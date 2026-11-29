# ===========================
# RAG Retrieval Benchmark (KazQAD)
# Models: BM25, BAAI/bge-m3, snowflake-arctic-embed-l-v2.0,
# intfloat/multilingual-e5-base (query:/passage:),
# sentence-transformers/LaBSE, OpenAI/text-embedding-3-large
# Metrics: Recall@1/3/5/10, MRR, DeltaCos, Time_s
# Chart: one common (grouped R columns@1/3/5/10)
# ===========================

# --- Force UTF-8 everywhere (to remove the 'ascii' codec ... errors) ---
import sys, io, os
if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
os.environ["PYTHONIOENCODING"] = "utf-8"
os.environ["LC_ALL"] = "C.UTF-8"
os.environ["LANG"] = "C.UTF-8"
os.environ.setdefault("PYTHONUTF8", "1")


from pathlib import Path

import re, gc, json, time, math, pickle, hashlib, warnings, unicodedata


import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import faiss

import pyarrow as pa
from datasets import Dataset


from rank_bm25 import BM25Okapi
from scipy import stats
from sentence_transformers import SentenceTransformer
from transformers import logging as hf_logging

warnings.filterwarnings("ignore")
hf_logging.set_verbosity_error()

# ========= Reproducibility =========
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

# ========= Config =========
DENSE_MODELS = [
    "BAAI/bge-m3",
    "snowflake/snowflake-arctic-embed-l-v2.0",
    "intfloat/multilingual-e5-base",      # <-- prefixes on
    "sentence-transformers/LaBSE",
    
]
USE_BM25      = True
KS            = [1, 3, 5, 10]
TOPK          = max(KS)
DATASET_NAME  = "issai/kazqad-retrieval"
SPLIT_ORDER   = ["validation", "test", "train"]

# batching / caching
BATCH_ST      = 64
CACHE_DIR     = "./emb_cache"
os.makedirs(CACHE_DIR, exist_ok=True)

# ========= OpenAI (client + REST fallback) =========
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
    _openai_client = None
except Exception:
    OPENAI_AVAILABLE = False
    _openai_client = None

import requests

def get_openai_client():
    global _openai_client
    if _openai_client is None:
        if not OPENAI_AVAILABLE:
            raise RuntimeError("The 'openai' package is not installed.")
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("The environment variable OPENAI_API_KEY is not set.")
        _openai_client = OpenAI()
    return _openai_client


def openai_embeddings_via_requests(texts, model="text-embedding-3-large"):
    """Direct REST request to the OpenAI Embeddings API."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not set.")

    url = "https://api.openai.com/v1/embeddings"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json; charset=utf-8",
    }

    payload = {
        "model": model,
        "input": [("" if t is None else str(t)) for t in texts],
    }

    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    r = requests.post(url, headers=headers, data=data, timeout=120)

    if r.status_code != 200:
        raise RuntimeError(f"OpenAI REST error {r.status_code}: {r.text[:500]}")

    resp = r.json()
    return [
        np.array(item["embedding"], dtype="float32")
        for item in resp["data"]
    ]

# ========= Helpers =========
def normalize_ws(s: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s)).strip()

def simple_kz_tokenize(text: str):
    toks = re.findall(r"[^\W_]+", str(text).casefold(), flags=re.UNICODE)
    return toks

def first_hit_rank(hits, gold_doc_set, idx2doc):
    if not gold_doc_set:
        return math.inf
    for pos, pid in enumerate(hits, start=1):
        if idx2doc[pid] in gold_doc_set:
            return pos
    return math.inf

def recall_at_k(ranks, k):
    arr = [r <= k for r in ranks]
    return float(np.mean(arr)) if arr else float("nan")

def mrr(ranks):
    vals = [0 if (not math.isfinite(r) or r <= 0) else 1.0 / r for r in ranks]
    return float(np.mean(vals)) if vals else float("nan")

def cosine_gap(pos_sims, neg_sims):
    if len(pos_sims) == 0 or len(neg_sims) == 0:
        return float("nan")
    return float(np.mean(pos_sims) - np.mean(neg_sims))

def needs_qp_prefix(model_name: str) -> bool:
    name = model_name.lower()
    return ("intfloat/multilingual-e5" in name) or ("/e5-" in name)

def apply_prefixes(texts, prefix: str):
    return [f"{prefix}{t}" for t in texts]

def _hash_key(name, texts):
    h = hashlib.sha256()
    h.update(name.encode("utf-8"))
    h.update(str(len(texts)).encode("utf-8"))
    if texts:
        h.update(texts[0][:256].encode("utf-8", "ignore"))
    return h.hexdigest()[:16]

def cache_path(kind, name, texts):
    key = _hash_key(name, texts)
    safe = re.sub(r"[/:]", "_", name)

    # Current cache naming format
    current_path = os.path.join(
        CACHE_DIR,
        f"{kind}__{safe}__{key}.pkl"
    )

    if os.path.exists(current_path):
        return current_path

    # Backward compatibility with existing passage/query caches
    if kind == "st_text":
        for old_kind in ("passage", "query"):
            old_path = os.path.join(
                CACHE_DIR,
                f"{safe}__{old_kind}_{key}.pkl"
            )

            if os.path.exists(old_path):
                return old_path

    return current_path

def save_cache(path, obj):
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def load_cache(path):
    if not os.path.exists(path):
        return None

    # Compatibility: cache created with NumPy 2.x,
    # while the current environment uses NumPy 1.26.x.
    import sys
    import numpy.core as np_core
    import numpy.core.numeric as np_core_numeric

    sys.modules.setdefault("numpy._core", np_core)
    sys.modules.setdefault("numpy._core.numeric", np_core_numeric)

    with open(path, "rb") as f:
        cached = pickle.load(f)

    if not isinstance(cached, np.ndarray):
        raise TypeError(f"Invalid embedding cache: {path}")

    return cached


# ========= Load dataset =========
# Read cached Arrow files directly.
# Workaround for datasets 3.0.2 incompatibility with List metadata.
# Original Arrow files are not modified.

cache_root = (
    Path.home()
    / ".cache"
    / "huggingface"
    / "datasets"
    / "issai___kazqad-retrieval"
)

ret = {}

for split_name in ["train", "validation", "test"]:
    matches = list(cache_root.rglob(f"*{split_name}.arrow"))

    if len(matches) != 1:
        raise RuntimeError(
            f"{split_name}: expected 1 Arrow file, "
            f"found {len(matches)}"
        )

    arrow_path = matches[0]

    try:
        table = pa.ipc.open_stream(arrow_path).read_all()
    except pa.ArrowInvalid:
        table = pa.ipc.open_file(arrow_path).read_all()

    # Remove incompatible metadata in memory only.
    table = table.replace_schema_metadata(None)
    ret[split_name] = Dataset(table)

    print(
        f"Loaded {split_name}: "
        f"{len(ret[split_name])} rows"
    )

# Preserve the original split selection order.
split = next(
    (s for s in SPLIT_ORDER if s in ret),
    list(ret.keys())[0]
)

print("Selected split:", split)

docid_to_text = {}

for ex in ret[split]:
    for p in ex.get("positive_passages", []):
        t = normalize_ws(p["text"])
        did = str(p["docid"])

        if did not in docid_to_text or len(t) > len(docid_to_text[did]):
            docid_to_text[did] = t

    for p in ex.get("negative_passages", []):
        t = normalize_ws(p["text"])
        did = str(p["docid"])

        if did not in docid_to_text or len(t) > len(docid_to_text[did]):
            docid_to_text[did] = t

doc_ids = list(docid_to_text.keys())
passages = [docid_to_text[d] for d in doc_ids]
docid_to_idx = {
    docid: idx
    for idx, docid in enumerate(doc_ids)
}

print(f"Corpus size: {len(passages)}")


queries = []
gold_sets = []
negative_sets = []

for ex in ret[split]:
    queries.append(ex["query"])

    positive_ids = set(
        str(p["docid"])
        for p in ex.get("positive_passages", [])
    )

    negative_ids = set(
        str(p["docid"])
        for p in ex.get("negative_passages", [])
    )

    gold_sets.append(positive_ids)
    negative_sets.append(negative_ids)


    # Check positive/negative passage availability per query.
num_no_positive = sum(len(s) == 0 for s in gold_sets)
num_no_negative = sum(len(s) == 0 for s in negative_sets)

num_overlap = sum(
    len(pos & neg) > 0
    for pos, neg in zip(gold_sets, negative_sets)
)

print(f"Queries without positive passages: {num_no_positive}")
print(f"Queries without negative passages: {num_no_negative}")
print(f"Queries with positive-negative overlap: {num_overlap}")

idx2doc = {
    i: doc_ids[i]
    for i in range(len(doc_ids))
}

print(f"Number of queries: {len(queries)}")


# ========= Encoders =========
_ST_CACHE = {}

# Cache-only mode: never recompute embeddings when cache is missing.
CACHE_ONLY = os.getenv("CACHE_ONLY", "0") == "1"

def encode_st(model_name: str, texts, bs=BATCH_ST, normalize=True):
    """SentenceTransformers encode with caching and OOM retry."""

    cp = cache_path("st_text", model_name, texts)
    cached = load_cache(cp)

    if cached is not None:
        if (
            cached.ndim == 2
            and cached.shape[0] == len(texts)
            and np.isfinite(cached).all()
        ):
            print(
                f"[CACHE HIT] {model_name}: "
                f"{cached.shape[0]} embeddings, "
                f"dimension={cached.shape[1]}"
            )
            return cached

        print(f"[CACHE INVALID] {model_name}: {cached.shape}")

    if CACHE_ONLY:
        raise RuntimeError(
            f"CACHE ONLY: Missing or invalid cache for "
            f"{model_name}, input_count={len(texts)}, path={cp}"
        )

    if model_name not in _ST_CACHE:
        _ST_CACHE[model_name] = SentenceTransformer(
            model_name,
            device=device,
            trust_remote_code=True
        )

    model = _ST_CACHE[model_name]

    try:
        X = model.encode(
            texts,
            batch_size=bs,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=normalize
        ).astype("float32")

    except RuntimeError as e:
        if "out of memory" in str(e).lower() and device == "cuda" and bs > 8:
            torch.cuda.empty_cache()
            print(f"[{model_name}] OOM: retry with smaller batch...")

            X = model.encode(
                texts,
                batch_size=max(8, bs // 2),
                show_progress_bar=True,
                convert_to_numpy=True,
                normalize_embeddings=normalize
            ).astype("float32")
        else:
            raise

    save_cache(cp, X)
    return X

def encode_openai(texts, model="text-embedding-3-large", bs=64, normalize=True):
    """OpenAI embeddings: client first, with Unicode error — REST fallback."""

    cp = cache_path("openai_text", model, texts)
    cached = load_cache(cp)

    if cached is not None:
        return cached

    embs = []
    ok = False

    # 1) Try the official OpenAI client
    try:
        client = get_openai_client()

        for i in tqdm(range(0, len(texts), bs), desc=f"OpenAI/{model} encode"):
            batch = []

            for t in texts[i:i + bs]:
                if t is None:
                    t = ""
                t = str(t)
                batch.append(t.encode("utf-8", "ignore").decode("utf-8"))

            resp = client.embeddings.create(model=model, input=batch)
            embs.extend([
                np.array(d.embedding, dtype="float32")
                for d in resp.data
            ])

        ok = True

    except Exception as e:
        print(f"[OpenAI client fallback] {e}")

    # 2) If the client failed, use direct REST
    if not ok:
        embs = []

        for i in tqdm(range(0, len(texts), bs), desc=f"OpenAI REST/{model} encode"):
            batch = []

            for t in texts[i:i + bs]:
                if t is None:
                    t = ""
                t = str(t)
                batch.append(t)

            vectors = openai_embeddings_via_requests(batch, model=model)
            embs.extend(vectors)

    X = np.vstack(embs).astype("float32")

    if normalize:
        X /= (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)

    save_cache(cp, X)
    return X


def encode_any(model_name: str, texts, bs=BATCH_ST, normalize=True):
    if model_name == "OpenAI/text-embedding-3-large":
        return encode_openai(texts, model="text-embedding-3-large", bs=bs, normalize=normalize)
    return encode_st(model_name, texts, bs=bs, normalize=normalize)


# ========= Evaluation =========
results = []
per_query_ranks = {}

# Store per-query positive and negative similarities for DeltaCos.
# We will only report DeltaCos if the original definition is verified.
delta_cos_values = {}


def evaluate_ranks(model_name, ranks, elapsed, delta_cos=float("nan")):
    """Calculate retrieval metrics and save per-query ranks."""
    row = {
        "Model": model_name,
        "Recall@1": recall_at_k(ranks, 1),
        "Recall@3": recall_at_k(ranks, 3),
        "Recall@5": recall_at_k(ranks, 5),
        "Recall@10": recall_at_k(ranks, 10),
        "MRR": mrr(ranks),
        "DeltaCos": delta_cos,
        "Time_s": float(elapsed),
    }

    results.append(row)
    per_query_ranks[model_name] = ranks

    print(
        f"{model_name}: "
        f"R@1={row['Recall@1']:.4f}, "
        f"R@3={row['Recall@3']:.4f}, "
        f"R@5={row['Recall@5']:.4f}, "
        f"R@10={row['Recall@10']:.4f}, "
        f"MRR={row['MRR']:.4f}, "
        f"DeltaCos={row['DeltaCos']:.4f}, "
        f"Time={elapsed:.2f}s"
    )


# ----- BM25 -----
if USE_BM25:
    print("\n== BM25 ==")
    t0 = time.time()

    toks = [simple_kz_tokenize(t) for t in passages]
    bm25 = BM25Okapi(toks)

    ranks = []

    for qi, q in enumerate(tqdm(queries, desc="BM25")):
        q_toks = simple_kz_tokenize(q)
        scores = bm25.get_scores(q_toks)
        idx = np.argsort(-scores)[:TOPK]

        rank = first_hit_rank(
            idx.tolist(),
            gold_sets[qi],
            idx2doc
        )
        ranks.append(rank)

    elapsed = time.time() - t0

    # BM25 không có cosine embeddings nên DeltaCos không áp dụng.
    evaluate_ranks("BM25", ranks, elapsed)


# ----- Dense retrieval models -----
for model_name in DENSE_MODELS:
    print(f"\n== {model_name} ==")

    t0 = time.time()

    # E5 requires different prefixes for queries and passages.
    if needs_qp_prefix(model_name):
        model_queries = apply_prefixes(queries, "query: ")
        model_passages = apply_prefixes(passages, "passage: ")
    else:
        model_queries = queries
        model_passages = passages

    # Encode passages and queries.
    passage_embeddings = encode_any(
        model_name,
        model_passages,
        bs=BATCH_ST,
        normalize=True
    )

    query_embeddings = encode_any(
        model_name,
        model_queries,
        bs=BATCH_ST,
        normalize=True
    )

    # Check embedding dimensions before FAISS indexing.
    if passage_embeddings.ndim != 2 or query_embeddings.ndim != 2:
        raise ValueError(
            f"Invalid embedding dimensions for {model_name}"
        )

    if passage_embeddings.shape[1] != query_embeddings.shape[1]:
        raise ValueError(
            f"Embedding dimension mismatch for {model_name}: "
            f"{passage_embeddings.shape[1]} vs "
            f"{query_embeddings.shape[1]}"
        )

    # FAISS inner product over normalized vectors = cosine similarity.
    index = faiss.IndexFlatIP(passage_embeddings.shape[1])

    index.add(
        np.ascontiguousarray(
            passage_embeddings,
            dtype="float32"
        )
    )

    scores, indices = index.search(
        np.ascontiguousarray(
            query_embeddings,
            dtype="float32"
        ),
        TOPK
    )

    # ========= Recall and MRR =========
    ranks = []

    for qi, hits in enumerate(indices):
        valid_hits = [
            int(pid)
            for pid in hits
            if pid >= 0
        ]

        rank = first_hit_rank(
            valid_hits,
            gold_sets[qi],
            idx2doc
        )

        ranks.append(rank)

    elapsed = time.time() - t0

    # ========= DeltaCos =========
    # Chỉ tính trên query có cả positive và negative passages.
    per_query_delta = []

    missing_positive_ids = 0
    missing_negative_ids = 0

    for qi, (positive_ids, negative_ids) in enumerate(
        zip(gold_sets, negative_sets)
    ):
        if not positive_ids or not negative_ids:
            continue

        # Chuyển docid thành chỉ số trong ma trận embedding.
        positive_indices = [
            docid_to_idx[docid]
            for docid in positive_ids
            if docid in docid_to_idx
        ]

        negative_indices = [
            docid_to_idx[docid]
            for docid in negative_ids
            if docid in docid_to_idx
        ]

        missing_positive_ids += (
            len(positive_ids) - len(positive_indices)
        )

        missing_negative_ids += (
            len(negative_ids) - len(negative_indices)
        )

        # Bỏ qua nếu không tìm thấy đủ hai nhóm passage.
        if not positive_indices or not negative_indices:
            continue

        # Embedding đã chuẩn hóa nên tích vô hướng chính là cosine.
        query_vector = query_embeddings[qi]

        positive_similarities = (
            passage_embeddings[positive_indices] @ query_vector
        )

        negative_similarities = (
            passage_embeddings[negative_indices] @ query_vector
        )

        delta = cosine_gap(
            positive_similarities,
            negative_similarities
        )

        if np.isfinite(delta):
            per_query_delta.append(delta)

    # Trung bình DeltaCos trên các query hợp lệ.
    delta_cos = (
        float(np.mean(per_query_delta))
        if per_query_delta
        else float("nan")
    )

    delta_cos_values[model_name] = per_query_delta

    print(
        f"{model_name}: DeltaCos={delta_cos:.4f}, "
        f"valid_queries={len(per_query_delta)}, "
        f"missing_positive_ids={missing_positive_ids}, "
        f"missing_negative_ids={missing_negative_ids}"
    )

    # Lưu kết quả của model hiện tại.
    evaluate_ranks(
        model_name,
        ranks,
        elapsed,
        delta_cos=delta_cos
    )

    # Release model and embedding memory before loading next model.
    del passage_embeddings
    del query_embeddings
    del index
    del scores
    del indices

    if model_name in _ST_CACHE:
        del _ST_CACHE[model_name]

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()



# ========= Save results =========
if not results:
    raise RuntimeError("No retrieval results were generated.")

results_df = pd.DataFrame(results)

os.makedirs("runs/retrieval", exist_ok=True)

summary_csv = "runs/retrieval/retrieval_summary.csv"
summary_json = "runs/retrieval/retrieval_summary.json"
per_query_csv = "runs/retrieval/retrieval_per_query.csv"

results_df.to_csv(summary_csv, index=False, encoding="utf-8-sig")

with open(summary_json, "w", encoding="utf-8") as f:
    json.dump(
        results,
        f,
        ensure_ascii=False,
        indent=2,
        allow_nan=True
    )

# Save the first relevant passage rank for every query and model.
per_query_rows = []

for model_name, ranks in per_query_ranks.items():
    for qi, rank in enumerate(ranks):
        per_query_rows.append({
            "Model": model_name,
            "Query_Index": qi,
            "Rank": rank if math.isfinite(rank) else None
        })

pd.DataFrame(per_query_rows).to_csv(
    per_query_csv,
    index=False,
    encoding="utf-8-sig"
)

print("\n===== RETRIEVAL SUMMARY =====")
print(results_df.to_string(index=False))

print("\nSaved:")
print(" -", summary_csv)
print(" -", summary_json)
print(" -", per_query_csv)


# ========= Plot Recall comparison =========
try:
    import matplotlib.pyplot as plt

    recall_columns = [
        "Recall@1",
        "Recall@3",
        "Recall@5",
        "Recall@10"
    ]

    plot_df = results_df.set_index("Model")[recall_columns]

    ax = plot_df.plot(
        kind="bar",
        figsize=(12, 6),
        width=0.8
    )

    ax.set_title("Retrieval Recall Comparison")
    ax.set_xlabel("Model")
    ax.set_ylabel("Recall")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(title="Metric")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()

    figure_path = "runs/retrieval/retrieval_recall_comparison.png"
    plt.savefig(figure_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(" -", figure_path)

except Exception as e:
    print(f"[Warning] Could not create Recall plot: {e}")

print("\nStage 1 retrieval evaluation finished.")
