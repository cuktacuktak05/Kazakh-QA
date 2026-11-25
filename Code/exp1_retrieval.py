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
os.environment.setdefault("PYTHONUTF8", "1") # Python 3.7+ respects this flag

import re, gc, json, time, math, pickle, hashlib, warnings, unicodedata
import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import faiss

from datasets import load_dataset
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
    "OpenAI/text-embedding-3-large",      # <-- via OpenAI API / REST fallback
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
            raise RuntimeError("The 'openai` package is not installed. pip install -U openai")
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("The environment variable OPENAI_API_KEY is not set.")
_openai_client = OpenAI()
return _openai_client

def openai_embeddings_via_requests(texts, model="text-embedding-3-large"):
"""Direct REST request to the OpenAI Embeddings API (Unicode resistant)."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not set.")
url = "https://api.openai.com/v1/embeddings "
headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json; charset=utf-8",
    }
    # Hardcoding UTF-8 JSON (without \uXXXX)
payload = {"model": model, "input": [("" if t is None else str(t)) for t in texts]}
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    r = requests.post(url, headers=headers, data=data, timeout=120)
    if r.status_code != 200:
        raise RuntimeError(f"OpenAI REST error {r.status_code}: {r.text[:500]}")
    resp = r.json()
    return [np.array(item["embedding"], dtype="float32") for item in resp["data"]]

# ========= Helpers =========
def normalize_ws(s: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s)).strip()

def simple_kz_tokenize(text: str):
    toks = re.findall(r"[A-Za-zÀ-EE-Ha-H0-9']+", text.lower())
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
    return os.path.join(CACHE_DIR, f"{kind}__{safe}__{key}.pkl")

def save_cache(path, obj):
    with open(path, "wb") as f:
        pickle.dump(obj, f)

def load_cache(path):
    return pickle.load(open(path, "rb")) if os.path.exists(path) else None

# ========= Load dataset =========
ret = load_dataset(DATASET_NAME)
split = next((s for s in SPLIT_ORDER if s in ret), list(ret.keys())[0])
print("Split:", split)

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

doc_ids  = list(docid_to_text.keys())
passages = [docid_to_text[d] for d in doc_ids]
print(f"Corpus size: {len(passages)}")

queries, gold_sets = [], []
for ex in ret[split]:
    queries.append(ex["query"])
    gold_sets.append(set(str(p["docid"]) for p in ex.get("positive_passages", [])))

idx2doc = {i: doc_ids[i] for i in range(len(doc_ids))}

# ========= Encoders =========
_ST_CACHE = {}

def encode_st(model_name: str, texts, bs=BATCH_ST, normalize=True):
    """SentenceTransformers encode with caching and OOM retry."""
    cp = cache_path("st_text", model_name, texts)
    cached = load_cache(cp)
    if cached is not None:
        return cached

    if model_name not in _ST_CACHE:
        _ST_CACHE[model_name] = SentenceTransformer(model_name, device=device, trust_remote_code=True)
    model = _ST_CACHE[model_name]

    try:
        X = model.encode(texts, batch_size=bs, show_progress_bar=True,
                         convert_to_numpy=True, normalize_embeddings=normalize).astype("float32")
    except RuntimeError as e:
        if "out of memory" in str(e).lower() and device == "cuda" and bs > 8:
            torch.cuda.empty_cache()
            print(f"[{model_name}] OOM: retry with smaller batch…")
            X = model.encode(texts, batch_size=max(8, bs//2), show_progress_bar=True,
                             convert_to_numpy=True, normalize_embeddings=normalize).astype("float32")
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
    #1) We are trying to use the official client
    try:
        client = get_openai_client()
        for i in tqdm(range(0, len(texts), bs), desc=f"OpenAI/{model} encode"):
            batch = []
            for t in texts[i:i+bs]:
                if t is None:
                    t = ""
t = str(t)
# strict transcoding
                batch.append(t.encode("utf-8", "ignore").decode("utf-8"))
            resp = client.embeddings.create(model=model, input=batch)
            embs.extend([np.array(d.embedding, dtype="float32") for d in resp.data])
        ok = True
    except Exception as e:
        print(f"[OpenAI client fallback] {e}")

    # 2) If the client failed, we use direct REST
if not ok.:
        embs = []
        for i in tqdm(range(0, len(texts), bs), desc=f"OpenAI REST/{model} encode"):
            batch = []
            for t in texts[i:i+bs]:
                if t is None:
                    t = ""
t = str(t)
batch.append(t) # REST itself will accept UTF-8 via json.dumps(..., ensure_ascii=False)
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
        ranks.append(first_hit_rank(idx.tolist(), gold_sets[qi], idx2doc))
    elapsed = time.time() - t0
