"""Batch equivalent of ideal_rag.py with passage scores and gold-hit diagnostics."""
import argparse
import hashlib
import json
import sys
import time

import faiss
import numpy as np
import pandas as pd
import torch
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError

from common import ROOT, RUN
sys.path.insert(0, str(ROOT / "Code"))
from embedding_model import STEmbeddingsSnowflake, BGEM3EmbeddingsLC

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--embedding", choices=["bge-m3", "snowflake"], required=True)
    args = parser.parse_args()
    torch.set_num_threads(8)
    name = args.embedding
    started = time.perf_counter()
    frame = pd.read_csv(ROOT / "datasets/dataset_fact_list_1129.csv", encoding="utf-8-sig", keep_default_na=False)
    texts = list(dict.fromkeys(t for t in frame.Context.astype(str).str.strip() if t))
    if name == "snowflake":
        emb = STEmbeddingsSnowflake(model_name=str(RUN / "models/arctic"), device="cpu", batch_size=8)
    else:
        try:
            local = snapshot_download("BAAI/bge-m3", local_files_only=True)
        except LocalEntryNotFoundError:
            local = snapshot_download("BAAI/bge-m3")
        emb = BGEM3EmbeddingsLC(model_name=local, device="cpu", batch_size=8)
    out = RUN / "retrieval"
    out.mkdir(parents=True, exist_ok=True)
    digest = hashlib.md5()
    digest.update(name.encode())
    for text in texts:
        digest.update(b"\n")
        digest.update(text.encode("utf-8", errors="ignore"))
    original_cache = ROOT / "emb_cache" / f"doc_vecs_{name}_{digest.hexdigest()[:16]}.npy"
    cache = original_cache if original_cache.exists() else out / f"doc_vecs_{name}.npy"
    if cache.exists():
        docs = np.load(cache).astype("float32")
        print("Using document cache", cache, docs.shape, flush=True)
    else:
        docs = np.array(emb.embed_documents(texts), dtype="float32")
        np.save(cache, docs)
    if docs.shape[0] != len(texts):
        raise ValueError("Document-cache length mismatch")
    query_cache = out / f"query_vecs_{name}.npy"
    if query_cache.exists():
        queries = np.load(query_cache).astype("float32")
    else:
        questions = frame.Question.astype(str).tolist()
        if name == "snowflake":
            queries = emb.model.encode(questions, batch_size=8, convert_to_numpy=True,
                                       normalize_embeddings=False, show_progress_bar=True).astype("float32")
        else:
            queries = emb.model.encode(questions, batch_size=8, max_length=2048)["dense_vecs"].astype("float32")
        faiss.normalize_L2(queries)
        np.save(query_cache, queries)
    if queries.shape != (len(frame), docs.shape[1]):
        raise ValueError("Query-cache shape mismatch")
    index = faiss.IndexFlatIP(docs.shape[1])
    index.add(docs)
    scores, indices = index.search(queries, 10)
    retrieved = []
    details = []
    for i, row in frame.iterrows():
        top5 = [(int(j), float(s)) for j, s in zip(indices[i, :5], scores[i, :5]) if j >= 0 and s > 0.35]
        retrieved.append(" |&| ".join(texts[j] for j, s in top5))
        gold = str(row.Context).strip()
        rank = next((rank for rank, j in enumerate(indices[i], 1) if j >= 0 and texts[j] == gold), None)
        details.append({"sample_index": i, "gold_rank_top10": rank,
                        "gold_hit_top5_before_threshold": rank is not None and rank <= 5,
                        "gold_hit_top5_after_threshold": any(texts[j] == gold for j, s in top5),
                        "retained_passages": len(top5), "context_characters": len(retrieved[-1]),
                        "top10": [{"passage_index": int(j), "score": float(s)} for j, s in zip(indices[i], scores[i]) if j >= 0]})
    frame["Retrieved_Context"] = retrieved
    path = out / f"dataset_fact_list_1129_{name}_retrieval.csv"
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    with (out / f"{name}_per_query.jsonl").open("w", encoding="utf-8") as stream:
        for detail in details:
            stream.write(json.dumps(detail, ensure_ascii=False) + "\n")
    summary = {"embedding": name, "rows": len(frame), "unique_contexts": len(texts),
               "topk": 5, "threshold": 0.35, "query_encoding_batch_size": 8,
               "elapsed_s": round(time.perf_counter() - started, 2),
               "gold_hit_top5_before_threshold": float(np.mean([r['gold_hit_top5_before_threshold'] for r in details])),
               "gold_hit_top5_after_threshold": float(np.mean([r['gold_hit_top5_after_threshold'] for r in details])),
               "empty_contexts": sum(not x for x in retrieved),
               "mean_retained_passages": float(np.mean([r['retained_passages'] for r in details])),
               "dataset": str(path.relative_to(ROOT)), "document_cache": str(cache),
               "note": "Exact gold-context hit on local corpus, not Stage 1 KazQAD benchmark Recall."}
    legacy = ROOT / "runs/retrieval_rag/dataset_fact_list_1129_bge-m3_retrieval.csv"
    if name == "bge-m3" and legacy.exists():
        old = pd.read_csv(legacy, encoding="utf-8-sig", keep_default_na=False)
        summary["legacy_contexts_equal"] = int(frame.Retrieved_Context.eq(old.Retrieved_Context).sum())
    (out / f"{name}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
