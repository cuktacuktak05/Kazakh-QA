# -*- coding: utf-8 -*-
"""ideal_rag.py

FAISS retrieval pipeline (used by Stage 3 / RAG retrieval).
"""

import argparse
import hashlib
import os
import sys
from uuid import uuid4

import faiss
import numpy as np
import pandas as pd
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.documents import Document
from dotenv import load_dotenv
from tqdm import tqdm

_CODE_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_CODE_DIR)
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

for _env_path in (
    os.path.join(os.path.dirname(_REPO_ROOT), ".env"),
    os.path.join(_REPO_ROOT, ".env"),
):
    if os.path.exists(_env_path):
        load_dotenv(_env_path, override=False)

from embedding_model import load_embedding_model


def load_csv_safely(path: str) -> pd.DataFrame:
    """Read a CSV file, trying common delimiters while preserving UTF-8."""
    best_df, best_cols = None, -1
    for sep in [",", ";", "\t", "|"]:
        try:
            df_try = pd.read_csv(path, sep=sep, engine="python", encoding="utf-8-sig")
            if df_try.shape[1] > best_cols:
                best_df, best_cols = df_try, df_try.shape[1]
        except Exception:
            pass
    if best_df is None:
        best_df = pd.read_csv(path, engine="python", encoding="utf-8-sig")
    return best_df


def _cache_file(cache_dir: str, embedding_type: str, texts: list) -> str:
    h = hashlib.md5()
    h.update(embedding_type.encode("utf-8"))
    for t in texts:
        h.update(b"\n")
        h.update(t.encode("utf-8", errors="ignore"))
    return os.path.join(cache_dir, f"doc_vecs_{embedding_type}_{h.hexdigest()[:16]}.npy")


def run_rag_pipeline(
    contexts_path: str,
    qa_path: str,
    embedding_type: str = "bge-m3",
    output_prefix: str = "output",
    topk: int = 10,
    threshold: float = 0.35,
    cache_dir: str = None,
    limit: int = None,
) -> str:
    """Build a FAISS index over unique Context passages and retrieve top-k passages for each Question."""
    print("\n==============================")
    print(f" Running retrieval pipeline for model: {embedding_type.upper()}")
    print("==============================")

    df = load_csv_safely(contexts_path)
    if "Context" not in df.columns:
        raise ValueError("Contexts CSV must contain a 'Context' column.")

    texts_series = df["Context"].astype(str).str.strip().replace({"nan": ""})
    # Preserve order while deduplicating passages so duplicate contexts do not crowd top-k.
    texts = list(dict.fromkeys(t for t in texts_series.tolist() if t))
    docs = [Document(page_content=t) for t in texts]
    ids = [str(uuid4()) for _ in docs]

    emb = load_embedding_model(embedding_type)
    print(f"Loaded {embedding_type.upper()} embedding model ({len(docs)} unique contexts).")

    cache_dir = cache_dir or os.path.join(_REPO_ROOT, "emb_cache")
    os.makedirs(cache_dir, exist_ok=True)
    cp = _cache_file(cache_dir, embedding_type, texts)

    if os.path.exists(cp):
        print(f"Loading cached document embeddings from: {cp}")
        doc_vecs = np.load(cp).astype("float32")
    else:
        print("Encoding documents...")
        doc_vecs = np.array(
            emb.embed_documents([d.page_content for d in docs]), dtype="float32"
        )
        np.save(cp, doc_vecs)
        print(f"Saved document embedding cache to: {cp}")

    dim = doc_vecs.shape[1]
    ip_index = faiss.IndexFlatIP(dim)
    ip_index.add(doc_vecs)

    docstore = InMemoryDocstore({ids[i]: docs[i] for i in range(len(docs))})
    index_to_docstore_id = {i: ids[i] for i in range(len(docs))}
    vectorstore = FAISS(
        embedding_function=emb,
        index=ip_index,
        docstore=docstore,
        index_to_docstore_id=index_to_docstore_id,
        distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT,
    )

    qa_df = load_csv_safely(qa_path)
    if "Question" not in qa_df.columns:
        raise ValueError("QA CSV must contain a 'Question' column.")
    if limit is not None and limit > 0:
        qa_df = qa_df.head(limit).copy()

    topk_contexts = []
    print(f"Retrieving top-{topk} contexts using {embedding_type.upper()}...")
    for q in tqdm(qa_df["Question"].astype(str).fillna(""), desc="Retrieving"):
        if not q.strip():
            topk_contexts.append("")
            continue
        hits = vectorstore.similarity_search_with_score(q, k=topk)
        hits = [(doc, score) for doc, score in hits if score > threshold]
        top_context = " |&| ".join([doc.page_content for doc, _ in hits]) if hits else ""
        topk_contexts.append(top_context)

    qa_df["Retrieved_Context"] = topk_contexts
    out_path = f"{output_prefix}_{embedding_type}_retrieval.csv"
    out_dir = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(out_dir, exist_ok=True)
    qa_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"Saved retrieved contexts to: {out_path}")
    return out_path


def main():
    default_csv = os.path.join(_REPO_ROOT, "datasets", "dataset_fact_list_1129.csv")
    default_prefix = os.path.join(_REPO_ROOT, "runs", "retrieval_rag", "dataset_fact_list_1129")

    parser = argparse.ArgumentParser(description="FAISS dense retrieval pipeline.")
    parser.add_argument("--contexts", default=default_csv, help="Path to CSV with Context column.")
    parser.add_argument("--qa", default=default_csv, help="Path to CSV with Question column.")
    parser.add_argument("--embedding", default="bge-m3", help="Embedding model: bge-m3, snowflake, e5, labse.")
    parser.add_argument("--output-prefix", default=default_prefix, help="Output path prefix for retrieval CSV.")
    parser.add_argument("--topk", type=int, default=5, help="Top-k contexts to retrieve per question.")
    parser.add_argument("--threshold", type=float, default=0.35, help="Minimum cosine similarity threshold.")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit on number of QA rows.")
    args = parser.parse_args()

    run_rag_pipeline(
        contexts_path=args.contexts,
        qa_path=args.qa,
        embedding_type=args.embedding,
        output_prefix=args.output_prefix,
        topk=args.topk,
        threshold=args.threshold,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
