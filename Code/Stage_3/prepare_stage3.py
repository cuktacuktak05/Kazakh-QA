"""Audit input data and record provenance before downloading or generating."""
import datetime as dt
import hashlib
import importlib.metadata as metadata
import json

import pandas as pd
import psutil

from common import ROOT, RUN


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "logs").mkdir(exist_ok=True)
    dataset = ROOT / "datasets/dataset_fact_list_1129.csv"
    frame = pd.read_csv(dataset, encoding="utf-8-sig", keep_default_na=False)
    for col in ["Question", "Answer", "Context"]:
        if col not in frame:
            raise ValueError(f"Missing required column: {col}")
        frame[col] = frame[col].astype(str).str.strip()
    if frame.empty or frame.Question.eq("").any() or frame.Context.eq("").any():
        raise ValueError("Dataset must have non-empty questions and gold contexts")
    sources = [dataset, ROOT / "runs/retrieval/retrieval_summary.csv",
               ROOT / "Code/Stage_2_3/stage2_3_runner.py",
               ROOT / "Code/Stage_2_3/evaluate_stage2_3.py", ROOT / "Code/embedding_model.py"]
    sources += sorted((ROOT / "Code/Stage_3").glob("*.py"))
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    path = RUN / "audit.json"
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        dataset_key = str(dataset.relative_to(ROOT))
        expected = previous.get("source_sha256", {}).get(dataset_key) or previous.get("source_sha256", {}).get(dataset_key.replace('\\', '/'))
        if expected and expected != hashes[dataset_key]:
            raise ValueError("Dataset changed; set STAGE3_RUN_DIR to a new directory")
        print(f"Preserving existing audit: {path}")
        return
    versions = {}
    for package in ["torch", "transformers", "ragas", "sentence-transformers", "openai", "FlagEmbedding"]:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "not installed"
    audit = {"created_at": dt.datetime.now(dt.timezone(dt.timedelta(hours=7))).isoformat(),
             "dataset_rows": len(frame), "unique_contexts": frame.Context.nunique(),
             "duplicate_questions": int(frame.Question.duplicated().sum()),
             "empty_answer_indices": frame.index[frame.Answer.eq("")].tolist(),
             "source_sha256": hashes,
             "stage1_results": pd.read_csv(sources[1]).fillna("").to_dict("records"),
             "ram_total_gib": round(psutil.virtual_memory().total / 2**30, 2),
             "versions": versions,
             "design": {"generator": "issai/Llama-3.1-KazLLM-1.0-8B",
                        "retrievers": ["BAAI/bge-m3", "Snowflake/snowflake-arctic-embed-l-v2.0"],
                        "topk": 5, "threshold": 0.35, "seed": 42, "do_sample": False,
                        "max_input_tokens": 2048, "max_new_tokens": 64,
                        "repetition_penalty": 1.05, "device": "cpu", "dtype": "bfloat16"}}
    path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Audited {len(frame)} rows; {len(audit['empty_answer_indices'])} missing reference answers")


if __name__ == "__main__":
    main()
