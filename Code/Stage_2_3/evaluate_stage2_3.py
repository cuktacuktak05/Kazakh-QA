# -*- coding: utf-8 -*-
"""
Evaluate Stage 2.3 predictions using RAGAS Answer Correctness (matching Code/ragas.py).

Supports:
  - Wide CSV (`predictions.csv`) containing any subset of:
    `Zero_Shot_Answer`, `Ideal_RAG_Answer`, `Retrieved_RAG_Answer`, or `Generated_Answer`.
  - Detailed JSONL (`predictions.jsonl`) produced by stage2_3_runner.py.
  - Optional `--reference` dataset verification (aligning `sample_index`, `Question`, `Answer`).

Outputs into `--output-dir`:
  - `answer_correctness_by_sample.csv`
  - `summary_answer_correctness.csv`
  - `evaluation_report.json`
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import logging
import os
import re
import sys
import warnings
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from datasets import Dataset
from dotenv import load_dotenv
from openai import AsyncOpenAI
from ragas import RunConfig, aevaluate
from ragas.embeddings import OpenAIEmbeddings as RagasOpenAIEmbeddings
from ragas.llms import llm_factory

with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    from ragas.metrics import answer_correctness


LOGGER = logging.getLogger("evaluate_stage2_3")

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent.parent

CONDITION_SPEC = [
    ("Zero-Shot", "Zero_Shot_Answer", "Zero_Shot_Status", "Zero_Shot"),
    ("Ideal-RAG", "Ideal_RAG_Answer", "Ideal_RAG_Status", "Ideal_RAG"),
    ("Retrieved-RAG", "Retrieved_RAG_Answer", "Retrieved_RAG_Status", "Retrieved_RAG"),
    ("Generated", "Generated_Answer", "status", "Generated"),
]


def configure_logging(level_name: str) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    if hasattr(sys.stderr, "reconfigure"):
        try:
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    level = getattr(logging, level_name.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )


def load_env_files() -> list[Path]:
    candidates = [
        Path.cwd() / ".env",
        _THIS_DIR / ".env",
        _REPO_ROOT / ".env",
        _REPO_ROOT.parent / ".env",
    ]
    loaded: list[Path] = []
    seen: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in seen or not resolved.exists():
            continue
        seen.add(resolved)
        load_dotenv(resolved, override=False)
        loaded.append(resolved)
    return loaded


def _resolve_path(path_str: str) -> Path:
    path = Path(path_str)
    if path.exists():
        return path
    repo_relative = _REPO_ROOT / path_str
    if repo_relative.exists():
        return repo_relative
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Stage 2.3 predictions using RAGAS answer_correctness."
    )
    parser.add_argument(
        "--predictions",
        default="runs/stage_2_3/predictions.csv",
        help="Path to wide CSV or detailed JSONL created by stage2_3_runner.py.",
    )
    parser.add_argument(
        "--reference",
        default=None,
        help=(
            "Optional reference dataset (CSV/JSON/JSONL) to verify 1-to-1 ID/Question/Answer alignment."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default="runs/stage2_3_evaluation",
        help="Directory for evaluation CSV and JSON reports.",
    )
    parser.add_argument(
        "--judge-model",
        default=os.getenv("RAGAS_JUDGE_MODEL", "gpt-4o-mini"),
        help="OpenAI evaluator LLM for RAGAS answer_correctness (default: gpt-4o-mini).",
    )
    parser.add_argument(
        "--embedding-model",
        default=os.getenv("RAGAS_EMBEDDING_MODEL", "text-embedding-3-small"),
        help="OpenAI embedding model for RAGAS answer similarity component.",
    )
    parser.add_argument("--timeout", type=int, default=120, help="Per-request timeout (seconds) for RAGAS.")
    parser.add_argument("--max-retries", type=int, default=3, help="Max retries per RAGAS request.")
    parser.add_argument("--max-workers", type=int, default=4, help="Parallel workers for RAGAS executor.")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args()


def _read_csv_utf8(path: Path) -> pd.DataFrame:
    best_df: pd.DataFrame | None = None
    best_cols = -1
    last_err: Exception | None = None
    for sep in [",", ";", "\t", "|"]:
        try:
            df_try = pd.read_csv(
                path,
                sep=sep,
                engine="python",
                encoding="utf-8-sig",
                dtype=str,
                keep_default_na=False,
            )
            if df_try.shape[1] > best_cols:
                best_df, best_cols = df_try, df_try.shape[1]
        except Exception as exc:
            last_err = exc
    if best_df is None:
        raise ValueError(f"Failed to parse CSV {path}: {last_err}")
    return best_df


def load_predictions(path: Path) -> tuple[pd.DataFrame, list[tuple[str, str, str, str]]]:
    """Load wide CSV or detailed JSONL predictions and validate schema."""
    if not path.exists():
        raise FileNotFoundError(f"Predictions file not found: {path.resolve()}")

    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        records: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    records.append(json.loads(stripped))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSONL at {path}:{line_no}: {exc}") from exc
        if not records:
            raise ValueError(f"Predictions JSONL is empty: {path}")

        long_df = pd.DataFrame(records)
        for req in ("sample_index", "condition", "Question", "Answer", "Generated_Answer"):
            if req not in long_df.columns:
                raise ValueError(f"Missing required field '{req}' in JSONL {path}. Found: {long_df.columns.tolist()}")
        long_df["sample_index"] = long_df["sample_index"].astype(int)
        if long_df.duplicated(subset=["sample_index", "condition"]).any():
            raise ValueError(f"Duplicate (sample_index, condition) entries found in {path}.")

        cond_map = {
            "zero_shot": ("Zero_Shot_Answer", "Zero_Shot_Status"),
            "ideal_rag": ("Ideal_RAG_Answer", "Ideal_RAG_Status"),
            "retrieved_rag": ("Retrieved_RAG_Answer", "Retrieved_RAG_Status"),
        }
        wide_rows: list[dict[str, Any]] = []
        for s_idx, group in long_df.groupby("sample_index", sort=True):
            recs = group.to_dict("records")
            base = recs[0]
            row_out: dict[str, Any] = {
                "sample_index": int(s_idx),
                "Question": str(base.get("Question", "")).strip(),
                "Answer": str(base.get("Answer", "")).strip(),
            }
            for r in recs:
                cond = str(r["condition"])
                if cond not in cond_map:
                    raise ValueError(f"Unsupported condition '{cond}' in {path}")
                ans_col, st_col = cond_map[cond]
                row_out[ans_col] = str(r.get("Generated_Answer", "")).strip()
                row_out[st_col] = str(r.get("status", "ok")).strip() or "ok"
            wide_rows.append(row_out)
        df = pd.DataFrame(wide_rows)
    elif suffix == ".csv":
        df = _read_csv_utf8(path)
        for req in ("Question", "Answer"):
            if req not in df.columns:
                raise ValueError(f"Missing required column '{req}' in {path}. Found: {df.columns.tolist()}")
        if "sample_index" not in df.columns:
            df.insert(0, "sample_index", range(len(df)))
        else:
            try:
                df["sample_index"] = df["sample_index"].astype(int)
            except ValueError as exc:
                raise ValueError(f"Column 'sample_index' in {path} must be integer.") from exc
    else:
        raise ValueError(f"Unsupported predictions format '{suffix}'. Use .csv or .jsonl.")

    if df.empty:
        raise ValueError(f"Predictions file contains 0 rows: {path}")
    if df["sample_index"].duplicated().any():
        dups = df.loc[df["sample_index"].duplicated(), "sample_index"].tolist()[:10]
        raise ValueError(f"Duplicate sample_index values found in predictions: {dups}")

    df = df.copy()
    df["Question"] = df["Question"].fillna("").astype(str).map(lambda x: x.strip())
    df["Answer"] = df["Answer"].fillna("").astype(str).map(lambda x: x.strip())
    if df["Question"].eq("").any():
        bad = df.loc[df["Question"].eq(""), "sample_index"].tolist()[:10]
        raise ValueError(f"Empty Question found in predictions at sample_index: {bad}")

    active_conditions: list[tuple[str, str, str, str]] = []
    for cond_name, ans_col, status_col, prefix in CONDITION_SPEC:
        if ans_col in df.columns:
            df[ans_col] = df[ans_col].fillna("").astype(str).map(lambda x: x.strip())
            if status_col not in df.columns:
                df[status_col] = "ok"
            else:
                df[status_col] = df[status_col].fillna("").astype(str).replace({"": "ok"})
            active_conditions.append((cond_name, ans_col, status_col, prefix))

    if not active_conditions:
        expected_cols = [spec[1] for spec in CONDITION_SPEC]
        raise ValueError(
            f"No prediction answer columns found in {path}. Expected at least one of: {expected_cols}; "
            f"found: {df.columns.tolist()}"
        )

    return df.sort_values("sample_index").reset_index(drop=True), active_conditions


def verify_against_reference(pred_df: pd.DataFrame, ref_path: Path) -> dict[str, Any]:
    """Verify 1-to-1 sample_index, Question, and Answer alignment with reference dataset."""
    if not ref_path.exists():
        raise FileNotFoundError(f"Reference dataset not found: {ref_path.resolve()}")

    suffix = ref_path.suffix.lower()
    if suffix == ".csv":
        ref_df = _read_csv_utf8(ref_path)
    elif suffix == ".jsonl":
        with ref_path.open("r", encoding="utf-8") as f:
            ref_df = pd.DataFrame([json.loads(line) for line in f if line.strip()])
    elif suffix == ".json":
        with ref_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        if isinstance(payload, dict):
            for key in ("data", "records", "rows", "items"):
                if isinstance(payload.get(key), list):
                    payload = payload[key]
                    break
        ref_df = pd.DataFrame(payload)
    else:
        raise ValueError(f"Unsupported reference format '{suffix}'.")

    for req in ("Question", "Answer"):
        if req not in ref_df.columns:
            raise ValueError(f"Reference dataset missing '{req}' column: {ref_path}")
    if "sample_index" not in ref_df.columns:
        ref_df.insert(0, "sample_index", range(len(ref_df)))
    else:
        ref_df["sample_index"] = ref_df["sample_index"].astype(int)

    ref_by_idx = ref_df.set_index("sample_index")
    missing_ids = [int(i) for i in pred_df["sample_index"] if int(i) not in ref_by_idx.index]
    if missing_ids:
        raise ValueError(f"Prediction sample_index not found in reference dataset: {missing_ids[:10]}")

    q_mismatches: list[int] = []
    a_mismatches: list[int] = []
    for _, row in pred_df.iterrows():
        s_idx = int(row["sample_index"])
        ref_row = ref_by_idx.loc[s_idx]
        ref_q = str(ref_row["Question"]).strip()
        ref_a = str(ref_row["Answer"]).strip()
        if row["Question"] != ref_q:
            q_mismatches.append(s_idx)
        if row["Answer"] != ref_a:
            a_mismatches.append(s_idx)

    if q_mismatches or a_mismatches:
        raise ValueError(
            f"Reference alignment mismatch! Question mismatches={q_mismatches[:10]}, "
            f"Answer mismatches={a_mismatches[:10]}."
        )

    LOGGER.info(
        "Reference verification PASSED: %d prediction rows matched 1-to-1 with %s.",
        len(pred_df),
        ref_path.resolve(),
    )
    return {
        "reference_path": str(ref_path.resolve()),
        "verified_rows": int(len(pred_df)),
        "question_mismatches": 0,
        "answer_mismatches": 0,
    }


def _norm_text(s: str) -> str:
    s = re.sub(r"\s+", " ", (s or "").strip())
    s = re.sub(r"[\s\.\,\!\?\:\;\"'“”»«\)\(\]\[\}\{]+$", "", s)
    return s.replace("–", "-").replace("—", "-").casefold()


def _tokenize_unicode(s: str) -> list[str]:
    return re.findall(r"[^\W_]+", _norm_text(s), flags=re.UNICODE)


def compute_em_f1(pred: str, gold: str) -> tuple[float, float]:
    if not gold:
        return float("nan"), float("nan")
    em = 1.0 if _norm_text(pred) == _norm_text(gold) else 0.0
    p_toks = _tokenize_unicode(pred)
    g_toks = _tokenize_unicode(gold)
    if not p_toks or not g_toks:
        f1 = 1.0 if (not p_toks and not g_toks) else 0.0
        return em, f1
    common = Counter(p_toks) & Counter(g_toks)
    overlap = sum(common.values())
    if overlap == 0:
        return em, 0.0
    prec = overlap / len(p_toks)
    rec = overlap / len(g_toks)
    return em, (2.0 * prec * rec) / (prec + rec)


async def score_condition(
    df: pd.DataFrame,
    cond_name: str,
    answer_col: str,
    status_col: str,
    prefix: str,
    judge_llm: Any,
    judge_embeddings: Any,
    run_config: RunConfig,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Score one condition with RAGAS answer_correctness + supplementary EM/F1."""
    n_total = len(df)
    ok_mask = df[status_col].eq("ok")
    has_gt_mask = df["Answer"].ne("")
    scorable_mask = ok_mask & has_gt_mask

    n_failed_gen = int((~ok_mask).sum())
    n_empty_gt = int((~has_gt_mask).sum())

    if n_failed_gen > 0:
        LOGGER.warning("%s: %d row(s) have failed generation status and will be excluded from mean.", cond_name, n_failed_gen)
    if n_empty_gt > 0:
        LOGGER.warning("%s: %d row(s) have empty ground-truth Answer and will be excluded from RAGAS scoring.", cond_name, n_empty_gt)

    ac_scores = [float("nan")] * n_total
    em_scores = [float("nan")] * n_total
    f1_scores = [float("nan")] * n_total

    scorable_indices = df.index[scorable_mask].tolist()
    if scorable_indices:
        sub = df.loc[scorable_indices]
        dataset = Dataset.from_dict(
            {
                "question": sub["Question"].tolist(),
                "answer": sub[answer_col].tolist(),
                "ground_truth": sub["Answer"].tolist(),
            }
        )
        metric_instance = copy.deepcopy(answer_correctness)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            eval_res = await aevaluate(
                dataset,
                metrics=[metric_instance],
                llm=judge_llm,
                embeddings=judge_embeddings,
                run_config=run_config,
                raise_exceptions=False,
                show_progress=True,
            )
        score_df = eval_res.to_pandas()
        if len(score_df) != len(scorable_indices):
            raise RuntimeError(
                f"RAGAS returned {len(score_df)} rows, expected {len(scorable_indices)} for {cond_name}."
            )
        ragas_col = [float(x) if pd.notna(x) else float("nan") for x in score_df["answer_correctness"].tolist()]
        if all(np.isnan(x) for x in ragas_col):
            raise RuntimeError(
                f"RAGAS evaluation failed for all {len(scorable_indices)} row(s) in '{cond_name}' "
                "(all scores are NaN). Check API credentials, base_url, model name, and rate limits."
            )
        for pos, df_idx in enumerate(scorable_indices):
            ac_scores[df_idx] = ragas_col[pos]
            em, f1 = compute_em_f1(df.at[df_idx, answer_col], df.at[df_idx, "Answer"])
            em_scores[df_idx] = em
            f1_scores[df_idx] = f1

    out_df = pd.DataFrame(
        {
            "sample_index": df["sample_index"].tolist(),
            f"{prefix}_Answer": df[answer_col].tolist(),
            f"{prefix}_Status": df[status_col].tolist(),
            f"{prefix}_Answer_Correctness": ac_scores,
            f"{prefix}_Exact_Match_Norm": em_scores,
            f"{prefix}_Token_F1": f1_scores,
        }
    )

    valid_ac = [x for x in ac_scores if not np.isnan(x)]
    valid_em = [x for x in em_scores if not np.isnan(x)]
    valid_f1 = [x for x in f1_scores if not np.isnan(x)]
    non_empty_preds = int((df.loc[ok_mask, answer_col] != "").sum())

    summary = {
        "Condition": cond_name,
        "N_Total": n_total,
        "N_Generation_OK": int(ok_mask.sum()),
        "N_Generation_Failed": n_failed_gen,
        "N_Empty_Ground_Truth": n_empty_gt,
        "N_Scored_RAGAS": len(valid_ac),
        "Mean_Answer_Correctness": round(float(np.mean(valid_ac)), 6) if valid_ac else None,
        "Std_Answer_Correctness": round(float(np.std(valid_ac, ddof=0)), 6) if valid_ac else None,
        "Supplementary_Mean_Exact_Match_Norm": round(float(np.mean(valid_em)), 6) if valid_em else None,
        "Supplementary_Mean_Token_F1": round(float(np.mean(valid_f1)), 6) if valid_f1 else None,
        "Non_Empty_Answer_Rate": round(non_empty_preds / max(1, int(ok_mask.sum())), 6),
    }
    return out_df, summary


def main() -> None:
    args = parse_args()
    configure_logging(args.log_level)
    loaded_envs = load_env_files()
    if loaded_envs:
        LOGGER.info("Loaded environment files: %s", [str(p) for p in loaded_envs])

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "OPENAI_API_KEY is required by the repository's RAGAS answer_correctness evaluator "
            "(Code/ragas.py). Set OPENAI_API_KEY (and optionally OPENAI_BASE_URL) in .env."
        )

    pred_path = _resolve_path(args.predictions)
    df, active_conditions = load_predictions(pred_path)
    LOGGER.info(
        "Loaded %d prediction row(s) from %s with conditions: %s",
        len(df),
        pred_path.resolve(),
        [c[0] for c in active_conditions],
    )

    ref_verification: dict[str, Any] | None = None
    if args.reference:
        ref_verification = verify_against_reference(df, _resolve_path(args.reference))

    base_url = os.getenv("OPENAI_BASE_URL") or None
    judge_model = args.judge_model
    embedding_model = args.embedding_model

    if not base_url and api_key.startswith("sk-or-v1-"):
        base_url = "https://openrouter.ai/api/v1"
        LOGGER.info("Detected OpenRouter API key prefix ('sk-or-v1-'); using base_url=%s", base_url)
    if base_url and "openrouter.ai" in base_url:
        if "/" not in judge_model:
            judge_model = f"openai/{judge_model}"
        if "/" not in embedding_model:
            embedding_model = f"openai/{embedding_model}"

    client_kwargs: dict[str, Any] = {"api_key": api_key}
    if base_url:
        client_kwargs["base_url"] = base_url

    run_config = RunConfig(
        timeout=args.timeout,
        max_retries=args.max_retries,
        max_workers=args.max_workers,
    )

    async def _run_all() -> tuple[pd.DataFrame, list[dict[str, Any]]]:
        openai_client = AsyncOpenAI(**client_kwargs)
        try:
            judge_llm = llm_factory(judge_model, client=openai_client)
            judge_embeddings = RagasOpenAIEmbeddings(client=openai_client, model=embedding_model)
            out_detail = df[["sample_index", "Question", "Answer"]].copy()
            out_summaries: list[dict[str, Any]] = []
            for cond_name, ans_col, status_col, prefix in active_conditions:
                LOGGER.info(
                    "Evaluating condition '%s' (judge=%s, emb=%s)...",
                    cond_name,
                    judge_model,
                    embedding_model,
                )
                cond_df, cond_summary = await score_condition(
                    df=df,
                    cond_name=cond_name,
                    answer_col=ans_col,
                    status_col=status_col,
                    prefix=prefix,
                    judge_llm=judge_llm,
                    judge_embeddings=judge_embeddings,
                    run_config=run_config,
                )
                out_detail = out_detail.merge(cond_df, on="sample_index", how="inner", validate="one_to_one")
                out_summaries.append(cond_summary)
            return out_detail, out_summaries
        finally:
            await openai_client.close()

    detail_df, summaries = asyncio.run(_run_all())

    paired_deltas: dict[str, float | None] = {}
    if "Zero_Shot_Answer_Correctness" in detail_df.columns and "Ideal_RAG_Answer_Correctness" in detail_df.columns:
        detail_df["AC_Delta_Ideal_Minus_ZeroShot"] = (
            detail_df["Ideal_RAG_Answer_Correctness"] - detail_df["Zero_Shot_Answer_Correctness"]
        )
        paired_deltas["Ideal_RAG_minus_Zero_Shot"] = (
            round(float(detail_df["AC_Delta_Ideal_Minus_ZeroShot"].mean(skipna=True)), 6)
            if detail_df["AC_Delta_Ideal_Minus_ZeroShot"].notna().any()
            else None
        )
    if "Zero_Shot_Answer_Correctness" in detail_df.columns and "Retrieved_RAG_Answer_Correctness" in detail_df.columns:
        detail_df["AC_Delta_Retrieved_Minus_ZeroShot"] = (
            detail_df["Retrieved_RAG_Answer_Correctness"] - detail_df["Zero_Shot_Answer_Correctness"]
        )
        paired_deltas["Retrieved_RAG_minus_Zero_Shot"] = (
            round(float(detail_df["AC_Delta_Retrieved_Minus_ZeroShot"].mean(skipna=True)), 6)
            if detail_df["AC_Delta_Retrieved_Minus_ZeroShot"].notna().any()
            else None
        )
    if "Ideal_RAG_Answer_Correctness" in detail_df.columns and "Retrieved_RAG_Answer_Correctness" in detail_df.columns:
        detail_df["AC_Delta_Retrieved_Minus_Ideal"] = (
            detail_df["Retrieved_RAG_Answer_Correctness"] - detail_df["Ideal_RAG_Answer_Correctness"]
        )
        paired_deltas["Retrieved_RAG_minus_Ideal_RAG"] = (
            round(float(detail_df["AC_Delta_Retrieved_Minus_Ideal"].mean(skipna=True)), 6)
            if detail_df["AC_Delta_Retrieved_Minus_Ideal"].notna().any()
            else None
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    detail_path = output_dir / "answer_correctness_by_sample.csv"
    summary_path = output_dir / "summary_answer_correctness.csv"
    report_path = output_dir / "evaluation_report.json"

    detail_df.to_csv(detail_path, index=False, encoding="utf-8-sig")
    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")

    report = {
        "predictions_path": str(pred_path.resolve()),
        "reference_verification": ref_verification,
        "evaluator_config": {
            "primary_metric": "ragas.metrics.answer_correctness",
            "judge_model": judge_model,
            "embedding_model": embedding_model,
            "openai_base_url": base_url or "default",
            "supplementary_metrics": ["Normalized_EM", "Token_F1"],
        },
        "summary_by_condition": summaries,
        "paired_answer_correctness_deltas": paired_deltas,
        "outputs": {
            "per_sample_csv": str(detail_path.resolve()),
            "summary_csv": str(summary_path.resolve()),
            "report_json": str(report_path.resolve()),
        },
    }
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\n=== Stage 2.3 Evaluation Summary ===")
    print(summary_df.to_string(index=False))
    if paired_deltas:
        print("\nPaired Answer Correctness deltas:")
        for key, val in paired_deltas.items():
            print(f"  {key}: {val}")
    print(f"\nSaved per-sample scores: {detail_path.resolve()}")
    print(f"Saved summary CSV:       {summary_path.resolve()}")
    print(f"Saved evaluation report: {report_path.resolve()}")


if __name__ == "__main__":
    main()
