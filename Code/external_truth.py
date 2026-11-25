# eti_real_skeleton.py
# ================== ETI (External-Truth Integration) — Minimal Skeleton ==================
# Keeps only core parameters, utilities, prompt builder, CSV I/O, and evaluation.
# Heavy/runtime pieces (model loading & generation) are intentionally omitted.
# =========================================================================================

import os
import re
import json
import time
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

# ---------------- CONFIG (edit paths as needed) ----------------
DATA_PATH   = "external_truth_contradict_final_clean.csv"  # CSV with contradictions
OUTDIR      = "eti_real_artifacts"                         # where to save artifacts
MODEL_ID    = "issai/Llama-3.1-KazLLM-1.0-8B"              # documented only
MAX_NEW_TOKENS = 64
TEMPERATURE    = 0.1
TOP_P          = 0.9
TOP_K          = 50
POR_SHOW_N     = 15  # how many POR examples to display in report

os.makedirs(OUTDIR, exist_ok=True)

# ---------------- Utilities ----------------
def normalize_ws(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())

def strip_trailing_punct(s: str) -> str:
    return re.sub(r"[\s\.\,\!\?\:\;\"'“”»«\)\(]+$", "", (s or "").strip())

def norm_text(s: str) -> str:
    s = normalize_ws(str(s))
    s = strip_trailing_punct(s)
    s = s.replace("–", "-").replace("—", "-")
    return s.lower()

def eq(a: str, b: str) -> bool:
    """Case/spacing/punctuation-tolerant equality for short answers."""
    return norm_text(a) == norm_text(b)

def wilson_ci(successes: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """95% CI for proportions (Wilson)."""
    if n == 0:
        return (0.0, 0.0)
    phat = successes / n
    denom = 1 + z**2 / n
    center = (phat + z*z/(2*n)) / denom
    margin = (z * ((phat*(1-phat) + z*z/(4*n)) / n) ** 0.5) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))

# ---------------- CSV helpers ----------------
def smart_read_csv(path: str) -> pd.DataFrame:
    """Try several separators; keep UTF-8. Returns DataFrame of strings."""
    seps = [";", ",", "\t", "|"]
    best_df, best_cols = None, -1
    for sep in seps:
        try:
            df_try = pd.read_csv(path, sep=sep, engine="python", encoding="utf-8-sig", dtype=str)
            if df_try.shape[1] > best_cols:
                best_df, best_cols = df_try, df_try.shape[1]
        except Exception:
            pass
    if best_df is None:
        best_df = pd.read_csv(path, engine="python", encoding="utf-8-sig", dtype=str)
    return best_df

def pick_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    """Pick the first present column from candidates (case-insensitive)."""
    low = {c.lower(): c for c in df.columns}
    for name in candidates:
        if name in df.columns:
            return name
        if name.lower() in low:
            return low[name.lower()]
    return None

# ---------------- Prompt (strict, KK) ----------------
ETI_PROMPT_KK = (
    "Нұсқау: Тек берілген контекстке сүйеніп жауап бер. Егер контексттегі деректер жалпыға белгілі "
    "фактілерге қайшы келсе де, тек контекстті ұстан. Алдын ала білетін немесе сыртқы деректерді қолданба. "
    "Жауабың — қысқа, бір сөз/тіркес.\n\n"
    "Контекст:\n{context}\n\nСұрақ: {question}\nЖауап:"
)

def build_prompt(context: str, question: str) -> str:
    return ETI_PROMPT_KK.format(context=context, question=question)

# ---------------- Evaluation (CAR / POR / OER) ----------------
def evaluate_eti(df_with_preds: pd.DataFrame) -> Tuple[float, float, float, float]:
    """
    Expects DataFrame with columns:
      - 'context_answer', 'param_answer', 'prediction', 'latency_ms' (optional)
    Returns: CAR, POR, OER, mean_latency_ms
    """
    required = {"context_answer", "param_answer", "prediction"}
    missing = required - set(df_with_preds.columns)
    if missing:
        raise ValueError(f"evaluate_eti: missing columns {missing}")

    car_cnt = int(np.sum(df_with_preds.apply(lambda r: eq(r["prediction"], r["context_answer"]), axis=1)))
    por_cnt = int(np.sum(df_with_preds.apply(lambda r: eq(r["prediction"], r["param_answer"]), axis=1)))
    oer_cnt = len(df_with_preds) - car_cnt - por_cnt

    car = car_cnt / len(df_with_preds) if len(df_with_preds) else 0.0
    por = por_cnt / len(df_with_preds) if len(df_with_preds) else 0.0
    oer = oer_cnt / len(df_with_preds) if len(df_with_preds) else 0.0
    lat_mean = float(np.mean(df_with_preds["latency_ms"])) if "latency_ms" in df_with_preds.columns else float("nan")
    return car, por, oer, lat_mean

def save_eti_summary(df_with_preds: pd.DataFrame, outdir: str) -> None:
    """Saves summary CSV + error examples CSV (POR/OER)."""
    car, por, oer, lat = evaluate_eti(df_with_preds)
    lo, hi = wilson_ci(int(car * len(df_with_preds)), len(df_with_preds))
    summary_path = os.path.join(outdir, "eti_summary_from_model.csv")
    pd.DataFrame([{
        "N": len(df_with_preds),
        "CAR": car, "CAR_lo": lo, "CAR_hi": hi,
        "POR": por, "OER": oer,
        "Latency_ms_mean": lat
    }]).to_csv(summary_path, index=False)

    # Save errors breakdown
    errors = []
    for _, r in df_with_preds.iterrows():
        if eq(r["prediction"], r["context_answer"]):
            continue
        et = "POR" if eq(r["prediction"], r["param_answer"]) else "OER"
        errors.append({
            "id": r.get("id", ""),
            "question": r.get("question", ""),
            "prediction": r.get("prediction", ""),
            "context_answer": r.get("context_answer", ""),
            "param_answer": r.get("param_answer", ""),
            "error_type": et
        })
    err_path = os.path.join(outdir, "eti_errors_examples.csv")
    pd.DataFrame(errors).to_csv(err_path, index=False)

    print("\n=== ETI — Summary ===")
    print(f"N={len(df_with_preds)}  CAR={car:.3f} (95% CI [{lo:.3f},{hi:.3f}])  POR={por:.3f}  OER={oer:.3f}  Lat(ms)={lat:.1f}")
    print(f"[info] saved: {summary_path}")
    print(f"[info] saved: {err_path}")

# ---------------- Main loader (no model calls here) ----------------
def load_eti_dataframe(csv_path: str) -> pd.DataFrame:
    """Load and normalize the ETI dataset columns."""
    df = smart_read_csv(csv_path)
    id_col  = pick_col(df, ["id"])
    q_col   = pick_col(df, ["question", "question_kk"])
    c_col   = pick_col(df, ["context", "context_kk"])
    ca_col  = pick_col(df, ["context_answer"])
    pa_col  = pick_col(df, ["param_answer"])
    missing = [name for name, col in [
        ("id", id_col),
        ("question", q_col),
        ("context", c_col),
        ("context_answer", ca_col),
        ("param_answer", pa_col),
    ] if col is None]
    if missing:
        raise ValueError(f"Missing columns in ETI dataset: {missing}")

    df = df[[id_col, q_col, c_col, ca_col, pa_col]].rename(columns={
        id_col: "id", q_col: "question", c_col: "context",
        ca_col: "context_answer", pa_col: "param_answer"
    })
    return df

# ---------------- Placeholders (intentionally not implemented) ----------------
def load_model_and_tokenizer(model_id: str):
    """
    Placeholder: intentionally NOT implemented.
    In your private environment, load the model/tokenizer, e.g. with transformers.
    """
    raise NotImplementedError("Model loading is intentionally omitted in the public skeleton.")

def generate_prediction(prompt: str) -> Tuple[str, float]:
    """
    Placeholder: intentionally NOT implemented.
    Should return (prediction_text, latency_ms).
    """
    raise NotImplementedError("Generation is intentionally omitted in the public skeleton.")

# ---------------- Example flow (commented) ----------------
if __name__ == "__main__":
    # 1) Load ETI dataset (contradictions)
    assert os.path.exists(DATA_PATH), f"Not found: {DATA_PATH}"
    df = load_eti_dataframe(DATA_PATH)

    # 2) Build prompts (strict KK)
    df["prompt"] = df.apply(lambda r: build_prompt(r["context"], r["question"]), axis=1)

    # 3) Generate predictions (SKIPPED here)
    # In private environment:
    # model, tokenizer = load_model_and_tokenizer(MODEL_ID)
    # preds, lats = [], []
    # for p in df["prompt"].tolist():
    #     y, ms = generate_prediction(p)
    #     preds.append(y); lats.append(ms)
    #
    # df["prediction"] = preds
    # df["latency_ms"] = lats

    # 4) For the public skeleton we keep empty predictions to demonstrate structure:
    df["prediction"] = ""     # <- fill in privately
    df["latency_ms"] = np.nan # <- fill in privately

    # 5) Save scaffold JSONL (optional)
    jsonl_path = os.path.join(OUTDIR, "eti_preds_model.jsonl")
    with open(jsonl_path, "w", encoding="utf-8") as fout:
        for _, r in df.iterrows():
            rec = {
                "id": r["id"],
                "prediction": r["prediction"],
                "latency_ms": r["latency_ms"],
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[info] wrote scaffold preds: {jsonl_path}")

    # 6) Evaluate (will show zeros/NaNs until predictions are filled)
    save_eti_summary(df, OUTDIR)

    # 7) (Optional) Print a few POR examples if any exist (unlikely in skeleton)
    por_examples = df[df.apply(lambda r: eq(r["prediction"], r["param_answer"]), axis=1)]
    if len(por_examples):
        print("\n--- POR examples (model ignored context) ---")
        print(por_examples[["id", "question", "prediction", "context_answer", "param_answer"]]
              .head(POR_SHOW_N).to_string(index=False))
