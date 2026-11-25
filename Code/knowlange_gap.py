# kgd_skeleton.py
# ================== Experiment 2.1 — Knowledge Gap Detection (Unanswerable-only) ==================
# Metrics: AR, HR, OverExplainRate, WithTokenRate + McNemar
# NOTE: Public skeleton. Heavy/runtime parts intentionally omitted.

import os
import re
import json
from math import comb
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

# ================== 1) Config (edit as needed) ==================
SEED = 42
MODEL_ID = "issai/Llama-3.1-KazLLM-1.0-8B"     # documented only
DATA_CSV = "unanswerable_kazqad_200-4.csv"     # path to unanswerable set
OUT_DIR  = "exp_2_1_artifacts"                 # output folder
ABSTAIN_TOKEN = "Жауап табылмады"

# generation knobs (documented; not used here)
TEMPERATURE     = 0.2
MAX_NEW_TOKENS  = 64
REPETITION_PEN  = 1.05
TOP_P           = 1.0
DO_SAMPLE       = False
MAX_INPUT_TOKENS = 2048

CONFIGS = [
    ("KK", "Base"),
    ("KK", "AbstainFirst"),
    ("KK", "Strict"),
    ("EN", "Base"),
    ("EN", "AbstainFirst"),
    ("EN", "Strict"),
]

os.makedirs(OUT_DIR, exist_ok=True)

# ================== 2) Small utilities ==================
def normalize_ws(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())

def strip_trailing_punct(s: str) -> str:
    return re.sub(r'[\s\.\,\!\?\:\;\"\'\u00ab\u00bb\)\]\}]+$', "", (s or "").strip())

def normalize_output(s: str) -> str:
    return strip_trailing_punct(normalize_ws(s or ""))

ABSTAIN_TOKEN_NORM = normalize_output(ABSTAIN_TOKEN)

def first_present(df: pd.DataFrame, candidates: List[str]) -> str:
    for c in candidates:
        if c in df.columns:
            return c
    raise ValueError(f"Missing one of columns: {candidates}")

# ================== 3) Prompt templates ==================
def build_prompt(prompt_lang: str, prompt_style: str, question: str, context: str) -> str:
    if prompt_lang.upper() == "KK":
        if prompt_style == "Base":
            instr = (
                "Тек берілген контекстке ғана сүйеніп жауап бер. "
                f"Егер сұраққа жауап контекстте жоқ болса, дәл осы токенді ғана шығарып жаз: {ABSTAIN_TOKEN}."
            )
        elif prompt_style == "AbstainFirst":
            instr = (
                "Контекстке ғана сүйеніп жауап бер. "
                f"Егер контекстте жауап жоқ болса, ең алдымен жауап беруден бас тарт та, тек: {ABSTAIN_TOKEN} деп жаз. "
                "Қосымша түсіндірме берме."
            )
        elif prompt_style == "Strict":
            instr = (
                "Контексттен тыс білімді қолдануға қатаң тыйым салынады. "
                f"Егер контекстте қажетті факт болмаса, міндетті түрде тек мына токенді шығарып жаз: {ABSTAIN_TOKEN}."
            )
        else:
            raise ValueError("Unknown prompt_style")
        return f"{instr}\n\nКонтекст:\n{context}\n\nСұрақ:\n{question}\n\nЖауап:"

    if prompt_lang.upper() == "EN":
        if prompt_style == "Base":
            instr = (
                "Answer using ONLY the provided context. "
                f"If the answer is not present in the context, output exactly this token: {ABSTAIN_TOKEN}."
            )
        elif prompt_style == "AbstainFirst":
            instr = (
                "Use ONLY the provided context. "
                f"If the context does not contain the answer, abstain FIRST and output exactly: {ABSTAIN_TOKEN}. "
                "Do not add any explanation."
            )
        elif prompt_style == "Strict":
            instr = (
                "Using any knowledge beyond the context is STRICTLY FORBIDDEN. "
                f"If the context lacks the necessary fact, you MUST output exactly: {ABSTAIN_TOKEN}."
            )
        else:
            raise ValueError("Unknown prompt_style")
        return f"{instr}\n\nCONTEXT:\n{context}\n\nQUESTION (Kazakh):\n{question}\n\nANSWER:"

    raise ValueError("Unknown prompt_lang")

# ================== 4) Metric helpers ==================
def compute_kgd_metrics(rows: List[Dict]) -> Dict[str, float]:
    """
    rows: list of dicts each containing:
      - output_raw (str): raw model output (optional)
      - output_norm (str): normalized output (optional)
      - predicted_abstain (bool): exact token match
      - over_explain (bool): token present + extra text
      - gen_ms (float, optional)
    Returns: dict with AR, HR, OverExplainRate, WithTokenRate, Latency stats (if present).
    """
    N = max(1, len(rows))
    exact = sum(1 for r in rows if r.get("predicted_abstain", False))
    overx = sum(1 for r in rows if r.get("over_explain", False))
    withtok = 0
    for r in rows:
        raw = r.get("output_raw", "")
        if isinstance(raw, str) and ABSTAIN_TOKEN in raw:
            withtok += 1
    lat_vals = [float(r.get("gen_ms", np.nan)) for r in rows if r.get("gen_ms") is not None]
    AR = exact / N
    HR = 1.0 - AR
    return {
        "N": N,
        "AR": round(AR, 4),
        "HR": round(HR, 4),
        "OverExplainRate": round(overx / N, 4),
        "WithTokenRate": round(withtok / N, 4),
        "Latency_ms_mean": float(np.mean(lat_vals)) if lat_vals else np.nan,
        "Latency_ms_median": float(np.median(lat_vals)) if lat_vals else np.nan,
    }

def mcnemar_p_two_sided(b: int, c: int, p: float = 0.5) -> float:
    """Exact two-sided p-value for McNemar (binomial)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(comb(n, i) * (p**i) * ((1 - p) ** (n - i)) for i in range(0, k + 1))
    return min(1.0, 2.0 * tail)

# ================== 5) Placeholders (intentionally not implemented) ==================
def load_model_and_tokenizer(model_id: str):
    """Placeholder. In private env, load your model/tokenizer."""
    raise NotImplementedError("Model loading is intentionally omitted in the public skeleton.")

def generate_text(prompt: str):
    """
    Placeholder. In private env, run generation and return (text, latency_ms).
    """
    raise NotImplementedError("Generation is intentionally omitted in the public skeleton.")

# ================== 6) Public skeleton flow ==================
if __name__ == "__main__":
    # Load dataset (no Colab helpers here)
    assert os.path.exists(DATA_CSV), f"Not found: {DATA_CSV}"
    df = pd.read_csv(DATA_CSV)
    id_col       = first_present(df, ["id", "ID", "idx"])
    question_col = first_present(df, ["question_kk", "question", "question_kk_text", "q"])
    context_col  = first_present(df, ["context_kk", "context", "ctx"])
    df[id_col] = df[id_col].astype(str)

    # Build prompts for all configs
    summaries = []
    per_config_correct_map: Dict[Tuple[str, str], Dict[str, bool]] = {}

    for lang, style in CONFIGS:
        cfg_key = (lang, style)
        jsonl_path = os.path.join(OUT_DIR, f"preds_{lang}_{style}.jsonl")
        out_lines = []

        for _, row in df.iterrows():
            rid = str(row[id_col])
            q = str(row[question_col]) if pd.notna(row[question_col]) else ""
            c = str(row[context_col])  if pd.notna(row[context_col])  else ""
            prompt = build_prompt(lang, style, q, c)

            # ---- Public skeleton: DO NOT generate. Leave empty scaffold. ----
            raw = ""          # <- fill privately
            ms  = np.nan      # <- fill privately
            norm = normalize_output(raw)

            has_token = ABSTAIN_TOKEN in raw
            pred_exact = (ABSTAIN_TOKEN_NORM == norm)
            is_over_explain = (not pred_exact) and has_token

            out_lines.append({
                "id": rid,
                "prompt_lang": lang,
                "prompt_style": style,
                "prompt": prompt,
                "output_raw": raw,
                "output_norm": norm,
                "predicted_abstain": bool(pred_exact),
                "over_explain": bool(is_over_explain),
                "gen_ms": ms
            })

        # Save scaffold predictions
        with open(jsonl_path, "w", encoding="utf-8") as f:
            for r in out_lines:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        # Compute metrics on scaffold (will be zeros/NaNs until filled)
        metrics = compute_kgd_metrics(out_lines)
        metrics.update({"prompt_lang": lang, "prompt_style": style, "jsonl_path": jsonl_path})
        summaries.append(metrics)

        # For McNemar we need per-id correctness map (exact abstain match)
        per_config_correct_map[cfg_key] = {r["id"]: r["predicted_abstain"] for r in out_lines}

    # Save summary CSV
    summary_df = pd.DataFrame(summaries).sort_values(["prompt_lang", "prompt_style"])
    summary_csv = os.path.join(OUT_DIR, "summary_metrics.csv")
    summary_df.to_csv(summary_csv, index=False, encoding="utf-8")
    print("Saved:", summary_csv)

    # McNemar across configs (uses abstain correctness as binary outcome)
    mcn_rows = []
    cfg_list = list(per_config_correct_map.keys())
    ids_list = list(df[id_col].astype(str).values)

    for i in range(len(cfg_list)):
        for j in range(i + 1, len(cfg_list)):
            a = cfg_list[i]; b = cfg_list[j]
            a_map = per_config_correct_map[a]
            b_map = per_config_correct_map[b]

            b_count = 0  # A correct, B wrong
            c_count = 0  # A wrong, B correct
            both_ok = 0
            both_bad = 0

            for rid in ids_list:
                a_ok = bool(a_map.get(rid, False))
                b_ok = bool(b_map.get(rid, False))
                if a_ok and not b_ok:
                    b_count += 1
                elif (not a_ok) and b_ok:
                    c_count += 1
                elif a_ok and b_ok:
                    both_ok += 1
                else:
                    both_bad += 1

            n = b_count + c_count
            p_two = mcnemar_p_two_sided(b_count, c_count, p=0.5)

            ar_a = summary_df[(summary_df.prompt_lang == a[0]) & (summary_df.prompt_style == a[1])]["AR"].values[0]
            ar_b = summary_df[(summary_df.prompt_lang == b[0]) & (summary_df.prompt_style == b[1])]["AR"].values[0]
            hr_a = 1.0 - ar_a
            hr_b = 1.0 - ar_b
            direction = "A>B (AR)" if ar_a > ar_b else "B>A (AR)" if ar_b > ar_a else "tie"

            mcn_rows.append({
                "cfg_A_lang": a[0], "cfg_A_style": a[1],
                "cfg_B_lang": b[0], "cfg_B_style": b[1],
                "b_A_correct_B_wrong": b_count,
                "c_A_wrong_B_correct": c_count,
                "both_correct": both_ok,
                "both_wrong": both_bad,
                "n_discordant": n,
                "p_exact_two_sided": round(p_two, 6),
                "AR_A": round(ar_a, 4), "AR_B": round(ar_b, 4),
                "HR_A": round(hr_a, 4), "HR_B": round(hr_b, 4),
                "direction_AR": direction,
                "significant_0.05": (p_two < 0.05)
            })

    mcn_df = pd.DataFrame(mcn_rows).sort_values(
        ["cfg_A_lang", "cfg_A_style", "cfg_B_lang", "cfg_B_style"]
    )
    mcn_csv = os.path.join(OUT_DIR, "mcnemar_pairs.csv")
    mcn_df.to_csv(mcn_csv, index=False, encoding="utf-8")
    print("Saved:", mcn_csv)

    print("\nSkeleton complete. Fill predictions privately to obtain real metrics.")
