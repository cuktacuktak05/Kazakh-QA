# kgd_skeleton.py
# ================== Experiment 2.1 — Knowledge Gap Detection (Unanswerable-only) ==================
# Metrics: AR, HR, OverExplainRate, WithTokenRate + McNemar
# NOTE: Public skeleton. Heavy/runtime parts intentionally omitted.

import os
import re
import json
import time
import urllib.request
import urllib.error
from math import comb
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

# ================== 1) Config (edit as needed) ==================
SEED = 42
MODEL_ID = "issai/Llama-3.1-KazLLM-1.0-8B"     # documented only
DATA_CSV = os.path.join("datasets", "unanswerable_kazqad_200-4.csv")   # path to unanswerable set
OUT_DIR  = "exp_2_1_full_artifacts"
TEST_LIMIT = 200
LLAMA_SERVER_URL = "http://127.0.0.1:9931/completion"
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


# ================== 5) Model connection and generation ==================

def load_model_and_tokenizer(model_id: str):
    """
    Kiểm tra kết nối tới llama-server.
    Model đã được nạp sẵn bởi llama-server, không nạp lại bằng Transformers.
    """
    health_url = "http://127.0.0.1:9931/health"

    request = urllib.request.Request(
        health_url,
        headers={"Content-Type": "application/json"},
        method="GET"
    )

    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            health = json.loads(response.read().decode("utf-8"))

        if health.get("status") != "ok":
            raise RuntimeError(f"llama-server is not ready: {health}")

        print(f"Connected to llama-server: {LLAMA_SERVER_URL}")
        print(f"Documented model ID: {model_id}")

        return True

    except Exception as e:
        raise RuntimeError(
            f"Cannot connect to llama-server at {health_url}: {e}"
        ) from e


def generate_text(prompt: str):
    """
    Gửi prompt tới llama-server và trả về:
        (generated_text, latency_ms)
    """

    # DO_SAMPLE=False tương ứng với greedy decoding.
    generation_temperature = TEMPERATURE if DO_SAMPLE else 0.0

    data = {
        "prompt": prompt,
        "n_predict": MAX_NEW_TOKENS,
        "temperature": generation_temperature,
        "top_p": TOP_P,
        "repeat_penalty": REPETITION_PEN,
        "seed": SEED,
        "stream": False
    }

    request = urllib.request.Request(
        LLAMA_SERVER_URL,
        data=json.dumps(data, ensure_ascii=False).encode("utf-8"),
        headers={
            "Content-Type": "application/json; charset=utf-8"
        },
        method="POST"
    )

    start_time = time.perf_counter()

    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            result = json.loads(response.read().decode("utf-8"))

        latency_ms = (time.perf_counter() - start_time) * 1000

        output = result.get("content", "")

        if not isinstance(output, str):
            raise ValueError("Invalid model output.")

        return output, latency_ms

    except Exception as e:
        raise RuntimeError(
            f"Text generation failed: {e}"
        ) from e

# ================== 6) Public skeleton flow ==================
if __name__ == "__main__":
    # Connect to the local model server
    load_model_and_tokenizer(MODEL_ID)

    # Load dataset (no Colab helpers here)
    assert os.path.exists(DATA_CSV), f"Not found: {DATA_CSV}"
    df = pd.read_csv(DATA_CSV)
    id_col       = first_present(df, ["id", "ID", "idx"])
    question_col = first_present(df, ["question_kk", "question", "question_kk_text", "q"])
    context_col  = first_present(df, ["context_kk", "context", "ctx"])
    df[id_col] = df[id_col].astype(str)


       # Build prompts and resume from per-sample JSONL checkpoints
    summaries = []
    per_config_correct_map: Dict[Tuple[str, str], Dict[int, bool]] = {}

    expected_rows = df.head(TEST_LIMIT)
    expected_indices = list(range(len(expected_rows)))

    id_order = {
        index: str(row[id_col])
        for index, (_, row) in enumerate(expected_rows.iterrows())
    }

    os.makedirs(OUT_DIR, exist_ok=True)

    for lang, style in CONFIGS:
        cfg_key = (lang, style)
        jsonl_path = os.path.join(
            OUT_DIR, f"preds_{lang}_{style}.jsonl"
        )

        out_lines = []
        existing_indices = set()

        # Load existing checkpoint
        if os.path.exists(jsonl_path):
            with open(jsonl_path, "r", encoding="utf-8") as f:
                record_position = 0

                for line_no, line in enumerate(f, start=1):
                    if not line.strip():
                        continue

                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError as e:
                        raise ValueError(
                            f"Invalid JSON in {jsonl_path}, "
                            f"line {line_no}: {e}"
                        ) from e

                    if "row_index" in record:
                        row_index = int(record["row_index"])
                    else:
                        row_index = record_position
                        record["row_index"] = row_index

                    record_position += 1

                    if row_index not in expected_indices:
                        raise ValueError(
                            f"Invalid row_index {row_index} "
                            f"in {jsonl_path}, line {line_no}"
                        )

                    if row_index in existing_indices:
                        raise ValueError(
                            f"Duplicate row_index {row_index} "
                            f"in {jsonl_path}"
                        )

                    if str(record.get("id", "")) != id_order[row_index]:
                        raise ValueError(
                            f"Dataset order mismatch at row_index "
                            f"{row_index} in {jsonl_path}"
                        )

                    if (
                        record.get("prompt_lang") != lang
                        or record.get("prompt_style") != style
                    ):
                        raise ValueError(
                            f"Config mismatch in {jsonl_path}, "
                            f"line {line_no}"
                        )

                    existing_indices.add(row_index)
                    out_lines.append(record)

        print(
            f"[{lang}-{style}] Existing checkpoint: "
            f"{len(existing_indices)}/{len(expected_indices)}"
        )

        # Generate only missing dataset rows
        for row_index, (_, row) in enumerate(expected_rows.iterrows()):
            if row_index in existing_indices:
                continue

            rid = str(row[id_col])

            q = (
                str(row[question_col])
                if pd.notna(row[question_col])
                else ""
            )
            c = (
                str(row[context_col])
                if pd.notna(row[context_col])
                else ""
            )

            prompt = build_prompt(lang, style, q, c)

            raw, ms = generate_text(prompt)
            norm = normalize_output(raw)

            has_token = ABSTAIN_TOKEN in raw
            pred_exact = (ABSTAIN_TOKEN_NORM == norm)
            is_over_explain = (not pred_exact) and has_token

            record = {
                "row_index": row_index,
                "id": rid,
                "prompt_lang": lang,
                "prompt_style": style,
                "prompt": prompt,
                "output_raw": raw,
                "output_norm": norm,
                "predicted_abstain": bool(pred_exact),
                "over_explain": bool(is_over_explain),
                "gen_ms": ms
            }

            # Save immediately after each generated sample
            with open(jsonl_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())

            out_lines.append(record)
            existing_indices.add(row_index)

            print(
                f"[{lang}-{style}] "
                f"Saved {len(existing_indices)}/{len(expected_indices)}"
            )

        if existing_indices != set(expected_indices):
            missing = set(expected_indices) - existing_indices
            raise ValueError(
                f"Incomplete config {cfg_key}; "
                f"missing {len(missing)} rows."
            )

        out_lines.sort(key=lambda r: int(r["row_index"]))

        # Compute metrics
        metrics = compute_kgd_metrics(out_lines)
        metrics.update({
            "prompt_lang": lang,
            "prompt_style": style,
            "jsonl_path": jsonl_path
        })
        summaries.append(metrics)

        # Store correctness using unique row_index
        per_config_correct_map[cfg_key] = {
            int(r["row_index"]): bool(r["predicted_abstain"])
            for r in out_lines
        }

    # Save summary CSV
    summary_df = pd.DataFrame(summaries).sort_values(
        ["prompt_lang", "prompt_style"]
    )
    summary_csv = os.path.join(OUT_DIR, "summary_metrics.csv")
    summary_df.to_csv(summary_csv, index=False, encoding="utf-8")
    print("Saved:", summary_csv)

    # McNemar across configurations
    mcn_rows = []
    cfg_list = list(per_config_correct_map.keys())

    expected_index_set = set(expected_indices)

    for cfg in cfg_list:
        actual_index_set = set(per_config_correct_map[cfg])

        if actual_index_set != expected_index_set:
            missing = expected_index_set - actual_index_set
            extra = actual_index_set - expected_index_set

            raise ValueError(
                f"Row index mismatch in configuration {cfg}. "
                f"Missing: {len(missing)}, Extra: {len(extra)}"
            )

    print(
        f"Row index validation passed: "
        f"{len(cfg_list)} configurations, "
        f"{len(expected_indices)} matching rows."
    )

    for i in range(len(cfg_list)):
        for j in range(i + 1, len(cfg_list)):
            a = cfg_list[i]
            b = cfg_list[j]

            a_map = per_config_correct_map[a]
            b_map = per_config_correct_map[b]

            b_count = 0
            c_count = 0
            both_ok = 0
            both_bad = 0

            for row_index in expected_indices:
                a_ok = bool(a_map[row_index])
                b_ok = bool(b_map[row_index])

                if a_ok and not b_ok:
                    b_count += 1
                elif (not a_ok) and b_ok:
                    c_count += 1
                elif a_ok and b_ok:
                    both_ok += 1
                else:
                    both_bad += 1

            n = b_count + c_count
            p_two = mcnemar_p_two_sided(
                b_count, c_count, p=0.5
            )

            ar_a = summary_df[
                (summary_df.prompt_lang == a[0])
                & (summary_df.prompt_style == a[1])
            ]["AR"].values[0]

            ar_b = summary_df[
                (summary_df.prompt_lang == b[0])
                & (summary_df.prompt_style == b[1])
            ]["AR"].values[0]

            hr_a = 1.0 - ar_a
            hr_b = 1.0 - ar_b

            direction = (
                "A>B (AR)" if ar_a > ar_b
                else "B>A (AR)" if ar_b > ar_a
                else "tie"
            )

            mcn_rows.append({
                "cfg_A_lang": a[0],
                "cfg_A_style": a[1],
                "cfg_B_lang": b[0],
                "cfg_B_style": b[1],
                "b_A_correct_B_wrong": b_count,
                "c_A_wrong_B_correct": c_count,
                "both_correct": both_ok,
                "both_wrong": both_bad,
                "n_discordant": n,
                "p_exact_two_sided": round(p_two, 6),
                "AR_A": round(ar_a, 4),
                "AR_B": round(ar_b, 4),
                "HR_A": round(hr_a, 4),
                "HR_B": round(hr_b, 4),
                "direction_AR": direction,
                "significant_0.05": (p_two < 0.05)
            })

    mcn_df = pd.DataFrame(mcn_rows).sort_values(
        ["cfg_A_lang", "cfg_A_style", "cfg_B_lang", "cfg_B_style"]
    )

    mcn_csv = os.path.join(OUT_DIR, "mcnemar_pairs.csv")
    mcn_df.to_csv(mcn_csv, index=False, encoding="utf-8")
    print("Saved:", mcn_csv)

    print("\nExperiment complete. Predictions and metrics saved successfully.")