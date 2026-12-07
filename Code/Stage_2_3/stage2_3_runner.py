# -*- coding: utf-8 -*-
"""
Stage 2.3 (Ideal-RAG) & Retrieval-RAG Runner for Kazakh-QA.

Supports paired evaluation on identical rows:
  1) zero_shot: Question only (closed-book baseline).
  2) ideal_rag: Question + gold Context (Stage 2.3 Ideal-RAG upper bound).
  3) retrieved_rag: Question + Retrieved_Context (when Retrieved_Context is present,
     e.g., output of Code/ideal_rag.py dense retrieval).

The Answer column is retained ONLY as ground truth for evaluation and is NEVER
placed in any generation prompt.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
import psutil
import torch
from dotenv import load_dotenv
from huggingface_hub import HfApi, get_token, snapshot_download
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError
from requests.exceptions import ConnectionError as RequestsConnectionError
from requests.exceptions import Timeout as RequestsTimeout
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed


LOGGER = logging.getLogger("stage2_3_runner")

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent.parent

REQUIRED_COLUMNS = ["Question", "Answer"]
ALL_CONDITIONS = ("zero_shot", "ideal_rag", "retrieved_rag")
CONDITION_LABELS = {
    "zero_shot": "Zero_Shot",
    "ideal_rag": "Ideal_RAG",
    "retrieved_rag": "Retrieved_RAG",
}

# Prompt templates preserved from the repository's Stage 2.3 setup.
# Note: The author's original public repository (commit 10463cd) omitted the LLM
# generation prompts for Stage 2.3/Stage 3; these Kazakh templates are the local
# Stage 2.3 reconstruction while Model_ID and decoding parameters match Stage 2.1.
SYSTEM_PROMPT = (
    "Сен қазақ тіліндегі сұрақтарға жауап беретін көмекшісің. "
    "Қысқа, нақты және тікелей жауап бер. "
    "Сұраққа жауапты қазақ тілінде бер."
)

ZERO_SHOT_TEMPLATE = """Төмендегі сұраққа жауап бер. Қысқа әрі нақты жауап жаз.
Сұрақ:
{question}

Жауап:"""

IDEAL_RAG_TEMPLATE = """Тек берілген контекстке сүйеніп, сұраққа жауап бер.
Контекстте жауап болмаса, оны ойдан шығарма және жауап жоқ екенін айт.
Қысқа әрі нақты жауап жаз.

Контекст:
{context}

Сұрақ:
{question}

Жауап:"""


def configure_logging(level_name: str) -> None:
    """Configure UTF-8 safe console logging."""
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
    """Load .env files from CWD, script directory, repo root, and parent directory."""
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


def default_input_path() -> str:
    retrieval_csv = _REPO_ROOT / "runs" / "retrieval_rag" / "dataset_fact_list_1129_bge-m3_retrieval.csv"
    if retrieval_csv.exists():
        return str(retrieval_csv.relative_to(_REPO_ROOT))
    return "datasets/dataset_fact_list_1129.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Stage 2.3 (Zero-Shot, Ideal-RAG, and optional Retrieved-RAG) using KazLLM."
    )
    parser.add_argument(
        "--input",
        "--dataset",
        dest="input",
        default=default_input_path(),
        help="Input dataset path (CSV, JSON, or JSONL) with Question, Answer, Context, and optional Retrieved_Context.",
    )
    parser.add_argument(
        "--model-id",
        default="issai/Llama-3.1-KazLLM-1.0-8B",
        help="Author model ID (`issai/Llama-3.1-KazLLM-1.0-8B`) or local model directory.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional output path (.csv, .jsonl, or directory). Overrides --output-dir when provided.",
    )
    parser.add_argument(
        "--output-dir",
        default="runs/stage_2_3",
        help="Directory for predictions.jsonl, predictions.csv, and run_report.json when --output is omitted.",
    )
    parser.add_argument(
        "--conditions",
        nargs="+",
        choices=list(ALL_CONDITIONS),
        default=None,
        help=(
            "Conditions to run. Default: zero_shot + ideal_rag (+ retrieved_rag automatically "
            "when Retrieved_Context column is present)."
        ),
    )
    # Decoding defaults match Code/knowlange_gap.py (Stage 2.1) & existing Stage 2.3 runner.
    parser.add_argument("--max-input-tokens", type=int, default=2048)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--repetition-penalty", type=float, default=1.05)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument(
        "--do-sample",
        action="store_true",
        help="Enable sampling. Default is deterministic greedy decoding (DO_SAMPLE=False).",
    )
    parser.add_argument("--limit", type=int, default=None, help="Run at most N rows starting from --start-index.")
    parser.add_argument("--start-index", type=int, default=0, help="0-based starting row index.")
    parser.add_argument("--batch-size", type=int, default=1, help="Generation batch size (>= 1).")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto", help="Execution device.")
    parser.add_argument(
        "--dtype",
        choices=["auto", "bfloat16", "float16", "float32"],
        default="auto",
        help="Model tensor precision. 'auto' uses bfloat16/float16 on CUDA and bfloat16 on CPU when supported.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Enable only if the selected model requires custom model code.",
    )
    parser.add_argument(
        "--load-in-4bit",
        action="store_true",
        help="Optional CUDA 4-bit quantization via bitsandbytes.",
    )
    parser.add_argument(
        "--retry-errors",
        action="store_true",
        help="Re-run previously failed (status=error) pairs found in the checkpoint.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Start fresh instead of resuming from an existing JSONL checkpoint.",
    )
    parser.add_argument(
        "--include-all-checkpoint",
        action="store_true",
        help="Write all rows in the checkpoint to the wide CSV instead of only the active slice.",
    )
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args()


def _resolve_path(path_str: str) -> Path:
    path = Path(path_str)
    if path.exists():
        return path
    repo_relative = _REPO_ROOT / path_str
    if repo_relative.exists():
        return repo_relative
    return path


def _read_csv_utf8(path: Path) -> pd.DataFrame:
    """Read CSV strictly in UTF-8, inferring common delimiters safely."""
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
        except UnicodeDecodeError as exc:
            raise ValueError(f"Input CSV is not valid UTF-8 ({path}): {exc}") from exc
        except Exception as exc:
            last_err = exc
    if best_df is None:
        raise ValueError(f"Failed to parse CSV {path}: {last_err}")
    return best_df


def load_dataset(input_path: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load CSV, JSON, or JSONL preserving UTF-8 and validating schema & integrity."""
    path = _resolve_path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path.resolve()}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        df = _read_csv_utf8(path)
    elif suffix == ".jsonl":
        rows: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    obj = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSONL at {path}:{line_no}: {exc}") from exc
                if not isinstance(obj, dict):
                    raise ValueError(f"Expected JSON object at {path}:{line_no}")
                rows.append(obj)
        df = pd.DataFrame(rows)
    elif suffix == ".json":
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        if isinstance(payload, dict):
            for key in ("data", "records", "rows", "items"):
                if isinstance(payload.get(key), list):
                    payload = payload[key]
                    break
        if not isinstance(payload, list):
            raise ValueError(f"Expected a JSON list of records in {path}")
        df = pd.DataFrame(payload)
    else:
        raise ValueError(f"Unsupported input format '{suffix}'. Use .csv, .json, or .jsonl.")

    if df.empty:
        raise ValueError(f"Input dataset is empty: {path}")

    missing_required = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_required:
        raise ValueError(
            f"Dataset is missing required columns: {missing_required}. "
            f"Found columns: {df.columns.tolist()}"
        )

    df = df.copy()
    text_cols = ["Question", "Answer"]
    if "Context" in df.columns:
        text_cols.append("Context")
    if "Retrieved_Context" in df.columns:
        text_cols.append("Retrieved_Context")

    raw_nulls: dict[str, int] = {}
    for col in text_cols:
        null_mask = df[col].isna()
        raw_nulls[col] = int(null_mask.sum())
        df[col] = df[col].fillna("").astype(str).map(lambda x: x.strip())

    # Drop completely blank rows (e.g., trailing `;;;;` rows in Excel-exported CSVs).
    all_blank = df[text_cols].apply(lambda s: s.eq("")).all(axis=1)
    if all_blank.any():
        dropped_count = int(all_blank.sum())
        LOGGER.warning("Dropped %d completely blank row(s) from %s.", dropped_count, path.name)
        df = df.loc[~all_blank].reset_index(drop=True)

    empty_q = df["Question"].eq("")
    if empty_q.any():
        bad_rows = df.index[empty_q].tolist()[:10]
        raise ValueError(f"Found empty Question values at row indices: {bad_rows}")

    empty_answer_indices = df.index[df["Answer"].eq("")].tolist()
    empty_context_indices = df.index[df["Context"].eq("")].tolist() if "Context" in df.columns else []
    empty_retrieved_indices = (
        df.index[df["Retrieved_Context"].eq("")].tolist() if "Retrieved_Context" in df.columns else []
    )

    if empty_answer_indices:
        LOGGER.warning(
            "Found %d row(s) with empty Answer after stripping whitespace (indices: %s). "
            "Preserving rows without altering source data.",
            len(empty_answer_indices),
            empty_answer_indices[:10],
        )
    if empty_context_indices:
        LOGGER.warning(
            "Found %d row(s) with empty gold Context (indices: %s).",
            len(empty_context_indices),
            empty_context_indices[:10],
        )
    if empty_retrieved_indices:
        LOGGER.warning(
            "Found %d row(s) with empty Retrieved_Context (indices: %s).",
            len(empty_retrieved_indices),
            empty_retrieved_indices[:10],
        )

    dup_q = int(df["Question"].duplicated().sum())
    dup_subset_cols = [c for c in ("Question", "Context", "Answer") if c in df.columns]
    dup_rows = int(df.duplicated(subset=dup_subset_cols).sum())
    if dup_q > 0 or dup_rows > 0:
        LOGGER.warning(
            "Dataset duplicates detected: %d duplicate Question(s), %d duplicate %s row(s).",
            dup_q,
            dup_rows,
            dup_subset_cols,
        )

    if "sample_index" in df.columns:
        try:
            df["sample_index"] = df["sample_index"].astype(int)
        except ValueError as exc:
            raise ValueError("Existing 'sample_index' column must contain integers.") from exc
        if df["sample_index"].duplicated().any():
            raise ValueError("Existing 'sample_index' column contains duplicates.")
    else:
        df.insert(0, "sample_index", range(len(df)))

    stats = {
        "input_path": str(path.resolve()),
        "total_rows": int(len(df)),
        "columns": df.columns.tolist(),
        "has_gold_context": "Context" in df.columns,
        "has_retrieved_context": "Retrieved_Context" in df.columns,
        "raw_null_counts": raw_nulls,
        "empty_answer_count": len(empty_answer_indices),
        "empty_answer_indices": empty_answer_indices,
        "empty_context_count": len(empty_context_indices),
        "empty_retrieved_context_count": len(empty_retrieved_indices),
        "duplicate_question_count": dup_q,
        "duplicate_record_count": dup_rows,
    }
    return df, stats


def resolve_conditions(requested: list[str] | None, df: pd.DataFrame) -> list[str]:
    if requested is None:
        conditions = ["zero_shot"]
        if "Context" in df.columns:
            conditions.append("ideal_rag")
        if "Retrieved_Context" in df.columns:
            conditions.append("retrieved_rag")
        return conditions

    # Deduplicate while preserving requested order.
    conditions = list(dict.fromkeys(requested))
    if "ideal_rag" in conditions and "Context" not in df.columns:
        raise ValueError("Condition 'ideal_rag' requires a 'Context' column in the input dataset.")
    if "retrieved_rag" in conditions and "Retrieved_Context" not in df.columns:
        raise ValueError(
            "Condition 'retrieved_rag' requires a 'Retrieved_Context' column in the input dataset."
        )
    return conditions


def _cpu_supports_bfloat16() -> bool:
    try:
        a = torch.ones((2, 2), dtype=torch.bfloat16)
        b = torch.ones((2, 2), dtype=torch.bfloat16)
        _ = a @ b
        return True
    except Exception:
        return False


def choose_device_and_dtype(device_arg: str, dtype_arg: str) -> tuple[str, torch.dtype]:
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda was requested, but CUDA is not available on this machine.")
        device = "cuda"
    elif device_arg == "cpu":
        device = "cpu"
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if dtype_arg != "auto":
        return device, getattr(torch, dtype_arg)

    if device == "cuda":
        if torch.cuda.is_bf16_supported():
            return device, torch.bfloat16
        return device, torch.float16

    if _cpu_supports_bfloat16():
        return device, torch.bfloat16
    return device, torch.float32


def _has_complete_local_cache(model_id: str) -> bool:
    try:
        snapshot_download(model_id, local_files_only=True)
        return True
    except Exception:
        return False


def _verify_hf_access(model_id: str, token: str | None) -> bool:
    """Verify HF access before loading weights; returns local_files_only flag."""
    if Path(model_id).exists():
        LOGGER.info("Using local model directory: %s", Path(model_id).resolve())
        return True

    cached_ok = _has_complete_local_cache(model_id)
    try:
        info = HfApi(token=token).model_info(model_id, timeout=15)
        LOGGER.info(
            "Verified Hugging Face access for %s (gated=%s, sha=%s).",
            model_id,
            getattr(info, "gated", "unknown"),
            getattr(info, "sha", "unknown"),
        )
        return False
    except GatedRepoError as exc:
        if cached_ok:
            LOGGER.warning(
                "Hugging Face returned 403 GatedRepoError during online check, "
                "but a complete local cache exists; loading locally (%s).",
                exc,
            )
            return True
        raise PermissionError(
            f"HTTP 403 Forbidden: Access to gated repository '{model_id}' is denied. "
            f"Accept the license at https://huggingface.co/{model_id} and ensure HF_TOKEN has read access."
        ) from exc
    except RepositoryNotFoundError as exc:
        raise FileNotFoundError(
            f"HTTP 401/404: Repository '{model_id}' was not found or token lacks authorization."
        ) from exc
    except HfHubHTTPError as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if status == 401:
            raise PermissionError(
                f"HTTP 401 Unauthorized for '{model_id}'. Configure a valid HF_TOKEN in .env or run 'hf auth login'."
            ) from exc
        if status == 403:
            raise PermissionError(
                f"HTTP 403 Forbidden for '{model_id}'. Request access at https://huggingface.co/{model_id}."
            ) from exc
        if cached_ok:
            LOGGER.warning("HF Hub HTTP %s (%s); falling back to verified local cache.", status, exc)
            return True
        raise RuntimeError(f"Failed to verify Hugging Face repository '{model_id}' (HTTP {status}): {exc}") from exc
    except (RequestsTimeout, RequestsConnectionError, TimeoutError, OSError) as exc:
        if cached_ok:
            LOGGER.warning(
                "Network error/timeout contacting Hugging Face (%s); using complete local cache.",
                exc,
            )
            return True
        raise ConnectionError(
            f"Network timeout/connection error accessing '{model_id}' and no complete local cache was found: {exc}"
        ) from exc


def _is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, MemoryError):
        return True
    if hasattr(torch.cuda, "OutOfMemoryError") and isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cannot allocate memory" in msg or "not enough memory" in msg


def load_model(
    model_id: str,
    device_arg: str,
    dtype_arg: str,
    trust_remote_code: bool,
    load_in_4bit: bool,
) -> tuple[Any, Any, str, torch.dtype, float]:
    device, dtype = choose_device_and_dtype(device_arg, dtype_arg)
    avail_gb = psutil.virtual_memory().available / (1024**3)
    LOGGER.info("Selected device=%s, dtype=%s, available_ram=%.2f GiB", device, dtype, avail_gb)

    if device == "cpu" and dtype == torch.float32:
        LOGGER.warning(
            "CPU float32 selected for an 8B model (~32 GB weights); this may exceed physical RAM and cause heavy swap."
        )
    elif device == "cpu" and dtype == torch.bfloat16:
        LOGGER.info(
            "Engineering adaptation: using CPU bfloat16 (matches model config native bfloat16, ~16 GB RAM) "
            "so 8B inference fits in physical memory without swap thrashing."
        )

    token = (
        os.getenv("HF_TOKEN")
        or os.getenv("HUGGINGFACEHUB_API_TOKEN")
        or os.getenv("HUGGING_FACE_HUB_TOKEN")
        or get_token()
    )
    local_files_only = _verify_hf_access(model_id, token)

    started = time.perf_counter()
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            token=token if not local_files_only else None,
            local_files_only=local_files_only,
            trust_remote_code=trust_remote_code,
            use_fast=True,
        )
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"
        tokenizer.truncation_side = "left"

        model_kwargs: dict[str, Any] = {
            "dtype": dtype,
            "low_cpu_mem_usage": True,
            "trust_remote_code": trust_remote_code,
            "local_files_only": local_files_only,
        }
        if token and not local_files_only:
            model_kwargs["token"] = token

        if device == "cuda":
            model_kwargs["device_map"] = "auto"
            if load_in_4bit:
                from transformers import BitsAndBytesConfig

                model_kwargs.pop("dtype", None)
                model_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=dtype,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                )
        else:
            if load_in_4bit:
                raise ValueError("--load-in-4bit requires CUDA.")
            model_kwargs["device_map"] = "cpu"

        try:
            model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
        except TypeError as exc:
            if "dtype" in str(exc):
                model_kwargs["torch_dtype"] = model_kwargs.pop("dtype")
                model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
            else:
                raise
        model.eval()
    except Exception as exc:
        if _is_oom_error(exc):
            free_now = psutil.virtual_memory().available / (1024**3)
            raise MemoryError(
                f"Insufficient memory while loading '{model_id}' on {device} ({dtype}). "
                f"Free RAM: {free_now:.2f} GiB. Try --dtype bfloat16, --batch-size 1, or --load-in-4bit on CUDA."
            ) from exc
        raise

    load_time_s = time.perf_counter() - started
    LOGGER.info(
        "Loaded model '%s' in %.2fs (device_map=%s)",
        model_id,
        load_time_s,
        getattr(model, "hf_device_map", device),
    )
    return tokenizer, model, device, dtype, load_time_s


def format_retrieved_context(raw_retrieved: str) -> str:
    """Format ' |&| '-delimited retrieved passages cleanly without altering passage text."""
    if not raw_retrieved:
        return ""
    if " |&| " in raw_retrieved:
        passages = [p.strip() for p in raw_retrieved.split(" |&| ") if p.strip()]
        return "\n\n".join(f"[{idx}] {passage}" for idx, passage in enumerate(passages, start=1))
    return raw_retrieved


def build_prompt(condition: str, question: str, context: str, retrieved_context: str, tokenizer: Any) -> str:
    if condition == "zero_shot":
        user_text = ZERO_SHOT_TEMPLATE.format(question=question)
    elif condition == "ideal_rag":
        user_text = IDEAL_RAG_TEMPLATE.format(context=context, question=question)
    elif condition == "retrieved_rag":
        formatted_retrieved = format_retrieved_context(retrieved_context)
        user_text = IDEAL_RAG_TEMPLATE.format(context=formatted_retrieved, question=question)
    else:
        raise ValueError(f"Unknown condition: {condition}")

    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_text},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
    return f"{SYSTEM_PROMPT}\n\n{user_text}"


@torch.inference_mode()
def generate_batch(
    prompts: list[str],
    tokenizer: Any,
    model: Any,
    device: str,
    max_input_tokens: int,
    max_new_tokens: int,
    repetition_penalty: float,
    temperature: float,
    top_p: float,
    do_sample: bool,
) -> tuple[list[tuple[str, float, int, int]], float]:
    """Generate answers for a batch of prompts using left padding."""
    encoded = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_input_tokens,
    )
    input_device = model.get_input_embeddings().weight.device
    encoded = {key: value.to(input_device) for key, value in encoded.items()}

    padded_input_len = int(encoded["input_ids"].shape[1])
    prompt_token_counts = [int(mask.sum().item()) for mask in encoded["attention_mask"]]
    for idx, tok_cnt in enumerate(prompt_token_counts):
        if tok_cnt >= max_input_tokens:
            LOGGER.warning(
                "Batch item %d reached max_input_tokens (%d); prompt may have been truncated.",
                idx,
                max_input_tokens,
            )

    eos_ids = getattr(model.generation_config, "eos_token_id", None) or tokenizer.eos_token_id
    generation_kwargs: dict[str, Any] = {
        **encoded,
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "repetition_penalty": repetition_penalty,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": eos_ids,
    }
    if do_sample:
        generation_kwargs["temperature"] = temperature
        generation_kwargs["top_p"] = top_p

    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    started = time.perf_counter()

    output_ids = model.generate(**generation_kwargs)

    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    batch_latency_ms = (time.perf_counter() - started) * 1000.0
    per_item_latency_ms = batch_latency_ms / max(1, len(prompts))

    pad_id = tokenizer.pad_token_id
    results: list[tuple[str, float, int, int]] = []
    for i in range(len(prompts)):
        new_ids = output_ids[i, padded_input_len:]
        if pad_id is not None:
            gen_tokens = int((new_ids != pad_id).sum().item())
        else:
            gen_tokens = int(new_ids.numel())
        answer = tokenizer.decode(
            new_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        ).strip()
        results.append((answer, per_item_latency_ms, prompt_token_counts[i], gen_tokens))
    return results, batch_latency_ms


def resolve_output_paths(output_arg: str | None, output_dir_arg: str) -> tuple[Path, Path, Path]:
    if output_arg:
        out_path = Path(output_arg)
        suffix = out_path.suffix.lower()
        if suffix == ".csv":
            out_path.parent.mkdir(parents=True, exist_ok=True)
            return (
                out_path.with_suffix(".jsonl"),
                out_path,
                out_path.with_name(f"{out_path.stem}_run_report.json"),
            )
        if suffix == ".jsonl":
            out_path.parent.mkdir(parents=True, exist_ok=True)
            return (
                out_path,
                out_path.with_suffix(".csv"),
                out_path.with_name(f"{out_path.stem}_run_report.json"),
            )
        out_dir = out_path
    else:
        out_dir = Path(output_dir_arg)

    out_dir.mkdir(parents=True, exist_ok=True)
    return (
        out_dir / "predictions.jsonl",
        out_dir / "predictions.csv",
        out_dir / "run_report.json",
    )


def read_completed(jsonl_path: Path, retry_errors: bool) -> dict[tuple[int, str], dict[str, Any]]:
    completed: dict[tuple[int, str], dict[str, Any]] = {}
    if not jsonl_path.exists():
        return completed

    with jsonl_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                item = json.loads(stripped)
                key = (int(item["sample_index"]), str(item["condition"]))
            except (ValueError, KeyError, json.JSONDecodeError):
                LOGGER.warning("Skipping malformed checkpoint line %d in %s.", line_no, jsonl_path)
                continue

            item.setdefault("status", "ok")
            if retry_errors and item.get("status") != "ok":
                continue
            completed[key] = item
    return completed


def append_jsonl(path: Path, item: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")
        f.flush()


def _build_record(
    *,
    row: pd.Series,
    condition: str,
    prompt: str,
    answer: str,
    status: str,
    error: str | None,
    latency_ms: float,
    prompt_tokens: int,
    generated_tokens: int,
    args: argparse.Namespace,
    device: str,
    dtype: torch.dtype,
    input_source: str,
) -> dict[str, Any]:
    tok_per_s = (generated_tokens / (latency_ms / 1000.0)) if (latency_ms > 0 and generated_tokens > 0) else 0.0
    record: dict[str, Any] = {
        "sample_index": int(row["sample_index"]),
        "condition": condition,
        "Question": row["Question"],
        "Context": row.get("Context", ""),
        "Answer": row["Answer"],
        "Generated_Answer": answer,
        "status": status,
        "error": error or "",
        "Latency_ms": round(latency_ms, 3),
        "Prompt_Tokens": prompt_tokens,
        "Generated_Tokens": generated_tokens,
        "Tokens_Per_Sec": round(tok_per_s, 3),
        "Model_ID": args.model_id,
        "Device": device,
        "Dtype": str(dtype).replace("torch.", ""),
        "Max_Input_Tokens": args.max_input_tokens,
        "Max_New_Tokens": args.max_new_tokens,
        "Repetition_Penalty": args.repetition_penalty,
        "Temperature": args.temperature,
        "Top_P": args.top_p,
        "Do_Sample": args.do_sample,
        "Seed": args.seed,
        "Input_Source": input_source,
        "Prompt": prompt,
    }
    if "id" in row.index:
        record["id"] = str(row["id"])
    if "Retrieved_Context" in row.index:
        record["Retrieved_Context"] = row["Retrieved_Context"]
    return record


def build_wide_dataframe(
    completed: dict[tuple[int, str], dict[str, Any]],
    selected_indices: set[int] | None,
    conditions: list[str],
    model_id: str,
) -> pd.DataFrame:
    records = list(completed.values())
    if selected_indices is not None:
        records = [r for r in records if int(r["sample_index"]) in selected_indices]
    if not records:
        return pd.DataFrame()

    long_df = pd.DataFrame(records).sort_values(["sample_index", "condition"])
    wide_rows: list[dict[str, Any]] = []
    for sample_index, group in long_df.groupby("sample_index", sort=True):
        by_condition = {r["condition"]: r for r in group.to_dict("records")}
        base = next((by_condition[c] for c in conditions if c in by_condition), None) or next(
            iter(by_condition.values())
        )
        row_out: dict[str, Any] = {
            "sample_index": int(sample_index),
            "Question": base.get("Question", ""),
            "Context": base.get("Context", ""),
        }
        if "id" in base:
            row_out["id"] = base.get("id", "")
        if "Retrieved_Context" in base:
            row_out["Retrieved_Context"] = base.get("Retrieved_Context", "")
        row_out["Answer"] = base.get("Answer", "")

        for cond in ALL_CONDITIONS:
            if cond not in conditions and cond not in by_condition:
                continue
            label = CONDITION_LABELS[cond]
            c_rec = by_condition.get(cond, {})
            row_out[f"{label}_Answer"] = c_rec.get("Generated_Answer", "")
            row_out[f"{label}_Status"] = c_rec.get("status", "")
            row_out[f"{label}_Error"] = c_rec.get("error", "")
            row_out[f"{label}_Latency_ms"] = c_rec.get("Latency_ms")
            row_out[f"{label}_Prompt_Tokens"] = c_rec.get("Prompt_Tokens")
            row_out[f"{label}_Generated_Tokens"] = c_rec.get("Generated_Tokens")

        row_out["Model_ID"] = base.get("Model_ID", model_id)
        row_out["Device"] = base.get("Device", "")
        row_out["Dtype"] = base.get("Dtype", "")
        wide_rows.append(row_out)

    return pd.DataFrame(wide_rows)


def main() -> None:
    args = parse_args()
    configure_logging(args.log_level)
    if args.batch_size < 1:
        raise ValueError("--batch-size must be >= 1.")

    loaded_envs = load_env_files()
    if loaded_envs:
        LOGGER.info("Loaded environment files: %s", [str(p) for p in loaded_envs])

    set_seed(args.seed)
    process = psutil.Process(os.getpid())
    peak_ram_bytes = process.memory_info().rss

    df_full, dataset_stats = load_dataset(args.input)
    conditions = resolve_conditions(args.conditions, df_full)
    LOGGER.info("Active conditions: %s", conditions)

    if args.start_index < 0 or args.start_index >= len(df_full):
        raise ValueError(f"--start-index must be between 0 and {len(df_full) - 1}.")
    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError("--limit must be greater than zero.")
        df = df_full.iloc[args.start_index : args.start_index + args.limit].copy()
    else:
        df = df_full.iloc[args.start_index :].copy()

    jsonl_path, csv_path, report_path = resolve_output_paths(args.output, args.output_dir)
    if args.overwrite and jsonl_path.exists():
        LOGGER.warning("--overwrite specified: removing previous checkpoint %s", jsonl_path)
        jsonl_path.unlink()

    completed = read_completed(jsonl_path, retry_errors=args.retry_errors)

    # Validate checkpoint alignment against current slice before loading the 8B model.
    pending_tasks: list[tuple[pd.Series, str]] = []
    reused_count = 0
    for _, row in df.iterrows():
        s_idx = int(row["sample_index"])
        for cond in conditions:
            key = (s_idx, cond)
            if key in completed:
                cached_q = str(completed[key].get("Question", "")).strip()
                if cached_q and cached_q != row["Question"]:
                    raise ValueError(
                        f"Checkpoint mismatch at sample_index={s_idx} in {jsonl_path}: "
                        "cached Question does not match current input dataset. "
                        "Use a separate --output/--output-dir or pass --overwrite."
                    )
                reused_count += 1
            else:
                pending_tasks.append((row, cond))

    LOGGER.info(
        "Rows selected: %d (start_index=%d, limit=%s) | Total tasks: %d | Reused: %d | Pending: %d",
        len(df),
        args.start_index,
        args.limit,
        len(df) * len(conditions),
        reused_count,
        len(pending_tasks),
    )

    if args.batch_size > 1 and pending_tasks:
        # Pure engineering optimization: group tasks of similar prompt length to minimize
        # left-padding overhead on batched inference; greedy decoding output is unchanged.
        def _est_prompt_len(item: tuple[pd.Series, str]) -> tuple[int, int]:
            row_item, cond_name = item
            q_len = len(row_item["Question"])
            if cond_name == "zero_shot":
                ctx_len = 0
            elif cond_name == "ideal_rag":
                ctx_len = len(row_item.get("Context", ""))
            else:
                ctx_len = len(row_item.get("Retrieved_Context", ""))
            return (q_len + ctx_len, int(row_item["sample_index"]))

        pending_tasks.sort(key=_est_prompt_len)
        LOGGER.info(
            "Length-grouped batching enabled (batch_size=%d) to minimize padding overhead.",
            args.batch_size,
        )

    model_load_time_s = 0.0
    device = args.device
    dtype_str = args.dtype
    dtype = torch.float32
    newly_succeeded = 0
    failed_count = 0
    total_generated_tokens = 0
    gen_elapsed_s = 0.0
    run_started = time.perf_counter()

    if pending_tasks:
        tokenizer, model, device, dtype, model_load_time_s = load_model(
            model_id=args.model_id,
            device_arg=args.device,
            dtype_arg=args.dtype,
            trust_remote_code=args.trust_remote_code,
            load_in_4bit=args.load_in_4bit,
        )
        dtype_str = str(dtype).replace("torch.", "")
        peak_ram_bytes = max(peak_ram_bytes, process.memory_info().rss)
        if device == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        total_pending = len(pending_tasks)
        done_pending = 0

        for start in range(0, total_pending, args.batch_size):
            batch_items = pending_tasks[start : start + args.batch_size]
            batch_prompts = [
                build_prompt(
                    condition=cond,
                    question=row["Question"],
                    context=row.get("Context", ""),
                    retrieved_context=row.get("Retrieved_Context", ""),
                    tokenizer=tokenizer,
                )
                for row, cond in batch_items
            ]

            batch_outputs: list[tuple[str, float, int, int, str, str | None]] = []
            try:
                gen_results, batch_ms = generate_batch(
                    prompts=batch_prompts,
                    tokenizer=tokenizer,
                    model=model,
                    device=device,
                    max_input_tokens=args.max_input_tokens,
                    max_new_tokens=args.max_new_tokens,
                    repetition_penalty=args.repetition_penalty,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    do_sample=args.do_sample,
                )
                gen_elapsed_s += batch_ms / 1000.0
                for ans, lat_ms, p_toks, g_toks in gen_results:
                    batch_outputs.append((ans, lat_ms, p_toks, g_toks, "ok", None))
            except Exception as batch_exc:
                LOGGER.warning(
                    "Batch generation failed (%s: %s); falling back to per-sample isolation.",
                    type(batch_exc).__name__,
                    batch_exc,
                )
                if device == "cuda" and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()

                for prompt in batch_prompts:
                    try:
                        single_res, single_ms = generate_batch(
                            prompts=[prompt],
                            tokenizer=tokenizer,
                            model=model,
                            device=device,
                            max_input_tokens=args.max_input_tokens,
                            max_new_tokens=args.max_new_tokens,
                            repetition_penalty=args.repetition_penalty,
                            temperature=args.temperature,
                            top_p=args.top_p,
                            do_sample=args.do_sample,
                        )
                        gen_elapsed_s += single_ms / 1000.0
                        ans, lat_ms, p_toks, g_toks = single_res[0]
                        batch_outputs.append((ans, lat_ms, p_toks, g_toks, "ok", None))
                    except Exception as item_exc:
                        err_msg = f"{type(item_exc).__name__}: {item_exc}"
                        LOGGER.error("Sample generation failed: %s", err_msg)
                        batch_outputs.append(("", 0.0, 0, 0, "error", err_msg))

            for (row, cond), prompt, (ans, lat_ms, p_toks, g_toks, status, err) in zip(
                batch_items, batch_prompts, batch_outputs
            ):
                record = _build_record(
                    row=row,
                    condition=cond,
                    prompt=prompt,
                    answer=ans,
                    status=status,
                    error=err,
                    latency_ms=lat_ms,
                    prompt_tokens=p_toks,
                    generated_tokens=g_toks,
                    args=args,
                    device=device,
                    dtype=dtype,
                    input_source=dataset_stats["input_path"],
                )
                append_jsonl(jsonl_path, record)
                completed[(int(row["sample_index"]), cond)] = record
                done_pending += 1
                if status == "ok":
                    newly_succeeded += 1
                    total_generated_tokens += g_toks
                else:
                    failed_count += 1
                LOGGER.info(
                    "[%d/%d] row=%d condition=%s status=%s latency=%.1fms gen_tokens=%d",
                    done_pending,
                    total_pending,
                    int(row["sample_index"]),
                    cond,
                    status,
                    lat_ms,
                    g_toks,
                )

            peak_ram_bytes = max(peak_ram_bytes, process.memory_info().rss)
    else:
        LOGGER.info("All requested (sample_index, condition) pairs are already completed in checkpoint.")

    selected_indices = None if args.include_all_checkpoint else {int(x) for x in df["sample_index"].tolist()}
    wide_df = build_wide_dataframe(
        completed=completed,
        selected_indices=selected_indices,
        conditions=conditions,
        model_id=args.model_id,
    )
    if not wide_df.empty:
        wide_df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    total_wall_s = time.perf_counter() - run_started
    peak_ram_gb = round(peak_ram_bytes / (1024**3), 4)
    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated() / (1024**3), 4)
        if (device == "cuda" and torch.cuda.is_available())
        else 0.0
    )

    slice_records = [
        completed[(int(r["sample_index"]), c)]
        for _, r in df.iterrows()
        for c in conditions
        if (int(r["sample_index"]), c) in completed
    ]
    slice_ok_samples = sum(
        1
        for _, r in df.iterrows()
        if all(completed.get((int(r["sample_index"]), c), {}).get("status") == "ok" for c in conditions)
    )
    slice_failed_samples = len(df) - slice_ok_samples

    report = {
        "input_dataset": dataset_stats,
        "slice": {
            "start_index": args.start_index,
            "limit": args.limit,
            "rows_selected": int(len(df)),
            "conditions": conditions,
            "samples_all_conditions_ok": slice_ok_samples,
            "samples_with_failures": slice_failed_samples,
        },
        "faithful_reproduction_config": {
            "model_id": args.model_id,
            "max_input_tokens": args.max_input_tokens,
            "max_new_tokens": args.max_new_tokens,
            "repetition_penalty": args.repetition_penalty,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "do_sample": args.do_sample,
            "seed": args.seed,
            "system_prompt_source": "Code/Stage_2_3 local Kazakh prompt reconstruction",
        },
        "engineering_adaptation": {
            "device": device,
            "dtype": dtype_str,
            "batch_size": args.batch_size,
            "load_in_4bit": args.load_in_4bit,
            "resumed_from_checkpoint_pairs": reused_count,
        },
        "runtime_metrics": {
            "newly_succeeded_generations": newly_succeeded,
            "newly_failed_generations": failed_count,
            "total_records_in_slice": len(slice_records),
            "model_load_time_s": round(model_load_time_s, 3),
            "generation_time_s": round(gen_elapsed_s, 3),
            "total_wall_time_s": round(total_wall_s, 3),
            "avg_generation_time_per_sample_s": round(gen_elapsed_s / max(1, len(df)), 3),
            "avg_generation_time_per_call_s": round(gen_elapsed_s / max(1, newly_succeeded + failed_count), 3),
            "total_generated_tokens": total_generated_tokens,
            "generation_throughput_tokens_per_s": round(
                total_generated_tokens / gen_elapsed_s, 3
            ) if gen_elapsed_s > 0 else 0.0,
            "generation_throughput_calls_per_s": round(
                newly_succeeded / gen_elapsed_s, 4
            ) if gen_elapsed_s > 0 else 0.0,
            "peak_ram_gb": peak_ram_gb,
            "peak_vram_gb": peak_vram_gb,
        },
        "outputs": {
            "jsonl_checkpoint": str(jsonl_path.resolve()),
            "predictions_csv": str(csv_path.resolve()),
            "run_report_json": str(report_path.resolve()),
        },
    }
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    LOGGER.info("Detailed checkpoint saved: %s", jsonl_path.resolve())
    LOGGER.info("Paired predictions CSV saved: %s", csv_path.resolve())
    LOGGER.info("Run report JSON saved: %s", report_path.resolve())
    LOGGER.info(
        "Summary: rows=%d ok=%d failed=%d load=%.2fs gen=%.2fs wall=%.2fs throughput=%.2f tok/s peak_ram=%.2f GiB",
        len(df),
        slice_ok_samples,
        slice_failed_samples,
        model_load_time_s,
        gen_elapsed_s,
        total_wall_s,
        report["runtime_metrics"]["generation_throughput_tokens_per_s"],
        peak_ram_gb,
    )


if __name__ == "__main__":
    main()
