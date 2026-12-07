"""Stage 3: paired, resumable comparisons using the existing Stage 2.3 code.

Does not change the original prompts, decoding settings, or source datasets.
Run from the repository root. Full execution is the default; --limit is a pilot.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback

from common import ROOT, RUN
sys.path.insert(0, str(ROOT / "Code" / "Stage_2_3"))
import stage2_3_runner as base
import pandas as pd
import torch

MODEL = "issai/Llama-3.1-KazLLM-1.0-8B"
CONFIGS = {"closed_book": "zero_shot", "bge_m3": "retrieved_rag", "arctic": "retrieved_rag"}


def now():
    return dt.datetime.now(dt.timezone(dt.timedelta(hours=7))).isoformat()


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def get_datasets():
    paths = {
        "closed_book": ROOT / "datasets/dataset_fact_list_1129.csv",
        "bge_m3": RUN / "retrieval/dataset_fact_list_1129_bge-m3_retrieval.csv",
        "arctic": RUN / "retrieval/dataset_fact_list_1129_snowflake_retrieval.csv",
    }
    frames = {name: base.load_dataset(str(path))[0] for name, path in paths.items()}
    reference = frames["closed_book"]
    for name, frame in frames.items():
        if len(frame) != len(reference):
            raise ValueError(f"Row count mismatch: {name}")
        for col in ["sample_index", "Question", "Answer", "Context"]:
            if not frame[col].equals(reference[col]):
                raise ValueError(f"Alignment mismatch: {name}/{col}")
    return paths, frames


def export_csv(checkpoints, selected):
    for name, cond in CONFIGS.items():
        frame = base.build_wide_dataframe(checkpoints[name], selected, [cond], MODEL)
        if not frame.empty:
            frame.to_csv(RUN / name / "predictions.csv", index=False, encoding="utf-8-sig")


def evaluate(checkpoints, frames, selected, limit):
    """Score a common set in small restartable chunks. Baseline is scored once."""
    common = sorted(i for i in selected if str(frames["closed_book"].iloc[i]["Answer"]).strip()
                    and all(checkpoints[c].get((i, cond), {}).get("status") == "ok"
                            for c, cond in CONFIGS.items()))
    label = "full" if limit is None else f"pilot_{limit}"
    for name, cond in CONFIGS.items():
        for start in range(0, len(common), 25):
            ids = set(common[start:start + 25])
            out = RUN / "evaluation" / label / name / f"chunk_{start:04d}"
            if (out / "evaluation_report.json").exists():
                continue
            out.mkdir(parents=True, exist_ok=True)
            pred = out / "input.csv"
            base.build_wide_dataframe(checkpoints[name], ids, [cond], MODEL).to_csv(
                pred, index=False, encoding="utf-8-sig")
            cmd = [sys.executable, str(ROOT / "Code/Stage_2_3/evaluate_stage2_3.py"),
                   "--predictions", str(pred), "--reference", str(ROOT / "datasets/dataset_fact_list_1129.csv"),
                   "--output-dir", str(out), "--max-workers", "4", "--max-retries", "1", "--timeout", "60"]
            with (out / "evaluation.log").open("w", encoding="utf-8") as log:
                rc = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
            if rc:
                raise RuntimeError(f"Evaluation failed ({name}, chunk {start}); see {out / 'evaluation.log'}")
    save_json(RUN / f"evaluation_{label}_complete.json", {"time": now(), "common_ids": common})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--reuse-verified", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1 or args.threads < 1 or (args.limit is not None and args.limit < 1):
        parser.error("batch-size, threads and limit must be positive")
    base.configure_logging("INFO")
    base.load_env_files()
    torch.set_num_threads(args.threads)
    base.set_seed(42)
    paths, frames = get_datasets()
    total = len(frames["closed_book"])
    ids = set(range(min(args.limit or total, total)))
    cp = {}
    for name in CONFIGS:
        (RUN / name).mkdir(parents=True, exist_ok=True)
        cp[name] = base.read_completed(RUN / name / "predictions.jsonl", retry_errors=True)
    state = {"started_at": now(), "phase": "loading_model", "pid": os.getpid(),
             "rows_requested": len(ids), "dataset_rows": total, "pilot": args.limit is not None,
             "configurations": list(CONFIGS), "batch_size": args.batch_size,
             "source_hashes": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in paths.values()}, "reused_records": []}
    save_json(RUN / "status.json", state)
    started = time.perf_counter()
    tokenizer, model, device, dtype, load_s = base.load_model(MODEL, "cpu", "bfloat16", False, False)
    decoding = {"Model_ID": MODEL, "Max_Input_Tokens": 2048, "Max_New_Tokens": 64,
                "Repetition_Penalty": 1.05, "Temperature": 0.2, "Top_P": 1.0,
                "Do_Sample": False, "Seed": 42, "Dtype": "bfloat16"}
    for name, records in cp.items():
        for (i, cond), old in records.items():
            if i not in ids:
                continue
            row = frames[name].iloc[i]
            prompt = base.build_prompt(CONFIGS[name], row.Question, row.get("Context", ""), row.get("Retrieved_Context", ""), tokenizer)
            if (cond != CONFIGS[name] or not all(old.get(k) == v for k, v in decoding.items())
                    or old.get("Question") != row.Question or old.get("Answer") != row.Answer
                    or old.get("Prompt") != prompt):
                raise ValueError(f"Checkpoint configuration/input mismatch: {name}/{i}")
    if args.reuse_verified:
        for source in [ROOT / "runs/stage2_3_test2/predictions.jsonl",
                       ROOT / "runs/stage2_3_test3/predictions.jsonl"]:
            for old in base.read_completed(source, False).values():
                name = "closed_book" if old["condition"] == "zero_shot" else "bge_m3" if old["condition"] == "retrieved_rag" else None
                i = int(old["sample_index"])
                if name is None or i not in ids or old.get("status") != "ok":
                    continue
                key = (i, CONFIGS[name])
                if key in cp[name]:
                    continue
                row = frames[name].iloc[i]
                prompt = base.build_prompt(CONFIGS[name], row.Question, row.get("Context", ""), row.get("Retrieved_Context", ""), tokenizer)
                if not (all(old.get(k) == v for k, v in decoding.items())
                        and old.get("Question") == row.Question and old.get("Answer") == row.Answer
                        and old.get("Prompt") == prompt):
                    continue
                record = dict(old, Configuration=name, Checkpoint_Source=str(source.relative_to(ROOT)),
                              Reused_At=now())
                base.append_jsonl(RUN / name / "predictions.jsonl", record)
                cp[name][key] = record
                state["reused_records"].append({"configuration": name, "sample_index": i, "source": str(source.relative_to(ROOT))})
    tasks = [(name, i) for i in sorted(ids) for name, cond in CONFIGS.items() if (i, cond) not in cp[name]]
    state.update(phase="generating", model_load_s=load_s, tasks_pending_at_start=len(tasks))
    save_json(RUN / "status.json", state)
    decoded_args = argparse.Namespace(model_id=MODEL, max_input_tokens=2048, max_new_tokens=64,
                                     repetition_penalty=1.05, temperature=0.2, top_p=1.0,
                                     do_sample=False, seed=42)
    for start in range(0, len(tasks), args.batch_size):
        batch = tasks[start:start + args.batch_size]
        prompts = [base.build_prompt(CONFIGS[name], frames[name].iloc[i].Question,
                                    frames[name].iloc[i].get("Context", ""),
                                    frames[name].iloc[i].get("Retrieved_Context", ""), tokenizer)
                   for name, i in batch]
        outputs = []
        try:
            result, _ = base.generate_batch(prompts, tokenizer, model, device, 2048, 64, 1.05, 0.2, 1.0, False)
            outputs = [(r, "ok", "") for r in result]
        except Exception as exc:
            base.LOGGER.warning("Batch failed, retrying individually: %s", exc)
            for prompt in prompts:
                try:
                    result, _ = base.generate_batch([prompt], tokenizer, model, device, 2048, 64, 1.05, 0.2, 1.0, False)
                    outputs.append((result[0], "ok", ""))
                except Exception as item_exc:
                    outputs.append((("", 0., 0, 0), "error", str(item_exc)))
        for (name, i), prompt, (result, status, error) in zip(batch, prompts, outputs):
            answer, ms, prompt_tokens, generated_tokens = result
            record = base._build_record(row=frames[name].iloc[i], condition=CONFIGS[name], prompt=prompt,
                                        answer=answer, status=status, error=error, latency_ms=ms,
                                        prompt_tokens=prompt_tokens, generated_tokens=generated_tokens,
                                        args=decoded_args, device=device, dtype=dtype, input_source=str(paths[name]))
            record.update(Configuration=name, Generated_At=now(), Checkpoint_Source="new_stage3_run",
                          Prompt_Tokens_Before_Truncation=len(tokenizer.encode(prompt)))
            base.append_jsonl(RUN / name / "predictions.jsonl", record)
            cp[name][(i, CONFIGS[name])] = record
            print(f"{now()} config={name} row={i} status={status} latency_s={ms/1000:.2f}", flush=True)
        state.update(updated_at=now(), tasks_processed=min(start + len(batch), len(tasks)),
                     elapsed_s=round(time.perf_counter() - started, 2),
                     completed_by_configuration={name: sum(1 for (i, _), r in records.items() if i in ids and r.get("status") == "ok")
                                                 for name, records in cp.items()})
        save_json(RUN / "status.json", state)
        export_csv(cp, ids)
    del model
    import gc
    gc.collect()
    state.update(phase="evaluating" if args.evaluate else "generation_finished", updated_at=now())
    save_json(RUN / "status.json", state)
    if args.evaluate:
        evaluate(cp, frames, ids, args.limit)
    state.update(phase="finished", updated_at=now(), elapsed_s=round(time.perf_counter() - started, 2))
    save_json(RUN / "status.json", state)


if __name__ == "__main__":
    try:
        main()
    except (Exception, KeyboardInterrupt) as exc:
        status_path = RUN / "status.json"
        state = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}
        state.update(phase="failed", updated_at=now(), error=f"{type(exc).__name__}: {exc}")
        save_json(status_path, state)
        traceback.print_exc()
        sys.exit(1)
