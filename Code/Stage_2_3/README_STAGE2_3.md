# Kazakh-QA — Stage 2.3 (Ideal-RAG & Retrieval-RAG)

## Overview

`Code/Stage_2_3/stage2_3_runner.py` runs `issai/Llama-3.1-KazLLM-1.0-8B` locally with Hugging Face Transformers across paired conditions on the same rows:

- `zero_shot`: Question only (closed-book baseline).
- `ideal_rag`: Question + gold `Context` (Stage 2.3 Ideal-RAG upper bound).
- `retrieved_rag`: Question + `Retrieved_Context` (automatically enabled when `Retrieved_Context` is present, e.g. `runs/retrieval_rag/dataset_fact_list_1129_bge-m3_retrieval.csv`).

`Answer` is retained ONLY as ground truth for evaluation and is never placed in generation prompts.

## Hardware & Faithfulness Notes

- **Faithful reproduction**:
  - Model: `issai/Llama-3.1-KazLLM-1.0-8B`
  - Decoding settings (matching `Code/knowlange_gap.py`): `max_input_tokens=2048`, `max_new_tokens=64`, `repetition_penalty=1.05`, `temperature=0.2`, `top_p=1.0`, `do_sample=False`, `seed=42`.
  - Evaluation metric (matching `Code/ragas.py`): RAGAS `answer_correctness`.
  - Note: The author's public repository (`commit 10463cd`) did not publish LLM prompt templates for Stage 2.3/Stage 3; the Kazakh prompts in `stage2_3_runner.py` are the repository's Stage 2.3 reconstruction.
- **Engineering adaptations**:
  - Supports `--input`, `--limit`, `--start-index`, `--batch-size`, `--output`, `--device` (`auto`/`cpu`/`cuda`), `--dtype` (`auto`/`bfloat16`/`float16`/`float32`).
  - On CPU without CUDA, `--dtype auto` selects `torch.bfloat16` when supported (matching the model's native `config.json` `torch_dtype`), avoiding >30 GB FP32 swap thrashing.
  - Incremental JSONL checkpointing (`status`, `error`, `Input_Source`) + per-sample fallback on batch errors.

## Usage

From repository root (`D:\CSHTTT\Kazakh-QA`):

```bash
# Run 5 samples on the retrieval dataset
python Code/Stage_2_3/stage2_3_runner.py --input "runs/retrieval_rag/dataset_fact_list_1129_bge-m3_retrieval.csv" --limit 5

# Run 20 samples starting from index 50
python Code/Stage_2_3/stage2_3_runner.py --input "runs/retrieval_rag/dataset_fact_list_1129_bge-m3_retrieval.csv" --start-index 50 --limit 20

# Evaluate predictions (requires OPENAI_API_KEY in .env)
python Code/Stage_2_3/evaluate_stage2_3.py --predictions "runs/stage_2_3/predictions.csv" --reference "runs/retrieval_rag/dataset_fact_list_1129_bge-m3_retrieval.csv" --output-dir "runs/stage2_3_evaluation"
```
