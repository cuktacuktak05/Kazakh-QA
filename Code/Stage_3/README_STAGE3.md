# Stage 3 - End-to-End Comparison

Compare the same KazLLM-8B generator on identical questions under three configurations:

| Configuration | Generator input |
| --- | --- |
| `closed_book` | Question only; one shared baseline |
| `bge_m3` | Question plus passages retrieved by BGE-M3 |
| `arctic` | Question plus passages retrieved by Arctic-Embed |

BGE-M3 and Arctic-Embed are the two highest-scoring dense retrievers in the existing
`runs/retrieval/retrieval_summary.csv`. This reuses Stage 1 evidence; it does not rerun
Stage 1 or establish KazLLM as the best generator among all possible models.

## Setup

Run from the repository root with Python 3.10 or later:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r Code/Stage_3/requirements-stage3.txt
```

Install Poppler and put `pdftoppm` on PATH, or set `STAGE3_PDFTOPPM` to its executable.
The PDF uses Windows Arial or Linux DejaVu Sans. Other systems can provide Unicode
TrueType fonts with `STAGE3_FONT_REGULAR` and `STAGE3_FONT_BOLD`.

Set `OPENAI_API_KEY` in an untracked `.env` at the repository root (or its parent).
`OPENAI_BASE_URL` is optional. The existing evaluator recognizes OpenRouter keys;
the default judge is `gpt-4o-mini` and the embedding model is `text-embedding-3-small`.
Evaluation makes paid API requests. Configure Hugging Face access with `HF_TOKEN`
if required for the KazLLM model.

The generation path is CPU/bfloat16 with batch size 4 and eight threads.
The 8B model needs roughly 16 GB for weights plus runtime memory, and a full run can
take many hours. Downloads include BGE-M3, KazLLM and about 2.3 GB of Arctic weights.

## Run

First run the five-question pilot, including retrieval, generation, evaluation and PDF:

```powershell
.\.venv\Scripts\python.exe Code/Stage_3/stage3_job.py --pilot-only
```

Then resume for the complete comparison:

```powershell
.\.venv\Scripts\python.exe Code/Stage_3/stage3_job.py
```

The job prepares an audit, creates missing retrieval datasets, runs the pilot,
continues the full comparison and generates a PDF after each completed stage.
It resumes JSONL checkpoints and previously completed evaluation chunks.
Do not launch two jobs against the same run directory.

For an independent run, set `STAGE3_RUN_DIR` to a new directory inside the repository
and optionally `STAGE3_PDF_PATH` to a separate PDF destination. Output defaults to
`runs/stage3_20261208/` and `output/pdf/stage3_report.pdf`.
If PDF dependencies are installed in another Python environment, set
`STAGE3_REPORT_PYTHON` to that interpreter.

Individual stages can also be run separately:

```powershell
.\.venv\Scripts\python.exe Code/Stage_3/prepare_stage3.py
.\.venv\Scripts\python.exe Code/Stage_3/download_arctic.py
.\.venv\Scripts\python.exe Code/Stage_3/retrieve_stage3.py --embedding bge-m3
.\.venv\Scripts\python.exe Code/Stage_3/retrieve_stage3.py --embedding snowflake
.\.venv\Scripts\python.exe Code/Stage_3/run_stage3.py --limit 5 --evaluate
.\.venv\Scripts\python.exe Code/Stage_3/report_stage3.py
```

Remove `--limit 5` for full generation. `--reuse-verified` optionally imports old
Stage 2.3 checkpoints only if questions, reference answers, complete prompts, model,
dtype and decoding parameters match. API scores are recomputed for this comparison.

## Protocol and outputs

- Dataset: `datasets/dataset_fact_list_1129.csv`; 1,129 questions and 992 unique gold passages.
  The whitespace-only answer at sample index 840 is retained for generation and excluded
  from scoring. IDs, questions, references and gold contexts must align across all inputs.
- Retrieval: normalized dense vectors, FAISS inner product, top-5, score strictly greater
  than 0.35. Query encoding is batched; the original document cache can be reused.
  Arctic is pinned to revision `ac6544c8a46e00af67e330e85a9028c66b8cfd9a`.
- Generation: `issai/Llama-3.1-KazLLM-1.0-8B`, seed 42, greedy decoding, input limit 2048,
  output limit 64, repetition penalty 1.05. Prompts and generation functions are imported
  from the existing Stage 2.3 runner. The repository's Kazakh prompts are a reconstruction,
  not a verified reproduction of unpublished author prompts. `Answer` is never inserted
  as a reference answer in generation prompts.
- Evaluation: RAGAS Answer Correctness plus supplementary normalized EM and Token-F1.
  Generation-successful rows with references are scored in restartable chunks of 25.
  The PDF compares only IDs with finite scores in all three configurations and explicitly
  distinguishes the pilot from a complete result.
- `audit.json`: input/code hashes, data validation, versions and experiment design.
- `retrieval/`: per-retriever CSVs, top-10 passage scores, gold-hit diagnostics and timings.
- `closed_book/`, `bge_m3/`, `arctic/`: incremental JSONL checkpoints and wide CSV exports.
- `evaluation/`: per-sample scores, chunk summaries, evaluator settings and API logs.
- `status.json`, `job_status.json`: generation and controller progress; `analysis_summary.json`
  holds the exact values used in the PDF. `pdf_verification.json` records text/layout checks.

Exact gold-passage hit rates on this local corpus are not the same benchmark as Stage 1
Recall. The same threshold can retain different numbers of passages across embedding
models. Five pilot questions do not support a general retriever ranking; even the full
two-retriever comparison does not establish a general correlation across retrievers.

## Validation performed

Both retrieval datasets were generated for all 1,129 questions with alignment checks.
New BGE-M3 contexts matched all 1,129 legacy contexts. A five-question paired pilot
completed and was scored using the existing RAGAS evaluator. The six-page Vietnamese
PDF was rendered and visually inspected, including Vietnamese and Kazakh text.
The full generation run was still in progress when this code was prepared for review;
no completed full-dataset answer-correctness result is claimed here.
