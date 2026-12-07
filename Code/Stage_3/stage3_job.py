"""Prepare retrieval, run the pilot and full Stage 3 comparison, then refresh PDF."""
import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import traceback

from dotenv import load_dotenv
from common import ROOT, RUN, PDF_PATH


def marker(phase, **extra):
    RUN.mkdir(parents=True, exist_ok=True)
    path = RUN / "job_status.json"
    value = {"phase": phase, "pid": os.getpid(),
             "updated_at": dt.datetime.now(dt.timezone(dt.timedelta(hours=7))).isoformat(), **extra}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    tmp.replace(path)
    print(json.dumps(value), flush=True)


def step(script, args=()):
    subprocess.run([sys.executable, "-u", str(ROOT / "Code/Stage_3" / script), *args],
                   cwd=ROOT, check=True)


def report(report_python, pdftoppm):
    subprocess.run([report_python, str(ROOT / "Code/Stage_3/report_stage3.py")], cwd=ROOT, check=True)
    dest = RUN / "pdf_preview"
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run([pdftoppm, "-scale-to", "1100", "-png", str(PDF_PATH), str(dest / "stage3")],
                   cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-only", action="store_true", help="Stop after the five-question pilot and PDF.")
    args = parser.parse_args()
    for path in [ROOT.parent / ".env", ROOT / ".env"]:
        load_dotenv(path, override=False)
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("Set OPENAI_API_KEY before starting the generation/evaluation job")
    report_python = os.getenv("STAGE3_REPORT_PYTHON", sys.executable)
    pdftoppm = shutil.which(os.getenv("STAGE3_PDFTOPPM", "pdftoppm"))
    if pdftoppm is None:
        raise FileNotFoundError("Install Poppler or set STAGE3_PDFTOPPM to pdftoppm")
    subprocess.run([report_python, "-c", "import reportlab, pdfplumber"], check=True)
    marker("preparing")
    step("prepare_stage3.py")
    if not (RUN / "retrieval/dataset_fact_list_1129_bge-m3_retrieval.csv").exists():
        step("retrieve_stage3.py", ["--embedding", "bge-m3"])
    if not (RUN / "retrieval/dataset_fact_list_1129_snowflake_retrieval.csv").exists():
        step("download_arctic.py")
        step("retrieve_stage3.py", ["--embedding", "snowflake"])
    stages = [("pilot", ["--limit", "5"])]
    if not args.pilot_only:
        stages.append(("full", []))
    for label, extra in stages:
        completion = RUN / f"evaluation_{'pilot_5' if label == 'pilot' else 'full'}_complete.json"
        if not completion.exists():
            marker(label)
            cmd = [sys.executable, "-u", str(ROOT / "Code/Stage_3/run_stage3.py"),
                   "--batch-size", "4", "--threads", "8", "--reuse-verified", "--evaluate", *extra]
            with (RUN / f"logs/{label}_generation.log").open("a", encoding="utf-8") as log:
                rc = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
            report(report_python, pdftoppm)
            if rc:
                raise RuntimeError(f"{label} failed with return code {rc}; see logs/{label}_generation.log")
            marker(f"{label}_finished")
        else:
            report(report_python, pdftoppm)
    marker("pilot_finished" if args.pilot_only else "finished", pdf=str(PDF_PATH))


if __name__ == "__main__":
    try:
        main()
    except (Exception, KeyboardInterrupt) as exc:
        marker("failed", error=f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
        sys.exit(1)
