"""Shared paths for Stage 3. Set STAGE3_RUN_DIR for an independent experiment."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN = (ROOT / os.getenv("STAGE3_RUN_DIR", "runs/stage3_20261208")).resolve()
if not RUN.is_relative_to(ROOT):
    raise ValueError("STAGE3_RUN_DIR must be inside the repository")
PDF_PATH = (ROOT / os.getenv("STAGE3_PDF_PATH", "output/pdf/stage3_report.pdf")).resolve()
