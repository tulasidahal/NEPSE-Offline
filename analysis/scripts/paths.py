"""Shared output location for the historical forecasting scripts."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = Path(os.environ.get("NEPSE_WORK", ROOT / "runs" / "manual" / "work")).resolve()
WORK.mkdir(parents=True, exist_ok=True)
# The original scripts concatenate filenames to W.
W = WORK.as_posix() + "/"
