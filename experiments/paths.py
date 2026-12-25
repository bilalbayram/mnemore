"""Keep pinned research artifacts separate from temporary inputs and new runs."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT / "datasets"
NOTEBOOKS = ROOT / "notebooks"
CACHE = ROOT / ".cache"
ARCHIVE = ROOT / "results" / "v1.0.0"
RAW = ARCHIVE / "raw"
PROCESSED = ARCHIVE / "processed"
CHARTS = ARCHIVE / "charts"
RUNS = ROOT / "runs"


def output_file(name: str) -> Path:
    """New measurements must never overwrite the published records."""
    RUNS.mkdir(exist_ok=True)
    return RUNS / name
