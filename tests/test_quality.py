"""Data-quality checks on both datasets. Run: python -m pytest tests -q"""
from pathlib import Path

import pandas as pd
import pytest

from src.checks.quality import SCHEMAS, run_checks

ROOT = Path(__file__).resolve().parents[1]
FILES = {"generated": ROOT / "data" / "generated" / "orders_logged.parquet",
         "sample": ROOT / "data" / "interim" / "orders_sample_clean.parquet"}


@pytest.mark.parametrize("name", list(FILES))
def test_dataset_passes_quality_checks(name):
    if not FILES[name].exists():
        pytest.skip(f"{FILES[name].name} not found")
    report = run_checks(pd.read_parquet(FILES[name]), SCHEMAS[name])
    failed = report[report["result"] == "FAIL"]
    assert failed.empty, f"{name} failed:\n{failed.to_string(index=False)}"