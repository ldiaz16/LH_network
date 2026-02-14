#!/usr/bin/env python3
"""Run ML v1 suite: train residual model and build hybrid backtest."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def _run(cmd: list[str], description: str) -> bool:
    """Run command and return success status."""
    print(f"\n==> {description}")
    result = subprocess.run(cmd, capture_output=False)
    if result.returncode != 0:
        print(f"FAILED: {description}")
        return False
    return True


def main() -> int:
    # Expected outputs
    expected_outputs = [
        Path("OUT/data/processed/ml_predictions_v1_residual.parquet"),
        Path("OUT/outputs/tables/ml_predictions_v1_residual.csv"),
        Path("OUT/outputs/logs/ml_v1_residual_train_report.txt"),
        Path("OUT/outputs/reports/backtest_hybrid_v1.md"),
        Path("OUT/outputs/tables/backtest_hybrid_v1_deciles.csv"),
        Path("OUT/outputs/tables/backtest_hybrid_v1_error_buckets.csv"),
    ]

    # Run training
    if not _run(
        [sys.executable, "MACHINE/train_ml_v1_residual.py", "--overwrite"],
        "Train ML v1 residual model",
    ):
        return 1

    # Run backtest
    if not _run(
        [sys.executable, "MACHINE/build_backtest_hybrid_v1.py", "--overwrite"],
        "Build Hybrid v1 backtest",
    ):
        return 1

    # Verify outputs exist
    print("\n==> Verifying outputs")
    missing = [p for p in expected_outputs if not p.exists()]
    if missing:
        print("FAILED: Missing outputs:")
        for p in missing:
            print(f"  - {p}")
        return 1

    print("All outputs verified.")
    print("\nML v1 suite PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
