#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def _load_config(path: Path) -> tuple[int, int]:
    min_dep = 12
    min_pax = 1000
    if not path.exists():
        return min_dep, min_pax
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        min_dep = int(data.get("min_dep", min_dep))
        min_pax = int(data.get("min_pax", min_pax))
    return min_dep, min_pax


def _run(cmd: list[str], label: str) -> None:
    print(f"\n==> {label}")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        raise SystemExit(result.returncode)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the v1 validation suite.")
    parser.add_argument(
        "--config",
        default="IN/Information/v1_config.json",
        help="Config JSON for thresholds.",
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python executable to use for running scripts.",
    )
    parser.add_argument("--skip-golden", action="store_true", help="Skip golden checks.")
    parser.add_argument("--skip-backtest", action="store_true", help="Skip backtest build.")
    args = parser.parse_args()

    min_dep, min_pax = _load_config(Path(args.config))
    python = args.python

    _run([python, "MACHINE/run_route_quarter_facts_validation.py", "--mode", "strict"],
         "Route-quarter facts validation")
    _run([python, "MACHINE/run_route_launch_validation.py"], "Route launch validation")
    _run(
        [
            python,
            "MACHINE/run_route_outcomes_validation.py",
            "--min-dep",
            str(min_dep),
            "--min-pax",
            str(min_pax),
        ],
        "Route outcomes validation",
    )
    _run([python, "MACHINE/run_decision_snapshots_validation.py"], "Decision snapshots validation")

    if not args.skip_golden:
        _run(
            [
                python,
                "MACHINE/run_golden_checks_v1.py",
                "--min-dep",
                str(min_dep),
                "--min-pax",
                str(min_pax),
            ],
            "Golden route checks",
        )

    if not args.skip_backtest:
        _run(
            [python, "MACHINE/build_backtest_v1.py", "--overwrite"],
            "Build backtest v1",
        )
        report_path = Path("OUT/outputs/reports/backtest_v1.md")
        deciles_path = Path("OUT/outputs/tables/backtest_deciles.csv")
        error_path = Path("OUT/outputs/tables/backtest_error_buckets.csv")
        missing = [path for path in (report_path, deciles_path, error_path) if not path.exists()]
        if missing:
            missing_list = ", ".join(str(path) for path in missing)
            raise SystemExit(f"Backtest outputs missing: {missing_list}")

    print("\nV1 suite PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
