#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
from pathlib import Path

import duckdb

READ_CSV_SQL = """
read_csv_auto(
    ?,
    header=true,
    union_by_name=true,
    ignore_errors=true,
    null_padding=true,
    strict_mode=false,
    max_line_size=10000000
)
""".strip()


def _count_parquet(con: duckdb.DuckDBPyConnection, path: Path) -> int:
    return int(con.execute("SELECT COUNT(*) FROM parquet_scan(?)", [str(path)]).fetchone()[0])


def _group_csvs(form_dir: Path) -> dict[str, list[Path]]:
    groups: dict[str, list[Path]] = {}
    for csv_path in form_dir.rglob("*.csv"):
        base = re.sub(r"-\d+$", "", csv_path.stem)
        groups.setdefault(base, []).append(csv_path)
    for key in groups:
        groups[key] = sorted(groups[key])
    return groups


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert Form 41 CSVs to Parquet.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing Parquet outputs.")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    form_dir = repo_root / "Datasets" / "Form 41 Datasets"
    if not form_dir.exists():
        print(f"Form 41 directory not found: {form_dir}")
        return 1

    groups = _group_csvs(form_dir)
    if not groups:
        print(f"No Form 41 CSVs found in {form_dir}")
        return 0

    output_dir = form_dir / "processed"
    output_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(database=":memory:")
    converted = 0
    skipped = 0
    failed = 0
    total_rows = 0

    print(f"Form 41 schedules: {len(groups)}")
    for schedule, files in sorted(groups.items()):
        out_path = output_dir / f"{schedule}.parquet"
        if out_path.exists() and not args.overwrite:
            rows = _count_parquet(con, out_path)
            print(f"  skip {schedule} -> {out_path.name} (rows={rows:,})")
            skipped += 1
            total_rows += rows
            continue

        if out_path.exists():
            out_path.unlink()

        try:
            con.execute(
                f"COPY (SELECT * FROM {READ_CSV_SQL}) TO ? (FORMAT PARQUET)",
                [str(out_path), [str(p) for p in files]],
            )
            rows = _count_parquet(con, out_path)
            print(f"  wrote {out_path.name} (rows={rows:,})")
            converted += 1
            total_rows += rows
        except Exception as exc:
            print(f"  failed {schedule}: {exc}")
            failed += 1

    print(
        f"Form 41 summary: schedules={len(groups)} converted={converted} skipped={skipped} "
        f"failed={failed} total_rows={total_rows:,}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
