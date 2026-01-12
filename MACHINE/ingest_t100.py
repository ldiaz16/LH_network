#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import duckdb

READ_CSV_SQL = """
read_csv_auto(
    ?,
    header=true,
    ignore_errors=true,
    null_padding=true,
    strict_mode=false,
    max_line_size=10000000
)
""".strip()


def _count_parquet(con: duckdb.DuckDBPyConnection, path: Path) -> int:
    return int(con.execute("SELECT COUNT(*) FROM parquet_scan(?)", [str(path)]).fetchone()[0])


def _convert_csvs(
    *,
    name: str,
    input_dir: Path,
    pattern: str,
    output_dir: Path,
    overwrite: bool,
) -> None:
    csvs = sorted(input_dir.glob(pattern))
    if not csvs:
        print(f"{name}: no CSVs found in {input_dir}")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(database=":memory:")
    converted = 0
    skipped = 0
    failed = 0
    total_rows = 0

    print(f"{name}: {len(csvs)} file(s)")
    for csv_path in csvs:
        out_path = output_dir / f"{csv_path.stem}.parquet"
        if out_path.exists() and not overwrite:
            rows = _count_parquet(con, out_path)
            print(f"  skip {csv_path.name} -> {out_path.name} (rows={rows:,})")
            skipped += 1
            total_rows += rows
            continue

        if out_path.exists():
            out_path.unlink()

        try:
            con.execute(
                f"COPY (SELECT * FROM {READ_CSV_SQL}) TO ? (FORMAT PARQUET)",
                [str(out_path), str(csv_path)],
            )
            rows = _count_parquet(con, out_path)
            print(f"  wrote {out_path.name} (rows={rows:,})")
            converted += 1
            total_rows += rows
        except Exception as exc:
            print(f"  failed {csv_path.name}: {exc}")
            failed += 1

    print(
        f"{name} summary: files={len(csvs)} converted={converted} skipped={skipped} "
        f"failed={failed} total_rows={total_rows:,}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert T100 segment CSVs to Parquet.")
    parser.add_argument("--international-only", action="store_true", help="Only process T100i.")
    parser.add_argument("--domestic-only", action="store_true", help="Only process T100d.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing Parquet outputs.")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]

    did_work = False
    if not args.domestic_only:
        intl_dir = repo_root / "Datasets" / "international"
        if intl_dir.exists():
            _convert_csvs(
                name="T100 international",
                input_dir=intl_dir,
                pattern="t100i_segment_*.csv",
                output_dir=intl_dir / "processed",
                overwrite=args.overwrite,
            )
            did_work = True
        else:
            print(f"T100 international directory not found: {intl_dir}")

    if not args.international_only:
        dom_dir = repo_root / "Datasets" / "domestic"
        if dom_dir.exists():
            _convert_csvs(
                name="T100 domestic",
                input_dir=dom_dir,
                pattern="t100d_segment_*.csv",
                output_dir=dom_dir / "processed",
                overwrite=args.overwrite,
            )
            did_work = True
        else:
            print(f"T100 domestic directory not found: {dom_dir}")

    if not did_work:
        print("No T100 datasets processed.")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
