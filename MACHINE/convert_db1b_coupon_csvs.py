#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
import shutil
import tempfile
import zipfile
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


def _find_db1b_root(repo_root: Path) -> Path | None:
    candidates = [repo_root / "Datasets" / "db1b", repo_root / "db1b"]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _find_single_csv_in_zip(zip_path: Path) -> str | None:
    try:
        with zipfile.ZipFile(zip_path) as zf:
            names = [n for n in zf.namelist() if n and not n.endswith("/")]
    except zipfile.BadZipFile:
        print(f"  Bad ZIP (corrupt): {zip_path.name} (skipping)")
        return None
    except OSError as exc:
        print(f"  Could not open ZIP: {zip_path.name} ({exc}) (skipping)")
        return None

    candidates: list[str] = []
    for name in names:
        lower = name.lower()
        if lower.endswith("readme.html"):
            continue
        if lower.startswith("__macosx/") or Path(name).name.startswith("._"):
            continue
        if lower.endswith(".csv"):
            candidates.append(name)

    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        print(f"  No CSV found inside ZIP: {zip_path.name} (skipping)")
        return None
    print(f"  Expected 1 CSV but found {len(candidates)} in {zip_path.name} (skipping)")
    return None


def _extract_csv(zip_path: Path, inner_csv: str, temp_root: Path) -> tuple[Path, tempfile.TemporaryDirectory[str]]:
    temp_root.mkdir(parents=True, exist_ok=True)
    temp_dir = tempfile.TemporaryDirectory(dir=temp_root)
    out_path = Path(temp_dir.name) / Path(inner_csv).name

    with zipfile.ZipFile(zip_path) as zf:
        with zf.open(inner_csv) as src, open(out_path, "wb") as dst:
            shutil.copyfileobj(src, dst)

    return out_path, temp_dir


def _parse_year_quarter(path: Path) -> tuple[str, str] | None:
    match = re.search(r"DB1BCoupon_(\d{4})_(\d)", path.stem)
    if not match:
        return None
    return match.group(1), match.group(2)


def _count_parquet(con: duckdb.DuckDBPyConnection, path: Path) -> int:
    return int(con.execute("SELECT COUNT(*) FROM parquet_scan(?)", [str(path)]).fetchone()[0])


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert DB1BCoupon CSVs/ZIPs to Parquet.")
    parser.add_argument("--keep-csv", action="store_true", help="Keep source CSVs after conversion.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing Parquet outputs.")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    db1b_root = _find_db1b_root(repo_root)
    if db1b_root is None:
        print("DB1B directory not found (expected Datasets/db1b or db1b)")
        return 1

    search_root = db1b_root / "raw"
    if not search_root.exists():
        search_root = db1b_root

    csv_sources = sorted(search_root.rglob("*DB1BCoupon*.csv"))
    zip_sources = sorted(search_root.rglob("*DB1BCoupon*.zip"))

    sources = [("csv", p) for p in csv_sources] + [("zip", p) for p in zip_sources]
    if not sources:
        print(f"No DB1BCoupon CSVs or ZIPs found under {search_root}")
        return 0

    out_dir = db1b_root / "processed" / "coupon_parquet"
    out_dir.mkdir(parents=True, exist_ok=True)

    temp_root = db1b_root / ".tmp_db1b_extract"

    con = duckdb.connect(database=":memory:")
    converted = 0
    skipped = 0
    failed = 0
    total_rows = 0

    print(f"Found {len(sources)} coupon source file(s).")
    for idx, (kind, path) in enumerate(sources, start=1):
        parsed = _parse_year_quarter(path)
        if parsed:
            year, quarter = parsed
            out_path = out_dir / f"db1b_coupon_{year}_q{quarter}.parquet"
        else:
            out_path = out_dir / f"{path.stem.lower()}.parquet"

        print(f"[{idx}/{len(sources)}] Processing {path.name}")
        if out_path.exists() and not args.overwrite:
            rows = _count_parquet(con, out_path)
            print(f"  skip {out_path.name} (rows={rows:,})")
            skipped += 1
            total_rows += rows
            continue

        temp_dir: tempfile.TemporaryDirectory[str] | None = None
        csv_source: str
        if kind == "zip":
            inner_csv = _find_single_csv_in_zip(path)
            if not inner_csv:
                failed += 1
                continue
            csv_path, temp_dir = _extract_csv(path, inner_csv, temp_root)
            csv_source = str(csv_path)
        else:
            csv_source = str(path)

        if out_path.exists():
            out_path.unlink()

        try:
            con.execute(
                f"COPY (SELECT * FROM {READ_CSV_SQL}) TO ? (FORMAT PARQUET)",
                [str(out_path), csv_source],
            )
            rows = _count_parquet(con, out_path)
            print(f"  wrote {out_path.name} (rows={rows:,})")
            converted += 1
            total_rows += rows
            if kind == "csv" and not args.keep_csv:
                path.unlink()
        except Exception as exc:
            print(f"  Failed to write Parquet for {path.name}: {exc}")
            failed += 1

        if temp_dir is not None:
            temp_dir.cleanup()

    print(
        f"Summary: sources={len(sources)} converted={converted} skipped={skipped} "
        f"failed={failed} total_rows={total_rows:,}"
    )
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
