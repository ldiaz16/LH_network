#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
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

ZIP_PATTERN = "Origin_and_Destination_Survey_DB1BMarket_*.zip"


def _sql_ident(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def _find_db1b_root(repo_root: Path) -> Path | None:
    candidates = [repo_root / "Datasets" / "db1b", repo_root / "db1b"]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _ensure_httpfs_loaded(con: duckdb.DuckDBPyConnection, base_dir: Path) -> bool:
    try:
        con.execute("LOAD httpfs")
        return True
    except Exception:
        pass

    try:
        con.execute("INSTALL httpfs")
        con.execute("LOAD httpfs")
        return True
    except Exception:
        pass

    try:
        ext_dir = base_dir / ".duckdb_extensions"
        ext_dir.mkdir(exist_ok=True)
        con.execute("SET extension_directory = ?", [str(ext_dir)])
        con.execute("INSTALL httpfs")
        con.execute("LOAD httpfs")
        return True
    except Exception:
        return False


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


def _pick_column(col_map: dict[str, str], candidates: list[str]) -> str | None:
    for name in candidates:
        if name in col_map:
            return col_map[name]
    return None


def _parse_year_quarter(zip_path: Path) -> tuple[str, str] | None:
    match = re.search(r"DB1BMarket_(\d{4})_(\d)", zip_path.stem)
    if not match:
        return None
    return match.group(1), match.group(2)


def _count_parquet(con: duckdb.DuckDBPyConnection, path: Path) -> int:
    return int(con.execute("SELECT COUNT(*) FROM parquet_scan(?)", [str(path)]).fetchone()[0])


def _convert_one_zip(
    con: duckdb.DuckDBPyConnection,
    zip_path: Path,
    *,
    out_path: Path,
    domestic_only: bool,
    use_httpfs: bool,
    temp_root: Path,
) -> tuple[bool, int]:
    inner_csv = _find_single_csv_in_zip(zip_path)
    if not inner_csv:
        return False, 0

    temp_dir: tempfile.TemporaryDirectory[str] | None = None
    csv_source: str
    if use_httpfs:
        csv_source = f"zip://{zip_path}!{inner_csv}"
    else:
        csv_path, temp_dir = _extract_csv(zip_path, inner_csv, temp_root)
        csv_source = str(csv_path)

    try:
        cur = con.execute(f"SELECT * FROM {READ_CSV_SQL} LIMIT 0", [csv_source])
        columns = [d[0] for d in cur.description]
    except Exception as exc:
        if temp_dir is not None:
            temp_dir.cleanup()
        print(f"  DuckDB read_csv_auto failed for {zip_path.name}: {exc} (skipping)")
        return False, 0

    col_map = {str(c).upper(): str(c) for c in columns}

    col_year = _pick_column(col_map, ["YEAR"])
    col_quarter = _pick_column(col_map, ["QUARTER"])
    col_carrier = _pick_column(col_map, ["RPCARRIER", "TKCARRIER", "OPCARRIER"])
    col_origin = _pick_column(col_map, ["ORIGIN"])
    col_dest = _pick_column(col_map, ["DEST"])
    col_passengers = _pick_column(col_map, ["PASSENGERS"])
    col_fare = _pick_column(col_map, ["MKTFARE", "FARE"])
    col_distance = _pick_column(col_map, ["MKTDISTANCE", "DISTANCE", "MILES", "MKT_MILES"])

    missing = [
        name
        for name, value in [
            ("YEAR", col_year),
            ("QUARTER", col_quarter),
            ("CARRIER", col_carrier),
            ("ORIGIN", col_origin),
            ("DEST", col_dest),
            ("PASSENGERS", col_passengers),
            ("FARE", col_fare),
            ("DISTANCE", col_distance),
        ]
        if value is None
    ]
    if missing:
        if temp_dir is not None:
            temp_dir.cleanup()
        print(f"  Missing required columns in {zip_path.name}: {', '.join(missing)} (skipping)")
        return False, 0

    where_clause = ""
    if domestic_only:
        col_origin_country = _pick_column(col_map, ["ORIGINCOUNTRY", "ORIGIN_COUNTRY"])
        col_dest_country = _pick_column(col_map, ["DESTCOUNTRY", "DEST_COUNTRY"])
        if col_origin_country and col_dest_country:
            where_clause = (
                f"WHERE {_sql_ident(col_origin_country)} = 'US' AND "
                f"{_sql_ident(col_dest_country)} = 'US'"
            )
        else:
            col_origin_state = _pick_column(col_map, ["ORIGINSTATE", "ORIGIN_STATE", "ORIGIN_STATE_ABR"])
            col_dest_state = _pick_column(col_map, ["DESTSTATE", "DEST_STATE", "DEST_STATE_ABR"])
            if col_origin_state and col_dest_state:
                where_clause = (
                    f"WHERE {_sql_ident(col_origin_state)} IS NOT NULL AND "
                    f"{_sql_ident(col_dest_state)} IS NOT NULL"
                )
            else:
                print(f"  Domestic filter requested but no country/state columns in {zip_path.name}")

    select_list = ", ".join(
        [
            f"{_sql_ident(col_year)} AS year",
            f"{_sql_ident(col_quarter)} AS quarter",
            f"{_sql_ident(col_carrier)} AS carrier",
            f"{_sql_ident(col_origin)} AS origin",
            f"{_sql_ident(col_dest)} AS destination",
            f"{_sql_ident(col_passengers)} AS passengers",
            f"{_sql_ident(col_fare)} AS fare",
            f"{_sql_ident(col_distance)} AS distance",
        ]
    )

    if out_path.exists():
        out_path.unlink()

    copy_sql = (
        f"COPY (SELECT {select_list} FROM {READ_CSV_SQL} {where_clause}) "
        "TO ? (FORMAT PARQUET)"
    )

    try:
        con.execute(copy_sql, [str(out_path), csv_source])
        rows = _count_parquet(con, out_path)
    except Exception as exc:
        print(f"  Failed to write Parquet for {zip_path.name}: {exc} (skipping)")
        if temp_dir is not None:
            temp_dir.cleanup()
        return False, 0

    if temp_dir is not None:
        temp_dir.cleanup()

    print(f"  wrote {out_path.name} (rows={rows:,})")
    return True, rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert DB1BMarket ZIPs to Parquet.")
    parser.add_argument("--domestic-only", action="store_true", help="Filter to US domestic itineraries.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing Parquet outputs.")
    parser.add_argument(
        "--no-combine",
        action="store_true",
        help="Skip building the combined processed/db1b.parquet file.",
    )
    parser.add_argument(
        "--use-httpfs",
        action="store_true",
        help="Use DuckDB httpfs to read ZIPs directly (faster, requires extension).",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    db1b_root = _find_db1b_root(repo_root)
    if db1b_root is None:
        print("DB1B directory not found (expected Datasets/db1b or db1b)")
        return 1

    zip_dir = db1b_root / "raw" / "market" / "zips"
    if not zip_dir.exists():
        print(f"ZIP directory not found: {zip_dir}")
        return 1

    zips = sorted(zip_dir.glob(ZIP_PATTERN))
    if not zips:
        print(f"No DB1BMarket ZIPs found in {zip_dir}")
        return 0

    con = duckdb.connect(database=":memory:")

    use_httpfs = False
    if args.use_httpfs:
        use_httpfs = _ensure_httpfs_loaded(con, db1b_root)
        if not use_httpfs:
            print("httpfs unavailable; falling back to extracting ZIPs")

    market_out_dir = db1b_root / "processed" / "market_parquet"
    market_out_dir.mkdir(parents=True, exist_ok=True)

    temp_root = db1b_root / ".tmp_db1b_extract"

    total_rows = 0
    converted = 0
    skipped = 0
    failed = 0

    print(f"Found {len(zips)} ZIP(s).")
    for idx, zip_path in enumerate(zips, start=1):
        parsed = _parse_year_quarter(zip_path)
        if not parsed:
            print(f"[{idx}/{len(zips)}] Unrecognized ZIP name: {zip_path.name} (skipping)")
            failed += 1
            continue

        year, quarter = parsed
        suffix = "_us" if args.domestic_only else ""
        out_path = market_out_dir / f"db1b_market_{year}_q{quarter}{suffix}.parquet"

        print(f"[{idx}/{len(zips)}] Processing {zip_path.name}")
        if out_path.exists() and not args.overwrite:
            rows = _count_parquet(con, out_path)
            print(f"  skip {out_path.name} (rows={rows:,})")
            skipped += 1
            total_rows += rows
            continue

        ok, rows = _convert_one_zip(
            con,
            zip_path,
            out_path=out_path,
            domestic_only=args.domestic_only,
            use_httpfs=use_httpfs,
            temp_root=temp_root,
        )
        if ok:
            converted += 1
            total_rows += rows
        else:
            failed += 1

    print(
        f"Summary: found={len(zips)} converted={converted} skipped={skipped} "
        f"failed={failed} total_rows={total_rows:,}"
    )

    if args.no_combine:
        return 0 if failed == 0 else 1

    combined_path = db1b_root / "processed" / "db1b.parquet"
    market_files = sorted(market_out_dir.glob("db1b_market_*.parquet"))
    if not market_files:
        print("No market parquet files found for combining.")
        return 0 if failed == 0 else 1

    if combined_path.exists() and not args.overwrite:
        rows = _count_parquet(con, combined_path)
        print(f"Combined exists: {combined_path.name} (rows={rows:,})")
        return 0 if failed == 0 else 1

    if combined_path.exists():
        combined_path.unlink()

    try:
        con.execute(
            "COPY (SELECT * FROM parquet_scan(?)) TO ? (FORMAT PARQUET)",
            [str(combined_path), [str(p) for p in market_files]],
        )
        rows = _count_parquet(con, combined_path)
        print(f"Wrote combined {combined_path.name} (rows={rows:,})")
    except Exception as exc:
        print(f"Failed to build combined db1b.parquet: {exc}")
        return 1

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
