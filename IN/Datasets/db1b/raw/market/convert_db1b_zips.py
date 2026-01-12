"""
Convert DB1B ZIPs (Market/Ticket) to Parquet using DuckDB.

Usage:
  python3 convert_db1b_zips.py

Optional:
  - NY-only filter: set FILTER_NY = True
  - Also write partitioned Parquet (YEAR/QUARTER) under ./out/: set WRITE_PARTITIONED = True
"""

from __future__ import annotations

import os
import shutil
import zipfile
from pathlib import Path


FILTER_NY = False
WRITE_PARTITIONED = False
PARTITIONED_OUT_DIRNAME = "out"

REQUIRED_COLUMNS = [
    "ORIGIN",
    "DEST",
    "ORIGIN_STATE_ABR",
    "DEST_STATE_ABR",
    "PASSENGERS",
    "FARE",
    "MILES",
    "YEAR",
    "QUARTER",
]

ZIP_PATTERNS = [
    "Origin_and_Destination_Survey_DB1BMarket_*.zip",
    "Origin_and_Destination_Survey_DB1BTicket_*.zip",
]

READ_CSV_CALL_SQL = """
read_csv(
    ?,
    delim=',',
    header=true,
    quote='"',
    escape='"',
    ignore_errors=true,
    null_padding=true,
    strict_mode=false,
    max_line_size=10000000
)
""".strip()


def _sql_ident(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def _output_base_from_zip_name(zip_name: str) -> str:
    stem = Path(zip_name).stem
    prefix = "Origin_and_Destination_Survey_DB1B"
    if stem.startswith(prefix):
        remainder = stem[len(prefix) :]
        remainder = remainder.lstrip("_")
        if remainder:
            return f"db1b_{remainder.lower()}"
    return f"db1b_{stem.lower()}"


def _find_zips(base_dir: Path) -> list[Path]:
    zips: list[Path] = []
    for pattern in ZIP_PATTERNS:
        zips.extend(base_dir.glob(pattern))
    return sorted(zips, key=lambda p: p.name)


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


def _ensure_httpfs_loaded(con, *, base_dir: Path) -> bool:
    try:
        con.execute("LOAD httpfs")
        return True
    except Exception:
        pass

    try:
        con.execute("INSTALL httpfs")
        con.execute("LOAD httpfs")
        return True
    except Exception as exc:
        fallback_exc: Exception | None = None
        try:
            ext_dir = base_dir / ".duckdb_extensions"
            ext_dir.mkdir(exist_ok=True)
            con.execute(
                "SET extension_directory = ?",
                [str(ext_dir)],
            )
            con.execute("INSTALL httpfs")
            con.execute("LOAD httpfs")
            return True
        except Exception as exc2:
            fallback_exc = exc2

        print("DuckDB 'zip://' URLs require the 'httpfs' extension.")
        print('Try: python3 -c "import duckdb; c=duckdb.connect(); c.execute(\'INSTALL httpfs\'); c.execute(\'LOAD httpfs\')"')
        print(f"Underlying error: {fallback_exc or exc}")
        return False


def _convert_one_zip(
    con,
    zip_path: Path,
    *,
    filter_ny: bool,
    write_partitioned: bool,
    base_dir: Path,
) -> tuple[bool, int]:
    inner_csv = _find_single_csv_in_zip(zip_path)
    if not inner_csv:
        return False, 0

    zip_url = f"zip://{zip_path.name}!{inner_csv}"

    try:
        cur = con.execute(f"SELECT * FROM {READ_CSV_CALL_SQL} LIMIT 0", [zip_url])
        available_cols = [d[0] for d in cur.description]
    except Exception as exc:
        print(f"  DuckDB read_csv failed for {zip_path.name}: {exc} (skipping)")
        return False, 0

    col_map: dict[str, str] = {}
    for col in available_cols:
        upper = str(col).upper()
        if upper not in col_map:
            col_map[upper] = str(col)

    missing = [c for c in REQUIRED_COLUMNS if c not in col_map]
    if missing:
        print(f"  Missing required columns in {zip_path.name}: {', '.join(missing)} (skipping)")
        return False, 0

    select_list = ", ".join(
        f"{_sql_ident(col_map[c])} AS {_sql_ident(c)}" for c in REQUIRED_COLUMNS
    )

    where_clause = ""
    if filter_ny:
        where_clause = (
            f"WHERE {_sql_ident(col_map['ORIGIN_STATE_ABR'])} = 'NY' "
            f"OR {_sql_ident(col_map['DEST_STATE_ABR'])} = 'NY'"
        )

    out_base = _output_base_from_zip_name(zip_path.name)
    out_path = base_dir / f"{out_base}.parquet"
    if out_path.exists():
        out_path.unlink()

    copy_sql = f"COPY (SELECT {select_list} FROM {READ_CSV_CALL_SQL} {where_clause}) TO ? (FORMAT PARQUET)"
    try:
        con.execute(copy_sql, [zip_url, str(out_path)])
    except Exception as exc:
        print(f"  Failed to write Parquet for {zip_path.name}: {exc} (skipping)")
        return False, 0

    try:
        rows = int(
            con.execute("SELECT COUNT(*) FROM parquet_scan(?)", [str(out_path)]).fetchone()[0]
        )
    except Exception as exc:
        print(f"  Wrote {out_path.name} but could not count rows: {exc}")
        return True, 0

    print(f"  Wrote {rows:,} rows -> {out_path.name}")

    if write_partitioned:
        partition_root = base_dir / PARTITIONED_OUT_DIRNAME
        partition_root.mkdir(exist_ok=True)
        partition_dir = partition_root / out_base
        if partition_dir.exists():
            shutil.rmtree(partition_dir)

        part_sql = (
            f"COPY (SELECT {select_list} FROM {READ_CSV_CALL_SQL} {where_clause}) "
            "TO ? (FORMAT PARQUET, PARTITION_BY (YEAR, QUARTER))"
        )
        try:
            con.execute(part_sql, [zip_url, str(partition_dir)])
        except Exception as exc:
            print(f"  Partitioned write failed for {zip_path.name}: {exc} (continuing)")

    return True, rows


def main() -> int:
    base_dir = Path(__file__).resolve().parent
    os.chdir(base_dir)

    zips = _find_zips(base_dir)
    if not zips:
        print("No matching ZIPs found.")
        return 0

    try:
        import duckdb  # type: ignore
    except ModuleNotFoundError:
        print("pip3 install duckdb")
        return 1

    con = duckdb.connect(database=":memory:")
    if not _ensure_httpfs_loaded(con, base_dir=base_dir):
        print(
            f"Summary: found={len(zips)} succeeded=0 failed={len(zips)} total_rows=0"
        )
        return 1

    succeeded = 0
    failed = 0
    total_rows = 0

    print(f"Found {len(zips)} ZIP(s).")
    for i, zip_path in enumerate(zips, start=1):
        print(f"[{i}/{len(zips)}] Processing {zip_path.name}")
        ok, rows = _convert_one_zip(
            con,
            zip_path,
            filter_ny=FILTER_NY,
            write_partitioned=WRITE_PARTITIONED,
            base_dir=base_dir,
        )
        if ok:
            succeeded += 1
            total_rows += rows
        else:
            failed += 1

    print(
        f"Summary: found={len(zips)} succeeded={succeeded} failed={failed} total_rows={total_rows}"
    )
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
