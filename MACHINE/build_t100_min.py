#!/usr/bin/env python3
from __future__ import annotations

import argparse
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


def _write_min_table(
    con: duckdb.DuckDBPyConnection,
    *,
    input_glob: str,
    out_path: Path,
    overwrite: bool,
    start_year: int,
) -> None:

    if out_path.exists() and not overwrite:
        return

    if out_path.exists():
        out_path.unlink()

    input_literal = input_glob.replace("'", "''")
    read_csv_sql = READ_CSV_SQL.replace("?", f"'{input_literal}'", 1)

    con.execute(
        f"""
        COPY (
            SELECT
                year,
                month,
                origin,
                dest,
                carrier,
                pax,
                seats,
                departures,
                lf_raw,
                CASE
                    WHEN lf_raw BETWEEN 0 AND 1.2 THEN TRUE
                    ELSE FALSE
                END AS lf_valid,
                CASE
                    WHEN lf_raw BETWEEN 0 AND 1.2 THEN lf_raw
                    ELSE NULL
                END AS lf
            FROM (
                SELECT
                    CAST(YEAR AS INTEGER) AS year,
                    CAST(MONTH AS INTEGER) AS month,
                    CAST(ORIGIN AS VARCHAR) AS origin,
                    CAST(DEST AS VARCHAR) AS dest,
                    CAST(COALESCE(UNIQUE_CARRIER, CARRIER) AS VARCHAR) AS carrier,
                    CAST(PASSENGERS AS DOUBLE) AS pax,
                    CAST(SEATS AS DOUBLE) AS seats,
                    CAST(DEPARTURES_PERFORMED AS DOUBLE) AS departures,
                    CASE
                        WHEN CAST(SEATS AS DOUBLE) > 0
                            THEN CAST(PASSENGERS AS DOUBLE) / CAST(SEATS AS DOUBLE)
                        ELSE NULL
                    END AS lf_raw
                FROM {read_csv_sql}
                WHERE CAST(YEAR AS INTEGER) >= {int(start_year)}
            )
        )
        TO ? (FORMAT PARQUET)
        """.strip(),
        [str(out_path)],
    )


def _latest_year_month(con: duckdb.DuckDBPyConnection, parquet_path: Path) -> tuple[int | None, int | None]:
    row = con.execute(
        "SELECT year, month FROM parquet_scan(?) ORDER BY year DESC, month DESC LIMIT 1",
        [str(parquet_path)],
    ).fetchone()
    if not row:
        return None, None
    return int(row[0]), int(row[1])


def _negative_counts(con: duckdb.DuckDBPyConnection, parquet_path: Path) -> tuple[int, int]:
    row = con.execute(
        """
        SELECT
            SUM(CASE WHEN pax < 0 THEN 1 ELSE 0 END) AS neg_pax,
            SUM(CASE WHEN seats < 0 THEN 1 ELSE 0 END) AS neg_seats
        FROM parquet_scan(?)
        """.strip(),
        [str(parquet_path)],
    ).fetchone()
    return int(row[0] or 0), int(row[1] or 0)


def _lf_stats(con: duckdb.DuckDBPyConnection, parquet_path: Path) -> tuple[float | None, float | None, int]:
    row = con.execute(
        """
        SELECT
            MIN(lf_raw) AS min_lf,
            MAX(lf_raw) AS max_lf,
            SUM(CASE WHEN lf_raw < 0 OR lf_raw > 1.2 THEN 1 ELSE 0 END) AS outliers
        FROM parquet_scan(?)
        """.strip(),
        [str(parquet_path)],
    ).fetchone()
    min_lf = float(row[0]) if row[0] is not None else None
    max_lf = float(row[1]) if row[1] is not None else None
    return min_lf, max_lf, int(row[2] or 0)


def _top_airports(con: duckdb.DuckDBPyConnection, dom_path: Path, int_path: Path) -> list[tuple[str, float]]:
    rows = con.execute(
        """
        WITH unioned AS (
            SELECT origin AS airport, pax FROM parquet_scan(?)
            UNION ALL
            SELECT dest AS airport, pax FROM parquet_scan(?)
            UNION ALL
            SELECT origin AS airport, pax FROM parquet_scan(?)
            UNION ALL
            SELECT dest AS airport, pax FROM parquet_scan(?)
        )
        SELECT airport, SUM(pax) AS total_pax
        FROM unioned
        WHERE airport IS NOT NULL
        GROUP BY airport
        ORDER BY total_pax DESC
        LIMIT 10
        """.strip(),
        [str(dom_path), str(dom_path), str(int_path), str(int_path)],
    ).fetchall()
    return [(str(airport), float(total)) for airport, total in rows]


def main() -> int:
    parser = argparse.ArgumentParser(description="Build minimal T-100 domestic/international tables.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs.")
    parser.add_argument("--start-year", type=int, default=2017, help="Minimum YEAR to include.")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    dom_dir = repo_root / "Datasets" / "domestic"
    int_dir = repo_root / "Datasets" / "international"

    dom_csvs = sorted(dom_dir.glob("t100d_segment_*.csv"))
    int_csvs = sorted(int_dir.glob("t100i_segment_*.csv"))

    if not dom_csvs:
        print(f"No domestic T100 files found in {dom_dir}")
        return 1
    if not int_csvs:
        print(f"No international T100 files found in {int_dir}")
        return 1

    data_dir = repo_root / "data" / "processed"
    data_dir.mkdir(parents=True, exist_ok=True)
    dom_out = data_dir / "t100_dom_min.parquet"
    int_out = data_dir / "t100_int_min.parquet"

    con = duckdb.connect(database=":memory:")

    dom_glob = str(dom_dir / "t100d_segment_*.csv")
    int_glob = str(int_dir / "t100i_segment_*.csv")

    _write_min_table(
        con,
        input_glob=dom_glob,
        out_path=dom_out,
        overwrite=args.overwrite,
        start_year=args.start_year,
    )
    _write_min_table(
        con,
        input_glob=int_glob,
        out_path=int_out,
        overwrite=args.overwrite,
        start_year=args.start_year,
    )

    dom_latest = _latest_year_month(con, dom_out)
    int_latest = _latest_year_month(con, int_out)
    overall_latest = con.execute(
        """
        SELECT year, month
        FROM (
            SELECT year, month FROM parquet_scan(?)
            UNION ALL
            SELECT year, month FROM parquet_scan(?)
        )
        ORDER BY year DESC, month DESC
        LIMIT 1
        """.strip(),
        [str(dom_out), str(int_out)],
    ).fetchone()
    overall_latest = (int(overall_latest[0]), int(overall_latest[1])) if overall_latest else (None, None)

    dom_neg = _negative_counts(con, dom_out)
    int_neg = _negative_counts(con, int_out)
    dom_lf = _lf_stats(con, dom_out)
    int_lf = _lf_stats(con, int_out)
    top_airports = _top_airports(con, dom_out, int_out)

    logs_dir = repo_root / "outputs" / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    report_path = logs_dir / "coverage_report.txt"

    with report_path.open("w", encoding="utf-8") as f:
        f.write("T100 coverage report (minimal tables)\n")
        f.write(
            "Columns: year, month, origin, dest, carrier, pax, seats, departures, lf_raw, lf_valid, lf\n"
        )
        f.write("Departures source: DEPARTURES_PERFORMED\n")
        f.write(f"Start year filter: {args.start_year}\n")
        f.write("\nLatest year/month:\n")
        f.write(f"  domestic: {dom_latest[0]}-{dom_latest[1]:02d}\n")
        f.write(f"  international: {int_latest[0]}-{int_latest[1]:02d}\n")
        f.write(f"  overall: {overall_latest[0]}-{overall_latest[1]:02d}\n")
        f.write("\nNegative values:\n")
        f.write(f"  domestic: pax={dom_neg[0]}, seats={dom_neg[1]}\n")
        f.write(f"  international: pax={int_neg[0]}, seats={int_neg[1]}\n")
        f.write("\nLoad factor (lf_raw) range and outliers (lf_raw < 0 or lf_raw > 1.2):\n")
        f.write(f"  domestic: min={dom_lf[0]}, max={dom_lf[1]}, outliers={dom_lf[2]}\n")
        f.write(f"  international: min={int_lf[0]}, max={int_lf[1]}, outliers={int_lf[2]}\n")
        f.write("\nTop 10 airports by pax (origin + destination, domestic + international):\n")
        for airport, total in top_airports:
            f.write(f"  {airport}: {total:,.0f}\n")

    print(f"Wrote {dom_out}")
    print(f"Wrote {int_out}")
    print(f"Wrote {report_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
