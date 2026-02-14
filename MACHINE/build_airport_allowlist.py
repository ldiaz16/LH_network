#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import duckdb


def _write_allowlist(
    con: duckdb.DuckDBPyConnection,
    *,
    t100_path: Path,
    out_path: Path,
    min_total_seats: int,
    min_quarter_departures: int,
) -> None:
    t100_sql_path = str(t100_path).replace("'", "''")
    con.execute(
        f"""
        COPY (
            WITH base AS (
                SELECT
                    UPPER(TRIM(origin)) AS airport,
                    CAST(year AS INTEGER) AS year,
                    CAST(month AS INTEGER) AS month,
                    CAST(seats AS DOUBLE) AS seats,
                    CAST(departures AS DOUBLE) AS departures
                FROM parquet_scan('{t100_sql_path}')
                WHERE origin IS NOT NULL
                UNION ALL
                SELECT
                    UPPER(TRIM(dest)) AS airport,
                    CAST(year AS INTEGER) AS year,
                    CAST(month AS INTEGER) AS month,
                    CAST(seats AS DOUBLE) AS seats,
                    CAST(departures AS DOUBLE) AS departures
                FROM parquet_scan('{t100_sql_path}')
                WHERE dest IS NOT NULL
            ),
            quarterly AS (
                SELECT
                    airport,
                    CAST(year * 4 + ((month - 1) // 3) AS INTEGER) AS period_id,
                    SUM(seats) AS seats,
                    SUM(departures) AS departures
                FROM base
                GROUP BY 1,2
            ),
            totals AS (
                SELECT
                    airport,
                    SUM(seats) AS total_seats,
                    MAX(departures) AS max_quarter_departures
                FROM quarterly
                GROUP BY 1
            )
            SELECT
                airport,
                total_seats,
                max_quarter_departures,
                CASE
                    WHEN total_seats >= {int(min_total_seats)}
                      OR max_quarter_departures >= {int(min_quarter_departures)}
                        THEN 1
                    ELSE 0
                END AS allow
            FROM totals
            ORDER BY airport
        )
        TO ? (FORMAT CSV, HEADER TRUE)
        """.strip(),
        [str(out_path)],
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Build airport allowlist from T100 data.")
    parser.add_argument(
        "--t100-int",
        default="OUT/data/processed/t100_int_min.parquet",
        help="International T100 minimal parquet.",
    )
    parser.add_argument(
        "--out",
        default="IN/Information/airport_allowlist.csv",
        help="Output allowlist CSV path.",
    )
    parser.add_argument(
        "--min-total-seats",
        type=int,
        default=500,
        help="Minimum total seats to allow an airport.",
    )
    parser.add_argument(
        "--min-quarter-departures",
        type=int,
        default=4,
        help="Minimum departures in any quarter to allow an airport.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs.")
    args = parser.parse_args()

    t100_path = Path(args.t100_int)
    out_path = Path(args.out)

    if not t100_path.exists():
        raise SystemExit(f"Missing input: {t100_path}")

    if out_path.exists() and not args.overwrite:
        raise SystemExit("Output already exists. Re-run with --overwrite to replace it.")

    if out_path.exists():
        out_path.unlink()

    out_path.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(database=":memory:")
    _write_allowlist(
        con,
        t100_path=t100_path,
        out_path=out_path,
        min_total_seats=args.min_total_seats,
        min_quarter_departures=args.min_quarter_departures,
    )

    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
