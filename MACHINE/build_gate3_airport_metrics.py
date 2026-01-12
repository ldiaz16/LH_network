#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import duckdb


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Gate 3 US airport gateway metrics.")
    parser.add_argument(
        "--dom",
        default="OUT/data/processed/t100_dom_min.parquet",
        help="Domestic T100 minimal parquet.",
    )
    parser.add_argument(
        "--airport-cbsa",
        default="OUT/data/processed/airport_cbsa.parquet",
        help="Airport CBSA mapping parquet (used only to filter to US airports).",
    )
    parser.add_argument(
        "--out",
        default="OUT/outputs/tables/us_airport_gateway_metrics.csv",
        help="Output CSV path.",
    )
    parser.add_argument(
        "--report",
        default="OUT/outputs/logs/gate3_airport_metrics_summary.txt",
        help="Output summary report path.",
    )
    args = parser.parse_args()

    dom_path = Path(args.dom)
    cbsa_path = Path(args.airport_cbsa)
    out_path = Path(args.out)
    report_path = Path(args.report)

    if not dom_path.exists():
        raise SystemExit(f"Missing input: {dom_path}")
    if not cbsa_path.exists():
        raise SystemExit(f"Missing input: {cbsa_path}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(database=":memory:")

    query = f"""
    WITH years AS (
      SELECT MAX(year) AS max_year
      FROM parquet_scan('{dom_path.as_posix()}')
    ),
    latest_full_year AS (
      SELECT CASE
        WHEN (
          SELECT MAX(month)
          FROM parquet_scan('{dom_path.as_posix()}')
          WHERE year = (SELECT max_year FROM years)
        ) = 12
        THEN (SELECT max_year FROM years)
        ELSE (SELECT max_year FROM years) - 1
      END AS year
    ),
    airport_year AS (
      SELECT
        origin AS airport,
        year,
        SUM(pax) AS pax,
        COUNT(DISTINCT dest) AS destinations
      FROM parquet_scan('{dom_path.as_posix()}')
      GROUP BY 1,2
    ),
    growth_windows AS (
      SELECT
        a.airport,
        MAX(CASE WHEN a.year = l.year THEN a.pax END) AS pax_latest,
        MAX(CASE WHEN a.year = l.year - 2 THEN a.pax END) AS pax_2yr_ago,
        MAX(CASE WHEN a.year = l.year - 5 THEN a.pax END) AS pax_5yr_ago,
        MAX(CASE WHEN a.year = l.year THEN a.destinations END) AS dest_latest,
        MAX(CASE WHEN a.year = l.year - 5 THEN a.destinations END) AS dest_5yr_ago
      FROM airport_year a
      CROSS JOIN latest_full_year l
      WHERE a.year IN (l.year, l.year - 2, l.year - 5)
      GROUP BY 1
    ),
    monthly AS (
      SELECT
        origin AS airport,
        year * 12 + month AS ym,
        SUM(pax) AS pax
      FROM parquet_scan('{dom_path.as_posix()}')
      GROUP BY 1,2
    ),
    volatility AS (
      SELECT
        airport,
        STDDEV(pax) / NULLIF(AVG(pax), 0) AS volatility_3yr
      FROM monthly
      WHERE ym BETWEEN (SELECT (year * 12 + 12) - 35 FROM latest_full_year)
                    AND (SELECT (year * 12 + 12) FROM latest_full_year)
      GROUP BY 1
    ),
    airport_filter AS (
      SELECT DISTINCT a.airport
      FROM airport_year a
      JOIN parquet_scan('{cbsa_path.as_posix()}') c
        ON c.iata = a.airport
    )
    SELECT
      g.airport,
      g.pax_latest AS dom_pax_latest,
      CASE
        WHEN g.pax_latest > 0 AND g.pax_5yr_ago > 0
          THEN POWER(g.pax_latest / g.pax_5yr_ago, 1.0/5) - 1
        ELSE NULL
      END AS dom_pax_cagr_5yr,
      g.dest_latest AS dom_destinations_latest,
      g.dest_latest - g.dest_5yr_ago AS dom_dest_delta_5yr,
      g.pax_5yr_ago IS NOT NULL AS has_5yr_history,
      g.pax_2yr_ago IS NOT NULL AS has_2yr_history,
      v.volatility_3yr,
      CASE
        WHEN g.pax_latest > 0 AND g.pax_2yr_ago > 0 AND g.pax_5yr_ago > 0
          THEN (POWER(g.pax_latest / g.pax_2yr_ago, 1.0/2) - 1)
             - (POWER(g.pax_2yr_ago / g.pax_5yr_ago, 1.0/3) - 1)
        ELSE NULL
      END AS momentum
    FROM growth_windows g
    JOIN airport_filter f ON g.airport = f.airport
    LEFT JOIN volatility v ON g.airport = v.airport
    ORDER BY g.airport
    """.strip()

    con.execute(
        "COPY (" + query + ") TO ? (FORMAT CSV, HEADER TRUE)",
        [str(out_path)],
    )

    latest_full_year = con.execute(
        f"""
        WITH years AS (
          SELECT MAX(year) AS max_year
          FROM parquet_scan('{dom_path.as_posix()}')
        )
        SELECT CASE
          WHEN (
            SELECT MAX(month)
            FROM parquet_scan('{dom_path.as_posix()}')
            WHERE year = (SELECT max_year FROM years)
          ) = 12
          THEN (SELECT max_year FROM years)
          ELSE (SELECT max_year FROM years) - 1
        END AS year
        """.strip()
    ).fetchone()[0]

    airport_count = con.execute(
        "SELECT COUNT(*) FROM read_csv_auto(?, header=true)",
        [str(out_path)],
    ).fetchone()[0]

    top_dest_delta = con.execute(
        """
        SELECT airport, dom_dest_delta_5yr, dom_destinations_latest, dom_pax_latest
        FROM read_csv_auto(?, header=true)
        ORDER BY dom_dest_delta_5yr DESC NULLS LAST
        LIMIT 10
        """.strip(),
        [str(out_path)],
    ).fetchall()

    top_cagr = con.execute(
        """
        SELECT airport, dom_pax_cagr_5yr, dom_pax_latest
        FROM read_csv_auto(?, header=true)
        WHERE dom_pax_latest >= 100000
        ORDER BY dom_pax_cagr_5yr DESC NULLS LAST
        LIMIT 10
        """.strip(),
        [str(out_path)],
    ).fetchall()

    with report_path.open("w", encoding="utf-8") as f:
        f.write("Gate 3 airport metrics summary\n")
        f.write(f"Latest full year: {latest_full_year}\n")
        f.write(f"Airports output: {airport_count}\n")
        f.write("\nTop 10 by dom_dest_delta_5yr:\n")
        for row in top_dest_delta:
            f.write(
                f"  {row[0]}: delta={row[1]}, dest_latest={row[2]}, dom_pax_latest={row[3]:,.0f}\n"
            )
        f.write("\nTop 10 by dom_pax_cagr_5yr (pax >= 100k):\n")
        for row in top_cagr:
            f.write(f"  {row[0]}: cagr={row[1]}, dom_pax_latest={row[2]:,.0f}\n")

    print(f"Wrote {out_path}")
    print(f"Wrote {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
