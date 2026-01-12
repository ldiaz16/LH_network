#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import duckdb


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Gate 4 CBSA opportunities.")
    parser.add_argument(
        "--screened",
        default="OUT/outputs/tables/us_gateway_airports_screened.csv",
        help="Gate 3.5 screened airports CSV.",
    )
    parser.add_argument(
        "--airport-cbsa",
        default="OUT/data/processed/airport_cbsa.parquet",
        help="Airport → CBSA mapping parquet.",
    )
    parser.add_argument(
        "--dom",
        default="OUT/data/processed/t100_dom_min.parquet",
        help="Domestic T100 minimal parquet.",
    )
    parser.add_argument(
        "--int",
        default="OUT/data/processed/t100_int_min.parquet",
        help="International T100 minimal parquet.",
    )
    parser.add_argument(
        "--min-pax",
        type=float,
        default=750_000,
        help="Minimum dom_pax_latest for gateway handoff.",
    )
    parser.add_argument(
        "--cbsa-out",
        default="OUT/outputs/tables/cbsa_gateway_strength.csv",
        help="CBSA gateway strength output.",
    )
    parser.add_argument(
        "--cbsa-intl-out",
        default="OUT/outputs/tables/cbsa_gateway_with_intl_context.csv",
        help="CBSA gateway + international context output.",
    )
    parser.add_argument(
        "--lh-out",
        default="OUT/outputs/tables/lh_hub_cbsa_opportunities.csv",
        help="LH hub → CBSA opportunities output.",
    )
    args = parser.parse_args()

    screened_path = Path(args.screened)
    cbsa_path = Path(args.airport_cbsa)
    dom_path = Path(args.dom)
    int_path = Path(args.int)

    cbsa_out = Path(args.cbsa_out)
    cbsa_intl_out = Path(args.cbsa_intl_out)
    lh_out = Path(args.lh_out)

    for path in [screened_path, cbsa_path, dom_path, int_path]:
        if not path.exists():
            raise SystemExit(f"Missing input: {path}")

    cbsa_out.parent.mkdir(parents=True, exist_ok=True)
    cbsa_intl_out.parent.mkdir(parents=True, exist_ok=True)
    lh_out.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(database=":memory:")

    screened = screened_path.as_posix()
    cbsa = cbsa_path.as_posix()
    dom = dom_path.as_posix()
    intl = int_path.as_posix()

    cbsa_gateway_query = f"""
    WITH gateway_airports AS (
      SELECT
        airport,
        dom_pax_latest,
        dom_destinations_latest,
        dom_dest_delta_5yr,
        volatility_3yr
      FROM read_csv_auto('{screened}', header=true)
      WHERE gateway_candidate = TRUE
        AND dom_pax_latest >= {args.min_pax}
    ),
    airport_cbsa AS (
      SELECT iata AS airport, cbsa_code, cbsa_name
      FROM parquet_scan('{cbsa}')
    ),
    gateway_with_cbsa AS (
      SELECT g.*, c.cbsa_code, c.cbsa_name
      FROM gateway_airports g
      JOIN airport_cbsa c ON g.airport = c.airport
    )
    SELECT
      cbsa_code,
      cbsa_name,
      COUNT(DISTINCT airport) AS gateway_airports,
      SUM(COALESCE(dom_pax_latest, 0)) AS cbsa_dom_pax,
      SUM(COALESCE(dom_destinations_latest, 0)) AS cbsa_destinations,
      SUM(COALESCE(dom_dest_delta_5yr, 0)) AS cbsa_dest_delta_5yr,
      AVG(volatility_3yr) AS avg_volatility,
      MAX(dom_pax_latest) AS max_airport_scale
    FROM gateway_with_cbsa
    GROUP BY 1,2
    """.strip()

    con.execute(
        "COPY (" + cbsa_gateway_query + ") TO ? (FORMAT CSV, HEADER TRUE)",
        [str(cbsa_out)],
    )

    cbsa_intl_query = f"""
    WITH cbsa_gateway AS (
      SELECT *
      FROM read_csv_auto('{cbsa_out.as_posix()}', header=true)
    ),
    latest_full_year AS (
      SELECT CASE
        WHEN (
          SELECT MAX(month)
          FROM parquet_scan('{intl}')
          WHERE year = (SELECT MAX(year) FROM parquet_scan('{intl}'))
        ) = 12
        THEN (SELECT MAX(year) FROM parquet_scan('{intl}'))
        ELSE (SELECT MAX(year) FROM parquet_scan('{intl}')) - 1
      END AS year
    ),
    airport_cbsa AS (
      SELECT iata AS airport, cbsa_code, cbsa_name
      FROM parquet_scan('{cbsa}')
    ),
    intl_base AS (
      SELECT origin, dest, pax
      FROM parquet_scan('{intl}')
      WHERE year = (SELECT year FROM latest_full_year)
    ),
    intl_legs AS (
      SELECT c.cbsa_code, c.cbsa_name, i.dest AS other_airport, i.pax
      FROM intl_base i
      JOIN airport_cbsa c ON i.origin = c.airport
      UNION ALL
      SELECT c.cbsa_code, c.cbsa_name, i.origin AS other_airport, i.pax
      FROM intl_base i
      JOIN airport_cbsa c ON i.dest = c.airport
    ),
    intl_by_cbsa AS (
      SELECT
        cbsa_code,
        cbsa_name,
        SUM(COALESCE(pax, 0)) AS intl_pax_latest,
        COUNT(DISTINCT other_airport) AS intl_destinations_latest
      FROM intl_legs
      GROUP BY 1,2
    )
    SELECT
      g.cbsa_code,
      g.cbsa_name,
      g.gateway_airports,
      g.cbsa_dom_pax,
      g.cbsa_destinations,
      g.cbsa_dest_delta_5yr,
      g.avg_volatility,
      g.max_airport_scale,
      COALESCE(i.intl_pax_latest, 0) AS intl_pax_latest,
      COALESCE(i.intl_destinations_latest, 0) AS intl_destinations_latest,
      CASE
        WHEN (COALESCE(i.intl_pax_latest, 0) + g.cbsa_dom_pax) > 0
          THEN COALESCE(i.intl_pax_latest, 0) / (COALESCE(i.intl_pax_latest, 0) + g.cbsa_dom_pax)
        ELSE NULL
      END AS intl_share
    FROM cbsa_gateway g
    LEFT JOIN intl_by_cbsa i USING (cbsa_code)
    """.strip()

    con.execute(
        "COPY (" + cbsa_intl_query + ") TO ? (FORMAT CSV, HEADER TRUE)",
        [str(cbsa_intl_out)],
    )

    lh_query = f"""
    WITH cbsa_context AS (
      SELECT *
      FROM read_csv_auto('{cbsa_intl_out.as_posix()}', header=true)
    ),
    hubs AS (
      SELECT * FROM (VALUES
        ('FRA'),
        ('MUC'),
        ('ZRH'),
        ('VIE'),
        ('BRU')
      ) AS t(hub)
    ),
    airport_cbsa AS (
      SELECT iata AS airport, cbsa_code, cbsa_name
      FROM parquet_scan('{cbsa}')
    ),
    cbsa_airports AS (
      SELECT c.cbsa_code, c.cbsa_name, a.airport
      FROM cbsa_context c
      JOIN airport_cbsa a ON c.cbsa_code = a.cbsa_code
    ),
    latest_ym AS (
      SELECT MAX(year * 12 + month) AS ym
      FROM parquet_scan('{intl}')
    ),
    intl_last12 AS (
      SELECT origin, dest, carrier
      FROM parquet_scan('{intl}')
      WHERE (year * 12 + month) BETWEEN (SELECT ym - 11 FROM latest_ym)
                                    AND (SELECT ym FROM latest_ym)
    ),
    hub_cbsa_any AS (
      SELECT h.hub, c.cbsa_code, c.cbsa_name, i.carrier
      FROM intl_last12 i
      JOIN hubs h ON i.origin = h.hub
      JOIN cbsa_airports c ON i.dest = c.airport
      UNION ALL
      SELECT h.hub, c.cbsa_code, c.cbsa_name, i.carrier
      FROM intl_last12 i
      JOIN hubs h ON i.dest = h.hub
      JOIN cbsa_airports c ON i.origin = c.airport
    ),
    served_flags AS (
      SELECT
        hub,
        cbsa_code,
        cbsa_name,
        MAX(CASE WHEN carrier IN ('LH','LX','OS','SN') THEN 1 ELSE 0 END) AS served_by_lh,
        1 AS served_nonstop_any
      FROM hub_cbsa_any
      GROUP BY 1,2,3
    ),
    hub_cbsa AS (
      SELECT h.hub, c.*
      FROM hubs h
      CROSS JOIN cbsa_context c
    )
    SELECT
      hc.hub,
      hc.cbsa_code,
      hc.cbsa_name,
      hc.gateway_airports,
      hc.cbsa_dom_pax,
      hc.cbsa_dest_delta_5yr,
      hc.intl_share,
      COALESCE(sf.served_by_lh, 0) = 1 AS served_by_lh,
      COALESCE(sf.served_nonstop_any, 0) = 1 AS served_nonstop_any,
      CASE
        WHEN COALESCE(sf.served_by_lh, 0) = 1 THEN 'Served'
        WHEN COALESCE(sf.served_nonstop_any, 0) = 1 THEN 'Competitive entry'
        ELSE 'Greenfield'
      END AS opportunity_type
    FROM hub_cbsa hc
    LEFT JOIN served_flags sf
      ON hc.hub = sf.hub AND hc.cbsa_code = sf.cbsa_code
    ORDER BY hc.hub, hc.cbsa_code
    """.strip()

    con.execute(
        "COPY (" + lh_query + ") TO ? (FORMAT CSV, HEADER TRUE)",
        [str(lh_out)],
    )

    print(f"Wrote {cbsa_out}")
    print("cbsa_destinations is SUM of gateway-airport destinations.")
    print(f"Wrote {cbsa_intl_out}")
    print(f"Wrote {lh_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
