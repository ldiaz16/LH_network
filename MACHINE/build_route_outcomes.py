#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import duckdb


DEFAULT_LABEL_OK_H2_MIN = 5
DEFAULT_LABEL_OK_LF_MIN = 3
DEFAULT_LABEL_TIER_A_H2 = 6
DEFAULT_LABEL_TIER_A_LF = 4


def _load_config(path: Path) -> tuple[dict[str, object], str, str]:
    raw = path.read_text(encoding="utf-8")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Config JSON is invalid: {path}") from exc
    if not isinstance(data, dict):
        raise SystemExit("Config JSON must be an object.")
    config_hash = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
    version = str(data.get("version", "unknown"))
    return data, config_hash, version


def _get_int(config: dict[str, object], key: str, default: int) -> int:
    if key not in config:
        return default
    value = config[key]
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise SystemExit(f"Config value for {key} must be an integer.") from exc


def _build_outcomes_table(
    con: duckdb.DuckDBPyConnection,
    *,
    facts_path: Path,
    launches_path: Path,
    min_dep: int,
    min_pax: int,
    label_ok_h2_min: int,
    label_ok_lf_min: int,
    label_tier_a_h2: int,
    label_tier_a_lf: int,
    config_hash: str,
    config_version: str,
) -> None:
    facts_literal = str(facts_path).replace("'", "''")
    launches_literal = str(launches_path).replace("'", "''")
    config_hash_literal = config_hash.replace("'", "''")
    config_version_literal = config_version.replace("'", "''")

    query = f"""
    WITH launches AS (
      SELECT
        UPPER(TRIM(carrier)) AS carrier,
        UPPER(TRIM(orig)) AS orig,
        UPPER(TRIM(dest)) AS dest,
        CAST(launch_period AS VARCHAR) AS launch_period
        ,
        CASE
          WHEN regexp_matches(launch_period, '^[0-9]{{4}}Q[1-4]$') THEN
            CAST(SUBSTR(launch_period, 1, 4) AS INTEGER) * 4
            + CAST(SUBSTR(launch_period, 6, 1) AS INTEGER) - 1
          ELSE NULL
        END AS launch_period_id
      FROM parquet_scan('{launches_literal}')
    ),
    facts AS (
      SELECT
        UPPER(TRIM(carrier)) AS carrier,
        UPPER(TRIM(orig)) AS orig,
        UPPER(TRIM(dest)) AS dest,
        CAST(year AS INTEGER) AS year,
        CAST(period_id AS INTEGER) AS period_id,
        CAST(pax AS DOUBLE) AS pax,
        CAST(seats AS DOUBLE) AS seats,
        CAST(departures AS DOUBLE) AS departures,
        CAST(lf AS DOUBLE) AS lf
      FROM parquet_scan('{facts_literal}')
      WHERE carrier_in_scope
        AND in_scope_transatlantic
    ),
    carrier_year_lf AS (
      SELECT
        carrier,
        year,
        median(lf) AS carrier_year_median_lf
      FROM facts
      WHERE lf IS NOT NULL
      GROUP BY 1,2
    ),
    series AS (
      SELECT
        l.carrier,
        l.orig,
        l.dest,
        l.launch_period_id,
        l.launch_period,
        CAST(l.launch_period_id // 4 AS INTEGER) AS launch_year,
        t.period_id
      FROM launches l
      CROSS JOIN generate_series(l.launch_period_id + 1, l.launch_period_id + 6) AS t(period_id)
      WHERE l.launch_period_id IS NOT NULL
    ),
    joined AS (
      SELECT
        s.carrier,
        s.orig,
        s.dest,
        s.launch_period_id,
        s.launch_period,
        s.launch_year,
        s.period_id,
        s.period_id - s.launch_period_id AS period_offset,
        f.pax,
        f.seats,
        f.departures,
        f.lf,
        CASE
          WHEN f.period_id IS NULL THEN 0
          ELSE 1
        END AS has_fact,
        CASE
          WHEN COALESCE(f.departures, 0) >= {min_dep}
           AND COALESCE(f.pax, 0) >= {min_pax}
            THEN 1
          ELSE 0
        END AS exists
      FROM series s
      LEFT JOIN facts f
        ON f.carrier = s.carrier
       AND f.orig = s.orig
       AND f.dest = s.dest
       AND f.period_id = s.period_id
    ),
    aggregated AS (
      SELECT
        carrier,
        orig,
        dest,
        launch_period_id,
        launch_period,
        launch_year,
        SUM(CASE WHEN period_offset BETWEEN 1 AND 6 THEN COALESCE(seats, 0) ELSE 0 END)
          AS sum_seats_h2,
        SUM(CASE WHEN period_offset BETWEEN 1 AND 6 THEN COALESCE(departures, 0) ELSE 0 END)
          AS sum_dep_h2,
        SUM(CASE WHEN period_offset BETWEEN 1 AND 6 THEN COALESCE(pax, 0) ELSE 0 END)
          AS sum_pax_h2,
        SUM(CASE WHEN period_offset BETWEEN 1 AND 2 THEN exists ELSE 0 END) AS exists_q1_2,
        SUM(CASE WHEN period_offset BETWEEN 3 AND 6 THEN exists ELSE 0 END) AS exists_q3_6,
        SUM(CASE WHEN period_offset BETWEEN 1 AND 6 THEN has_fact ELSE 0 END)
          AS h2_quarters_present,
        SUM(CASE WHEN period_offset BETWEEN 3 AND 6 AND lf IS NOT NULL THEN 1 ELSE 0 END)
          AS lf_q3_6_quarters_present,
        CASE
          WHEN MAX(CASE WHEN period_offset IN (5, 6) THEN exists ELSE 0 END) >= 1
            THEN TRUE
          ELSE FALSE
        END AS survive_h2,
        SUM(CASE WHEN period_offset BETWEEN 1 AND 2 THEN COALESCE(departures, 0) ELSE 0 END)
          / 2.0 AS avg_dep_q1_2,
        SUM(CASE WHEN period_offset BETWEEN 3 AND 6 THEN COALESCE(departures, 0) ELSE 0 END)
          / 4.0 AS avg_dep_q3_6,
        AVG(CASE WHEN period_offset BETWEEN 3 AND 6 THEN lf ELSE NULL END) AS avg_lf_q3_6
      FROM joined
      GROUP BY 1,2,3,4,5,6
    ),
    final AS (
      SELECT
        a.*,
        CASE
          WHEN a.avg_dep_q1_2 > 0 THEN a.avg_dep_q3_6 / a.avg_dep_q1_2 - 1
          ELSE NULL
        END AS dep_growth,
        CASE
          WHEN a.h2_quarters_present >= {label_ok_h2_min} THEN TRUE
          ELSE FALSE
        END AS h2_coverage_ok,
        CASE
          WHEN a.lf_q3_6_quarters_present >= {label_ok_lf_min} THEN TRUE
          ELSE FALSE
        END AS lf_quality_ok,
        CASE
          WHEN a.h2_quarters_present >= {label_ok_h2_min}
           AND a.lf_q3_6_quarters_present >= {label_ok_lf_min}
            THEN TRUE
          ELSE FALSE
        END AS label_ok,
        CASE
          WHEN a.h2_quarters_present >= {label_tier_a_h2}
           AND a.lf_q3_6_quarters_present >= {label_tier_a_lf}
            THEN 'A'
          WHEN a.h2_quarters_present >= {label_ok_h2_min}
           AND a.lf_q3_6_quarters_present >= {label_ok_lf_min}
            THEN 'B'
          ELSE 'C'
        END AS label_tier,
        c.carrier_year_median_lf,
        CASE
          WHEN a.survive_h2
           AND a.avg_lf_q3_6 IS NOT NULL
           AND c.carrier_year_median_lf IS NOT NULL
           AND a.avg_lf_q3_6 >= c.carrier_year_median_lf
            THEN TRUE
          ELSE FALSE
        END AS success_h2
      FROM aggregated a
      LEFT JOIN carrier_year_lf c
        ON c.carrier = a.carrier
       AND c.year = a.launch_year
    )
    SELECT
      carrier,
      orig,
      dest,
      launch_period_id,
      launch_period,
      launch_year,
      survive_h2,
      exists_q1_2,
      exists_q3_6,
      h2_quarters_present,
      h2_coverage_ok,
      lf_q3_6_quarters_present,
      lf_quality_ok,
      label_ok,
      label_tier,
      sum_seats_h2,
      sum_dep_h2,
      sum_pax_h2,
      avg_dep_q1_2,
      avg_dep_q3_6,
      dep_growth,
      avg_lf_q3_6,
      carrier_year_median_lf,
      success_h2,
      '{config_hash_literal}' AS config_hash,
      '{config_version_literal}' AS config_version
    FROM final
    ORDER BY launch_period_id, carrier, orig, dest
    """.strip()

    con.execute("CREATE OR REPLACE TEMP TABLE route_outcomes AS " + query)


def _debug_route(
    con: duckdb.DuckDBPyConnection,
    *,
    facts_path: Path,
    launches_path: Path,
    debug_route: str,
    min_dep: int,
    min_pax: int,
) -> None:
    parts = [part.strip() for part in debug_route.split(",")]
    if len(parts) != 4:
        raise SystemExit("Debug route must be carrier,orig,dest,launch_period (e.g., DL,JFK,CDG,2022Q2).")
    carrier, orig, dest, launch_period = parts
    carrier = carrier.upper()
    orig = orig.upper()
    dest = dest.upper()

    launches_literal = str(launches_path).replace("'", "''")
    facts_literal = str(facts_path).replace("'", "''")

    launch_row = con.execute(
        f"""
        SELECT
          UPPER(TRIM(carrier)) AS carrier,
          UPPER(TRIM(orig)) AS orig,
          UPPER(TRIM(dest)) AS dest,
          CAST(launch_period AS VARCHAR) AS launch_period,
          CASE
            WHEN regexp_matches(launch_period, '^[0-9]{{4}}Q[1-4]$') THEN
              CAST(SUBSTR(launch_period, 1, 4) AS INTEGER) * 4
              + CAST(SUBSTR(launch_period, 6, 1) AS INTEGER) - 1
            ELSE NULL
          END AS launch_period_id
        FROM parquet_scan('{launches_literal}')
        WHERE UPPER(TRIM(carrier)) = ?
          AND UPPER(TRIM(orig)) = ?
          AND UPPER(TRIM(dest)) = ?
          AND launch_period = ?
        """.strip(),
        [carrier, orig, dest, launch_period],
    ).fetchone()

    if not launch_row:
        print(f"No launch found for {carrier},{orig},{dest},{launch_period}.")
        return

    if launch_row[4] is None:
        print(f"Launch period {launch_period} is not in YYYYQn format.")
        return
    launch_period_id = int(launch_row[4])
    launch_year = launch_period_id // 4

    median_lf = con.execute(
        f"""
        SELECT median(lf)
        FROM parquet_scan('{facts_literal}')
        WHERE carrier_in_scope
          AND in_scope_transatlantic
          AND UPPER(TRIM(carrier)) = ?
          AND CAST(year AS INTEGER) = ?
          AND lf IS NOT NULL
        """.strip(),
        [carrier, launch_year],
    ).fetchone()[0]

    rows = con.execute(
        f"""
        WITH series AS (
          SELECT * FROM generate_series({launch_period_id - 2}, {launch_period_id + 8})
            AS t(period_id)
        ),
        facts AS (
          SELECT
            CAST(period_id AS INTEGER) AS period_id,
            CAST(pax AS DOUBLE) AS pax,
            CAST(seats AS DOUBLE) AS seats,
            CAST(departures AS DOUBLE) AS departures,
            CAST(lf AS DOUBLE) AS lf
          FROM parquet_scan('{facts_literal}')
          WHERE carrier_in_scope
            AND in_scope_transatlantic
            AND UPPER(TRIM(carrier)) = '{carrier}'
            AND UPPER(TRIM(orig)) = '{orig}'
            AND UPPER(TRIM(dest)) = '{dest}'
        )
        SELECT
          s.period_id,
          CAST(s.period_id // 4 AS INTEGER) AS year,
          CAST((s.period_id % 4) + 1 AS INTEGER) AS quarter,
          COALESCE(f.pax, 0) AS pax,
          COALESCE(f.seats, 0) AS seats,
          COALESCE(f.departures, 0) AS departures,
          f.lf AS lf,
          CASE
            WHEN COALESCE(f.departures, 0) >= {min_dep}
             AND COALESCE(f.pax, 0) >= {min_pax}
              THEN 1
            ELSE 0
          END AS exists
        FROM series s
        LEFT JOIN facts f
          ON f.period_id = s.period_id
        ORDER BY s.period_id
        """.strip()
    ).fetchall()

    print(f"Debug route: {carrier} {orig}-{dest} launch={launch_period} (period_id={launch_period_id})")
    if median_lf is None:
        print("Baseline carrier-year median LF: NULL")
    else:
        print(f"Baseline carrier-year median LF: {median_lf:.3f}")
    print("period,year,quarter,pax,seats,departures,lf,exists")
    exists_l5_l6 = 0
    for period_id, year, quarter, pax, seats, departures, lf, exists in rows:
        if period_id in (launch_period_id + 5, launch_period_id + 6):
            exists_l5_l6 = max(exists_l5_l6, int(exists))
        lf_label = "" if lf is None else f"{lf:.3f}"
        print(
            f"{period_id},{year}Q{quarter},{year},{quarter},"
            f"{pax:g},{seats:g},{departures:g},{lf_label},{exists}"
        )
    print(f"survive_h2 (exists in L+5/L+6): {bool(exists_l5_l6)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build route outcomes table.")
    parser.add_argument(
        "--facts",
        default="OUT/data/processed/route_quarter_facts.parquet",
        help="Route-quarter facts parquet.",
    )
    parser.add_argument(
        "--launches",
        default="OUT/data/processed/route_launch_events.parquet",
        help="Route launch events parquet.",
    )
    parser.add_argument(
        "--out-parquet",
        default="OUT/data/processed/route_outcomes.parquet",
        help="Output Parquet path.",
    )
    parser.add_argument(
        "--out-csv",
        default="OUT/outputs/tables/route_outcomes.csv",
        help="Output CSV path.",
    )
    parser.add_argument("--min-dep", type=int, default=12, help="Minimum departures per quarter.")
    parser.add_argument("--min-pax", type=int, default=1000, help="Minimum passengers per quarter.")
    parser.add_argument(
        "--label-ok-h2-min",
        type=int,
        default=DEFAULT_LABEL_OK_H2_MIN,
        help="Minimum H2 quarters for label_ok.",
    )
    parser.add_argument(
        "--label-ok-lf-min",
        type=int,
        default=DEFAULT_LABEL_OK_LF_MIN,
        help="Minimum LF quarters (Q3-Q6) for label_ok.",
    )
    parser.add_argument(
        "--label-tier-a-h2",
        type=int,
        default=DEFAULT_LABEL_TIER_A_H2,
        help="Minimum H2 quarters for tier A.",
    )
    parser.add_argument(
        "--label-tier-a-lf",
        type=int,
        default=DEFAULT_LABEL_TIER_A_LF,
        help="Minimum LF quarters (Q3-Q6) for tier A.",
    )
    parser.add_argument(
        "--config",
        help="Optional JSON config file with thresholds (min_dep, min_pax, label_ok_h2_min, "
        "label_ok_lf_min, label_tier_a_h2, label_tier_a_lf).",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs.")
    parser.add_argument(
        "--debug-route",
        help="Print per-quarter series for carrier,orig,dest,launch_period (e.g., DL,JFK,CDG,2022Q2).",
    )
    args = parser.parse_args()

    facts_path = Path(args.facts)
    launches_path = Path(args.launches)
    out_parquet = Path(args.out_parquet)
    out_csv = Path(args.out_csv)

    config_hash = "none"
    config_version = "unknown"
    if args.config:
        config_path = Path(args.config)
        if not config_path.exists():
            raise SystemExit(f"Missing config: {config_path}")
        config_data, config_hash, config_version = _load_config(config_path)
        args.min_dep = _get_int(config_data, "min_dep", args.min_dep)
        args.min_pax = _get_int(config_data, "min_pax", args.min_pax)
        args.label_ok_h2_min = _get_int(config_data, "label_ok_h2_min", args.label_ok_h2_min)
        args.label_ok_lf_min = _get_int(config_data, "label_ok_lf_min", args.label_ok_lf_min)
        args.label_tier_a_h2 = _get_int(config_data, "label_tier_a_h2", args.label_tier_a_h2)
        args.label_tier_a_lf = _get_int(config_data, "label_tier_a_lf", args.label_tier_a_lf)
    else:
        config_payload = {
            "min_dep": args.min_dep,
            "min_pax": args.min_pax,
            "label_ok_h2_min": args.label_ok_h2_min,
            "label_ok_lf_min": args.label_ok_lf_min,
            "label_tier_a_h2": args.label_tier_a_h2,
            "label_tier_a_lf": args.label_tier_a_lf,
        }
        config_hash = hashlib.sha256(
            json.dumps(config_payload, sort_keys=True).encode("utf-8")
        ).hexdigest()[:12]
        config_version = "manual"

    if not facts_path.exists():
        raise SystemExit(f"Missing input: {facts_path}")
    if not launches_path.exists():
        raise SystemExit(f"Missing input: {launches_path}")

    if not args.overwrite:
        if out_parquet.exists():
            raise SystemExit("Output parquet already exists. Re-run with --overwrite to replace it.")
        if out_csv.exists():
            raise SystemExit("Output CSV already exists. Re-run with --overwrite to replace it.")

    if args.overwrite:
        if out_parquet.exists():
            out_parquet.unlink()
        if out_csv.exists():
            out_csv.unlink()

    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(database=":memory:")
    _build_outcomes_table(
        con,
        facts_path=facts_path,
        launches_path=launches_path,
        min_dep=args.min_dep,
        min_pax=args.min_pax,
        label_ok_h2_min=args.label_ok_h2_min,
        label_ok_lf_min=args.label_ok_lf_min,
        label_tier_a_h2=args.label_tier_a_h2,
        label_tier_a_lf=args.label_tier_a_lf,
        config_hash=config_hash,
        config_version=config_version,
    )

    count = int(con.execute("SELECT COUNT(*) FROM route_outcomes").fetchone()[0])
    con.execute("COPY route_outcomes TO ? (FORMAT PARQUET)", [str(out_parquet)])
    con.execute("COPY route_outcomes TO ? (FORMAT CSV, HEADER TRUE)", [str(out_csv)])

    print(f"Wrote {out_parquet} ({count:,} rows)")
    print(f"Wrote {out_csv}")

    if args.debug_route:
        _debug_route(
            con,
            facts_path=facts_path,
            launches_path=launches_path,
            debug_route=args.debug_route,
            min_dep=args.min_dep,
            min_pax=args.min_pax,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
