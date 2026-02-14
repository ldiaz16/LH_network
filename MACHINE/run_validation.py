#!/usr/bin/env python3
"""Consolidated validation scripts.

Subcommands:
  snapshots  - Validate decision snapshots output
  launches   - Validate route launch events output
  outcomes   - Validate route outcomes output
  facts      - Validate route-quarter facts output
  golden     - Run golden route checks for v1 pipeline
"""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import duckdb


# ---------------------------------------------------------------------------
# Shared utilities
# ---------------------------------------------------------------------------

@dataclass
class CheckResult:
    name: str
    status: str
    detail: str


def _add(results: list[CheckResult], name: str, status: str, detail: str) -> None:
    results.append(CheckResult(name=name, status=status, detail=detail))


def _format_results(results: Iterable[CheckResult]) -> list[str]:
    return [f"[{result.status}] {result.name}: {result.detail}" for result in results]


def _append_failures(
    failures: list[dict[str, object | None]],
    *,
    failed_check: str,
    rows: list[tuple],
    columns: list[str],
    failure_columns: list[str],
) -> None:
    for row in rows:
        record: dict[str, object | None] = {key: None for key in failure_columns}
        record["failed_check"] = failed_check
        for key, value in zip(columns, row):
            record[key] = value
        failures.append(record)


def _scan_sql(path: Path) -> str:
    sql_path = str(path).replace("'", "''")
    if path.suffix.lower() == ".parquet":
        return f"parquet_scan('{sql_path}')"
    return f"read_csv_auto('{sql_path}', header=true)"


def _sql_literal(path: Path) -> str:
    return str(path).replace("'", "''")


def _format_examples(rows: list[tuple], formatter) -> str:
    if not rows:
        return "none"
    return "; ".join(formatter(row) for row in rows)


def _format_top_counts(rows: list[tuple[object, object]]) -> str:
    formatted: list[str] = []
    for key, value in rows:
        label = "NULL" if key is None else str(key)
        formatted.append(f"{label}={int(value)}")
    return ", ".join(formatted)


# ---------------------------------------------------------------------------
# Snapshots validation
# ---------------------------------------------------------------------------

SNAPSHOTS_FAILURE_COLUMNS = [
    "failed_check",
    "carrier",
    "orig",
    "dest",
    "launch_period",
    "launch_period_id",
    "decision_lag_q",
    "decision_period",
    "decision_period_id",
    "trail_q",
    "trail_start_period_id",
    "trail_end_period_id",
    "market",
    "market_sorted",
    "market_pax_t4q",
    "market_dep_t4q",
    "market_num_carriers_t4q",
    "market_top_carrier_share_t4q",
    "demand_score",
    "network_score",
    "competition_score",
    "stability_score",
    "route_score_v1",
]


def _parse_lags(value: str) -> list[int]:
    parts = [part.strip() for part in value.split(",") if part.strip()]
    if not parts:
        raise SystemExit("At least one lag is required.")
    lags: list[int] = []
    for part in parts:
        try:
            lag = int(part)
        except ValueError as exc:
            raise SystemExit(f"Invalid lag: {part}") from exc
        if lag <= 0:
            raise SystemExit(f"Invalid lag: {lag}")
        lags.append(lag)
    return lags


def _run_snapshots_checks(
    con: duckdb.DuckDBPyConnection,
    *,
    snapshots_path: Path,
    launches_path: Path,
    facts_path: Path,
    lags: list[int],
    trail_q: int,
    failures_limit: int,
) -> tuple[list[CheckResult], list[dict[str, object | None]]]:
    results: list[CheckResult] = []
    failures: list[dict[str, object | None]] = []

    snapshots_sql = _scan_sql(snapshots_path)
    launches_sql = _scan_sql(launches_path)
    facts_sql = _scan_sql(facts_path)

    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW snapshots AS
        SELECT
          UPPER(TRIM(carrier)) AS carrier,
          UPPER(TRIM(orig)) AS orig,
          UPPER(TRIM(dest)) AS dest,
          CAST(market AS VARCHAR) AS market,
          CAST(market_sorted AS VARCHAR) AS market_sorted,
          CAST(launch_period AS VARCHAR) AS launch_period,
          CAST(launch_period_id AS INTEGER) AS launch_period_id,
          CAST(decision_lag_q AS INTEGER) AS decision_lag_q,
          CAST(decision_period AS VARCHAR) AS decision_period,
          CAST(decision_period_id AS INTEGER) AS decision_period_id,
          CAST(trail_q AS INTEGER) AS trail_q,
          CAST(trail_start_period_id AS INTEGER) AS trail_start_period_id,
          CAST(trail_end_period_id AS INTEGER) AS trail_end_period_id,
          CAST(orig_carrier_dep_t4q AS DOUBLE) AS orig_carrier_dep_t4q,
          CAST(dest_carrier_dep_t4q AS DOUBLE) AS dest_carrier_dep_t4q,
          CAST(orig_carrier_pax_t4q AS DOUBLE) AS orig_carrier_pax_t4q,
          CAST(dest_carrier_pax_t4q AS DOUBLE) AS dest_carrier_pax_t4q,
          CAST(market_pax_t4q AS DOUBLE) AS market_pax_t4q,
          CAST(market_dep_t4q AS DOUBLE) AS market_dep_t4q,
          CAST(market_num_carriers_t4q AS INTEGER) AS market_num_carriers_t4q,
          CAST(market_top_carrier_share_t4q AS DOUBLE) AS market_top_carrier_share_t4q,
          CAST(market_pax_std_t4q AS DOUBLE) AS market_pax_std_t4q,
          CAST(orig_total_dep_std_t4q AS DOUBLE) AS orig_total_dep_std_t4q,
          CAST(orig_intl_dep_t4q AS DOUBLE) AS orig_intl_dep_t4q,
          CAST(dest_intl_dep_t4q AS DOUBLE) AS dest_intl_dep_t4q,
          CAST(demand_score AS DOUBLE) AS demand_score,
          CAST(network_score AS DOUBLE) AS network_score,
          CAST(competition_score AS DOUBLE) AS competition_score,
          CAST(stability_score AS DOUBLE) AS stability_score,
          CAST(route_score_v1 AS DOUBLE) AS route_score_v1,
          CAST(weights_json AS VARCHAR) AS weights_json,
          CAST(feature_spec_version AS VARCHAR) AS feature_spec_version
        FROM {snapshots_sql}
        """.strip()
    )

    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW launches AS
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
        FROM {launches_sql}
        """.strip()
    )

    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW facts AS
        SELECT
          UPPER(TRIM(carrier)) AS carrier,
          UPPER(TRIM(orig)) AS orig,
          UPPER(TRIM(dest)) AS dest,
          CAST(period_id AS INTEGER) AS period_id,
          CAST(pax AS DOUBLE) AS pax,
          CAST(departures AS DOUBLE) AS departures,
          LEAST(UPPER(TRIM(orig)), UPPER(TRIM(dest)))
            || '-' ||
          GREATEST(UPPER(TRIM(orig)), UPPER(TRIM(dest))) AS market_sorted
        FROM {facts_sql}
        WHERE carrier_in_scope
          AND in_scope_transatlantic
        """.strip()
    )

    total_rows = int(con.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0])
    launch_count = int(
        con.execute("SELECT COUNT(*) FROM launches WHERE launch_period_id IS NOT NULL").fetchone()[0]
    )
    expected_rows = launch_count * len(lags)
    status = "PASS" if total_rows == expected_rows else "FAIL"
    _add(
        results,
        "DecisionSnapshots A1 row count",
        status,
        f"rows={total_rows}, expected={expected_rows}",
    )

    distinct_keys = int(
        con.execute(
            "SELECT COUNT(DISTINCT carrier || '|' || orig || '|' || dest || '|' "
            "|| launch_period || '|' || decision_lag_q) FROM snapshots"
        ).fetchone()[0]
    )
    status = "PASS" if total_rows == distinct_keys else "FAIL"
    _add(results, "DecisionSnapshots A2 unique key", status, f"distinct={distinct_keys}")
    if status == "FAIL":
        dup_rows = con.execute(
            f"""
            WITH dupes AS (
              SELECT carrier, orig, dest, launch_period, decision_lag_q
              FROM snapshots
              GROUP BY 1,2,3,4,5
              HAVING COUNT(*) > 1
            )
            SELECT
              s.carrier, s.orig, s.dest, s.launch_period, s.launch_period_id,
              s.decision_lag_q, s.decision_period, s.decision_period_id,
              s.trail_q, s.trail_start_period_id, s.trail_end_period_id,
              s.market, s.market_sorted, s.market_pax_t4q, s.market_dep_t4q,
              s.market_num_carriers_t4q, s.market_top_carrier_share_t4q,
              s.demand_score, s.network_score, s.competition_score,
              s.stability_score, s.route_score_v1
            FROM snapshots s
            INNER JOIN dupes d
              ON d.carrier = s.carrier AND d.orig = s.orig AND d.dest = s.dest
             AND d.launch_period = s.launch_period AND d.decision_lag_q = s.decision_lag_q
            LIMIT {failures_limit}
            """.strip()
        ).fetchall()
        _append_failures(
            failures,
            failed_check="DecisionSnapshots A2 unique key",
            rows=dup_rows,
            columns=[
                "carrier", "orig", "dest", "launch_period", "launch_period_id",
                "decision_lag_q", "decision_period", "decision_period_id",
                "trail_q", "trail_start_period_id", "trail_end_period_id",
                "market", "market_sorted", "market_pax_t4q", "market_dep_t4q",
                "market_num_carriers_t4q", "market_top_carrier_share_t4q",
                "demand_score", "network_score", "competition_score",
                "stability_score", "route_score_v1",
            ],
            failure_columns=SNAPSHOTS_FAILURE_COLUMNS,
        )

    missing_counts = con.execute(
        """
        SELECT
          SUM(CASE WHEN carrier IS NULL OR carrier = '' THEN 1 ELSE 0 END) AS missing_carrier,
          SUM(CASE WHEN orig IS NULL OR orig = '' THEN 1 ELSE 0 END) AS missing_orig,
          SUM(CASE WHEN dest IS NULL OR dest = '' THEN 1 ELSE 0 END) AS missing_dest,
          SUM(CASE WHEN market IS NULL OR market = '' THEN 1 ELSE 0 END) AS missing_market,
          SUM(CASE WHEN market_sorted IS NULL OR market_sorted = '' THEN 1 ELSE 0 END)
            AS missing_market_sorted,
          SUM(CASE WHEN launch_period IS NULL OR launch_period = '' THEN 1 ELSE 0 END)
            AS missing_launch_period,
          SUM(CASE WHEN launch_period_id IS NULL THEN 1 ELSE 0 END) AS missing_launch_period_id,
          SUM(CASE WHEN decision_period IS NULL OR decision_period = '' THEN 1 ELSE 0 END)
            AS missing_decision_period,
          SUM(CASE WHEN decision_period_id IS NULL THEN 1 ELSE 0 END)
            AS missing_decision_period_id,
          SUM(CASE WHEN trail_q IS NULL THEN 1 ELSE 0 END) AS missing_trail_q,
          SUM(CASE WHEN trail_start_period_id IS NULL THEN 1 ELSE 0 END)
            AS missing_trail_start,
          SUM(CASE WHEN trail_end_period_id IS NULL THEN 1 ELSE 0 END)
            AS missing_trail_end
        FROM snapshots
        """.strip()
    ).fetchone()
    missing_total = sum(int(val or 0) for val in missing_counts)
    status = "PASS" if missing_total == 0 else "FAIL"
    _add(
        results,
        "DecisionSnapshots A3 required fields present",
        status,
        "missing_carrier={0}, missing_orig={1}, missing_dest={2}, missing_market={3}, "
        "missing_market_sorted={4}, missing_launch_period={5}, missing_launch_period_id={6}, "
        "missing_decision_period={7}, missing_decision_period_id={8}, missing_trail_q={9}, "
        "missing_trail_start={10}, missing_trail_end={11}".format(*missing_counts),
    )

    lag_values_sql = ", ".join(str(lag) for lag in lags)
    lag_issues = con.execute(
        f"""
        SELECT
          SUM(CASE WHEN decision_lag_q NOT IN ({lag_values_sql}) THEN 1 ELSE 0 END)
            AS invalid_lag,
          SUM(CASE WHEN decision_period_id >= launch_period_id THEN 1 ELSE 0 END)
            AS invalid_period_order,
          SUM(CASE WHEN trail_q != {trail_q} THEN 1 ELSE 0 END) AS invalid_trail_q,
          SUM(CASE
                WHEN trail_start_period_id != decision_period_id - (trail_q - 1)
                  THEN 1
                ELSE 0
              END) AS invalid_trail_start,
          SUM(CASE WHEN trail_end_period_id != decision_period_id THEN 1 ELSE 0 END)
            AS invalid_trail_end
        FROM snapshots
        """.strip()
    ).fetchone()
    invalid_total = sum(int(val or 0) for val in lag_issues)
    status = "PASS" if invalid_total == 0 else "FAIL"
    _add(
        results,
        "DecisionSnapshots B1 lag/window logic",
        status,
        "invalid_lag={0}, invalid_period_order={1}, invalid_trail_q={2}, "
        "invalid_trail_start={3}, invalid_trail_end={4}".format(*lag_issues),
    )

    period_mismatch = int(
        con.execute(
            """
            SELECT COUNT(*)
            FROM snapshots
            WHERE NOT regexp_matches(decision_period, '^[0-9]{4}Q[1-4]$')
               OR decision_period != CONCAT(
                    CAST(decision_period_id // 4 AS VARCHAR),
                    'Q',
                    CAST((decision_period_id % 4) + 1 AS VARCHAR)
                  )
            """.strip()
        ).fetchone()[0]
    )
    status = "PASS" if period_mismatch == 0 else "FAIL"
    _add(
        results,
        "DecisionSnapshots B2 decision period format",
        status,
        f"mismatches={period_mismatch}",
    )

    mismatch_count = int(
        con.execute(
            """
            WITH joined AS (
              SELECT
                s.carrier, s.orig, s.dest, s.launch_period, s.decision_lag_q, s.market_sorted,
                SUM(CASE WHEN f.market_sorted = s.market_sorted THEN f.pax ELSE 0 END)
                  AS market_pax_t4q_calc
              FROM snapshots s
              LEFT JOIN facts f
                ON f.period_id BETWEEN s.trail_start_period_id AND s.trail_end_period_id
              GROUP BY 1,2,3,4,5,6
            )
            SELECT COUNT(*)
            FROM snapshots s
            INNER JOIN joined j
              ON j.carrier = s.carrier AND j.orig = s.orig AND j.dest = s.dest
             AND j.launch_period = s.launch_period AND j.decision_lag_q = s.decision_lag_q
            WHERE ABS(COALESCE(s.market_pax_t4q, 0) - COALESCE(j.market_pax_t4q_calc, 0)) > 0.001
            """.strip()
        ).fetchone()[0]
    )
    status = "PASS" if mismatch_count == 0 else "FAIL"
    _add(
        results,
        "DecisionSnapshots C1 leakage guard (market_pax_t4q)",
        status,
        f"mismatches={mismatch_count}",
    )

    range_issues = con.execute(
        """
        SELECT
          SUM(CASE WHEN market_num_carriers_t4q < 0 THEN 1 ELSE 0 END) AS neg_carriers,
          SUM(CASE
                WHEN market_top_carrier_share_t4q IS NOT NULL
                 AND (market_top_carrier_share_t4q < 0 OR market_top_carrier_share_t4q > 1)
                  THEN 1
                ELSE 0
              END) AS share_out_of_range,
          SUM(CASE WHEN demand_score < 0 OR demand_score > 1 THEN 1 ELSE 0 END) AS demand_out,
          SUM(CASE WHEN network_score < 0 OR network_score > 1 THEN 1 ELSE 0 END) AS network_out,
          SUM(CASE WHEN competition_score < 0 OR competition_score > 1 THEN 1 ELSE 0 END)
            AS competition_out,
          SUM(CASE WHEN stability_score < 0 OR stability_score > 1 THEN 1 ELSE 0 END)
            AS stability_out,
          SUM(CASE WHEN route_score_v1 < 0 OR route_score_v1 > 1 THEN 1 ELSE 0 END)
            AS route_score_out
        FROM snapshots
        """.strip()
    ).fetchone()
    range_total = sum(int(val or 0) for val in range_issues)
    status = "PASS" if range_total == 0 else "FAIL"
    _add(
        results,
        "DecisionSnapshots D1 range sanity",
        status,
        "neg_carriers={0}, share_out_of_range={1}, demand_out={2}, network_out={3}, "
        "competition_out={4}, stability_out={5}, route_score_out={6}".format(*range_issues),
    )

    return results, failures


def cmd_snapshots(args: argparse.Namespace) -> int:
    snapshots_path = Path(args.snapshots)
    launches_path = Path(args.launches)
    facts_path = Path(args.facts)
    out_log = Path(args.out_log)
    out_failures = Path(args.out_failures)

    if not snapshots_path.exists():
        raise SystemExit(f"Missing input: {snapshots_path}")
    if not launches_path.exists():
        raise SystemExit(f"Missing input: {launches_path}")
    if not facts_path.exists():
        raise SystemExit(f"Missing input: {facts_path}")

    out_log.parent.mkdir(parents=True, exist_ok=True)
    out_failures.parent.mkdir(parents=True, exist_ok=True)

    lags = _parse_lags(args.lags)

    con = duckdb.connect(database=":memory:")
    results, failures = _run_snapshots_checks(
        con,
        snapshots_path=snapshots_path,
        launches_path=launches_path,
        facts_path=facts_path,
        lags=lags,
        trail_q=args.trail_q,
        failures_limit=args.failures_limit,
    )

    lines = _format_results(results)
    out_log.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_log}")

    any_fail = any(result.status == "FAIL" for result in results)
    if any_fail and failures:
        with out_failures.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=SNAPSHOTS_FAILURE_COLUMNS)
            writer.writeheader()
            writer.writerows(failures)
        print(f"Wrote {out_failures}")

    return 0 if not any_fail else 1


# ---------------------------------------------------------------------------
# Launches validation
# ---------------------------------------------------------------------------

LAUNCHES_FAILURE_COLUMNS = [
    "failed_check",
    "carrier",
    "orig",
    "dest",
    "direction",
    "launch_period",
    "first_seen_period",
    "event_type",
    "confidence",
    "orig_region",
    "dest_region",
    "existed_prelookback",
    "existed_in_lookback",
    "exists_launch",
    "exists_next",
]


def _run_launches_checks(
    con: duckdb.DuckDBPyConnection,
    *,
    path: Path,
    airport_region: Path,
    t100_int: Path,
    min_dep: int,
    min_pax: int,
    lookback: int,
    persistence: int,
    restart_lookback: int,
    persistence_severity: str,
    failures_limit: int,
) -> tuple[list[CheckResult], list[dict[str, object | None]]]:
    results: list[CheckResult] = []
    failures: list[dict[str, object | None]] = []
    csv_path = path.as_posix()
    csv_literal = _sql_literal(path)
    airport_region_literal = _sql_literal(airport_region)
    t100_literal = _sql_literal(t100_int)

    con.execute(
        "CREATE OR REPLACE TEMP VIEW events AS "
        "SELECT "
        "  UPPER(TRIM(carrier)) AS carrier, "
        "  UPPER(TRIM(orig)) AS orig, "
        "  UPPER(TRIM(dest)) AS dest, "
        "  direction, "
        "  launch_period, "
        "  first_seen_period, "
        "  event_type, "
        "  confidence, "
        "  dep_evidence, "
        "  pax_evidence, "
        "  CASE "
        "    WHEN regexp_matches(launch_period, '^[0-9]{4}Q[1-4]$') THEN "
        "      CAST(SUBSTR(launch_period, 1, 4) AS INTEGER) * 4 + "
        "      CAST(SUBSTR(launch_period, 6, 1) AS INTEGER) - 1 "
        "    ELSE NULL "
        "  END AS launch_period_id "
        f"FROM read_csv_auto('{csv_literal}', header=true)",
    )

    con.execute(
        "CREATE OR REPLACE TEMP VIEW airport_region AS "
        "SELECT UPPER(TRIM(airport)) AS airport, UPPER(TRIM(region)) AS region "
        f"FROM read_csv_auto('{airport_region_literal}', header=true)",
    )

    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW route_exists AS
        WITH base AS (
          SELECT
            CAST(year AS INTEGER) AS year,
            CAST(month AS INTEGER) AS month,
            UPPER(TRIM(origin)) AS origin,
            UPPER(TRIM(dest)) AS dest,
            UPPER(TRIM(carrier)) AS carrier,
            CAST(pax AS DOUBLE) AS pax,
            CAST(departures AS DOUBLE) AS departures
          FROM parquet_scan('{t100_literal}')
          WHERE origin IS NOT NULL AND dest IS NOT NULL
        ),
        quarterly AS (
          SELECT
            carrier, origin, dest,
            CAST(year * 4 + ((month - 1) // 3) AS INTEGER) AS period_id,
            SUM(pax) AS pax,
            SUM(departures) AS departures
          FROM base
          GROUP BY 1,2,3,4
        ),
        regioned AS (
          SELECT q.*, ro.region AS origin_region, rd.region AS dest_region
          FROM quarterly q
          LEFT JOIN airport_region ro ON ro.airport = q.origin
          LEFT JOIN airport_region rd ON rd.airport = q.dest
          WHERE (ro.region = 'NA' AND rd.region = 'EU')
             OR (ro.region = 'EU' AND rd.region = 'NA')
        )
        SELECT
          carrier, origin, dest, period_id,
          CASE WHEN departures >= {min_dep} AND pax >= {min_pax} THEN 1 ELSE 0 END AS exists
        FROM regioned
        """.strip()
    )

    restart_window_sql = "0 AS restart_exists"
    if restart_lookback > lookback:
        restart_window_sql = (
            f"COALESCE(SUM(CASE WHEN r.period_id BETWEEN e.launch_period_id - {restart_lookback} "
            f"AND e.launch_period_id - {lookback + 1} THEN r.exists ELSE 0 END), 0) "
            "AS restart_exists"
        )

    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW event_stats AS
        SELECT
          e.carrier, e.orig, e.dest, e.direction, e.launch_period, e.event_type, e.launch_period_id,
          COALESCE(MAX(CASE WHEN r.period_id = e.launch_period_id THEN r.exists ELSE 0 END), 0)
            AS launch_exists,
          COALESCE(SUM(CASE WHEN r.period_id BETWEEN e.launch_period_id - {lookback}
            AND e.launch_period_id - 1 THEN r.exists ELSE 0 END), 0) AS lookback_exists,
          COALESCE(SUM(CASE WHEN r.period_id BETWEEN e.launch_period_id + 1
            AND e.launch_period_id + {persistence} THEN r.exists ELSE 0 END), 0) AS forward_exists,
          {restart_window_sql}
        FROM events e
        LEFT JOIN route_exists r
          ON r.carrier = e.carrier AND r.origin = e.orig AND r.dest = e.dest
        WHERE e.launch_period_id IS NOT NULL
        GROUP BY 1,2,3,4,5,6,7
        """.strip()
    )

    total = con.execute(
        "SELECT COUNT(*) FROM read_csv_auto(?, header=true)",
        [csv_path],
    ).fetchone()[0]
    _add(results, "RouteLaunch A1 row count", "INFO", f"rows={total}")

    distinct_keys = con.execute(
        "SELECT COUNT(DISTINCT carrier || '|' || orig || '|' || dest || '|' || launch_period) "
        "FROM read_csv_auto(?, header=true)",
        [csv_path],
    ).fetchone()[0]
    status = "PASS" if total == distinct_keys else "FAIL"
    _add(results, "RouteLaunch A2 unique key", status, f"rows={total}, distinct_keys={distinct_keys}")

    dupes = con.execute(
        "SELECT COUNT(*) FROM ("
        "  SELECT carrier, orig, dest, launch_period, COUNT(*) AS c "
        "  FROM read_csv_auto(?, header=true) "
        "  GROUP BY 1,2,3,4 HAVING c > 1"
        ")",
        [csv_path],
    ).fetchone()[0]
    status = "PASS" if dupes == 0 else "FAIL"
    _add(results, "RouteLaunch A3 duplicate keys", status, f"duplicates={dupes}")

    missing = con.execute(
        "SELECT "
        "SUM(CASE WHEN carrier IS NULL OR TRIM(carrier) = '' THEN 1 ELSE 0 END) AS miss_carrier, "
        "SUM(CASE WHEN orig IS NULL OR TRIM(orig) = '' THEN 1 ELSE 0 END) AS miss_orig, "
        "SUM(CASE WHEN dest IS NULL OR TRIM(dest) = '' THEN 1 ELSE 0 END) AS miss_dest, "
        "SUM(CASE WHEN direction IS NULL OR TRIM(direction) = '' THEN 1 ELSE 0 END) AS miss_direction, "
        "SUM(CASE WHEN launch_period IS NULL OR TRIM(launch_period) = '' THEN 1 ELSE 0 END) AS miss_launch "
        "FROM read_csv_auto(?, header=true)",
        [csv_path],
    ).fetchone()
    missing_total = sum(int(val or 0) for val in missing)
    status = "PASS" if missing_total == 0 else "FAIL"
    _add(
        results,
        "RouteLaunch B1 required fields present",
        status,
        f"missing_carrier={missing[0]}, missing_orig={missing[1]}, missing_dest={missing[2]}, "
        f"missing_direction={missing[3]}, missing_launch={missing[4]}",
    )

    invalid_periods = con.execute(
        "SELECT "
        "SUM(CASE WHEN NOT regexp_matches(launch_period, '^[0-9]{4}Q[1-4]$') THEN 1 ELSE 0 END) AS bad_launch, "
        "SUM(CASE WHEN first_seen_period IS NULL OR "
        "NOT regexp_matches(first_seen_period, '^[0-9]{4}Q[1-4]$') THEN 1 ELSE 0 END) AS bad_first_seen "
        "FROM read_csv_auto(?, header=true)",
        [csv_path],
    ).fetchone()
    status = "PASS" if invalid_periods == (0, 0) else "FAIL"
    _add(results, "RouteLaunch B2 period formatting", status,
         f"bad_launch={invalid_periods[0]}, bad_first_seen={invalid_periods[1]}")

    order_violations = con.execute(
        "WITH parsed AS ("
        "  SELECT "
        "    CAST(SUBSTR(launch_period, 1, 4) AS INTEGER) * 4 + "
        "      CAST(SUBSTR(launch_period, 6, 1) AS INTEGER) - 1 AS launch_id, "
        "    CAST(SUBSTR(first_seen_period, 1, 4) AS INTEGER) * 4 + "
        "      CAST(SUBSTR(first_seen_period, 6, 1) AS INTEGER) - 1 AS first_id "
        "  FROM read_csv_auto(?, header=true) "
        "  WHERE regexp_matches(launch_period, '^[0-9]{4}Q[1-4]$') "
        "    AND regexp_matches(first_seen_period, '^[0-9]{4}Q[1-4]$') "
        ") SELECT COUNT(*) FROM parsed WHERE first_id > launch_id",
        [csv_path],
    ).fetchone()[0]
    status = "PASS" if order_violations == 0 else "FAIL"
    _add(results, "RouteLaunch B3 first_seen <= launch", status, f"violations={order_violations}")

    bad_direction = con.execute(
        "SELECT COUNT(*) FROM read_csv_auto(?, header=true) "
        "WHERE direction NOT IN ('NA->EU', 'EU->NA')",
        [csv_path],
    ).fetchone()[0]
    status = "PASS" if bad_direction == 0 else "FAIL"
    _add(results, "RouteLaunch B4 direction values", status, f"invalid={bad_direction}")

    bad_event_type = con.execute(
        "SELECT COUNT(*) FROM read_csv_auto(?, header=true) "
        "WHERE event_type NOT IN ('NEW', 'RESTART')",
        [csv_path],
    ).fetchone()[0]
    status = "PASS" if bad_event_type == 0 else "FAIL"
    _add(results, "RouteLaunch B5 event_type values", status, f"invalid={bad_event_type}")

    bad_confidence = con.execute(
        "SELECT COUNT(*) FROM read_csv_auto(?, header=true) "
        "WHERE confidence NOT IN ('HIGH', 'MED', 'LOW')",
        [csv_path],
    ).fetchone()[0]
    status = "PASS" if bad_confidence == 0 else "FAIL"
    _add(results, "RouteLaunch B6 confidence values", status, f"invalid={bad_confidence}")

    neg_evidence = con.execute(
        "SELECT "
        "SUM(CASE WHEN dep_evidence IS NULL OR dep_evidence < 0 THEN 1 ELSE 0 END), "
        "SUM(CASE WHEN pax_evidence IS NULL OR pax_evidence < 0 THEN 1 ELSE 0 END) "
        "FROM read_csv_auto(?, header=true)",
        [csv_path],
    ).fetchone()
    status = "PASS" if neg_evidence == (0, 0) else "FAIL"
    _add(results, "RouteLaunch C1 non-negative evidence", status,
         f"bad_dep={neg_evidence[0]}, bad_pax={neg_evidence[1]}")

    below_threshold = con.execute(
        "SELECT COUNT(*) FROM read_csv_auto(?, header=true) "
        "WHERE dep_evidence < ? OR pax_evidence < ?",
        [csv_path, min_dep, min_pax],
    ).fetchone()[0]
    _add(
        results,
        "RouteLaunch C2 meets min thresholds",
        "PASS" if below_threshold == 0 else "WARN",
        f"below_threshold={below_threshold} (min_dep={min_dep}, min_pax={min_pax})",
    )

    transatlantic_mismatch = con.execute(
        "SELECT COUNT(*) "
        "FROM events e "
        "LEFT JOIN airport_region ro ON ro.airport = e.orig "
        "LEFT JOIN airport_region rd ON rd.airport = e.dest "
        "WHERE NOT ("
        "  (e.direction = 'NA->EU' AND ro.region = 'NA' AND rd.region = 'EU') "
        "  OR (e.direction = 'EU->NA' AND ro.region = 'EU' AND rd.region = 'NA')"
        ")",
    ).fetchone()[0]
    transatlantic_rows = con.execute(
        "SELECT e.carrier, e.orig, e.dest, e.direction, "
        "COALESCE(ro.region, 'MISSING') AS orig_region, "
        "COALESCE(rd.region, 'MISSING') AS dest_region "
        "FROM events e "
        "LEFT JOIN airport_region ro ON ro.airport = e.orig "
        "LEFT JOIN airport_region rd ON rd.airport = e.dest "
        "WHERE NOT ("
        "  (e.direction = 'NA->EU' AND ro.region = 'NA' AND rd.region = 'EU') "
        "  OR (e.direction = 'EU->NA' AND ro.region = 'EU' AND rd.region = 'NA')"
        ") LIMIT 20"
    ).fetchall()
    transatlantic_detail = _format_examples(
        transatlantic_rows,
        lambda row: f"{row[0]} {row[1]}-{row[2]} {row[3]} ({row[4]}->{row[5]})",
    )
    status = "PASS" if transatlantic_mismatch == 0 else "FAIL"
    _add(results, "RouteLaunch E1 transatlantic truth", status,
         f"mismatches={transatlantic_mismatch}; examples={transatlantic_detail}")

    new_mislabels = con.execute(
        "SELECT COUNT(*) FROM event_stats WHERE event_type = 'NEW' AND lookback_exists > 0",
    ).fetchone()[0]
    restart_mislabels = con.execute(
        "SELECT COUNT(*) FROM event_stats WHERE event_type = 'RESTART' AND restart_exists = 0",
    ).fetchone()[0]
    mislabeled_rows = con.execute(
        "SELECT carrier, orig, dest, launch_period, event_type, lookback_exists, restart_exists "
        "FROM event_stats "
        "WHERE (event_type = 'NEW' AND lookback_exists > 0) "
        "   OR (event_type = 'RESTART' AND restart_exists = 0) "
        "LIMIT 20"
    ).fetchall()
    mislabeled_detail = _format_examples(
        mislabeled_rows,
        lambda row: f"{row[0]} {row[1]}-{row[2]} {row[3]} {row[4]} (lookback={row[5]}, restart={row[6]})",
    )
    status = "PASS" if (new_mislabels + restart_mislabels) == 0 else "FAIL"
    _add(results, "RouteLaunch E2 new/restart coherence", status,
         f"new_mislabels={new_mislabels}, restart_mislabels={restart_mislabels}; examples={mislabeled_detail}")

    non_persistent = con.execute(
        "SELECT COUNT(*) FROM event_stats WHERE launch_exists = 0 OR forward_exists < ?",
        [persistence],
    ).fetchone()[0]
    non_persistent_rows = con.execute(
        "SELECT carrier, orig, dest, launch_period, launch_exists, forward_exists "
        "FROM event_stats WHERE launch_exists = 0 OR forward_exists < ? LIMIT 20",
        [persistence],
    ).fetchall()
    non_persistent_detail = _format_examples(
        non_persistent_rows,
        lambda row: f"{row[0]} {row[1]}-{row[2]} {row[3]} (launch={row[4]}, forward={row[5]})",
    )
    status = "PASS" if non_persistent == 0 else persistence_severity
    _add(results, "RouteLaunch E3 persistence check", status,
         f"non_persistent={non_persistent}; examples={non_persistent_detail}")

    counts = con.execute(
        "SELECT "
        "SUM(CASE WHEN direction = 'NA->EU' THEN 1 ELSE 0 END) AS na_eu, "
        "SUM(CASE WHEN direction = 'EU->NA' THEN 1 ELSE 0 END) AS eu_na, "
        "SUM(CASE WHEN event_type = 'NEW' THEN 1 ELSE 0 END) AS new_count, "
        "SUM(CASE WHEN event_type = 'RESTART' THEN 1 ELSE 0 END) AS restart_count "
        "FROM read_csv_auto(?, header=true)",
        [csv_path],
    ).fetchone()
    _add(results, "RouteLaunch D1 direction split", "INFO", f"NA->EU={counts[0]}, EU->NA={counts[1]}")
    _add(results, "RouteLaunch D2 event_type split", "INFO", f"NEW={counts[2]}, RESTART={counts[3]}")

    top_carriers = con.execute(
        "SELECT carrier, COUNT(*) AS c FROM read_csv_auto(?, header=true) "
        "GROUP BY carrier ORDER BY c DESC LIMIT 10",
        [csv_path],
    ).fetchall()
    carrier_detail = "; ".join(f"{row[0]}({row[1]})" for row in top_carriers)
    _add(results, "RouteLaunch D3 top carriers", "INFO", carrier_detail or "none")

    by_year = con.execute(
        "SELECT SUBSTR(launch_period, 1, 4) AS year, COUNT(*) AS c "
        "FROM read_csv_auto(?, header=true) "
        "WHERE regexp_matches(launch_period, '^[0-9]{4}Q[1-4]$') "
        "GROUP BY 1 ORDER BY year",
        [csv_path],
    ).fetchall()
    by_year_detail = "; ".join(f"{row[0]}({row[1]})" for row in by_year)
    _add(results, "RouteLaunch D6 launches by year", "INFO", by_year_detail or "none")

    return results, failures


def cmd_launches(args: argparse.Namespace) -> int:
    events_path = Path(args.events)
    airport_region_path = Path(args.airport_region)
    t100_int_path = Path(args.t100_int)
    out_path = Path(args.out)
    failures_path = Path(args.failures_path)

    if not events_path.exists():
        raise SystemExit(f"Missing input: {events_path}")
    if not airport_region_path.exists():
        raise SystemExit(f"Missing input: {airport_region_path}")
    if not t100_int_path.exists():
        raise SystemExit(f"Missing input: {t100_int_path}")

    out_path.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(database=":memory:")
    results, failures = _run_launches_checks(
        con,
        path=events_path,
        airport_region=airport_region_path,
        t100_int=t100_int_path,
        min_dep=args.min_dep,
        min_pax=args.min_pax,
        lookback=args.lookback,
        persistence=args.persistence,
        restart_lookback=args.restart_lookback,
        persistence_severity=args.persistence_severity,
        failures_limit=args.failures_limit,
    )

    lines = _format_results(results)
    summary = {
        "PASS": sum(r.status == "PASS" for r in results),
        "WARN": sum(r.status == "WARN" for r in results),
        "FAIL": sum(r.status == "FAIL" for r in results),
        "INFO": sum(r.status == "INFO" for r in results),
    }
    lines.append("")
    lines.append("Summary: " + ", ".join(f"{key}={value}" for key, value in summary.items()))

    with out_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    if summary["FAIL"] > 0:
        failures_path.parent.mkdir(parents=True, exist_ok=True)
        with failures_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=LAUNCHES_FAILURE_COLUMNS)
            writer.writeheader()
            for row in failures:
                writer.writerow(row)
        print(f"Wrote {failures_path}")
    elif failures_path.exists():
        failures_path.unlink()

    print("\n".join(lines))
    return 1 if summary["FAIL"] > 0 else 0


# ---------------------------------------------------------------------------
# Outcomes validation
# ---------------------------------------------------------------------------

OUTCOMES_FAILURE_COLUMNS = [
    "failed_check",
    "carrier",
    "orig",
    "dest",
    "launch_period",
    "launch_period_id",
    "survive_h2",
    "exists_q1_2",
    "exists_q3_6",
    "h2_quarters_present",
    "h2_coverage_ok",
    "lf_q3_6_quarters_present",
    "lf_quality_ok",
    "label_ok",
    "label_tier",
    "sum_seats_h2",
    "sum_dep_h2",
    "sum_pax_h2",
    "avg_dep_q1_2",
    "avg_dep_q3_6",
    "dep_growth",
    "avg_lf_q3_6",
    "carrier_year_median_lf",
    "success_h2",
]


def _run_outcomes_checks(
    con: duckdb.DuckDBPyConnection,
    *,
    outcomes_path: Path,
    facts_path: Path,
    min_dep: int,
    min_pax: int,
    lf_warn: float,
    lf_fail: float,
    failures_limit: int,
) -> tuple[list[CheckResult], list[dict[str, object | None]]]:
    results: list[CheckResult] = []
    failures: list[dict[str, object | None]] = []

    outcomes_sql = _scan_sql(outcomes_path)
    facts_sql = _scan_sql(facts_path)

    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW outcomes AS
        SELECT
          UPPER(TRIM(carrier)) AS carrier,
          UPPER(TRIM(orig)) AS orig,
          UPPER(TRIM(dest)) AS dest,
          CAST(launch_period AS VARCHAR) AS launch_period,
          CAST(launch_period_id AS INTEGER) AS launch_period_id,
          CAST(survive_h2 AS BOOLEAN) AS survive_h2,
          CAST(exists_q1_2 AS INTEGER) AS exists_q1_2,
          CAST(exists_q3_6 AS INTEGER) AS exists_q3_6,
          CAST(h2_quarters_present AS INTEGER) AS h2_quarters_present,
          CAST(h2_coverage_ok AS BOOLEAN) AS h2_coverage_ok,
          CAST(lf_q3_6_quarters_present AS INTEGER) AS lf_q3_6_quarters_present,
          CAST(lf_quality_ok AS BOOLEAN) AS lf_quality_ok,
          CAST(label_ok AS BOOLEAN) AS label_ok,
          CAST(label_tier AS VARCHAR) AS label_tier,
          CAST(sum_seats_h2 AS DOUBLE) AS sum_seats_h2,
          CAST(sum_dep_h2 AS DOUBLE) AS sum_dep_h2,
          CAST(sum_pax_h2 AS DOUBLE) AS sum_pax_h2,
          CAST(avg_dep_q1_2 AS DOUBLE) AS avg_dep_q1_2,
          CAST(avg_dep_q3_6 AS DOUBLE) AS avg_dep_q3_6,
          CAST(dep_growth AS DOUBLE) AS dep_growth,
          CAST(avg_lf_q3_6 AS DOUBLE) AS avg_lf_q3_6,
          CAST(carrier_year_median_lf AS DOUBLE) AS carrier_year_median_lf,
          CAST(success_h2 AS BOOLEAN) AS success_h2
        FROM {outcomes_sql}
        """.strip()
    )

    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW facts AS
        SELECT
          UPPER(TRIM(carrier)) AS carrier,
          UPPER(TRIM(orig)) AS orig,
          UPPER(TRIM(dest)) AS dest,
          CAST(period_id AS INTEGER) AS period_id,
          CAST(pax AS DOUBLE) AS pax,
          CAST(seats AS DOUBLE) AS seats,
          CAST(departures AS DOUBLE) AS departures,
          CAST(lf AS DOUBLE) AS lf
        FROM {facts_sql}
        WHERE carrier_in_scope AND in_scope_transatlantic
        """.strip()
    )

    total_rows = int(con.execute("SELECT COUNT(*) FROM outcomes").fetchone()[0])
    _add(results, "RouteOutcomes A1 row count", "INFO", f"rows={total_rows}")

    distinct_keys = int(
        con.execute(
            "SELECT COUNT(DISTINCT carrier || '|' || orig || '|' || dest || '|' || launch_period) "
            "FROM outcomes"
        ).fetchone()[0]
    )
    status = "PASS" if total_rows == distinct_keys else "FAIL"
    _add(results, "RouteOutcomes A2 unique key", status, f"distinct={distinct_keys}")

    missing_counts = con.execute(
        """
        SELECT
          SUM(CASE WHEN carrier IS NULL OR carrier = '' THEN 1 ELSE 0 END) AS missing_carrier,
          SUM(CASE WHEN orig IS NULL OR orig = '' THEN 1 ELSE 0 END) AS missing_orig,
          SUM(CASE WHEN dest IS NULL OR dest = '' THEN 1 ELSE 0 END) AS missing_dest,
          SUM(CASE WHEN launch_period IS NULL OR launch_period = '' THEN 1 ELSE 0 END)
            AS missing_launch_period,
          SUM(CASE WHEN launch_period_id IS NULL THEN 1 ELSE 0 END) AS missing_launch_period_id,
          SUM(CASE WHEN label_tier IS NULL OR label_tier = '' THEN 1 ELSE 0 END)
            AS missing_label_tier
        FROM outcomes
        """.strip()
    ).fetchone()
    missing_total = sum(int(val or 0) for val in missing_counts)
    status = "PASS" if missing_total == 0 else "FAIL"
    _add(
        results,
        "RouteOutcomes A3 required fields present",
        status,
        "missing_carrier={0}, missing_orig={1}, missing_dest={2}, "
        "missing_launch_period={3}, missing_launch_period_id={4}, "
        "missing_label_tier={5}".format(*missing_counts),
    )

    mismatch_count = int(
        con.execute(
            f"""
            WITH series AS (
              SELECT o.*, t.period_id
              FROM outcomes o
              CROSS JOIN generate_series(o.launch_period_id + 1, o.launch_period_id + 6) AS t(period_id)
            ),
            joined AS (
              SELECT
                s.carrier, s.orig, s.dest, s.launch_period_id, s.launch_period, s.period_id,
                s.period_id - s.launch_period_id AS period_offset,
                f.pax, f.seats, f.departures, f.lf,
                CASE WHEN f.period_id IS NULL THEN 0 ELSE 1 END AS has_fact,
                CASE WHEN COALESCE(f.departures, 0) >= {min_dep} AND COALESCE(f.pax, 0) >= {min_pax}
                  THEN 1 ELSE 0 END AS exists
              FROM series s
              LEFT JOIN facts f
                ON f.carrier = s.carrier AND f.orig = s.orig AND f.dest = s.dest AND f.period_id = s.period_id
            ),
            recalced AS (
              SELECT
                carrier, orig, dest, launch_period_id, launch_period,
                SUM(CASE WHEN period_offset BETWEEN 1 AND 6 THEN COALESCE(seats, 0) ELSE 0 END) AS sum_seats_h2_calc,
                SUM(CASE WHEN period_offset BETWEEN 1 AND 6 THEN COALESCE(departures, 0) ELSE 0 END) AS sum_dep_h2_calc,
                SUM(CASE WHEN period_offset BETWEEN 1 AND 6 THEN COALESCE(pax, 0) ELSE 0 END) AS sum_pax_h2_calc,
                SUM(CASE WHEN period_offset BETWEEN 1 AND 2 THEN exists ELSE 0 END) AS exists_q1_2_calc,
                SUM(CASE WHEN period_offset BETWEEN 3 AND 6 THEN exists ELSE 0 END) AS exists_q3_6_calc,
                SUM(CASE WHEN period_offset BETWEEN 1 AND 6 THEN has_fact ELSE 0 END) AS h2_quarters_present_calc,
                SUM(CASE WHEN period_offset BETWEEN 3 AND 6 AND lf IS NOT NULL THEN 1 ELSE 0 END) AS lf_q3_6_quarters_present_calc,
                CASE WHEN MAX(CASE WHEN period_offset IN (5, 6) THEN exists ELSE 0 END) >= 1 THEN TRUE ELSE FALSE END AS survive_h2_calc
              FROM joined
              GROUP BY 1,2,3,4,5
            )
            SELECT COUNT(*)
            FROM outcomes o
            INNER JOIN recalced r
              ON r.carrier = o.carrier AND r.orig = o.orig AND r.dest = o.dest AND r.launch_period = o.launch_period
            WHERE ABS(COALESCE(o.sum_dep_h2, 0) - COALESCE(r.sum_dep_h2_calc, 0)) > 0.001
               OR ABS(COALESCE(o.sum_pax_h2, 0) - COALESCE(r.sum_pax_h2_calc, 0)) > 0.001
               OR ABS(COALESCE(o.sum_seats_h2, 0) - COALESCE(r.sum_seats_h2_calc, 0)) > 0.001
               OR COALESCE(o.exists_q1_2, 0) != COALESCE(r.exists_q1_2_calc, 0)
               OR COALESCE(o.exists_q3_6, 0) != COALESCE(r.exists_q3_6_calc, 0)
               OR COALESCE(o.h2_quarters_present, 0) != COALESCE(r.h2_quarters_present_calc, 0)
               OR COALESCE(o.lf_q3_6_quarters_present, 0) != COALESCE(r.lf_q3_6_quarters_present_calc, 0)
               OR COALESCE(o.survive_h2, FALSE) != COALESCE(r.survive_h2_calc, FALSE)
            """.strip()
        ).fetchone()[0]
    )
    status = "PASS" if mismatch_count == 0 else "FAIL"
    _add(results, "RouteOutcomes B1 windowing leakage", status, f"mismatches={mismatch_count}")

    coverage = con.execute(
        """
        SELECT
          SUM(CASE WHEN coverage = 6 THEN 1 ELSE 0 END) AS full_coverage,
          COUNT(*) AS total
        FROM (
          SELECT o.carrier, o.orig, o.dest, o.launch_period_id, COUNT(DISTINCT f.period_id) AS coverage
          FROM outcomes o
          LEFT JOIN facts f
            ON f.carrier = o.carrier AND f.orig = o.orig AND f.dest = o.dest
           AND f.period_id BETWEEN o.launch_period_id + 1 AND o.launch_period_id + 6
          GROUP BY 1,2,3,4
        )
        """.strip()
    ).fetchone()
    full_coverage = int(coverage[0] or 0)
    coverage_total = int(coverage[1] or 0)
    coverage_pct = (full_coverage / coverage_total * 100) if coverage_total else 0.0
    _add(results, "RouteOutcomes C1 H2 coverage", "INFO",
         f"full_coverage={full_coverage}/{coverage_total} ({coverage_pct:.2f}%)")

    label_stats = con.execute(
        """
        SELECT
          SUM(CASE WHEN label_ok THEN 1 ELSE 0 END) AS label_ok,
          SUM(CASE WHEN label_tier = 'A' THEN 1 ELSE 0 END) AS label_tier_a,
          SUM(CASE WHEN label_tier = 'B' THEN 1 ELSE 0 END) AS label_tier_b,
          SUM(CASE WHEN label_tier = 'C' THEN 1 ELSE 0 END) AS label_tier_c,
          COUNT(*) AS total
        FROM outcomes
        """.strip()
    ).fetchone()
    label_ok = int(label_stats[0] or 0)
    label_tier_a = int(label_stats[1] or 0)
    label_tier_b = int(label_stats[2] or 0)
    label_tier_c = int(label_stats[3] or 0)
    label_total = int(label_stats[4] or 0)
    label_pct = (label_ok / label_total * 100) if label_total else 0.0
    _add(results, "RouteOutcomes C2 label readiness", "INFO",
         f"label_ok={label_ok}/{label_total} ({label_pct:.2f}%) tier_a={label_tier_a} tier_b={label_tier_b} tier_c={label_tier_c}")

    inconsistent_warn = int(
        con.execute("SELECT COUNT(*) FROM outcomes WHERE survive_h2 = TRUE AND exists_q3_6 = 0").fetchone()[0]
    )
    warn_status = "WARN" if inconsistent_warn > 0 else "PASS"
    _add(results, "RouteOutcomes D1 survive/exists consistency warn", warn_status,
         f"survive_true_exists_q3_6_zero={inconsistent_warn}")

    inconsistent_fail = int(
        con.execute("SELECT COUNT(*) FROM outcomes WHERE survive_h2 = FALSE AND exists_q3_6 = 4").fetchone()[0]
    )
    status = "PASS" if inconsistent_fail == 0 else "FAIL"
    _add(results, "RouteOutcomes D2 survive/exists consistency fail", status,
         f"survive_false_exists_q3_6_eq_4={inconsistent_fail}")

    lf_bad = int(
        con.execute(
            "SELECT COUNT(*) FROM outcomes WHERE avg_lf_q3_6 IS NOT NULL AND (avg_lf_q3_6 < 0 OR avg_lf_q3_6 > ?)",
            [lf_fail],
        ).fetchone()[0]
    )
    status = "PASS" if lf_bad == 0 else "FAIL"
    _add(results, "RouteOutcomes E1 LF range", status, f"out_of_range={lf_bad}")

    lf_warn_count = int(
        con.execute(
            "SELECT COUNT(*) FROM outcomes WHERE avg_lf_q3_6 IS NOT NULL AND avg_lf_q3_6 > ? AND avg_lf_q3_6 <= ?",
            [lf_warn, lf_fail],
        ).fetchone()[0]
    )
    warn_status = "WARN" if lf_warn_count > 0 else "PASS"
    _add(results, "RouteOutcomes E2 LF high", warn_status, f"lf_over_{lf_warn:g}={lf_warn_count}")

    return results, failures


def cmd_outcomes(args: argparse.Namespace) -> int:
    outcomes_path = Path(args.outcomes)
    facts_path = Path(args.facts)
    out_log = Path(args.out_log)
    out_failures = Path(args.out_failures)

    if not outcomes_path.exists():
        raise SystemExit(f"Missing input: {outcomes_path}")
    if not facts_path.exists():
        raise SystemExit(f"Missing input: {facts_path}")

    out_log.parent.mkdir(parents=True, exist_ok=True)
    out_failures.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(database=":memory:")
    results, failures = _run_outcomes_checks(
        con,
        outcomes_path=outcomes_path,
        facts_path=facts_path,
        min_dep=args.min_dep,
        min_pax=args.min_pax,
        lf_warn=args.lf_warn,
        lf_fail=args.lf_fail,
        failures_limit=args.failures_limit,
    )

    lines = _format_results(results)
    out_log.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_log}")

    any_fail = any(result.status == "FAIL" for result in results)
    if any_fail and failures:
        with out_failures.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=OUTCOMES_FAILURE_COLUMNS)
            writer.writeheader()
            writer.writerows(failures)
        print(f"Wrote {out_failures}")

    return 0 if not any_fail else 1


# ---------------------------------------------------------------------------
# Facts validation
# ---------------------------------------------------------------------------

FACTS_FAILURE_COLUMNS = [
    "failed_check",
    "carrier",
    "orig",
    "dest",
    "period",
    "year",
    "quarter",
    "period_id",
    "pax",
    "seats",
    "departures",
    "lf",
    "lf_raw",
    "lf_capped",
    "lf_flag",
    "orig_region",
    "dest_region",
    "direction",
    "is_transatlantic",
    "market",
    "market_sorted",
]


def _run_facts_checks(
    con: duckdb.DuckDBPyConnection,
    *,
    facts_path: Path,
    failures_limit: int,
    lf_warn: float,
    lf_fail: float,
    region_missing_warn: float,
    region_missing_fail: float,
    mode: str,
) -> tuple[list[CheckResult], list[dict[str, object | None]]]:
    results: list[CheckResult] = []
    failures: list[dict[str, object | None]] = []

    scan_sql = _scan_sql(facts_path)
    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW facts AS
        SELECT
          UPPER(TRIM(carrier)) AS carrier,
          UPPER(TRIM(orig)) AS orig,
          UPPER(TRIM(dest)) AS dest,
          CAST(year AS INTEGER) AS year,
          CAST(quarter AS INTEGER) AS quarter,
          CAST(period_id AS INTEGER) AS period_id,
          CAST(period AS VARCHAR) AS period,
          CAST(pax AS DOUBLE) AS pax,
          CAST(seats AS DOUBLE) AS seats,
          CAST(departures AS DOUBLE) AS departures,
          CAST(lf AS DOUBLE) AS lf,
          CAST(lf_raw AS DOUBLE) AS lf_raw,
          CAST(lf_capped AS DOUBLE) AS lf_capped,
          UPPER(TRIM(lf_flag)) AS lf_flag,
          UPPER(TRIM(orig_region)) AS orig_region,
          UPPER(TRIM(dest_region)) AS dest_region,
          CAST(allowlist_ok AS BOOLEAN) AS allowlist_ok,
          CAST(carrier_in_scope AS BOOLEAN) AS carrier_in_scope,
          CAST(direction AS VARCHAR) AS direction,
          CAST(is_transatlantic AS BOOLEAN) AS is_transatlantic,
          CAST(is_region_missing AS BOOLEAN) AS is_region_missing,
          CAST(in_scope_transatlantic AS BOOLEAN) AS in_scope_transatlantic,
          CAST(market AS VARCHAR) AS market,
          CAST(market_sorted AS VARCHAR) AS market_sorted
        FROM {scan_sql}
        """.strip(),
    )

    total_rows = int(con.execute("SELECT COUNT(*) FROM facts").fetchone()[0])
    _add(results, "RouteQuarter A1 row count", "INFO", f"rows={total_rows}")

    in_scope_rows = int(
        con.execute("SELECT COUNT(*) FROM facts WHERE in_scope_transatlantic").fetchone()[0]
    )
    in_scope_share = (in_scope_rows / total_rows * 100) if total_rows else 0.0
    _add(results, "RouteQuarter A1c in-scope transatlantic", "INFO",
         f"rows={in_scope_rows} ({in_scope_share:.2f}%)")

    distinct_keys = int(
        con.execute(
            "SELECT COUNT(DISTINCT carrier || '|' || orig || '|' || dest || '|' || period) FROM facts"
        ).fetchone()[0]
    )
    status = "PASS" if total_rows == distinct_keys else "FAIL"
    _add(results, "RouteQuarter A2 unique key", status, f"distinct={distinct_keys}")

    scope_mismatch = int(
        con.execute(
            """
            SELECT COUNT(*) FROM facts
            WHERE in_scope_transatlantic AND (NOT is_transatlantic OR is_region_missing OR NOT allowlist_ok)
            """.strip()
        ).fetchone()[0]
    )
    status = "PASS" if scope_mismatch == 0 else "FAIL"
    _add(results, "RouteQuarter A3 in-scope logic", status, f"mismatches={scope_mismatch}")

    lf_mismatch = int(
        con.execute(
            """
            SELECT COUNT(*) FROM facts
            WHERE (lf_flag = 'SEATS_ZERO' AND NOT (seats IS NULL OR seats <= 0))
               OR (lf_flag = 'LF_NEG' AND NOT (lf_raw < 0))
               OR (lf_flag = 'LF_GT_1_2' AND NOT (lf_raw > 1.2))
               OR (lf_flag = 'LF_GT_1' AND NOT (lf_raw > 1.0 AND lf_raw <= 1.2))
               OR (lf_flag = 'OK' AND NOT (seats > 0 AND lf_raw >= 0 AND lf_raw <= 1))
            """.strip()
        ).fetchone()[0]
    )
    status = "PASS" if lf_mismatch == 0 else "FAIL"
    _add(results, "RouteQuarter A4 lf_flag consistency", status, f"mismatches={lf_mismatch}")

    negative_counts = con.execute(
        """
        SELECT
          SUM(CASE WHEN pax < 0 THEN 1 ELSE 0 END) AS neg_pax,
          SUM(CASE WHEN seats < 0 THEN 1 ELSE 0 END) AS neg_seats,
          SUM(CASE WHEN departures < 0 THEN 1 ELSE 0 END) AS neg_departures
        FROM facts
        """.strip()
    ).fetchone()
    neg_total = sum(int(val or 0) for val in negative_counts)
    status = "PASS" if neg_total == 0 else "FAIL"
    _add(results, "RouteQuarter B1 non-negative metrics", status,
         f"neg_pax={negative_counts[0]}, neg_seats={negative_counts[1]}, neg_departures={negative_counts[2]}")

    lf_bad_count = int(
        con.execute("SELECT COUNT(*) FROM facts WHERE lf_raw IS NOT NULL AND lf_raw > ?", [lf_fail]).fetchone()[0]
    )
    status = "WARN" if lf_bad_count > 0 else "PASS"
    _add(results, "RouteQuarter B2 LF severe", status, f"lf_over_{lf_fail:g}={lf_bad_count}")

    lf_warn_count = int(
        con.execute(
            "SELECT COUNT(*) FROM facts WHERE lf_raw IS NOT NULL AND lf_raw > ? AND lf_raw <= ?",
            [lf_warn, lf_fail],
        ).fetchone()[0]
    )
    warn_status = "WARN" if lf_warn_count > 0 else "PASS"
    _add(results, "RouteQuarter B3 LF high", warn_status, f"lf_over_{lf_warn:g}={lf_warn_count}")

    lf_flag_rows = con.execute(
        """
        SELECT COALESCE(lf_flag, 'NULL') AS lf_flag, COUNT(*) AS total
        FROM facts GROUP BY 1 ORDER BY total DESC, lf_flag
        """.strip()
    ).fetchall()
    if lf_flag_rows:
        _add(results, "RouteQuarter B4 LF flags", "INFO", _format_top_counts(lf_flag_rows))

    missing_regions = int(
        con.execute(
            "SELECT COUNT(*) FROM facts WHERE orig_region IS NULL OR orig_region = '' "
            "OR orig_region = 'MISSING' OR dest_region IS NULL OR dest_region = '' OR dest_region = 'MISSING'"
        ).fetchone()[0]
    )
    carrier_allowlist_rows = int(
        con.execute("SELECT COUNT(*) FROM facts WHERE carrier_in_scope AND allowlist_ok").fetchone()[0]
    )
    missing_carrier_allowlist = int(
        con.execute(
            "SELECT COUNT(*) FROM facts WHERE carrier_in_scope AND allowlist_ok "
            "AND (orig_region IS NULL OR orig_region = '' OR orig_region = 'MISSING' "
            "OR dest_region IS NULL OR dest_region = '' OR dest_region = 'MISSING')"
        ).fetchone()[0]
    )
    missing_pct = (missing_regions / total_rows * 100) if total_rows else 0.0
    scoped_pct = (missing_carrier_allowlist / carrier_allowlist_rows * 100) if carrier_allowlist_rows else 0.0
    if mode == "patch":
        region_status = "WARN" if scoped_pct > region_missing_warn else "PASS"
    else:
        if scoped_pct > region_missing_fail:
            region_status = "FAIL"
        elif scoped_pct > region_missing_warn:
            region_status = "WARN"
        else:
            region_status = "PASS"
    _add(
        results,
        "RouteQuarter C1 region coverage",
        region_status,
        f"missing={missing_regions} ({missing_pct:.2f}%) overall; "
        f"scoped_missing={missing_carrier_allowlist} ({scoped_pct:.2f}%) "
        f"on carrier_in_scope+allowlist (rows={carrier_allowlist_rows})",
    )

    bad_period = int(
        con.execute(
            "SELECT COUNT(*) FROM facts WHERE period IS NULL OR NOT regexp_matches(period, '^[0-9]{4}Q[1-4]$')"
        ).fetchone()[0]
    )
    status = "PASS" if bad_period == 0 else "FAIL"
    _add(results, "RouteQuarter D1 period formatting", status, f"invalid={bad_period}")

    return results, failures


def cmd_facts(args: argparse.Namespace) -> int:
    facts_path = Path(args.facts)
    out_log = Path(args.out_log)
    out_failures = Path(args.out_failures)

    if not facts_path.exists():
        raise SystemExit(f"Missing input: {facts_path}")

    out_log.parent.mkdir(parents=True, exist_ok=True)
    out_failures.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(database=":memory:")
    results, failures = _run_facts_checks(
        con,
        facts_path=facts_path,
        failures_limit=args.failures_limit,
        lf_warn=args.lf_warn,
        lf_fail=args.lf_fail,
        region_missing_warn=args.region_missing_warn,
        region_missing_fail=args.region_missing_fail,
        mode=args.mode,
    )

    lines = _format_results(results)
    out_log.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_log}")

    any_fail = any(result.status == "FAIL" for result in results)
    if any_fail and failures:
        with out_failures.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FACTS_FAILURE_COLUMNS)
            writer.writeheader()
            writer.writerows(failures)
        print(f"Wrote {out_failures}")

    return 0 if not any_fail else 1


# ---------------------------------------------------------------------------
# Golden checks
# ---------------------------------------------------------------------------

def _load_routes(path: Path) -> list[dict[str, str]]:
    routes: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            carrier = (row.get("carrier") or "").strip().upper()
            orig = (row.get("orig") or "").strip().upper()
            dest = (row.get("dest") or "").strip().upper()
            launch_period = (row.get("launch_period") or "").strip()
            if not carrier or not orig or not dest or not launch_period:
                continue
            routes.append({
                "carrier": carrier,
                "orig": orig,
                "dest": dest,
                "launch_period": launch_period,
            })
    return routes


def _load_expected(path: Path) -> dict[str, dict[str, object]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "routes" not in data:
        raise SystemExit("golden_expected.json must contain a top-level 'routes' list.")
    expected: dict[str, dict[str, object]] = {}
    for row in data["routes"]:
        if not isinstance(row, dict):
            continue
        key = _route_key(
            str(row.get("carrier", "")).upper(),
            str(row.get("orig", "")).upper(),
            str(row.get("dest", "")).upper(),
            str(row.get("launch_period", "")),
        )
        if not key or key in expected:
            continue
        expected[key] = row
    return expected


def _route_key(carrier: str, orig: str, dest: str, launch_period: str) -> str:
    return f"{carrier}|{orig}|{dest}|{launch_period}"


def _format_num(value: object, decimals: int = 3) -> str:
    if value is None:
        return "NA"
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.{decimals}f}"
    return str(value)


def cmd_golden(args: argparse.Namespace) -> int:
    routes_path = Path(args.routes)
    expected_path = Path(args.expected)
    facts_path = Path(args.facts)
    outcomes_path = Path(args.outcomes)
    snapshots_path = Path(args.snapshots)

    if not routes_path.exists():
        raise SystemExit(f"Missing golden routes file: {routes_path}")
    if not expected_path.exists():
        raise SystemExit(f"Missing golden expected file: {expected_path}")
    if not facts_path.exists():
        raise SystemExit(f"Missing facts file: {facts_path}")
    if not outcomes_path.exists():
        raise SystemExit(f"Missing outcomes file: {outcomes_path}")
    if not snapshots_path.exists():
        raise SystemExit(f"Missing snapshots file: {snapshots_path}")

    min_dep = 12
    min_pax = 1000
    config_path = Path(args.config)
    if config_path.exists():
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if isinstance(config, dict):
            min_dep = int(config.get("min_dep", min_dep))
            min_pax = int(config.get("min_pax", min_pax))
    if args.min_dep is not None:
        min_dep = args.min_dep
    if args.min_pax is not None:
        min_pax = args.min_pax

    routes = _load_routes(routes_path)
    expected = _load_expected(expected_path)
    if not routes:
        raise SystemExit("No golden routes found.")

    lag_list: list[int] = []
    for part in args.lags.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            lag_list.append(int(part))
        except ValueError as exc:
            raise SystemExit(f"Invalid lag: {part}") from exc

    con = duckdb.connect(database=":memory:")

    failure_count = 0
    for route in routes:
        carrier = route["carrier"]
        orig = route["orig"]
        dest = route["dest"]
        launch_period = route["launch_period"]
        key = _route_key(carrier, orig, dest, launch_period)
        expected_row = expected.get(key)
        if expected_row is None:
            print(f"FAIL: Missing expected entry for {key}")
            failure_count += 1
            continue

        outcome = con.execute(
            """
            SELECT launch_period_id, survive_h2, label_tier
            FROM parquet_scan(?)
            WHERE carrier = ? AND orig = ? AND dest = ? AND launch_period = ?
            """,
            [str(outcomes_path), carrier, orig, dest, launch_period],
        ).fetchone()
        if not outcome:
            print(f"FAIL: Missing outcomes row for {key}")
            failure_count += 1
            continue

        launch_period_id, survive_h2, label_tier = outcome

        snapshots = con.execute(
            """
            SELECT
              decision_lag_q, decision_period_id, route_score_v1,
              demand_score, network_score, competition_score, stability_score
            FROM parquet_scan(?)
            WHERE carrier = ? AND orig = ? AND dest = ? AND launch_period = ?
            ORDER BY decision_lag_q
            """,
            [str(snapshots_path), carrier, orig, dest, launch_period],
        ).fetchall()

        print("")
        print(f"Route: {carrier} {orig}-{dest} {launch_period}")
        print(f"Outcome: launch_period_id={launch_period_id} survive_h2={survive_h2} label_tier={label_tier}")

        print("Decision snapshots:")
        print("lag,decision_period_id,route_score,demand,network,competition,stability")
        for lag, decision_period_id, score, demand, network, competition, stability in snapshots:
            print(
                f"{lag},{decision_period_id},{_format_num(score)},"
                f"{_format_num(demand)},{_format_num(network)},"
                f"{_format_num(competition)},{_format_num(stability)}"
            )

        series = con.execute(
            f"""
            WITH series AS (
              SELECT * FROM generate_series({int(launch_period_id) - 2}, {int(launch_period_id) + 8}) AS t(period_id)
            ),
            facts AS (
              SELECT
                CAST(period_id AS INTEGER) AS period_id,
                CAST(pax AS DOUBLE) AS pax,
                CAST(seats AS DOUBLE) AS seats,
                CAST(departures AS DOUBLE) AS departures,
                CAST(lf AS DOUBLE) AS lf
              FROM parquet_scan('{facts_path.as_posix()}')
              WHERE UPPER(TRIM(carrier)) = '{carrier}'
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
              CASE WHEN COALESCE(f.departures, 0) >= {min_dep} AND COALESCE(f.pax, 0) >= {min_pax}
                THEN 1 ELSE 0 END AS exists
            FROM series s
            LEFT JOIN facts f ON f.period_id = s.period_id
            ORDER BY s.period_id
            """.strip()
        ).fetchall()

        print("Launch existence series (L-2..L+8):")
        print("period_id,year,quarter,pax,seats,departures,lf,exists")
        for row in series:
            period_id, year, quarter, pax, seats, departures, lf, exists = row
            lf_label = "" if lf is None else f"{lf:.3f}"
            print(f"{period_id},{year},{quarter},{pax:g},{seats:g},{departures:g},{lf_label},{exists}")

        expected_launch_id = expected_row.get("launch_period_id")
        expected_survive = expected_row.get("survive_h2")
        expected_tier = expected_row.get("label_tier")
        expected_decision = expected_row.get("decision_period_id", {})

        if int(launch_period_id) != int(expected_launch_id):
            print(f"FAIL: {key} launch_period_id expected={expected_launch_id} got={launch_period_id}")
            failure_count += 1
        if bool(survive_h2) != bool(expected_survive):
            print(f"FAIL: {key} survive_h2 expected={expected_survive} got={survive_h2}")
            failure_count += 1
        if str(label_tier) != str(expected_tier):
            print(f"FAIL: {key} label_tier expected={expected_tier} got={label_tier}")
            failure_count += 1

        snapshot_map = {int(row[0]): int(row[1]) for row in snapshots}
        for lag in lag_list:
            expected_period = expected_decision.get(str(lag))
            actual_period = snapshot_map.get(lag)
            if expected_period is None:
                print(f"FAIL: {key} missing expected decision_period_id for lag={lag}")
                failure_count += 1
            elif actual_period is None:
                print(f"FAIL: {key} missing snapshot for lag={lag}")
                failure_count += 1
            elif int(actual_period) != int(expected_period):
                print(f"FAIL: {key} lag={lag} decision_period_id expected={expected_period} got={actual_period}")
                failure_count += 1

    if failure_count > 0:
        print(f"\nGolden checks FAIL ({failure_count} issues)")
        return 1
    print("\nGolden checks PASS")
    return 0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Consolidated validation scripts.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Snapshots subcommand
    sp_snapshots = subparsers.add_parser("snapshots", help="Validate decision snapshots output.")
    sp_snapshots.add_argument(
        "--snapshots", default="OUT/data/processed/decision_snapshots.parquet",
        help="Decision snapshots input (parquet or CSV).",
    )
    sp_snapshots.add_argument(
        "--launches", default="OUT/data/processed/route_launch_events.parquet",
        help="Route launch events input (parquet or CSV).",
    )
    sp_snapshots.add_argument(
        "--facts", default="OUT/data/processed/route_quarter_facts.parquet",
        help="Route-quarter facts input (parquet or CSV).",
    )
    sp_snapshots.add_argument(
        "--out-log", default="OUT/outputs/logs/decision_snapshots_validation.txt",
        help="Validation log output.",
    )
    sp_snapshots.add_argument(
        "--out-failures", default="OUT/outputs/logs/decision_snapshots_validation_failures.csv",
        help="Failure CSV output (written only on FAIL).",
    )
    sp_snapshots.add_argument("--lags", default="2,3,4", help="Comma-separated decision lags in quarters.")
    sp_snapshots.add_argument("--trail-q", type=int, default=4, help="Trailing window length in quarters.")
    sp_snapshots.add_argument("--failures-limit", type=int, default=200, help="Max rows to include per failed check.")
    sp_snapshots.set_defaults(func=cmd_snapshots)

    # Launches subcommand
    sp_launches = subparsers.add_parser("launches", help="Validate route launch events output.")
    sp_launches.add_argument("--events", default="OUT/outputs/tables/route_launch_events.csv", help="Route launch events CSV.")
    sp_launches.add_argument("--airport-region", default="IN/Information/airport_region.csv", help="Airport region lookup.")
    sp_launches.add_argument("--t100-int", default="OUT/data/processed/t100_int_min.parquet", help="International T100 minimal parquet.")
    sp_launches.add_argument("--out", default="OUT/outputs/logs/route_launch_validation.txt", help="Output report path.")
    sp_launches.add_argument("--min-dep", type=int, default=12, help="Expected min departures.")
    sp_launches.add_argument("--min-pax", type=int, default=1000, help="Expected min passengers.")
    sp_launches.add_argument("--lookback", type=int, default=8, help="Lookback window in quarters.")
    sp_launches.add_argument("--persistence", type=int, default=1, help="Forward persistence in quarters.")
    sp_launches.add_argument("--restart-lookback", type=int, default=32, help="Historical window (quarters) to flag restarts.")
    sp_launches.add_argument("--persistence-severity", choices=["WARN", "FAIL"], default="FAIL", help="Severity for persistence failures.")
    sp_launches.add_argument("--failures-limit", type=int, default=20, help="Max rows to emit per failed check.")
    sp_launches.add_argument("--failures-path", default="OUT/outputs/logs/route_launch_validation_failures.csv", help="CSV path for failure examples.")
    sp_launches.set_defaults(func=cmd_launches)

    # Outcomes subcommand
    sp_outcomes = subparsers.add_parser("outcomes", help="Validate route outcomes output.")
    sp_outcomes.add_argument("--outcomes", default="OUT/data/processed/route_outcomes.parquet", help="Route outcomes input.")
    sp_outcomes.add_argument("--facts", default="OUT/data/processed/route_quarter_facts.parquet", help="Route-quarter facts input.")
    sp_outcomes.add_argument("--out-log", default="OUT/outputs/logs/route_outcomes_validation.txt", help="Validation log output.")
    sp_outcomes.add_argument("--out-failures", default="OUT/outputs/logs/route_outcomes_validation_failures.csv", help="Failure CSV output.")
    sp_outcomes.add_argument("--min-dep", type=int, default=12, help="Minimum departures per quarter.")
    sp_outcomes.add_argument("--min-pax", type=int, default=1000, help="Minimum passengers per quarter.")
    sp_outcomes.add_argument("--lf-warn", type=float, default=1.05, help="Warn threshold for avg_lf_q3_6.")
    sp_outcomes.add_argument("--lf-fail", type=float, default=1.2, help="Fail threshold for avg_lf_q3_6.")
    sp_outcomes.add_argument("--failures-limit", type=int, default=200, help="Max rows to include per failed check.")
    sp_outcomes.set_defaults(func=cmd_outcomes)

    # Facts subcommand
    sp_facts = subparsers.add_parser("facts", help="Validate route-quarter facts output.")
    sp_facts.add_argument("--facts", default="OUT/data/processed/route_quarter_facts.parquet", help="Route-quarter facts input.")
    sp_facts.add_argument("--out-log", default="OUT/outputs/logs/route_quarter_facts_validation.txt", help="Validation log output.")
    sp_facts.add_argument("--out-failures", default="OUT/outputs/logs/route_quarter_facts_validation_failures.csv", help="Failure CSV output.")
    sp_facts.add_argument("--failures-limit", type=int, default=200, help="Max rows to include per failed check.")
    sp_facts.add_argument("--lf-warn", type=float, default=1.05, help="Warn threshold for lf_raw.")
    sp_facts.add_argument("--lf-fail", type=float, default=1.2, help="Severe LF threshold for lf_raw.")
    sp_facts.add_argument("--region-missing-warn", type=float, default=0.5, help="Warn threshold for missing region percent.")
    sp_facts.add_argument("--region-missing-fail", type=float, default=2.0, help="Fail threshold for missing region percent.")
    sp_facts.add_argument("--mode", choices=["strict", "patch"], default="strict", help="Use strict or patch mode for region coverage checks.")
    sp_facts.set_defaults(func=cmd_facts)

    # Golden subcommand
    sp_golden = subparsers.add_parser("golden", help="Run golden route checks for v1 pipeline.")
    sp_golden.add_argument("--routes", default="IN/Information/golden_routes.csv", help="Golden routes CSV path.")
    sp_golden.add_argument("--expected", default="IN/Information/golden_expected.json", help="Golden expected JSON path.")
    sp_golden.add_argument("--facts", default="OUT/data/processed/route_quarter_facts.parquet", help="Route-quarter facts parquet path.")
    sp_golden.add_argument("--outcomes", default="OUT/data/processed/route_outcomes.parquet", help="Route outcomes parquet path.")
    sp_golden.add_argument("--snapshots", default="OUT/data/processed/decision_snapshots.parquet", help="Decision snapshots parquet path.")
    sp_golden.add_argument("--config", default="IN/Information/v1_config.json", help="Optional config JSON to source min_dep/min_pax defaults.")
    sp_golden.add_argument("--min-dep", type=int, help="Override min departures threshold.")
    sp_golden.add_argument("--min-pax", type=int, help="Override min pax threshold.")
    sp_golden.add_argument("--lags", default="2,3,4", help="Comma-separated lags to expect.")
    sp_golden.set_defaults(func=cmd_golden)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
