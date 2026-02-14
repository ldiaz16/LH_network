#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import duckdb


@dataclass
class CheckResult:
    name: str
    status: str
    detail: str


FAILURE_COLUMNS = [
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


def _add(results: list[CheckResult], name: str, status: str, detail: str) -> None:
    results.append(CheckResult(name=name, status=status, detail=detail))


def _append_failures(
    failures: list[dict[str, object | None]],
    *,
    failed_check: str,
    rows: list[tuple],
    columns: list[str],
) -> None:
    for row in rows:
        record: dict[str, object | None] = {key: None for key in FAILURE_COLUMNS}
        record["failed_check"] = failed_check
        for key, value in zip(columns, row):
            record[key] = value
        failures.append(record)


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


def _scan_sql(path: Path) -> str:
    sql_path = str(path).replace("'", "''")
    if path.suffix.lower() == ".parquet":
        return f"parquet_scan('{sql_path}')"
    return f"read_csv_auto('{sql_path}', header=true)"


def _format_results(results: list[CheckResult]) -> list[str]:
    return [f"[{result.status}] {result.name}: {result.detail}" for result in results]


def _run_checks(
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
              s.carrier,
              s.orig,
              s.dest,
              s.launch_period,
              s.launch_period_id,
              s.decision_lag_q,
              s.decision_period,
              s.decision_period_id,
              s.trail_q,
              s.trail_start_period_id,
              s.trail_end_period_id,
              s.market,
              s.market_sorted,
              s.market_pax_t4q,
              s.market_dep_t4q,
              s.market_num_carriers_t4q,
              s.market_top_carrier_share_t4q,
              s.demand_score,
              s.network_score,
              s.competition_score,
              s.stability_score,
              s.route_score_v1
            FROM snapshots s
            INNER JOIN dupes d
              ON d.carrier = s.carrier
             AND d.orig = s.orig
             AND d.dest = s.dest
             AND d.launch_period = s.launch_period
             AND d.decision_lag_q = s.decision_lag_q
            LIMIT {failures_limit}
            """.strip()
        ).fetchall()
        _append_failures(
            failures,
            failed_check="DecisionSnapshots A2 unique key",
            rows=dup_rows,
            columns=[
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
            ],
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
    if status == "FAIL":
        missing_rows = con.execute(
            f"""
            SELECT
              carrier,
              orig,
              dest,
              launch_period,
              launch_period_id,
              decision_lag_q,
              decision_period,
              decision_period_id,
              trail_q,
              trail_start_period_id,
              trail_end_period_id,
              market,
              market_sorted,
              market_pax_t4q,
              market_dep_t4q,
              market_num_carriers_t4q,
              market_top_carrier_share_t4q,
              demand_score,
              network_score,
              competition_score,
              stability_score,
              route_score_v1
            FROM snapshots
            WHERE carrier IS NULL OR carrier = ''
               OR orig IS NULL OR orig = ''
               OR dest IS NULL OR dest = ''
               OR market IS NULL OR market = ''
               OR market_sorted IS NULL OR market_sorted = ''
               OR launch_period IS NULL OR launch_period = ''
               OR launch_period_id IS NULL
               OR decision_period IS NULL OR decision_period = ''
               OR decision_period_id IS NULL
               OR trail_q IS NULL
               OR trail_start_period_id IS NULL
               OR trail_end_period_id IS NULL
            LIMIT {failures_limit}
            """.strip()
        ).fetchall()
        _append_failures(
            failures,
            failed_check="DecisionSnapshots A3 required fields present",
            rows=missing_rows,
            columns=[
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
            ],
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
    if status == "FAIL":
        bad_rows = con.execute(
            f"""
            SELECT
              carrier,
              orig,
              dest,
              launch_period,
              launch_period_id,
              decision_lag_q,
              decision_period,
              decision_period_id,
              trail_q,
              trail_start_period_id,
              trail_end_period_id,
              market,
              market_sorted,
              market_pax_t4q,
              market_dep_t4q,
              market_num_carriers_t4q,
              market_top_carrier_share_t4q,
              demand_score,
              network_score,
              competition_score,
              stability_score,
              route_score_v1
            FROM snapshots
            WHERE decision_lag_q NOT IN ({lag_values_sql})
               OR decision_period_id >= launch_period_id
               OR trail_q != {trail_q}
               OR trail_start_period_id != decision_period_id - (trail_q - 1)
               OR trail_end_period_id != decision_period_id
            LIMIT {failures_limit}
            """.strip()
        ).fetchall()
        _append_failures(
            failures,
            failed_check="DecisionSnapshots B1 lag/window logic",
            rows=bad_rows,
            columns=[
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
            ],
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
    if status == "FAIL":
        bad_rows = con.execute(
            f"""
            SELECT
              carrier,
              orig,
              dest,
              launch_period,
              launch_period_id,
              decision_lag_q,
              decision_period,
              decision_period_id,
              trail_q,
              trail_start_period_id,
              trail_end_period_id,
              market,
              market_sorted,
              market_pax_t4q,
              market_dep_t4q,
              market_num_carriers_t4q,
              market_top_carrier_share_t4q,
              demand_score,
              network_score,
              competition_score,
              stability_score,
              route_score_v1
            FROM snapshots
            WHERE NOT regexp_matches(decision_period, '^[0-9]{{4}}Q[1-4]$')
               OR decision_period != CONCAT(
                    CAST(decision_period_id // 4 AS VARCHAR),
                    'Q',
                    CAST((decision_period_id % 4) + 1 AS VARCHAR)
                  )
            LIMIT {failures_limit}
            """.strip()
        ).fetchall()
        _append_failures(
            failures,
            failed_check="DecisionSnapshots B2 decision period format",
            rows=bad_rows,
            columns=[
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
            ],
        )

    mismatch_count = int(
        con.execute(
            """
            WITH joined AS (
              SELECT
                s.carrier,
                s.orig,
                s.dest,
                s.launch_period,
                s.decision_lag_q,
                s.market_sorted,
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
              ON j.carrier = s.carrier
             AND j.orig = s.orig
             AND j.dest = s.dest
             AND j.launch_period = s.launch_period
             AND j.decision_lag_q = s.decision_lag_q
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
    if status == "FAIL":
        bad_rows = con.execute(
            f"""
            WITH joined AS (
              SELECT
                s.carrier,
                s.orig,
                s.dest,
                s.launch_period,
                s.decision_lag_q,
                s.market_sorted,
                SUM(CASE WHEN f.market_sorted = s.market_sorted THEN f.pax ELSE 0 END)
                  AS market_pax_t4q_calc
              FROM snapshots s
              LEFT JOIN facts f
                ON f.period_id BETWEEN s.trail_start_period_id AND s.trail_end_period_id
              GROUP BY 1,2,3,4,5,6
            )
            SELECT
              s.carrier,
              s.orig,
              s.dest,
              s.launch_period,
              s.launch_period_id,
              s.decision_lag_q,
              s.decision_period,
              s.decision_period_id,
              s.trail_q,
              s.trail_start_period_id,
              s.trail_end_period_id,
              s.market,
              s.market_sorted,
              s.market_pax_t4q,
              s.market_dep_t4q,
              s.market_num_carriers_t4q,
              s.market_top_carrier_share_t4q,
              s.demand_score,
              s.network_score,
              s.competition_score,
              s.stability_score,
              s.route_score_v1
            FROM snapshots s
            INNER JOIN joined j
              ON j.carrier = s.carrier
             AND j.orig = s.orig
             AND j.dest = s.dest
             AND j.launch_period = s.launch_period
             AND j.decision_lag_q = s.decision_lag_q
            WHERE ABS(COALESCE(s.market_pax_t4q, 0) - COALESCE(j.market_pax_t4q_calc, 0)) > 0.001
            LIMIT {failures_limit}
            """.strip()
        ).fetchall()
        _append_failures(
            failures,
            failed_check="DecisionSnapshots C1 leakage guard (market_pax_t4q)",
            rows=bad_rows,
            columns=[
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
            ],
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
    if status == "FAIL":
        bad_rows = con.execute(
            f"""
            SELECT
              carrier,
              orig,
              dest,
              launch_period,
              launch_period_id,
              decision_lag_q,
              decision_period,
              decision_period_id,
              trail_q,
              trail_start_period_id,
              trail_end_period_id,
              market,
              market_sorted,
              market_pax_t4q,
              market_dep_t4q,
              market_num_carriers_t4q,
              market_top_carrier_share_t4q,
              demand_score,
              network_score,
              competition_score,
              stability_score,
              route_score_v1
            FROM snapshots
            WHERE market_num_carriers_t4q < 0
               OR (market_top_carrier_share_t4q IS NOT NULL
                   AND (market_top_carrier_share_t4q < 0 OR market_top_carrier_share_t4q > 1))
               OR demand_score < 0 OR demand_score > 1
               OR network_score < 0 OR network_score > 1
               OR competition_score < 0 OR competition_score > 1
               OR stability_score < 0 OR stability_score > 1
               OR route_score_v1 < 0 OR route_score_v1 > 1
            LIMIT {failures_limit}
            """.strip()
        ).fetchall()
        _append_failures(
            failures,
            failed_check="DecisionSnapshots D1 range sanity",
            rows=bad_rows,
            columns=[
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
            ],
        )

    return results, failures


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate decision snapshots output.")
    parser.add_argument(
        "--snapshots",
        default="OUT/data/processed/decision_snapshots.parquet",
        help="Decision snapshots input (parquet or CSV).",
    )
    parser.add_argument(
        "--launches",
        default="OUT/data/processed/route_launch_events.parquet",
        help="Route launch events input (parquet or CSV).",
    )
    parser.add_argument(
        "--facts",
        default="OUT/data/processed/route_quarter_facts.parquet",
        help="Route-quarter facts input (parquet or CSV).",
    )
    parser.add_argument(
        "--out-log",
        default="OUT/outputs/logs/decision_snapshots_validation.txt",
        help="Validation log output.",
    )
    parser.add_argument(
        "--out-failures",
        default="OUT/outputs/logs/decision_snapshots_validation_failures.csv",
        help="Failure CSV output (written only on FAIL).",
    )
    parser.add_argument(
        "--lags",
        default="2,3,4",
        help="Comma-separated decision lags in quarters.",
    )
    parser.add_argument(
        "--trail-q",
        type=int,
        default=4,
        help="Trailing window length in quarters.",
    )
    parser.add_argument(
        "--failures-limit",
        type=int,
        default=200,
        help="Max rows to include per failed check.",
    )
    args = parser.parse_args()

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
    results, failures = _run_checks(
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
            writer = csv.DictWriter(f, fieldnames=FAILURE_COLUMNS)
            writer.writeheader()
            writer.writerows(failures)
        print(f"Wrote {out_failures}")

    return 0 if not any_fail else 1


if __name__ == "__main__":
    raise SystemExit(main())
