#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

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


def _add(results: list[CheckResult], name: str, status: str, detail: str) -> None:
    results.append(CheckResult(name=name, status=status, detail=detail))


def _format_results(results: Iterable[CheckResult]) -> list[str]:
    return [f"[{result.status}] {result.name}: {result.detail}" for result in results]


def _format_examples(rows: list[tuple], formatter) -> str:
    if not rows:
        return "none"
    return "; ".join(formatter(row) for row in rows)


def _sql_literal(path: Path) -> str:
    return str(path).replace("'", "''")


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


def _run_checks(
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
) -> list[CheckResult]:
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
          WHERE origin IS NOT NULL
            AND dest IS NOT NULL
        ),
        quarterly AS (
          SELECT
            carrier,
            origin,
            dest,
            CAST(year * 4 + ((month - 1) // 3) AS INTEGER) AS period_id,
            SUM(pax) AS pax,
            SUM(departures) AS departures
          FROM base
          GROUP BY 1,2,3,4
        ),
        regioned AS (
          SELECT
            q.*,
            ro.region AS origin_region,
            rd.region AS dest_region
          FROM quarterly q
          LEFT JOIN airport_region ro ON ro.airport = q.origin
          LEFT JOIN airport_region rd ON rd.airport = q.dest
          WHERE (ro.region = 'NA' AND rd.region = 'EU')
             OR (ro.region = 'EU' AND rd.region = 'NA')
        )
        SELECT
          carrier,
          origin,
          dest,
          period_id,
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
          e.carrier,
          e.orig,
          e.dest,
          e.direction,
          e.launch_period,
          e.event_type,
          e.launch_period_id,
          COALESCE(MAX(CASE WHEN r.period_id = e.launch_period_id THEN r.exists ELSE 0 END), 0)
            AS launch_exists,
          COALESCE(SUM(CASE WHEN r.period_id BETWEEN e.launch_period_id - {lookback}
            AND e.launch_period_id - 1 THEN r.exists ELSE 0 END), 0) AS lookback_exists,
          COALESCE(SUM(CASE WHEN r.period_id BETWEEN e.launch_period_id + 1
            AND e.launch_period_id + {persistence} THEN r.exists ELSE 0 END), 0) AS forward_exists,
          {restart_window_sql}
        FROM events e
        LEFT JOIN route_exists r
          ON r.carrier = e.carrier
         AND r.origin = e.orig
         AND r.dest = e.dest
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
    _add(
        results,
        "RouteLaunch A2 unique key",
        status,
        f"rows={total}, distinct_keys={distinct_keys}",
    )
    if status == "FAIL":
        dup_rows = con.execute(
            f"""
            WITH dupes AS (
              SELECT carrier, orig, dest, launch_period
              FROM events
              GROUP BY 1,2,3,4
              HAVING COUNT(*) > 1
            )
            SELECT
              e.carrier, e.orig, e.dest, e.direction, e.launch_period,
              e.first_seen_period, e.event_type, e.confidence
            FROM events e
            INNER JOIN dupes d
              ON d.carrier = e.carrier
             AND d.orig = e.orig
             AND d.dest = e.dest
             AND d.launch_period = e.launch_period
            LIMIT {failures_limit}
            """.strip()
        ).fetchall()
        _append_failures(
            failures,
            failed_check="RouteLaunch A2 unique key",
            rows=dup_rows,
            columns=[
                "carrier",
                "orig",
                "dest",
                "direction",
                "launch_period",
                "first_seen_period",
                "event_type",
                "confidence",
            ],
        )

    dupes = con.execute(
        "SELECT COUNT(*) FROM ("
        "  SELECT carrier, orig, dest, launch_period, COUNT(*) AS c "
        "  FROM read_csv_auto(?, header=true) "
        "  GROUP BY 1,2,3,4 "
        "  HAVING c > 1"
        ")",
        [csv_path],
    ).fetchone()[0]
    status = "PASS" if dupes == 0 else "FAIL"
    _add(
        results,
        "RouteLaunch A3 duplicate keys",
        status,
        f"duplicates={dupes}",
    )
    if status == "FAIL":
        dup_rows = con.execute(
            f"""
            WITH dupes AS (
              SELECT carrier, orig, dest, launch_period
              FROM events
              GROUP BY 1,2,3,4
              HAVING COUNT(*) > 1
            )
            SELECT
              e.carrier, e.orig, e.dest, e.direction, e.launch_period,
              e.first_seen_period, e.event_type, e.confidence
            FROM events e
            INNER JOIN dupes d
              ON d.carrier = e.carrier
             AND d.orig = e.orig
             AND d.dest = e.dest
             AND d.launch_period = e.launch_period
            LIMIT {failures_limit}
            """.strip()
        ).fetchall()
        _append_failures(
            failures,
            failed_check="RouteLaunch A3 duplicate keys",
            rows=dup_rows,
            columns=[
                "carrier",
                "orig",
                "dest",
                "direction",
                "launch_period",
                "first_seen_period",
                "event_type",
                "confidence",
            ],
        )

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
    if status == "FAIL":
        missing_rows = con.execute(
            f"""
            SELECT
              carrier, orig, dest, direction, launch_period,
              first_seen_period, event_type, confidence
            FROM events
            WHERE carrier IS NULL OR carrier = ''
               OR orig IS NULL OR orig = ''
               OR dest IS NULL OR dest = ''
               OR direction IS NULL OR direction = ''
               OR launch_period IS NULL OR launch_period = ''
            LIMIT {failures_limit}
            """.strip()
        ).fetchall()
        _append_failures(
            failures,
            failed_check="RouteLaunch B1 required fields present",
            rows=missing_rows,
            columns=[
                "carrier",
                "orig",
                "dest",
                "direction",
                "launch_period",
                "first_seen_period",
                "event_type",
                "confidence",
            ],
        )

    invalid_periods = con.execute(
        "SELECT "
        "SUM(CASE WHEN NOT regexp_matches(launch_period, '^[0-9]{4}Q[1-4]$') "
        "THEN 1 ELSE 0 END) AS bad_launch, "
        "SUM(CASE WHEN first_seen_period IS NULL OR "
        "NOT regexp_matches(first_seen_period, '^[0-9]{4}Q[1-4]$') "
        "THEN 1 ELSE 0 END) AS bad_first_seen "
        "FROM read_csv_auto(?, header=true)",
        [csv_path],
    ).fetchone()
    status = "PASS" if invalid_periods == (0, 0) else "FAIL"
    _add(
        results,
        "RouteLaunch B2 period formatting",
        status,
        f"bad_launch={invalid_periods[0]}, bad_first_seen={invalid_periods[1]}",
    )
    if status == "FAIL":
        bad_period_rows = con.execute(
            f"""
            SELECT
              carrier, orig, dest, direction, launch_period,
              first_seen_period, event_type, confidence
            FROM events
            WHERE NOT regexp_matches(launch_period, '^[0-9]{4}Q[1-4]$')
               OR first_seen_period IS NULL
               OR NOT regexp_matches(first_seen_period, '^[0-9]{4}Q[1-4]$')
            LIMIT {failures_limit}
            """.strip()
        ).fetchall()
        _append_failures(
            failures,
            failed_check="RouteLaunch B2 period formatting",
            rows=bad_period_rows,
            columns=[
                "carrier",
                "orig",
                "dest",
                "direction",
                "launch_period",
                "first_seen_period",
                "event_type",
                "confidence",
            ],
        )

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
        ") "
        "SELECT COUNT(*) FROM parsed WHERE first_id > launch_id",
        [csv_path],
    ).fetchone()[0]
    status = "PASS" if order_violations == 0 else "FAIL"
    _add(
        results,
        "RouteLaunch B3 first_seen <= launch",
        status,
        f"violations={order_violations}",
    )
    if status == "FAIL":
        order_rows = con.execute(
            f"""
            WITH parsed AS (
              SELECT
                carrier, orig, dest, direction, launch_period, first_seen_period,
                event_type, confidence,
                CAST(SUBSTR(launch_period, 1, 4) AS INTEGER) * 4 +
                  CAST(SUBSTR(launch_period, 6, 1) AS INTEGER) - 1 AS launch_id,
                CAST(SUBSTR(first_seen_period, 1, 4) AS INTEGER) * 4 +
                  CAST(SUBSTR(first_seen_period, 6, 1) AS INTEGER) - 1 AS first_id
              FROM events
              WHERE regexp_matches(launch_period, '^[0-9]{4}Q[1-4]$')
                AND regexp_matches(first_seen_period, '^[0-9]{4}Q[1-4]$')
            )
            SELECT
              carrier, orig, dest, direction, launch_period,
              first_seen_period, event_type, confidence
            FROM parsed
            WHERE first_id > launch_id
            LIMIT {failures_limit}
            """.strip()
        ).fetchall()
        _append_failures(
            failures,
            failed_check="RouteLaunch B3 first_seen <= launch",
            rows=order_rows,
            columns=[
                "carrier",
                "orig",
                "dest",
                "direction",
                "launch_period",
                "first_seen_period",
                "event_type",
                "confidence",
            ],
        )

    bad_direction = con.execute(
        "SELECT COUNT(*) FROM read_csv_auto(?, header=true) "
        "WHERE direction NOT IN ('NA->EU', 'EU->NA')",
        [csv_path],
    ).fetchone()[0]
    status = "PASS" if bad_direction == 0 else "FAIL"
    _add(
        results,
        "RouteLaunch B4 direction values",
        status,
        f"invalid={bad_direction}",
    )
    if status == "FAIL":
        direction_rows = con.execute(
            f"""
            SELECT
              carrier, orig, dest, direction, launch_period,
              first_seen_period, event_type, confidence
            FROM events
            WHERE direction NOT IN ('NA->EU', 'EU->NA')
            LIMIT {failures_limit}
            """.strip()
        ).fetchall()
        _append_failures(
            failures,
            failed_check="RouteLaunch B4 direction values",
            rows=direction_rows,
            columns=[
                "carrier",
                "orig",
                "dest",
                "direction",
                "launch_period",
                "first_seen_period",
                "event_type",
                "confidence",
            ],
        )

    bad_event_type = con.execute(
        "SELECT COUNT(*) FROM read_csv_auto(?, header=true) "
        "WHERE event_type NOT IN ('NEW', 'RESTART')",
        [csv_path],
    ).fetchone()[0]
    status = "PASS" if bad_event_type == 0 else "FAIL"
    _add(
        results,
        "RouteLaunch B5 event_type values",
        status,
        f"invalid={bad_event_type}",
    )
    if status == "FAIL":
        event_rows = con.execute(
            f"""
            SELECT
              carrier, orig, dest, direction, launch_period,
              first_seen_period, event_type, confidence
            FROM events
            WHERE event_type NOT IN ('NEW', 'RESTART')
            LIMIT {failures_limit}
            """.strip()
        ).fetchall()
        _append_failures(
            failures,
            failed_check="RouteLaunch B5 event_type values",
            rows=event_rows,
            columns=[
                "carrier",
                "orig",
                "dest",
                "direction",
                "launch_period",
                "first_seen_period",
                "event_type",
                "confidence",
            ],
        )

    bad_confidence = con.execute(
        "SELECT COUNT(*) FROM read_csv_auto(?, header=true) "
        "WHERE confidence NOT IN ('HIGH', 'MED', 'LOW')",
        [csv_path],
    ).fetchone()[0]
    status = "PASS" if bad_confidence == 0 else "FAIL"
    _add(
        results,
        "RouteLaunch B6 confidence values",
        status,
        f"invalid={bad_confidence}",
    )
    if status == "FAIL":
        conf_rows = con.execute(
            f"""
            SELECT
              carrier, orig, dest, direction, launch_period,
              first_seen_period, event_type, confidence
            FROM events
            WHERE confidence NOT IN ('HIGH', 'MED', 'LOW')
            LIMIT {failures_limit}
            """.strip()
        ).fetchall()
        _append_failures(
            failures,
            failed_check="RouteLaunch B6 confidence values",
            rows=conf_rows,
            columns=[
                "carrier",
                "orig",
                "dest",
                "direction",
                "launch_period",
                "first_seen_period",
                "event_type",
                "confidence",
            ],
        )

    neg_evidence = con.execute(
        "SELECT "
        "SUM(CASE WHEN dep_evidence IS NULL OR dep_evidence < 0 THEN 1 ELSE 0 END), "
        "SUM(CASE WHEN pax_evidence IS NULL OR pax_evidence < 0 THEN 1 ELSE 0 END) "
        "FROM read_csv_auto(?, header=true)",
        [csv_path],
    ).fetchone()
    status = "PASS" if neg_evidence == (0, 0) else "FAIL"
    _add(
        results,
        "RouteLaunch C1 non-negative evidence",
        status,
        f"bad_dep={neg_evidence[0]}, bad_pax={neg_evidence[1]}",
    )
    if status == "FAIL":
        neg_rows = con.execute(
            f"""
            SELECT
              carrier, orig, dest, direction, launch_period,
              first_seen_period, event_type, confidence
            FROM read_csv_auto('{csv_literal}', header=true)
            WHERE dep_evidence IS NULL OR dep_evidence < 0
               OR pax_evidence IS NULL OR pax_evidence < 0
            LIMIT {failures_limit}
            """.strip()
        ).fetchall()
        _append_failures(
            failures,
            failed_check="RouteLaunch C1 non-negative evidence",
            rows=neg_rows,
            columns=[
                "carrier",
                "orig",
                "dest",
                "direction",
                "launch_period",
                "first_seen_period",
                "event_type",
                "confidence",
            ],
        )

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
        ") "
        "LIMIT 20"
    ).fetchall()
    transatlantic_detail = _format_examples(
        transatlantic_rows,
        lambda row: f"{row[0]} {row[1]}-{row[2]} {row[3]} ({row[4]}->{row[5]})",
    )
    status = "PASS" if transatlantic_mismatch == 0 else "FAIL"
    _add(
        results,
        "RouteLaunch E1 transatlantic truth",
        status,
        f"mismatches={transatlantic_mismatch}; examples={transatlantic_detail}",
    )
    if status == "FAIL":
        mismatch_rows = con.execute(
            f"""
            SELECT
              e.carrier, e.orig, e.dest, e.direction, e.launch_period,
              e.first_seen_period, e.event_type, e.confidence,
              COALESCE(ro.region, 'MISSING') AS orig_region,
              COALESCE(rd.region, 'MISSING') AS dest_region
            FROM events e
            LEFT JOIN airport_region ro ON ro.airport = e.orig
            LEFT JOIN airport_region rd ON rd.airport = e.dest
            WHERE NOT (
              (e.direction = 'NA->EU' AND ro.region = 'NA' AND rd.region = 'EU')
              OR (e.direction = 'EU->NA' AND ro.region = 'EU' AND rd.region = 'NA')
            )
            LIMIT {failures_limit}
            """.strip()
        ).fetchall()
        _append_failures(
            failures,
            failed_check="RouteLaunch E1 transatlantic truth",
            rows=mismatch_rows,
            columns=[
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
            ],
        )

    new_mislabels = con.execute(
        "SELECT COUNT(*) FROM event_stats "
        "WHERE event_type = 'NEW' AND lookback_exists > 0",
    ).fetchone()[0]
    restart_mislabels = con.execute(
        "SELECT COUNT(*) FROM event_stats "
        "WHERE event_type = 'RESTART' AND restart_exists = 0",
    ).fetchone()[0]
    mislabeled_rows = con.execute(
        "SELECT carrier, orig, dest, launch_period, event_type, "
        "lookback_exists, restart_exists "
        "FROM event_stats "
        "WHERE (event_type = 'NEW' AND lookback_exists > 0) "
        "   OR (event_type = 'RESTART' AND restart_exists = 0) "
        "LIMIT 20"
    ).fetchall()
    mislabeled_detail = _format_examples(
        mislabeled_rows,
        lambda row: (
            f"{row[0]} {row[1]}-{row[2]} {row[3]} {row[4]} "
            f"(lookback={row[5]}, restart={row[6]})"
        ),
    )
    status = "PASS" if (new_mislabels + restart_mislabels) == 0 else "FAIL"
    _add(
        results,
        "RouteLaunch E2 new/restart coherence",
        status,
        f"new_mislabels={new_mislabels}, restart_mislabels={restart_mislabels}; "
        f"examples={mislabeled_detail}",
    )
    if status == "FAIL":
        mislabeled_full = con.execute(
            f"""
            SELECT
              e.carrier, e.orig, e.dest, e.direction, e.launch_period,
              e.first_seen_period, e.event_type, e.confidence,
              s.restart_exists AS existed_prelookback,
              s.lookback_exists AS existed_in_lookback
            FROM event_stats s
            INNER JOIN events e
              ON e.carrier = s.carrier
             AND e.orig = s.orig
             AND e.dest = s.dest
             AND e.launch_period = s.launch_period
            WHERE (s.event_type = 'NEW' AND s.lookback_exists > 0)
               OR (s.event_type = 'RESTART' AND s.restart_exists = 0)
            LIMIT {failures_limit}
            """.strip()
        ).fetchall()
        _append_failures(
            failures,
            failed_check="RouteLaunch E2 new/restart coherence",
            rows=mislabeled_full,
            columns=[
                "carrier",
                "orig",
                "dest",
                "direction",
                "launch_period",
                "first_seen_period",
                "event_type",
                "confidence",
                "existed_prelookback",
                "existed_in_lookback",
            ],
        )

    non_persistent = con.execute(
        "SELECT COUNT(*) FROM event_stats "
        "WHERE launch_exists = 0 OR forward_exists < ?",
        [persistence],
    ).fetchone()[0]
    non_persistent_rows = con.execute(
        "SELECT carrier, orig, dest, launch_period, launch_exists, forward_exists "
        "FROM event_stats "
        "WHERE launch_exists = 0 OR forward_exists < ? "
        "LIMIT 20",
        [persistence],
    ).fetchall()
    non_persistent_detail = _format_examples(
        non_persistent_rows,
        lambda row: (
            f"{row[0]} {row[1]}-{row[2]} {row[3]} "
            f"(launch={row[4]}, forward={row[5]})"
        ),
    )
    status = "PASS" if non_persistent == 0 else persistence_severity
    _add(
        results,
        "RouteLaunch E3 persistence check",
        status,
        f"non_persistent={non_persistent}; examples={non_persistent_detail}",
    )
    if status == "FAIL":
        non_persistent_full = con.execute(
            f"""
            SELECT
              e.carrier, e.orig, e.dest, e.direction, e.launch_period,
              e.first_seen_period, e.event_type, e.confidence,
              s.launch_exists AS exists_launch,
              s.forward_exists AS exists_next
            FROM event_stats s
            INNER JOIN events e
              ON e.carrier = s.carrier
             AND e.orig = s.orig
             AND e.dest = s.dest
             AND e.launch_period = s.launch_period
            WHERE s.launch_exists = 0 OR s.forward_exists < {persistence}
            LIMIT {failures_limit}
            """.strip()
        ).fetchall()
        _append_failures(
            failures,
            failed_check="RouteLaunch E3 persistence check",
            rows=non_persistent_full,
            columns=[
                "carrier",
                "orig",
                "dest",
                "direction",
                "launch_period",
                "first_seen_period",
                "event_type",
                "confidence",
                "exists_launch",
                "exists_next",
            ],
        )

    counts = con.execute(
        "SELECT "
        "SUM(CASE WHEN direction = 'NA->EU' THEN 1 ELSE 0 END) AS na_eu, "
        "SUM(CASE WHEN direction = 'EU->NA' THEN 1 ELSE 0 END) AS eu_na, "
        "SUM(CASE WHEN event_type = 'NEW' THEN 1 ELSE 0 END) AS new_count, "
        "SUM(CASE WHEN event_type = 'RESTART' THEN 1 ELSE 0 END) AS restart_count "
        "FROM read_csv_auto(?, header=true)",
        [csv_path],
    ).fetchone()
    _add(
        results,
        "RouteLaunch D1 direction split",
        "INFO",
        f"NA->EU={counts[0]}, EU->NA={counts[1]}",
    )
    _add(
        results,
        "RouteLaunch D2 event_type split",
        "INFO",
        f"NEW={counts[2]}, RESTART={counts[3]}",
    )

    top_carriers = con.execute(
        "SELECT carrier, COUNT(*) AS c FROM read_csv_auto(?, header=true) "
        "GROUP BY carrier ORDER BY c DESC LIMIT 10",
        [csv_path],
    ).fetchall()
    carrier_detail = "; ".join(f"{row[0]}({row[1]})" for row in top_carriers)
    _add(results, "RouteLaunch D3 top carriers", "INFO", carrier_detail or "none")

    top_orig = con.execute(
        "SELECT orig, COUNT(*) AS c FROM read_csv_auto(?, header=true) "
        "GROUP BY orig ORDER BY c DESC LIMIT 10",
        [csv_path],
    ).fetchall()
    orig_detail = "; ".join(f"{row[0]}({row[1]})" for row in top_orig)
    _add(results, "RouteLaunch D4 top origins", "INFO", orig_detail or "none")

    top_dest = con.execute(
        "SELECT dest, COUNT(*) AS c FROM read_csv_auto(?, header=true) "
        "GROUP BY dest ORDER BY c DESC LIMIT 10",
        [csv_path],
    ).fetchall()
    dest_detail = "; ".join(f"{row[0]}({row[1]})" for row in top_dest)
    _add(results, "RouteLaunch D5 top destinations", "INFO", dest_detail or "none")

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


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate route launch event outputs.")
    parser.add_argument(
        "--events",
        default="OUT/outputs/tables/route_launch_events.csv",
        help="Route launch events CSV.",
    )
    parser.add_argument(
        "--airport-region",
        default="IN/Information/airport_region.csv",
        help="Airport region lookup (CSV with airport,region).",
    )
    parser.add_argument(
        "--t100-int",
        default="OUT/data/processed/t100_int_min.parquet",
        help="International T100 minimal parquet.",
    )
    parser.add_argument(
        "--out",
        default="OUT/outputs/logs/route_launch_validation.txt",
        help="Output report path.",
    )
    parser.add_argument("--min-dep", type=int, default=12, help="Expected min departures.")
    parser.add_argument("--min-pax", type=int, default=1000, help="Expected min passengers.")
    parser.add_argument("--lookback", type=int, default=8, help="Lookback window in quarters.")
    parser.add_argument("--persistence", type=int, default=1, help="Forward persistence in quarters.")
    parser.add_argument(
        "--restart-lookback",
        type=int,
        default=32,
        help="Historical window (quarters) to flag restarts.",
    )
    parser.add_argument(
        "--persistence-severity",
        choices=["WARN", "FAIL"],
        default="FAIL",
        help="Severity to use when persistence fails.",
    )
    parser.add_argument(
        "--failures-limit",
        type=int,
        default=20,
        help="Max rows to emit per failed check.",
    )
    parser.add_argument(
        "--failures-path",
        default="OUT/outputs/logs/route_launch_validation_failures.csv",
        help="CSV path for failure examples (only written on FAIL).",
    )
    args = parser.parse_args()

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
    results, failures = _run_checks(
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
    lines.append(
        "Summary: " + ", ".join(f"{key}={value}" for key, value in summary.items())
    )

    with out_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    if summary["FAIL"] > 0:
        failures_path.parent.mkdir(parents=True, exist_ok=True)
        with failures_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FAILURE_COLUMNS)
            writer.writeheader()
            for row in failures:
                writer.writerow(row)
        print(f"Wrote {failures_path}")
    elif failures_path.exists():
        failures_path.unlink()

    print("\n".join(lines))
    return 1 if summary["FAIL"] > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
