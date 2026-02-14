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


def _facts_scan_sql(path: Path) -> str:
    sql_path = str(path).replace("'", "''")
    if path.suffix.lower() == ".parquet":
        return f"parquet_scan('{sql_path}')"
    return f"read_csv_auto('{sql_path}', header=true)"


def _format_results(results: list[CheckResult]) -> list[str]:
    return [f"[{result.status}] {result.name}: {result.detail}" for result in results]


def _run_checks(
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

    outcomes_sql = _facts_scan_sql(outcomes_path)
    facts_sql = _facts_scan_sql(facts_path)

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
        WHERE carrier_in_scope
          AND in_scope_transatlantic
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
    if status == "FAIL":
        dup_rows = con.execute(
            f"""
            WITH dupes AS (
              SELECT carrier, orig, dest, launch_period
              FROM outcomes
              GROUP BY 1,2,3,4
              HAVING COUNT(*) > 1
            )
            SELECT
              o.carrier,
              o.orig,
              o.dest,
              o.launch_period,
              o.launch_period_id,
              o.survive_h2,
              o.exists_q1_2,
              o.exists_q3_6,
              o.h2_quarters_present,
              o.h2_coverage_ok,
              o.lf_q3_6_quarters_present,
              o.lf_quality_ok,
              o.label_ok,
              o.label_tier,
              o.sum_seats_h2,
              o.sum_dep_h2,
              o.sum_pax_h2,
              o.avg_dep_q1_2,
              o.avg_dep_q3_6,
              o.dep_growth,
              o.avg_lf_q3_6,
              o.carrier_year_median_lf,
              o.success_h2
            FROM outcomes o
            INNER JOIN dupes d
              ON d.carrier = o.carrier
             AND d.orig = o.orig
             AND d.dest = o.dest
             AND d.launch_period = o.launch_period
            LIMIT {failures_limit}
            """.strip()
        ).fetchall()
        _append_failures(
            failures,
            failed_check="RouteOutcomes A2 unique key",
            rows=dup_rows,
            columns=[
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
            ],
        )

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
    if status == "FAIL":
        missing_rows = con.execute(
            f"""
            SELECT
              carrier,
              orig,
              dest,
              launch_period,
              launch_period_id,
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
              success_h2
            FROM outcomes
            WHERE carrier IS NULL OR carrier = ''
               OR orig IS NULL OR orig = ''
               OR dest IS NULL OR dest = ''
               OR launch_period IS NULL OR launch_period = ''
               OR launch_period_id IS NULL
               OR label_tier IS NULL OR label_tier = ''
            LIMIT {failures_limit}
            """.strip()
        ).fetchall()
        _append_failures(
            failures,
            failed_check="RouteOutcomes A3 required fields present",
            rows=missing_rows,
            columns=[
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
            ],
        )

    mismatch_count = int(
        con.execute(
            f"""
            WITH series AS (
              SELECT
                o.*,
                t.period_id
              FROM outcomes o
              CROSS JOIN generate_series(o.launch_period_id + 1, o.launch_period_id + 6)
                AS t(period_id)
            ),
            joined AS (
              SELECT
                s.carrier,
                s.orig,
                s.dest,
                s.launch_period_id,
                s.launch_period,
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
            recalced AS (
              SELECT
                carrier,
                orig,
                dest,
                launch_period_id,
                launch_period,
                SUM(CASE WHEN period_offset BETWEEN 1 AND 6 THEN COALESCE(seats, 0) ELSE 0 END)
                  AS sum_seats_h2_calc,
                SUM(CASE WHEN period_offset BETWEEN 1 AND 6 THEN COALESCE(departures, 0) ELSE 0 END)
                  AS sum_dep_h2_calc,
                SUM(CASE WHEN period_offset BETWEEN 1 AND 6 THEN COALESCE(pax, 0) ELSE 0 END)
                  AS sum_pax_h2_calc,
                SUM(CASE WHEN period_offset BETWEEN 1 AND 2 THEN exists ELSE 0 END)
                  AS exists_q1_2_calc,
                SUM(CASE WHEN period_offset BETWEEN 3 AND 6 THEN exists ELSE 0 END)
                  AS exists_q3_6_calc,
                SUM(CASE WHEN period_offset BETWEEN 1 AND 6 THEN has_fact ELSE 0 END)
                  AS h2_quarters_present_calc,
                SUM(CASE WHEN period_offset BETWEEN 3 AND 6 AND lf IS NOT NULL THEN 1 ELSE 0 END)
                  AS lf_q3_6_quarters_present_calc,
                CASE
                  WHEN MAX(CASE WHEN period_offset IN (5, 6) THEN exists ELSE 0 END) >= 1
                    THEN TRUE
                  ELSE FALSE
                END AS survive_h2_calc
              FROM joined
              GROUP BY 1,2,3,4,5
            )
            SELECT COUNT(*)
            FROM outcomes o
            INNER JOIN recalced r
              ON r.carrier = o.carrier
             AND r.orig = o.orig
             AND r.dest = o.dest
             AND r.launch_period = o.launch_period
            WHERE ABS(COALESCE(o.sum_dep_h2, 0) - COALESCE(r.sum_dep_h2_calc, 0)) > 0.001
               OR ABS(COALESCE(o.sum_pax_h2, 0) - COALESCE(r.sum_pax_h2_calc, 0)) > 0.001
               OR ABS(COALESCE(o.sum_seats_h2, 0) - COALESCE(r.sum_seats_h2_calc, 0)) > 0.001
               OR COALESCE(o.exists_q1_2, 0) != COALESCE(r.exists_q1_2_calc, 0)
               OR COALESCE(o.exists_q3_6, 0) != COALESCE(r.exists_q3_6_calc, 0)
               OR COALESCE(o.h2_quarters_present, 0) != COALESCE(r.h2_quarters_present_calc, 0)
               OR COALESCE(o.lf_q3_6_quarters_present, 0) != COALESCE(r.lf_q3_6_quarters_present_calc, 0)
               OR COALESCE(o.h2_coverage_ok, FALSE)
                  != (CASE WHEN COALESCE(r.h2_quarters_present_calc, 0) >= 5 THEN TRUE ELSE FALSE END)
               OR COALESCE(o.lf_quality_ok, FALSE)
                  != (CASE WHEN COALESCE(r.lf_q3_6_quarters_present_calc, 0) >= 3 THEN TRUE ELSE FALSE END)
               OR COALESCE(o.label_ok, FALSE)
                  != (
                    CASE
                      WHEN COALESCE(r.h2_quarters_present_calc, 0) >= 5
                       AND COALESCE(r.lf_q3_6_quarters_present_calc, 0) >= 3
                        THEN TRUE
                      ELSE FALSE
                    END
                  )
               OR COALESCE(o.label_tier, '')
                  != (
                    CASE
                      WHEN COALESCE(r.h2_quarters_present_calc, 0) = 6
                       AND COALESCE(r.lf_q3_6_quarters_present_calc, 0) = 4
                        THEN 'A'
                      WHEN COALESCE(r.h2_quarters_present_calc, 0) >= 5
                       AND COALESCE(r.lf_q3_6_quarters_present_calc, 0) >= 3
                        THEN 'B'
                      ELSE 'C'
                    END
                  )
               OR COALESCE(o.survive_h2, FALSE) != COALESCE(r.survive_h2_calc, FALSE)
            """.strip()
        ).fetchone()[0]
    )
    status = "PASS" if mismatch_count == 0 else "FAIL"
    _add(results, "RouteOutcomes B1 windowing leakage", status, f"mismatches={mismatch_count}")
    if status == "FAIL":
        mismatch_rows = con.execute(
            f"""
            WITH series AS (
              SELECT
                o.*,
                t.period_id
              FROM outcomes o
              CROSS JOIN generate_series(o.launch_period_id + 1, o.launch_period_id + 6)
                AS t(period_id)
            ),
            joined AS (
              SELECT
                s.carrier,
                s.orig,
                s.dest,
                s.launch_period_id,
                s.launch_period,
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
            recalced AS (
              SELECT
                carrier,
                orig,
                dest,
                launch_period_id,
                launch_period,
                SUM(CASE WHEN period_offset BETWEEN 1 AND 6 THEN COALESCE(seats, 0) ELSE 0 END)
                  AS sum_seats_h2_calc,
                SUM(CASE WHEN period_offset BETWEEN 1 AND 6 THEN COALESCE(departures, 0) ELSE 0 END)
                  AS sum_dep_h2_calc,
                SUM(CASE WHEN period_offset BETWEEN 1 AND 6 THEN COALESCE(pax, 0) ELSE 0 END)
                  AS sum_pax_h2_calc,
                SUM(CASE WHEN period_offset BETWEEN 1 AND 2 THEN exists ELSE 0 END)
                  AS exists_q1_2_calc,
                SUM(CASE WHEN period_offset BETWEEN 3 AND 6 THEN exists ELSE 0 END)
                  AS exists_q3_6_calc,
                SUM(CASE WHEN period_offset BETWEEN 1 AND 6 THEN has_fact ELSE 0 END)
                  AS h2_quarters_present_calc,
                SUM(CASE WHEN period_offset BETWEEN 3 AND 6 AND lf IS NOT NULL THEN 1 ELSE 0 END)
                  AS lf_q3_6_quarters_present_calc,
                CASE
                  WHEN MAX(CASE WHEN period_offset IN (5, 6) THEN exists ELSE 0 END) >= 1
                    THEN TRUE
                  ELSE FALSE
                END AS survive_h2_calc
              FROM joined
              GROUP BY 1,2,3,4,5
            )
            SELECT
              o.carrier,
              o.orig,
              o.dest,
              o.launch_period,
              o.launch_period_id,
              o.survive_h2,
              o.exists_q1_2,
              o.exists_q3_6,
              o.h2_quarters_present,
              o.h2_coverage_ok,
              o.lf_q3_6_quarters_present,
              o.lf_quality_ok,
              o.label_ok,
              o.label_tier,
              o.sum_seats_h2,
              o.sum_dep_h2,
              o.sum_pax_h2,
              o.avg_dep_q1_2,
              o.avg_dep_q3_6,
              o.dep_growth,
              o.avg_lf_q3_6,
              o.carrier_year_median_lf,
              o.success_h2
            FROM outcomes o
            INNER JOIN recalced r
              ON r.carrier = o.carrier
             AND r.orig = o.orig
             AND r.dest = o.dest
             AND r.launch_period = o.launch_period
            WHERE ABS(COALESCE(o.sum_dep_h2, 0) - COALESCE(r.sum_dep_h2_calc, 0)) > 0.001
               OR ABS(COALESCE(o.sum_pax_h2, 0) - COALESCE(r.sum_pax_h2_calc, 0)) > 0.001
               OR ABS(COALESCE(o.sum_seats_h2, 0) - COALESCE(r.sum_seats_h2_calc, 0)) > 0.001
               OR COALESCE(o.exists_q1_2, 0) != COALESCE(r.exists_q1_2_calc, 0)
               OR COALESCE(o.exists_q3_6, 0) != COALESCE(r.exists_q3_6_calc, 0)
               OR COALESCE(o.h2_quarters_present, 0) != COALESCE(r.h2_quarters_present_calc, 0)
               OR COALESCE(o.lf_q3_6_quarters_present, 0) != COALESCE(r.lf_q3_6_quarters_present_calc, 0)
               OR COALESCE(o.h2_coverage_ok, FALSE)
                  != (CASE WHEN COALESCE(r.h2_quarters_present_calc, 0) >= 5 THEN TRUE ELSE FALSE END)
               OR COALESCE(o.lf_quality_ok, FALSE)
                  != (CASE WHEN COALESCE(r.lf_q3_6_quarters_present_calc, 0) >= 3 THEN TRUE ELSE FALSE END)
               OR COALESCE(o.label_ok, FALSE)
                  != (
                    CASE
                      WHEN COALESCE(r.h2_quarters_present_calc, 0) >= 5
                       AND COALESCE(r.lf_q3_6_quarters_present_calc, 0) >= 3
                        THEN TRUE
                      ELSE FALSE
                    END
                  )
               OR COALESCE(o.label_tier, '')
                  != (
                    CASE
                      WHEN COALESCE(r.h2_quarters_present_calc, 0) = 6
                       AND COALESCE(r.lf_q3_6_quarters_present_calc, 0) = 4
                        THEN 'A'
                      WHEN COALESCE(r.h2_quarters_present_calc, 0) >= 5
                       AND COALESCE(r.lf_q3_6_quarters_present_calc, 0) >= 3
                        THEN 'B'
                      ELSE 'C'
                    END
                  )
               OR COALESCE(o.survive_h2, FALSE) != COALESCE(r.survive_h2_calc, FALSE)
            LIMIT {failures_limit}
            """.strip()
        ).fetchall()
        _append_failures(
            failures,
            failed_check="RouteOutcomes B1 windowing leakage",
            rows=mismatch_rows,
            columns=[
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
            ],
        )

    coverage = con.execute(
        """
        SELECT
          SUM(CASE WHEN coverage = 6 THEN 1 ELSE 0 END) AS full_coverage,
          COUNT(*) AS total
        FROM (
          SELECT
            o.carrier,
            o.orig,
            o.dest,
            o.launch_period_id,
            COUNT(DISTINCT f.period_id) AS coverage
          FROM outcomes o
          LEFT JOIN facts f
            ON f.carrier = o.carrier
           AND f.orig = o.orig
           AND f.dest = o.dest
           AND f.period_id BETWEEN o.launch_period_id + 1 AND o.launch_period_id + 6
          GROUP BY 1,2,3,4
        )
        """.strip()
    ).fetchone()
    full_coverage = int(coverage[0] or 0)
    coverage_total = int(coverage[1] or 0)
    coverage_pct = (full_coverage / coverage_total * 100) if coverage_total else 0.0
    _add(
        results,
        "RouteOutcomes C1 H2 coverage",
        "INFO",
        f"full_coverage={full_coverage}/{coverage_total} ({coverage_pct:.2f}%)",
    )

    label_stats = con.execute(
        """
        SELECT
          SUM(CASE WHEN label_ok THEN 1 ELSE 0 END) AS label_ok,
          SUM(CASE WHEN h2_quarters_present = 5 THEN 1 ELSE 0 END) AS h2_missing_one,
          SUM(CASE WHEN h2_quarters_present <= 4 THEN 1 ELSE 0 END) AS h2_missing_many,
          SUM(CASE WHEN lf_q3_6_quarters_present = 3 THEN 1 ELSE 0 END) AS lf_missing_one,
          SUM(CASE WHEN lf_q3_6_quarters_present <= 2 THEN 1 ELSE 0 END) AS lf_missing_many,
          SUM(CASE WHEN label_tier = 'A' THEN 1 ELSE 0 END) AS label_tier_a,
          SUM(CASE WHEN label_tier = 'B' THEN 1 ELSE 0 END) AS label_tier_b,
          SUM(CASE WHEN label_tier = 'C' THEN 1 ELSE 0 END) AS label_tier_c,
          COUNT(*) AS total
        FROM outcomes
        """.strip()
    ).fetchone()
    label_ok = int(label_stats[0] or 0)
    h2_missing_one = int(label_stats[1] or 0)
    h2_missing_many = int(label_stats[2] or 0)
    lf_missing_one = int(label_stats[3] or 0)
    lf_missing_many = int(label_stats[4] or 0)
    label_tier_a = int(label_stats[5] or 0)
    label_tier_b = int(label_stats[6] or 0)
    label_tier_c = int(label_stats[7] or 0)
    label_total = int(label_stats[8] or 0)
    label_pct = (label_ok / label_total * 100) if label_total else 0.0
    _add(
        results,
        "RouteOutcomes C2 label readiness",
        "INFO",
        "label_ok={0}/{1} ({2:.2f}%) h2_missing_1={3} h2_missing_many={4} "
        "lf_missing_1={5} lf_missing_many={6} tier_a={7} tier_b={8} tier_c={9}".format(
            label_ok,
            label_total,
            label_pct,
            h2_missing_one,
            h2_missing_many,
            lf_missing_one,
            lf_missing_many,
            label_tier_a,
            label_tier_b,
            label_tier_c,
        ),
    )

    inconsistent_warn = int(
        con.execute(
            "SELECT COUNT(*) FROM outcomes WHERE survive_h2 = TRUE AND exists_q3_6 = 0"
        ).fetchone()[0]
    )
    warn_status = "WARN" if inconsistent_warn > 0 else "PASS"
    _add(
        results,
        "RouteOutcomes D1 survive/exists consistency warn",
        warn_status,
        f"survive_true_exists_q3_6_zero={inconsistent_warn}",
    )
    inconsistent_fail = int(
        con.execute(
            "SELECT COUNT(*) FROM outcomes WHERE survive_h2 = FALSE AND exists_q3_6 = 4"
        ).fetchone()[0]
    )
    status = "PASS" if inconsistent_fail == 0 else "FAIL"
    _add(
        results,
        "RouteOutcomes D2 survive/exists consistency fail",
        status,
        f"survive_false_exists_q3_6_eq_4={inconsistent_fail}",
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
              success_h2
            FROM outcomes
            WHERE survive_h2 = FALSE AND exists_q3_6 = 4
            LIMIT {failures_limit}
            """.strip()
        ).fetchall()
        _append_failures(
            failures,
            failed_check="RouteOutcomes D2 survive/exists consistency fail",
            rows=bad_rows,
            columns=[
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
            ],
        )

    lf_bad = int(
        con.execute(
            "SELECT COUNT(*) FROM outcomes WHERE avg_lf_q3_6 IS NOT NULL "
            "AND (avg_lf_q3_6 < 0 OR avg_lf_q3_6 > ?)",
            [lf_fail],
        ).fetchone()[0]
    )
    status = "PASS" if lf_bad == 0 else "FAIL"
    _add(results, "RouteOutcomes E1 LF range", status, f"out_of_range={lf_bad}")
    if status == "FAIL":
        lf_rows = con.execute(
            f"""
            SELECT
              carrier,
              orig,
              dest,
              launch_period,
              launch_period_id,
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
              success_h2
            FROM outcomes
            WHERE avg_lf_q3_6 IS NOT NULL AND (avg_lf_q3_6 < 0 OR avg_lf_q3_6 > {lf_fail})
            LIMIT {failures_limit}
            """.strip()
        ).fetchall()
        _append_failures(
            failures,
            failed_check="RouteOutcomes E1 LF range",
            rows=lf_rows,
            columns=[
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
            ],
        )

    lf_warn_count = int(
        con.execute(
            "SELECT COUNT(*) FROM outcomes WHERE avg_lf_q3_6 IS NOT NULL "
            "AND avg_lf_q3_6 > ? AND avg_lf_q3_6 <= ?",
            [lf_warn, lf_fail],
        ).fetchone()[0]
    )
    warn_status = "WARN" if lf_warn_count > 0 else "PASS"
    _add(
        results,
        "RouteOutcomes E2 LF high",
        warn_status,
        f"lf_over_{lf_warn:g}={lf_warn_count}",
    )

    return results, failures


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate route outcomes output.")
    parser.add_argument(
        "--outcomes",
        default="OUT/data/processed/route_outcomes.parquet",
        help="Route outcomes input (parquet or CSV).",
    )
    parser.add_argument(
        "--facts",
        default="OUT/data/processed/route_quarter_facts.parquet",
        help="Route-quarter facts input (parquet or CSV).",
    )
    parser.add_argument(
        "--out-log",
        default="OUT/outputs/logs/route_outcomes_validation.txt",
        help="Validation log output.",
    )
    parser.add_argument(
        "--out-failures",
        default="OUT/outputs/logs/route_outcomes_validation_failures.csv",
        help="Failure CSV output (written only on FAIL).",
    )
    parser.add_argument(
        "--min-dep",
        type=int,
        default=12,
        help="Minimum departures per quarter (must match builder).",
    )
    parser.add_argument(
        "--min-pax",
        type=int,
        default=1000,
        help="Minimum passengers per quarter (must match builder).",
    )
    parser.add_argument(
        "--lf-warn",
        type=float,
        default=1.05,
        help="Warn threshold for avg_lf_q3_6.",
    )
    parser.add_argument(
        "--lf-fail",
        type=float,
        default=1.2,
        help="Fail threshold for avg_lf_q3_6.",
    )
    parser.add_argument(
        "--failures-limit",
        type=int,
        default=200,
        help="Max rows to include per failed check.",
    )
    args = parser.parse_args()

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
    results, failures = _run_checks(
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
            writer = csv.DictWriter(f, fieldnames=FAILURE_COLUMNS)
            writer.writeheader()
            writer.writerows(failures)
        print(f"Wrote {out_failures}")

    return 0 if not any_fail else 1


if __name__ == "__main__":
    raise SystemExit(main())
