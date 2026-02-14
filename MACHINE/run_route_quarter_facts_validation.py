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


def _format_top_counts(rows: list[tuple[object, object]]) -> str:
    formatted: list[str] = []
    for key, value in rows:
        label = "NULL" if key is None else str(key)
        formatted.append(f"{label}={int(value)}")
    return ", ".join(formatted)


def _format_outlier_rows(rows: list[tuple]) -> str:
    formatted: list[str] = []
    for carrier, orig, dest, period, pax, seats, lf_raw, market in rows:
        pax_label = "NULL" if pax is None else f"{pax:g}"
        seats_label = "NULL" if seats is None else f"{seats:g}"
        lf_label = "NULL" if lf_raw is None else f"{lf_raw:.3f}"
        formatted.append(
            f"{carrier} {orig}-{dest} {period} lf_raw={lf_label} seats={seats_label} pax={pax_label} market={market}"
        )
    return "; ".join(formatted)


def _format_results(results: list[CheckResult]) -> list[str]:
    return [f"[{result.status}] {result.name}: {result.detail}" for result in results]


def _run_checks(
    con: duckdb.DuckDBPyConnection,
    *,
    facts_path: Path,
    failures_limit: int,
    lf_warn: float,
    lf_fail: float,
    region_missing_warn: float,
    region_missing_fail: float,
    missing_airports_top: int,
    lf_top_n: int,
    seats_tiny: int,
    mode: str,
) -> tuple[list[CheckResult], list[dict[str, object | None]]]:
    results: list[CheckResult] = []
    failures: list[dict[str, object | None]] = []

    scan_sql = _facts_scan_sql(facts_path)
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

    allowlist_rows = int(
        con.execute("SELECT COUNT(*) FROM facts WHERE allowlist_ok").fetchone()[0]
    )
    allowlist_share = (allowlist_rows / total_rows * 100) if total_rows else 0.0
    _add(
        results,
        "RouteQuarter A1a allowlist rows",
        "INFO",
        f"allowed_rows={allowlist_rows} ({allowlist_share:.2f}%)",
    )
    allowlist_airports = int(
        con.execute(
            """
            SELECT COUNT(DISTINCT airport) FROM (
              SELECT orig AS airport FROM facts WHERE allowlist_ok
              UNION ALL
              SELECT dest AS airport FROM facts WHERE allowlist_ok
            )
            """.strip()
        ).fetchone()[0]
    )
    _add(
        results,
        "RouteQuarter A1b allowlist airports",
        "INFO",
        f"allowed_airports={allowlist_airports}",
    )
    in_scope_rows = int(
        con.execute("SELECT COUNT(*) FROM facts WHERE in_scope_transatlantic").fetchone()[0]
    )
    in_scope_share = (in_scope_rows / total_rows * 100) if total_rows else 0.0
    _add(
        results,
        "RouteQuarter A1c in-scope transatlantic",
        "INFO",
        f"rows={in_scope_rows} ({in_scope_share:.2f}%)",
    )

    distinct_keys = int(
        con.execute(
            "SELECT COUNT(DISTINCT carrier || '|' || orig || '|' || dest || '|' || period) "
            "FROM facts"
        ).fetchone()[0]
    )
    status = "PASS" if total_rows == distinct_keys else "FAIL"
    _add(results, "RouteQuarter A2 unique key", status, f"distinct={distinct_keys}")
    if status == "FAIL":
        dup_rows = con.execute(
            f"""
            WITH dupes AS (
              SELECT carrier, orig, dest, period
              FROM facts
              GROUP BY 1,2,3,4
              HAVING COUNT(*) > 1
            )
            SELECT
              f.carrier,
              f.orig,
              f.dest,
              f.period,
              f.year,
              f.quarter,
              f.period_id,
              f.pax,
              f.seats,
              f.departures,
              f.lf,
              f.lf_raw,
              f.lf_capped,
              f.lf_flag,
              f.orig_region,
              f.dest_region,
              f.direction,
              f.is_transatlantic,
              f.market,
              f.market_sorted
            FROM facts f
            INNER JOIN dupes d
              ON d.carrier = f.carrier
             AND d.orig = f.orig
             AND d.dest = f.dest
             AND d.period = f.period
            LIMIT {failures_limit}
            """.strip()
        ).fetchall()
        _append_failures(
            failures,
            failed_check="RouteQuarter A2 unique key",
            rows=dup_rows,
            columns=[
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
            ],
        )

    scope_mismatch = int(
        con.execute(
            """
            SELECT COUNT(*) FROM facts
            WHERE in_scope_transatlantic
              AND (
                NOT is_transatlantic
                OR is_region_missing
                OR NOT allowlist_ok
              )
            """.strip()
        ).fetchone()[0]
    )
    status = "PASS" if scope_mismatch == 0 else "FAIL"
    _add(
        results,
        "RouteQuarter A3 in-scope logic",
        status,
        f"mismatches={scope_mismatch}",
    )
    if status == "FAIL":
        bad_rows = con.execute(
            f"""
            SELECT
              carrier,
              orig,
              dest,
              period,
              year,
              quarter,
              period_id,
              pax,
              seats,
              departures,
              lf,
              lf_raw,
              lf_capped,
              lf_flag,
              orig_region,
              dest_region,
              direction,
              is_transatlantic,
              market,
              market_sorted
            FROM facts
            WHERE in_scope_transatlantic
              AND (
                NOT is_transatlantic
                OR is_region_missing
                OR NOT allowlist_ok
              )
            LIMIT {failures_limit}
            """.strip()
        ).fetchall()
        _append_failures(
            failures,
            failed_check="RouteQuarter A3 in-scope logic",
            rows=bad_rows,
            columns=[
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
            ],
        )

    lf_mismatch = int(
        con.execute(
            """
            SELECT COUNT(*) FROM facts
            WHERE (
              lf_flag = 'SEATS_ZERO' AND NOT (seats IS NULL OR seats <= 0)
            ) OR (
              lf_flag = 'LF_NEG' AND NOT (lf_raw < 0)
            ) OR (
              lf_flag = 'LF_GT_1_2' AND NOT (lf_raw > 1.2)
            ) OR (
              lf_flag = 'LF_GT_1' AND NOT (lf_raw > 1.0 AND lf_raw <= 1.2)
            ) OR (
              lf_flag = 'OK' AND NOT (seats > 0 AND lf_raw >= 0 AND lf_raw <= 1)
            )
            """.strip()
        ).fetchone()[0]
    )
    status = "PASS" if lf_mismatch == 0 else "FAIL"
    _add(results, "RouteQuarter A4 lf_flag consistency", status, f"mismatches={lf_mismatch}")
    if status == "FAIL":
        bad_rows = con.execute(
            f"""
            SELECT
              carrier,
              orig,
              dest,
              period,
              year,
              quarter,
              period_id,
              pax,
              seats,
              departures,
              lf,
              lf_raw,
              lf_capped,
              lf_flag,
              orig_region,
              dest_region,
              direction,
              is_transatlantic,
              market,
              market_sorted
            FROM facts
            WHERE (
              lf_flag = 'SEATS_ZERO' AND NOT (seats IS NULL OR seats <= 0)
            ) OR (
              lf_flag = 'LF_NEG' AND NOT (lf_raw < 0)
            ) OR (
              lf_flag = 'LF_GT_1_2' AND NOT (lf_raw > 1.2)
            ) OR (
              lf_flag = 'LF_GT_1' AND NOT (lf_raw > 1.0 AND lf_raw <= 1.2)
            ) OR (
              lf_flag = 'OK' AND NOT (seats > 0 AND lf_raw >= 0 AND lf_raw <= 1)
            )
            LIMIT {failures_limit}
            """.strip()
        ).fetchall()
        _append_failures(
            failures,
            failed_check="RouteQuarter A4 lf_flag consistency",
            rows=bad_rows,
            columns=[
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
            ],
        )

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
    _add(
        results,
        "RouteQuarter B1 non-negative metrics",
        status,
        f"neg_pax={negative_counts[0]}, neg_seats={negative_counts[1]}, neg_departures={negative_counts[2]}",
    )
    if status == "FAIL":
        neg_rows = con.execute(
            f"""
            SELECT
              carrier,
              orig,
              dest,
              period,
              year,
              quarter,
              period_id,
              pax,
              seats,
              departures,
              lf,
              lf_raw,
              lf_capped,
              lf_flag,
              orig_region,
              dest_region,
              direction,
              is_transatlantic,
              market,
              market_sorted
            FROM facts
            WHERE pax < 0 OR seats < 0 OR departures < 0
            LIMIT {failures_limit}
            """.strip()
        ).fetchall()
        _append_failures(
            failures,
            failed_check="RouteQuarter B1 non-negative metrics",
            rows=neg_rows,
            columns=[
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
            ],
        )

    lf_bad_count = int(
        con.execute(
            "SELECT COUNT(*) FROM facts WHERE lf_raw IS NOT NULL AND lf_raw > ?",
            [lf_fail],
        ).fetchone()[0]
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
        FROM facts
        GROUP BY 1
        ORDER BY total DESC, lf_flag
        """.strip()
    ).fetchall()
    if lf_flag_rows:
        _add(
            results,
            "RouteQuarter B4 LF flags",
            "INFO",
            _format_top_counts(lf_flag_rows),
        )

    if lf_bad_count > 0:
        seats_zero = int(
            con.execute(
                "SELECT COUNT(*) FROM facts WHERE seats = 0 AND lf_raw > ?",
                [lf_fail],
            ).fetchone()[0]
        )
        seats_tiny_count = int(
            con.execute(
                "SELECT COUNT(*) FROM facts WHERE seats > 0 AND seats <= ? AND lf_raw > ?",
                [seats_tiny, lf_fail],
            ).fetchone()[0]
        )
        _add(
            results,
            "RouteQuarter B5 LF severe seats",
            "INFO",
            f"seats_zero={seats_zero}, seats_tiny={seats_tiny_count} (<= {seats_tiny})",
        )
        top_rows = con.execute(
            f"""
            SELECT
              carrier,
              orig,
              dest,
              period,
              pax,
              seats,
              lf_raw,
              market
            FROM facts
            WHERE lf_raw > {lf_fail}
            ORDER BY lf_raw DESC
            LIMIT {lf_top_n}
            """.strip()
        ).fetchall()
        if top_rows:
            _add(
                results,
                "RouteQuarter B6 LF severe top rows",
                "INFO",
                _format_outlier_rows(top_rows),
            )
        top_carriers = con.execute(
            f"""
            SELECT carrier, COUNT(*) AS total
            FROM facts
            WHERE lf_raw > {lf_fail}
            GROUP BY 1
            ORDER BY total DESC, carrier
            LIMIT {lf_top_n}
            """.strip()
        ).fetchall()
        if top_carriers:
            _add(
                results,
                "RouteQuarter B7 LF severe top carriers",
                "INFO",
                _format_top_counts(top_carriers),
            )
        top_markets = con.execute(
            f"""
            SELECT market_sorted, COUNT(*) AS total
            FROM facts
            WHERE lf_raw > {lf_fail}
            GROUP BY 1
            ORDER BY total DESC, market_sorted
            LIMIT {lf_top_n}
            """.strip()
        ).fetchall()
        if top_markets:
            _add(
                results,
                "RouteQuarter B8 LF severe top markets",
                "INFO",
                _format_top_counts(top_markets),
            )

    missing_regions = int(
        con.execute(
            "SELECT COUNT(*) FROM facts WHERE orig_region IS NULL OR orig_region = '' "
            "OR orig_region = 'MISSING' OR dest_region IS NULL OR dest_region = '' "
            "OR dest_region = 'MISSING'"
        ).fetchone()[0]
    )
    missing_in_scope = int(
        con.execute(
            "SELECT COUNT(*) FROM facts WHERE in_scope_transatlantic "
            "AND (orig_region IS NULL OR orig_region = '' OR orig_region = 'MISSING' "
            "OR dest_region IS NULL OR dest_region = '' OR dest_region = 'MISSING')"
        ).fetchone()[0]
    )
    missing_allowlist = int(
        con.execute(
            "SELECT COUNT(*) FROM facts WHERE allowlist_ok "
            "AND (orig_region IS NULL OR orig_region = '' OR orig_region = 'MISSING' "
            "OR dest_region IS NULL OR dest_region = '' OR dest_region = 'MISSING')"
        ).fetchone()[0]
    )
    missing_carrier_scope = int(
        con.execute(
            "SELECT COUNT(*) FROM facts WHERE carrier_in_scope "
            "AND (orig_region IS NULL OR orig_region = '' OR orig_region = 'MISSING' "
            "OR dest_region IS NULL OR dest_region = '' OR dest_region = 'MISSING')"
        ).fetchone()[0]
    )
    missing_carrier_allowlist = int(
        con.execute(
            "SELECT COUNT(*) FROM facts WHERE carrier_in_scope AND allowlist_ok "
            "AND (orig_region IS NULL OR orig_region = '' OR orig_region = 'MISSING' "
            "OR dest_region IS NULL OR dest_region = '' OR dest_region = 'MISSING')"
        ).fetchone()[0]
    )
    missing_breakdown = con.execute(
        """
        SELECT
          SUM(CASE WHEN orig_missing THEN 1 ELSE 0 END) AS orig_missing,
          SUM(CASE WHEN dest_missing THEN 1 ELSE 0 END) AS dest_missing,
          SUM(CASE WHEN orig_missing AND dest_missing THEN 1 ELSE 0 END) AS both_missing
        FROM (
          SELECT
            (orig_region IS NULL OR orig_region = '' OR orig_region = 'MISSING') AS orig_missing,
            (dest_region IS NULL OR dest_region = '' OR dest_region = 'MISSING') AS dest_missing
          FROM facts
        )
        """.strip()
    ).fetchone()
    orig_missing_count = int(missing_breakdown[0] or 0)
    dest_missing_count = int(missing_breakdown[1] or 0)
    both_missing_count = int(missing_breakdown[2] or 0)
    orig_only = max(orig_missing_count - both_missing_count, 0)
    dest_only = max(dest_missing_count - both_missing_count, 0)
    missing_pct = (missing_regions / total_rows * 100) if total_rows else 0.0
    carrier_allowlist_rows = int(
        con.execute(
            "SELECT COUNT(*) FROM facts WHERE carrier_in_scope AND allowlist_ok"
        ).fetchone()[0]
    )
    scoped_pct = (
        (missing_carrier_allowlist / carrier_allowlist_rows * 100)
        if carrier_allowlist_rows
        else 0.0
    )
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
    if in_scope_rows:
        missing_in_scope_pct = (missing_in_scope / in_scope_rows) * 100
        _add(
            results,
            "RouteQuarter C1a region missing in-scope",
            "INFO",
            f"missing_in_scope={missing_in_scope} ({missing_in_scope_pct:.2f}%)",
        )
    if allowlist_rows:
        missing_allowlist_pct = (missing_allowlist / allowlist_rows) * 100
        _add(
            results,
            "RouteQuarter C1b region missing allowlist",
            "INFO",
            f"missing_allowlist={missing_allowlist} ({missing_allowlist_pct:.2f}%)",
        )
    carrier_scope_rows = int(
        con.execute("SELECT COUNT(*) FROM facts WHERE carrier_in_scope").fetchone()[0]
    )
    if carrier_scope_rows:
        missing_carrier_pct = (missing_carrier_scope / carrier_scope_rows) * 100
        _add(
            results,
            "RouteQuarter C1c region missing carrier-scope",
            "INFO",
            f"missing_carrier_scope={missing_carrier_scope} ({missing_carrier_pct:.2f}%)",
        )
    if carrier_allowlist_rows:
        missing_carrier_allowlist_pct = (
            missing_carrier_allowlist / carrier_allowlist_rows
        ) * 100
        _add(
            results,
            "RouteQuarter C1d region missing carrier+allowlist",
            "INFO",
            "missing_carrier_allowlist="
            f"{missing_carrier_allowlist} ({missing_carrier_allowlist_pct:.2f}%)",
        )
    if missing_regions > 0:
        orig_only_pct = orig_only / missing_regions * 100
        dest_only_pct = dest_only / missing_regions * 100
        both_pct = both_missing_count / missing_regions * 100
        _add(
            results,
            "RouteQuarter C0 region missing split",
            "INFO",
            f"orig_only={orig_only} ({orig_only_pct:.2f}%), "
            f"dest_only={dest_only} ({dest_only_pct:.2f}%), "
            f"both={both_missing_count} ({both_pct:.2f}%)",
        )
    if region_status == "FAIL":
        region_rows = con.execute(
            f"""
            SELECT
              carrier,
              orig,
              dest,
              period,
              year,
              quarter,
              period_id,
              pax,
              seats,
              departures,
              lf,
              lf_raw,
              lf_capped,
              lf_flag,
              orig_region,
              dest_region,
              direction,
              is_transatlantic,
              market,
              market_sorted
            FROM facts
            WHERE orig_region IS NULL OR orig_region = '' OR orig_region = 'MISSING'
               OR dest_region IS NULL OR dest_region = '' OR dest_region = 'MISSING'
            LIMIT {failures_limit}
            """.strip()
        ).fetchall()
        _append_failures(
            failures,
            failed_check="RouteQuarter C1 region coverage",
            rows=region_rows,
            columns=[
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
            ],
        )
    if missing_regions > 0:
        top_missing_orig = con.execute(
            f"""
            SELECT orig, COUNT(*) AS total
            FROM facts
            WHERE orig_region IS NULL OR orig_region = '' OR orig_region = 'MISSING'
            GROUP BY 1
            ORDER BY total DESC, orig
            LIMIT {missing_airports_top}
            """.strip()
        ).fetchall()
        if top_missing_orig:
            _add(
                results,
                "RouteQuarter C2 missing orig airports",
                "INFO",
                _format_top_counts(top_missing_orig),
            )
            top_orig_total = sum(int(row[1] or 0) for row in top_missing_orig)
            if orig_missing_count:
                top_orig_share = top_orig_total / orig_missing_count * 100
                _add(
                    results,
                    "RouteQuarter C4 missing orig concentration",
                    "INFO",
                    f"top_{missing_airports_top}_share={top_orig_share:.2f}% "
                    f"({top_orig_total}/{orig_missing_count})",
                )
        top_missing_dest = con.execute(
            f"""
            SELECT dest, COUNT(*) AS total
            FROM facts
            WHERE dest_region IS NULL OR dest_region = '' OR dest_region = 'MISSING'
            GROUP BY 1
            ORDER BY total DESC, dest
            LIMIT {missing_airports_top}
            """.strip()
        ).fetchall()
        if top_missing_dest:
            _add(
                results,
                "RouteQuarter C3 missing dest airports",
                "INFO",
                _format_top_counts(top_missing_dest),
            )
            top_dest_total = sum(int(row[1] or 0) for row in top_missing_dest)
            if dest_missing_count:
                top_dest_share = top_dest_total / dest_missing_count * 100
                _add(
                    results,
                    "RouteQuarter C5 missing dest concentration",
                    "INFO",
                    f"top_{missing_airports_top}_share={top_dest_share:.2f}% "
                    f"({top_dest_total}/{dest_missing_count})",
                )
        top_missing_carriers = con.execute(
            f"""
            SELECT carrier, COUNT(*) AS total
            FROM facts
            WHERE orig_region IS NULL OR orig_region = '' OR orig_region = 'MISSING'
               OR dest_region IS NULL OR dest_region = '' OR dest_region = 'MISSING'
            GROUP BY 1
            ORDER BY total DESC, carrier
            LIMIT {missing_airports_top}
            """.strip()
        ).fetchall()
        if top_missing_carriers:
            _add(
                results,
                "RouteQuarter C6 missing carriers",
                "INFO",
                _format_top_counts(top_missing_carriers),
            )
            top_carrier, top_count = top_missing_carriers[0]
            top_share = (int(top_count) / missing_regions * 100) if missing_regions else 0.0
            _add(
                results,
                "RouteQuarter C7 missing carrier concentration",
                "INFO",
                f"top_carrier={top_carrier} ({top_count}, {top_share:.2f}%)",
            )

    bad_period = int(
        con.execute(
            "SELECT COUNT(*) FROM facts WHERE period IS NULL "
            "OR NOT regexp_matches(period, '^[0-9]{4}Q[1-4]$')"
        ).fetchone()[0]
    )
    status = "PASS" if bad_period == 0 else "FAIL"
    _add(results, "RouteQuarter D1 period formatting", status, f"invalid={bad_period}")
    if status == "FAIL":
        period_rows = con.execute(
            f"""
            SELECT
              carrier,
              orig,
              dest,
              period,
              year,
              quarter,
              period_id,
              pax,
              seats,
              departures,
              lf,
              lf_raw,
              lf_capped,
              lf_flag,
              orig_region,
              dest_region,
              direction,
              is_transatlantic,
              market,
              market_sorted
            FROM facts
            WHERE period IS NULL OR NOT regexp_matches(period, '^[0-9]{{4}}Q[1-4]$')
            LIMIT {failures_limit}
            """.strip()
        ).fetchall()
        _append_failures(
            failures,
            failed_check="RouteQuarter D1 period formatting",
            rows=period_rows,
            columns=[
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
            ],
        )

    return results, failures


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate route-quarter facts output.")
    parser.add_argument(
        "--facts",
        default="OUT/data/processed/route_quarter_facts.parquet",
        help="Route-quarter facts input (parquet or CSV).",
    )
    parser.add_argument(
        "--out-log",
        default="OUT/outputs/logs/route_quarter_facts_validation.txt",
        help="Validation log output.",
    )
    parser.add_argument(
        "--out-failures",
        default="OUT/outputs/logs/route_quarter_facts_validation_failures.csv",
        help="Failure CSV output (written only on FAIL).",
    )
    parser.add_argument(
        "--failures-limit",
        type=int,
        default=200,
        help="Max rows to include per failed check.",
    )
    parser.add_argument(
        "--lf-warn",
        type=float,
        default=1.05,
        help="Warn threshold for lf_raw.",
    )
    parser.add_argument(
        "--lf-fail",
        type=float,
        default=1.2,
        help="Severe LF threshold for lf_raw (still WARN).",
    )
    parser.add_argument(
        "--region-missing-warn",
        type=float,
        default=0.5,
        help="Warn threshold for missing region percent.",
    )
    parser.add_argument(
        "--region-missing-fail",
        type=float,
        default=2.0,
        help="Fail threshold for missing region percent.",
    )
    parser.add_argument(
        "--missing-airports-top",
        type=int,
        default=25,
        help="Top missing airports to report.",
    )
    parser.add_argument(
        "--lf-top-n",
        type=int,
        default=10,
        help="Top LF outliers to report.",
    )
    parser.add_argument(
        "--seats-tiny",
        type=int,
        default=10,
        help="Seats threshold for LF outlier triage.",
    )
    parser.add_argument(
        "--mode",
        choices=["strict", "patch"],
        default="strict",
        help="Use strict (default) or patch mode for region coverage checks.",
    )
    args = parser.parse_args()

    facts_path = Path(args.facts)
    out_log = Path(args.out_log)
    out_failures = Path(args.out_failures)

    if not facts_path.exists():
        raise SystemExit(f"Missing input: {facts_path}")

    out_log.parent.mkdir(parents=True, exist_ok=True)
    out_failures.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(database=":memory:")
    results, failures = _run_checks(
        con,
        facts_path=facts_path,
        failures_limit=args.failures_limit,
        lf_warn=args.lf_warn,
        lf_fail=args.lf_fail,
        region_missing_warn=args.region_missing_warn,
        region_missing_fail=args.region_missing_fail,
        missing_airports_top=args.missing_airports_top,
        lf_top_n=args.lf_top_n,
        seats_tiny=args.seats_tiny,
        mode=args.mode,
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
