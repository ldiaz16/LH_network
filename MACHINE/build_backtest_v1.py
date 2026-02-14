#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from datetime import date
from pathlib import Path

import duckdb


ERROR_BUCKET_COLUMNS = [
    "carrier",
    "orig",
    "dest",
    "launch_period",
    "decision_lag_q",
    "route_score_v1",
    "demand_score",
    "network_score",
    "competition_score",
    "stability_score",
    "success_h2",
    "label_tier",
]

COMPONENTS = ["demand_score", "network_score", "competition_score", "stability_score"]

V2_SUGGESTIONS = {
    "competition_score": "competition intensity at launch",
    "stability_score": "pre-launch LF volatility",
    "network_score": "hub-bank alignment",
    "demand_score": "aircraft size mismatch",
}


def _scan_sql(path: Path) -> str:
    sql_path = str(path).replace("'", "''")
    if path.suffix.lower() == ".parquet":
        return f"parquet_scan('{sql_path}')"
    return f"read_csv_auto('{sql_path}', header=true)"


def _format_value(value: object, *, decimals: int = 3) -> str:
    if value is None:
        return "NA"
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.{decimals}f}"
    return str(value)


def _markdown_table(headers: list[str], rows: list[tuple]) -> str:
    header_line = "| " + " | ".join(headers) + " |"
    divider_line = "| " + " | ".join(["---"] * len(headers)) + " |"
    body_lines = [
        "| " + " | ".join(_format_value(value) for value in row) + " |" for row in rows
    ]
    return "\n".join([header_line, divider_line, *body_lines])


def _write_csv(path: Path, headers: list[str], rows: list[tuple]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)


def _describe_columns(con: duckdb.DuckDBPyConnection, scan_sql: str) -> list[str]:
    rows = con.execute(f"DESCRIBE SELECT * FROM {scan_sql} LIMIT 1").fetchall()
    return [row[0] for row in rows]


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _component_means(rows: list[tuple], columns: list[str]) -> dict[str, float | None]:
    means: dict[str, float | None] = {}
    for component in COMPONENTS:
        idx = columns.index(component)
        values = [row[idx] for row in rows if isinstance(row[idx], (int, float))]
        means[component] = _mean(values)
    return means


def _build_conclusion(
    deciles_rows: list[tuple],
    hit_row: tuple,
    fp_rows: list[tuple],
    fn_rows: list[tuple],
    error_columns: list[str],
) -> str:
    decile_success = {row[0]: row[2] for row in deciles_rows}
    d1 = decile_success.get(1)
    d10 = decile_success.get(10)
    hit_at_10pct = hit_row[0]

    if d1 is None or d10 is None:
        calibration_text = "Directional calibration is unclear due to missing decile stats."
    elif d10 >= d1:
        calibration_text = (
            "The model is directionally calibrated: "
            f"success rises from decile 1 ({_format_value(d1)}) to decile 10 ({_format_value(d10)}), "
            f"with hit@10% at {_format_value(hit_at_10pct)}."
        )
    else:
        calibration_text = (
            "The model is not directionally calibrated: "
            f"success drops from decile 1 ({_format_value(d1)}) to decile 10 ({_format_value(d10)}), "
            f"with hit@10% at {_format_value(hit_at_10pct)}."
        )

    fp_means = _component_means(fp_rows, error_columns)
    fn_means = _component_means(fn_rows, error_columns)
    gaps = {}
    for component in COMPONENTS:
        fp_mean = fp_means.get(component)
        fn_mean = fn_means.get(component)
        if fp_mean is None or fn_mean is None:
            continue
        gaps[component] = fp_mean - fn_mean

    if gaps:
        biggest_component = max(gaps, key=lambda key: abs(gaps[key]))
        fp_mean = fp_means[biggest_component]
        fn_mean = fn_means[biggest_component]
        gap = gaps[biggest_component]
        miss_text = (
            "Biggest miss pattern: high-score failures are skewed toward "
            f"higher {biggest_component} than low-score successes "
            f"({_format_value(fp_mean)} vs {_format_value(fn_mean)}; gap {_format_value(gap)})."
        )
        v2_step = V2_SUGGESTIONS.get(biggest_component, "feature refinement")
    else:
        miss_text = "Biggest miss pattern: insufficient FP/FN rows to infer a consistent component skew."
        v2_step = "feature refinement"

    return f"{calibration_text} {miss_text} V2 focus: {v2_step}."


def _query_deciles(con: duckdb.DuckDBPyConnection, table_name: str) -> tuple[list[tuple], list[str]]:
    query = f"""
        WITH ranked AS (
          SELECT
            *,
            NTILE(10) OVER (ORDER BY route_score_v1) AS decile
          FROM {table_name}
        )
        SELECT
          decile,
          COUNT(*) AS n,
          AVG(CASE WHEN success_h2 THEN 1 ELSE 0 END) AS success_rate,
          AVG(route_score_v1) AS avg_score,
          AVG(demand_score) AS avg_demand,
          AVG(network_score) AS avg_network,
          AVG(competition_score) AS avg_competition,
          AVG(stability_score) AS avg_stability
        FROM ranked
        GROUP BY 1
        ORDER BY decile
    """.strip()
    cursor = con.execute(query)
    return cursor.fetchall(), [col[0] for col in cursor.description]


def _query_hit(con: duckdb.DuckDBPyConnection, table_name: str) -> tuple[tuple, list[str]]:
    query = f"""
        WITH ranked AS (
          SELECT
            *,
            PERCENT_RANK() OVER (ORDER BY route_score_v1) AS p
          FROM {table_name}
        )
        SELECT
          AVG(CASE WHEN p >= 0.90 THEN CAST(success_h2 AS DOUBLE) ELSE NULL END) AS hit_at_10pct,
          AVG(CASE WHEN p >= 0.80 THEN CAST(success_h2 AS DOUBLE) ELSE NULL END) AS hit_at_20pct,
          SUM(CASE WHEN p >= 0.90 THEN 1 ELSE 0 END) AS n_top_10pct,
          SUM(CASE WHEN p >= 0.80 THEN 1 ELSE 0 END) AS n_top_20pct,
          COUNT(*) AS n_total
        FROM ranked
    """.strip()
    cursor = con.execute(query)
    return cursor.fetchone(), [col[0] for col in cursor.description]


def _hit_table_rows(hit_row: tuple) -> list[tuple]:
    return [
        ("hit@10%", hit_row[0], hit_row[2]),
        ("hit@20%", hit_row[1], hit_row[3]),
    ]


def _collect_warnings(
    deciles_rows: list[tuple],
    hit_row: tuple,
    baseline_rate: float | None,
    corr_row: tuple | None,
) -> list[str]:
    warnings: list[str] = []
    min_decile_n = 20
    hit_baseline_tol = 0.02
    flat_success_tol = 0.01
    corr_floor = 0.05

    small_deciles = [row[0] for row in deciles_rows if row[1] is not None and row[1] < min_decile_n]
    if small_deciles:
        warnings.append(f"small_deciles<{min_decile_n}: {', '.join(str(d) for d in small_deciles)}")

    success_rates = [row[2] for row in deciles_rows if row[2] is not None]
    if success_rates:
        spread = max(success_rates) - min(success_rates)
        if spread < flat_success_tol:
            warnings.append(f"decile_success_flat (spread={spread:.3f})")

    hit_at_10 = hit_row[0]
    if baseline_rate is not None and hit_at_10 is not None:
        if abs(hit_at_10 - baseline_rate) < hit_baseline_tol:
            warnings.append(
                "hit_at_10pct_near_baseline "
                f"(hit={hit_at_10:.3f}, baseline={baseline_rate:.3f})"
            )

    if corr_row is not None:
        for idx, component in enumerate(COMPONENTS):
            corr_value = corr_row[idx]
            if corr_value is None:
                continue
            if abs(corr_value) < corr_floor:
                warnings.append(f"low_corr_{component} (corr={corr_value:.3f})")

    return warnings


def main() -> int:
    parser = argparse.ArgumentParser(description="Build backtest v1 report and tables.")
    parser.add_argument(
        "--snapshots",
        default="OUT/data/processed/decision_snapshots.parquet",
        help="Decision snapshots parquet path.",
    )
    parser.add_argument(
        "--outcomes",
        default="OUT/data/processed/route_outcomes.parquet",
        help="Route outcomes parquet path.",
    )
    parser.add_argument(
        "--out-report",
        default="OUT/outputs/reports/backtest_v1.md",
        help="Backtest report markdown output path.",
    )
    parser.add_argument(
        "--out-deciles-csv",
        default="OUT/outputs/tables/backtest_deciles.csv",
        help="Optional deciles CSV output path.",
    )
    parser.add_argument(
        "--out-error-buckets-csv",
        default="OUT/outputs/tables/backtest_error_buckets.csv",
        help="Optional error buckets CSV output path.",
    )
    parser.add_argument("--no-deciles-csv", action="store_true", help="Skip deciles CSV output.")
    parser.add_argument(
        "--no-error-buckets-csv", action="store_true", help="Skip error buckets CSV output."
    )
    parser.add_argument("--error-limit", type=int, default=25, help="Rows per error bucket.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs.")
    args = parser.parse_args()

    snapshots_path = Path(args.snapshots)
    outcomes_path = Path(args.outcomes)
    out_report = Path(args.out_report)
    out_deciles_csv = None if args.no_deciles_csv else Path(args.out_deciles_csv)
    out_error_csv = None if args.no_error_buckets_csv else Path(args.out_error_buckets_csv)

    if not snapshots_path.exists():
        raise SystemExit(f"Missing input: {snapshots_path}")
    if not outcomes_path.exists():
        raise SystemExit(f"Missing input: {outcomes_path}")

    outputs = [out_report]
    if out_deciles_csv is not None:
        outputs.append(out_deciles_csv)
    if out_error_csv is not None:
        outputs.append(out_error_csv)

    if not args.overwrite:
        existing = [path for path in outputs if path.exists()]
        if existing:
            existing_list = ", ".join(str(path) for path in existing)
            raise SystemExit(f"Outputs already exist: {existing_list}. Re-run with --overwrite.")

    if args.overwrite:
        for path in outputs:
            if path.exists():
                path.unlink()

    out_report.parent.mkdir(parents=True, exist_ok=True)
    if out_deciles_csv is not None:
        out_deciles_csv.parent.mkdir(parents=True, exist_ok=True)
    if out_error_csv is not None:
        out_error_csv.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(database=":memory:")
    snapshots_sql = _scan_sql(snapshots_path)
    outcomes_sql = _scan_sql(outcomes_path)

    outcomes_columns = _describe_columns(con, outcomes_sql)
    has_config_hash = "config_hash" in outcomes_columns
    has_config_version = "config_version" in outcomes_columns

    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW snap AS
        SELECT
          UPPER(TRIM(carrier)) AS carrier,
          UPPER(TRIM(orig)) AS orig,
          UPPER(TRIM(dest)) AS dest,
          CAST(market AS VARCHAR) AS market,
          CAST(market_sorted AS VARCHAR) AS market_sorted,
          CAST(launch_period AS VARCHAR) AS launch_period,
          CAST(launch_period_id AS INTEGER) AS launch_period_id,
          CAST(decision_lag_q AS INTEGER) AS decision_lag_q,
          CAST(decision_period_id AS INTEGER) AS decision_period_id,
          CAST(decision_period AS VARCHAR) AS decision_period,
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

    out_select = [
        "UPPER(TRIM(carrier)) AS carrier",
        "UPPER(TRIM(orig)) AS orig",
        "UPPER(TRIM(dest)) AS dest",
        "CAST(launch_period_id AS INTEGER) AS launch_period_id",
        "CAST(launch_period AS VARCHAR) AS launch_period",
        "CAST(label_ok AS BOOLEAN) AS label_ok",
        "CAST(label_tier AS VARCHAR) AS label_tier",
        "CAST(success_h2 AS BOOLEAN) AS success_h2",
    ]
    if has_config_hash:
        out_select.append("CAST(config_hash AS VARCHAR) AS config_hash")
    if has_config_version:
        out_select.append("CAST(config_version AS VARCHAR) AS config_version")
    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW out AS
        SELECT
          {", ".join(out_select)}
        FROM {outcomes_sql}
        """.strip()
    )

    snapshots_rows = int(con.execute("SELECT COUNT(*) FROM snap").fetchone()[0])
    launch_events = int(con.execute("SELECT COUNT(*) FROM out").fetchone()[0])
    lag_rows = con.execute(
        "SELECT DISTINCT decision_lag_q FROM snap ORDER BY decision_lag_q"
    ).fetchall()
    lags = [row[0] for row in lag_rows if row[0] is not None]
    label_ok_count = int(con.execute("SELECT COUNT(*) FROM out WHERE label_ok").fetchone()[0])
    label_tiers_raw = con.execute(
        "SELECT label_tier, COUNT(*) FROM out GROUP BY 1 ORDER BY label_tier"
    ).fetchall()
    label_tiers = {tier: count for tier, count in label_tiers_raw if tier is not None}
    feature_versions = [
        row[0]
        for row in con.execute(
            "SELECT DISTINCT feature_spec_version FROM snap ORDER BY feature_spec_version"
        ).fetchall()
        if row[0] is not None
    ]
    feature_spec_version = ", ".join(feature_versions) if feature_versions else "unknown"
    config_hashes: list[str] = []
    if has_config_hash:
        config_hashes = [
            row[0]
            for row in con.execute(
                "SELECT DISTINCT config_hash FROM out WHERE config_hash IS NOT NULL ORDER BY config_hash"
            ).fetchall()
            if row[0] is not None
        ]
    config_versions: list[str] = []
    if has_config_version:
        config_versions = [
            row[0]
            for row in con.execute(
                "SELECT DISTINCT config_version FROM out WHERE config_version IS NOT NULL "
                "ORDER BY config_version"
            ).fetchall()
            if row[0] is not None
        ]

    con.execute(
        """
        CREATE OR REPLACE TEMP VIEW bt AS
        SELECT
          s.*,
          o.success_h2,
          o.label_ok,
          o.label_tier
        FROM snap s
        JOIN out o
          ON o.carrier = s.carrier
         AND o.orig = s.orig
         AND o.dest = s.dest
         AND o.launch_period = s.launch_period
        WHERE o.label_ok = TRUE
        """.strip()
    )

    deciles_rows, deciles_columns = _query_deciles(con, "bt")
    hit_row, hit_columns = _query_hit(con, "bt")
    baseline_rate = con.execute(
        "SELECT AVG(CASE WHEN success_h2 THEN 1 ELSE 0 END) FROM bt"
    ).fetchone()[0]
    corr_row = con.execute(
        """
        SELECT
          corr(route_score_v1, demand_score) AS corr_demand,
          corr(route_score_v1, network_score) AS corr_network,
          corr(route_score_v1, competition_score) AS corr_competition,
          corr(route_score_v1, stability_score) AS corr_stability
        FROM bt
        """.strip()
    ).fetchone()
    warnings = _collect_warnings(deciles_rows, hit_row, baseline_rate, corr_row)

    lag_query = """
        WITH ranked AS (
          SELECT
            *,
            PERCENT_RANK() OVER (PARTITION BY decision_lag_q ORDER BY route_score_v1) AS p_lag
          FROM bt
        )
        SELECT
          decision_lag_q,
          COUNT(*) AS n,
          AVG(CASE WHEN success_h2 THEN 1 ELSE 0 END) AS success_rate,
          AVG(CASE WHEN p_lag >= 0.90 THEN CAST(success_h2 AS DOUBLE) ELSE NULL END)
            AS hit_at_10pct
        FROM ranked
        GROUP BY 1
        ORDER BY decision_lag_q
    """.strip()
    lag_cursor = con.execute(lag_query)
    lag_rows = lag_cursor.fetchall()
    lag_columns = [col[0] for col in lag_cursor.description]

    error_columns = ERROR_BUCKET_COLUMNS
    error_select = ", ".join(error_columns)
    error_common = f"""
        SELECT
          {error_select}
        FROM bt
    """.strip()

    fp_query = f"""
        {error_common}
        WHERE success_h2 = FALSE
        ORDER BY route_score_v1 DESC
        LIMIT {args.error_limit}
    """.strip()
    fp_rows = con.execute(fp_query).fetchall()

    fn_query = f"""
        {error_common}
        WHERE success_h2 = TRUE
        ORDER BY route_score_v1 ASC
        LIMIT {args.error_limit}
    """.strip()
    fn_rows = con.execute(fn_query).fetchall()

    con.execute(
        """
        CREATE OR REPLACE TEMP VIEW bt_best AS
        SELECT * EXCLUDE (rn)
        FROM (
          SELECT
            bt.*,
            ROW_NUMBER() OVER (
              PARTITION BY carrier, orig, dest, launch_period
              ORDER BY route_score_v1 DESC, decision_lag_q ASC
            ) AS rn
          FROM bt
        )
        WHERE rn = 1
        """.strip()
    )
    best_count = int(con.execute("SELECT COUNT(*) FROM bt_best").fetchone()[0])
    best_deciles_rows, best_deciles_columns = _query_deciles(con, "bt_best")
    best_hit_row, best_hit_columns = _query_hit(con, "bt_best")

    if out_deciles_csv is not None:
        _write_csv(out_deciles_csv, deciles_columns, deciles_rows)

    if out_error_csv is not None:
        error_rows: list[tuple] = []
        for row in fp_rows:
            error_rows.append(("high_score_failure",) + row)
        for row in fn_rows:
            error_rows.append(("low_score_success",) + row)
        _write_csv(out_error_csv, ["bucket", *error_columns], error_rows)

    conclusion = _build_conclusion(deciles_rows, hit_row, fp_rows, fn_rows, error_columns)

    lags_label = "{" + ",".join(str(lag) for lag in lags) + "}"
    label_tier_rows = [
        ("A", label_tiers.get("A", 0)),
        ("B", label_tiers.get("B", 0)),
        ("C", label_tiers.get("C", 0)),
    ]

    hit_table_rows = _hit_table_rows(hit_row)
    best_hit_table_rows = _hit_table_rows(best_hit_row)
    if warnings:
        for warning in warnings:
            print(f"WARN: {warning}")

    report_lines = [
        f"# Backtest v1 - {date.today().isoformat()} - feature_spec_version: {feature_spec_version}",
        "",
        "## Data summary",
        f"- snapshots rows: {snapshots_rows}",
        f"- launch events: {launch_events}",
        f"- lags: {lags_label}",
        f"- evaluation set: label_ok count ({label_ok_count})",
        "- evaluation unit: snapshot-level (label_ok = TRUE)",
        f"- config_hash: {', '.join(config_hashes) if config_hashes else 'unknown'}",
        f"- config_version: {', '.join(config_versions) if config_versions else 'unknown'}",
        f"- sanity_warnings: {', '.join(warnings) if warnings else 'none'}",
        "",
        "## Label tiers table",
        _markdown_table(["label_tier", "count"], label_tier_rows),
        "",
        "## Decile calibration table",
        _markdown_table(deciles_columns, deciles_rows),
        "",
        "## Hit@K table",
        _markdown_table(["metric", "success_rate", "n"], hit_table_rows),
        "",
        "## Lag sensitivity table",
        _markdown_table(lag_columns, lag_rows),
        "",
        "## Appendix: Best-lag-per-launch (route-level)",
        f"- launches (label_ok): {best_count}",
        "- selection rule: max(route_score_v1) per launch across lags (tie-breaker: smallest lag)",
        "",
        "### Decile calibration table (best-lag)",
        _markdown_table(best_deciles_columns, best_deciles_rows),
        "",
        "### Hit@K table (best-lag)",
        _markdown_table(["metric", "success_rate", "n"], best_hit_table_rows),
        "",
        "## Error buckets",
        "High-score failures (FP):",
        _markdown_table(error_columns, fp_rows),
        "",
        "Low-score successes (FN):",
        _markdown_table(error_columns, fn_rows),
        "",
        "## Conclusions + v2 next step",
        conclusion,
        "",
    ]

    out_report.write_text("\n".join(report_lines), encoding="utf-8")

    print(f"Wrote {out_report}")
    if out_deciles_csv is not None:
        print(f"Wrote {out_deciles_csv}")
    if out_error_csv is not None:
        print(f"Wrote {out_error_csv}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
