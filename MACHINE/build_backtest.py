#!/usr/bin/env python3
"""Consolidated backtest scripts.

Subcommands:
    v1      Build backtest v1 report (route_score_v1)
    v2      Build backtest v2 report with configurable score column
    ml      Build backtest report for ML predictions
    hybrid  Build backtest report for ML v1 Hybrid with V2.2 comparison
"""
from __future__ import annotations

import argparse
import csv
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd


# =============================================================================
# SHARED UTILITIES
# =============================================================================


COMPONENTS = ["demand_score", "network_score", "competition_score", "stability_score"]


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


def _hit_table_rows(hit_row: tuple) -> list[tuple]:
    return [
        ("hit@10%", hit_row[0], hit_row[2]),
        ("hit@20%", hit_row[1], hit_row[3]),
    ]


# Pandas-based utilities for ML backtests
def _compute_decile_table_pd(df: pd.DataFrame, score_col: str) -> pd.DataFrame:
    df = df.copy()
    df["decile"] = pd.qcut(df[score_col], 10, labels=False, duplicates="drop") + 1
    decile_stats = df.groupby("decile").agg(
        n=("success_h2", "count"),
        success_rate=("success_h2", "mean"),
        avg_score=(score_col, "mean"),
    ).reset_index()
    return decile_stats


def _compute_hit_at_k_pd(df: pd.DataFrame, score_col: str, k_pct: float) -> tuple[float, int]:
    if len(df) == 0:
        return 0.0, 0
    n_top = max(1, int(len(df) * k_pct))
    top_df = df.nlargest(n_top, score_col)
    return top_df["success_h2"].mean(), n_top


def _compute_gradient_pd(df: pd.DataFrame, score_col: str) -> tuple[float, float, float]:
    if len(df) < 10:
        return 0.0, 0.0, 0.0
    df = df.copy()
    df["decile"] = pd.qcut(df[score_col], 10, labels=False, duplicates="drop") + 1
    decile_stats = df.groupby("decile")["success_h2"].mean()
    d1 = decile_stats.iloc[0] if len(decile_stats) > 0 else 0.0
    d10 = decile_stats.iloc[-1] if len(decile_stats) > 0 else 0.0
    return d1, d10, d10 - d1


def _compute_error_buckets_pd(df: pd.DataFrame, score_col: str) -> pd.DataFrame:
    df = df.copy()
    df["decile"] = pd.qcut(df[score_col], 10, labels=False, duplicates="drop") + 1
    df["predicted_success"] = df[score_col] >= 0.5
    df["tp"] = (df["predicted_success"] & df["success_h2"]).astype(int)
    df["fp"] = (df["predicted_success"] & ~df["success_h2"]).astype(int)
    df["tn"] = (~df["predicted_success"] & ~df["success_h2"]).astype(int)
    df["fn"] = (~df["predicted_success"] & df["success_h2"]).astype(int)
    error_stats = df.groupby("decile").agg(
        n=("success_h2", "count"),
        tp=("tp", "sum"),
        fp=("fp", "sum"),
        tn=("tn", "sum"),
        fn=("fn", "sum"),
        avg_score=(score_col, "mean"),
    ).reset_index()
    return error_stats


def _compute_lag_sensitivity_pd(df: pd.DataFrame, score_col: str) -> pd.DataFrame:
    lag_stats = []
    for lag in sorted(df["decision_lag_q"].unique()):
        lag_df = df[df["decision_lag_q"] == lag]
        if len(lag_df) < 10:
            continue
        n = len(lag_df)
        success_rate = lag_df["success_h2"].mean()
        avg_score = lag_df[score_col].mean()
        _, _, gradient = _compute_gradient_pd(lag_df, score_col)
        hit10, _ = _compute_hit_at_k_pd(lag_df, score_col, 0.10)
        lag_stats.append({
            "decision_lag_q": lag,
            "n": n,
            "success_rate": success_rate,
            "avg_score": avg_score,
            "gradient": gradient,
            "hit10": hit10,
        })
    return pd.DataFrame(lag_stats)


# =============================================================================
# V1 SUBCOMMAND
# =============================================================================


V1_ERROR_BUCKET_COLUMNS = [
    "carrier", "orig", "dest", "launch_period", "decision_lag_q",
    "route_score_v1", "demand_score", "network_score", "competition_score",
    "stability_score", "success_h2", "label_tier",
]

V2_SUGGESTIONS = {
    "competition_score": "competition intensity at launch",
    "stability_score": "pre-launch LF volatility",
    "network_score": "hub-bank alignment",
    "demand_score": "aircraft size mismatch",
}


def _component_means(rows: list[tuple], columns: list[str]) -> dict[str, float | None]:
    means: dict[str, float | None] = {}
    for component in COMPONENTS:
        if component not in columns:
            continue
        idx = columns.index(component)
        values = [row[idx] for row in rows if isinstance(row[idx], (int, float))]
        means[component] = _mean(values)
    return means


def _query_deciles_v1(con: duckdb.DuckDBPyConnection, table_name: str) -> tuple[list[tuple], list[str]]:
    query = f"""
        WITH ranked AS (
          SELECT *, NTILE(10) OVER (ORDER BY route_score_v1) AS decile FROM {table_name}
        )
        SELECT decile, COUNT(*) AS n,
          AVG(CASE WHEN success_h2 THEN 1 ELSE 0 END) AS success_rate,
          AVG(route_score_v1) AS avg_score,
          AVG(demand_score) AS avg_demand, AVG(network_score) AS avg_network,
          AVG(competition_score) AS avg_competition, AVG(stability_score) AS avg_stability
        FROM ranked GROUP BY 1 ORDER BY decile
    """.strip()
    cursor = con.execute(query)
    return cursor.fetchall(), [col[0] for col in cursor.description]


def _query_hit_v1(con: duckdb.DuckDBPyConnection, table_name: str) -> tuple[tuple, list[str]]:
    query = f"""
        WITH ranked AS (
          SELECT *, PERCENT_RANK() OVER (ORDER BY route_score_v1) AS p FROM {table_name}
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


def _build_conclusion_v1(
    deciles_rows: list[tuple], hit_row: tuple,
    fp_rows: list[tuple], fn_rows: list[tuple], error_columns: list[str],
) -> str:
    decile_success = {row[0]: row[2] for row in deciles_rows}
    d1, d10 = decile_success.get(1), decile_success.get(10)
    hit_at_10pct = hit_row[0]

    if d1 is None or d10 is None:
        calibration_text = "Directional calibration is unclear due to missing decile stats."
    elif d10 >= d1:
        calibration_text = (
            f"The model is directionally calibrated: success rises from decile 1 ({_format_value(d1)}) "
            f"to decile 10 ({_format_value(d10)}), with hit@10% at {_format_value(hit_at_10pct)}."
        )
    else:
        calibration_text = (
            f"The model is not directionally calibrated: success drops from decile 1 ({_format_value(d1)}) "
            f"to decile 10 ({_format_value(d10)}), with hit@10% at {_format_value(hit_at_10pct)}."
        )

    fp_means = _component_means(fp_rows, error_columns)
    fn_means = _component_means(fn_rows, error_columns)
    gaps = {}
    for component in COMPONENTS:
        fp_mean, fn_mean = fp_means.get(component), fn_means.get(component)
        if fp_mean is not None and fn_mean is not None:
            gaps[component] = fp_mean - fn_mean

    if gaps:
        biggest_component = max(gaps, key=lambda key: abs(gaps[key]))
        fp_mean, fn_mean, gap = fp_means[biggest_component], fn_means[biggest_component], gaps[biggest_component]
        miss_text = (
            f"Biggest miss pattern: high-score failures are skewed toward higher {biggest_component} "
            f"than low-score successes ({_format_value(fp_mean)} vs {_format_value(fn_mean)}; gap {_format_value(gap)})."
        )
        v2_step = V2_SUGGESTIONS.get(biggest_component, "feature refinement")
    else:
        miss_text = "Biggest miss pattern: insufficient FP/FN rows to infer a consistent component skew."
        v2_step = "feature refinement"

    return f"{calibration_text} {miss_text} V2 focus: {v2_step}."


def cmd_v1(args: argparse.Namespace) -> int:
    """Build backtest v1 report and tables."""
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
    if out_deciles_csv:
        outputs.append(out_deciles_csv)
    if out_error_csv:
        outputs.append(out_error_csv)

    if not args.overwrite:
        existing = [p for p in outputs if p.exists()]
        if existing:
            raise SystemExit(f"Outputs already exist: {', '.join(str(p) for p in existing)}. Use --overwrite.")

    for p in outputs:
        if p.exists():
            p.unlink()
        p.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(database=":memory:")
    snapshots_sql = _scan_sql(snapshots_path)
    outcomes_sql = _scan_sql(outcomes_path)

    outcomes_columns = _describe_columns(con, outcomes_sql)
    has_config_hash = "config_hash" in outcomes_columns
    has_config_version = "config_version" in outcomes_columns

    con.execute(f"""
        CREATE OR REPLACE TEMP VIEW snap AS
        SELECT UPPER(TRIM(carrier)) AS carrier, UPPER(TRIM(orig)) AS orig, UPPER(TRIM(dest)) AS dest,
          CAST(launch_period AS VARCHAR) AS launch_period, CAST(launch_period_id AS INTEGER) AS launch_period_id,
          CAST(decision_lag_q AS INTEGER) AS decision_lag_q,
          CAST(demand_score AS DOUBLE) AS demand_score, CAST(network_score AS DOUBLE) AS network_score,
          CAST(competition_score AS DOUBLE) AS competition_score, CAST(stability_score AS DOUBLE) AS stability_score,
          CAST(route_score_v1 AS DOUBLE) AS route_score_v1,
          CAST(feature_spec_version AS VARCHAR) AS feature_spec_version
        FROM {snapshots_sql}
    """)

    out_select = [
        "UPPER(TRIM(carrier)) AS carrier", "UPPER(TRIM(orig)) AS orig", "UPPER(TRIM(dest)) AS dest",
        "CAST(launch_period AS VARCHAR) AS launch_period", "CAST(label_ok AS BOOLEAN) AS label_ok",
        "CAST(label_tier AS VARCHAR) AS label_tier", "CAST(success_h2 AS BOOLEAN) AS success_h2",
    ]
    if has_config_hash:
        out_select.append("CAST(config_hash AS VARCHAR) AS config_hash")
    if has_config_version:
        out_select.append("CAST(config_version AS VARCHAR) AS config_version")
    con.execute(f"CREATE OR REPLACE TEMP VIEW out AS SELECT {', '.join(out_select)} FROM {outcomes_sql}")

    snapshots_rows = int(con.execute("SELECT COUNT(*) FROM snap").fetchone()[0])
    launch_events = int(con.execute("SELECT COUNT(*) FROM out").fetchone()[0])
    label_ok_count = int(con.execute("SELECT COUNT(*) FROM out WHERE label_ok").fetchone()[0])
    label_tiers_raw = con.execute("SELECT label_tier, COUNT(*) FROM out GROUP BY 1 ORDER BY label_tier").fetchall()
    label_tiers = {tier: count for tier, count in label_tiers_raw if tier is not None}
    feature_versions = [r[0] for r in con.execute("SELECT DISTINCT feature_spec_version FROM snap").fetchall() if r[0]]
    feature_spec_version = ", ".join(feature_versions) if feature_versions else "unknown"

    con.execute("""
        CREATE OR REPLACE TEMP VIEW bt AS
        SELECT s.*, o.success_h2, o.label_ok, o.label_tier
        FROM snap s JOIN out o ON o.carrier = s.carrier AND o.orig = s.orig AND o.dest = s.dest
          AND o.launch_period = s.launch_period WHERE o.label_ok = TRUE
    """)

    deciles_rows, deciles_columns = _query_deciles_v1(con, "bt")
    hit_row, _ = _query_hit_v1(con, "bt")
    baseline_rate = con.execute("SELECT AVG(CASE WHEN success_h2 THEN 1 ELSE 0 END) FROM bt").fetchone()[0]

    error_columns = V1_ERROR_BUCKET_COLUMNS
    error_select = ", ".join(error_columns)
    fp_rows = con.execute(f"SELECT {error_select} FROM bt WHERE success_h2 = FALSE ORDER BY route_score_v1 DESC LIMIT {args.error_limit}").fetchall()
    fn_rows = con.execute(f"SELECT {error_select} FROM bt WHERE success_h2 = TRUE ORDER BY route_score_v1 ASC LIMIT {args.error_limit}").fetchall()

    if out_deciles_csv:
        _write_csv(out_deciles_csv, deciles_columns, deciles_rows)

    if out_error_csv:
        error_rows = [("high_score_failure",) + r for r in fp_rows] + [("low_score_success",) + r for r in fn_rows]
        _write_csv(out_error_csv, ["bucket", *error_columns], error_rows)

    conclusion = _build_conclusion_v1(deciles_rows, hit_row, fp_rows, fn_rows, error_columns)
    label_tier_rows = [("A", label_tiers.get("A", 0)), ("B", label_tiers.get("B", 0)), ("C", label_tiers.get("C", 0))]

    report_lines = [
        f"# Backtest v1 - {date.today().isoformat()} - feature_spec_version: {feature_spec_version}",
        "", "## Data summary",
        f"- snapshots rows: {snapshots_rows}", f"- launch events: {launch_events}",
        f"- evaluation set: label_ok count ({label_ok_count})",
        "", "## Label tiers table", _markdown_table(["label_tier", "count"], label_tier_rows),
        "", "## Decile calibration table", _markdown_table(deciles_columns, deciles_rows),
        "", "## Hit@K table", _markdown_table(["metric", "success_rate", "n"], _hit_table_rows(hit_row)),
        "", "## Error buckets", "High-score failures (FP):", _markdown_table(error_columns, fp_rows),
        "", "Low-score successes (FN):", _markdown_table(error_columns, fn_rows),
        "", "## Conclusions + v2 next step", conclusion, "",
    ]

    out_report.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"Wrote {out_report}")
    if out_deciles_csv:
        print(f"Wrote {out_deciles_csv}")
    if out_error_csv:
        print(f"Wrote {out_error_csv}")
    return 0


# =============================================================================
# V2 SUBCOMMAND
# =============================================================================


def _query_deciles_v2(con: duckdb.DuckDBPyConnection, table_name: str, score_col: str) -> tuple[list[tuple], list[str]]:
    query = f"""
        WITH ranked AS (SELECT *, NTILE(10) OVER (ORDER BY {score_col}) AS decile FROM {table_name})
        SELECT decile, COUNT(*) AS n, AVG(CASE WHEN success_h2 THEN 1 ELSE 0 END) AS success_rate,
          AVG({score_col}) AS avg_score, AVG(demand_score) AS avg_demand, AVG(network_score) AS avg_network,
          AVG(competition_score) AS avg_competition, AVG(stability_score) AS avg_stability
        FROM ranked GROUP BY 1 ORDER BY decile
    """.strip()
    cursor = con.execute(query)
    return cursor.fetchall(), [col[0] for col in cursor.description]


def _query_hit_v2(con: duckdb.DuckDBPyConnection, table_name: str, score_col: str) -> tuple[tuple, list[str]]:
    query = f"""
        WITH ranked AS (SELECT *, PERCENT_RANK() OVER (ORDER BY {score_col}) AS p FROM {table_name})
        SELECT AVG(CASE WHEN p >= 0.90 THEN CAST(success_h2 AS DOUBLE) ELSE NULL END) AS hit_at_10pct,
          AVG(CASE WHEN p >= 0.80 THEN CAST(success_h2 AS DOUBLE) ELSE NULL END) AS hit_at_20pct,
          SUM(CASE WHEN p >= 0.90 THEN 1 ELSE 0 END) AS n_top_10pct,
          SUM(CASE WHEN p >= 0.80 THEN 1 ELSE 0 END) AS n_top_20pct, COUNT(*) AS n_total
        FROM ranked
    """.strip()
    cursor = con.execute(query)
    return cursor.fetchone(), [col[0] for col in cursor.description]


def cmd_v2(args: argparse.Namespace) -> int:
    """Build backtest v2 report with configurable score column."""
    snapshots_path = Path(args.snapshots)
    outcomes_path = Path(args.outcomes)
    score_col = args.score_col
    out_report = Path(args.out_report)
    out_deciles_csv = None if args.no_deciles_csv else Path(args.out_deciles_csv)

    if not snapshots_path.exists():
        raise SystemExit(f"Missing input: {snapshots_path}")
    if not outcomes_path.exists():
        raise SystemExit(f"Missing input: {outcomes_path}")

    outputs = [out_report]
    if out_deciles_csv:
        outputs.append(out_deciles_csv)

    if not args.overwrite:
        existing = [p for p in outputs if p.exists()]
        if existing:
            raise SystemExit(f"Outputs already exist: {', '.join(str(p) for p in existing)}. Use --overwrite.")

    for p in outputs:
        if p.exists():
            p.unlink()
        p.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(database=":memory:")
    snapshots_sql = _scan_sql(snapshots_path)
    outcomes_sql = _scan_sql(outcomes_path)

    snapshots_columns = _describe_columns(con, snapshots_sql)
    if score_col not in snapshots_columns:
        raise SystemExit(f"Score column '{score_col}' not found. Available: {', '.join(snapshots_columns)}")

    con.execute(f"""
        CREATE OR REPLACE TEMP VIEW snap AS
        SELECT UPPER(TRIM(carrier)) AS carrier, UPPER(TRIM(orig)) AS orig, UPPER(TRIM(dest)) AS dest,
          CAST(launch_period AS VARCHAR) AS launch_period, CAST(decision_lag_q AS INTEGER) AS decision_lag_q,
          CAST(demand_score AS DOUBLE) AS demand_score, CAST(network_score AS DOUBLE) AS network_score,
          CAST(competition_score AS DOUBLE) AS competition_score, CAST(stability_score AS DOUBLE) AS stability_score,
          CAST({score_col} AS DOUBLE) AS score
        FROM {snapshots_sql} WHERE {score_col} IS NOT NULL
    """)

    con.execute(f"""
        CREATE OR REPLACE TEMP VIEW out AS
        SELECT UPPER(TRIM(carrier)) AS carrier, UPPER(TRIM(orig)) AS orig, UPPER(TRIM(dest)) AS dest,
          CAST(launch_period AS VARCHAR) AS launch_period, CAST(label_ok AS BOOLEAN) AS label_ok,
          CAST(label_tier AS VARCHAR) AS label_tier, CAST(success_h2 AS BOOLEAN) AS success_h2
        FROM {outcomes_sql}
    """)

    con.execute("""
        CREATE OR REPLACE TEMP VIEW bt AS
        SELECT s.*, o.success_h2, o.label_ok, o.label_tier
        FROM snap s JOIN out o ON o.carrier = s.carrier AND o.orig = s.orig AND o.dest = s.dest
          AND o.launch_period = s.launch_period WHERE o.label_ok = TRUE
    """)

    bt_count = int(con.execute("SELECT COUNT(*) FROM bt").fetchone()[0])
    deciles_rows, deciles_columns = _query_deciles_v2(con, "bt", "score")
    hit_row, _ = _query_hit_v2(con, "bt", "score")
    baseline_rate = con.execute("SELECT AVG(CASE WHEN success_h2 THEN 1 ELSE 0 END) FROM bt").fetchone()[0]

    decile_success = {row[0]: row[2] for row in deciles_rows}
    d1, d10 = decile_success.get(1), decile_success.get(10)
    gradient = (d10 - d1) if d1 is not None and d10 is not None else None

    if out_deciles_csv:
        _write_csv(out_deciles_csv, deciles_columns, deciles_rows)

    report_lines = [
        f"# Backtest v2 - {date.today().isoformat()}", "",
        "## Configuration", f"- score_col: `{score_col}`", "",
        "## Data summary", f"- backtest rows: {bt_count}", f"- baseline success rate: {_format_value(baseline_rate)}", "",
        "## Key metrics", f"- **Gradient (d10 - d1)**: {_format_value(gradient)}",
        f"- **hit@10%**: {_format_value(hit_row[0])}", f"- **hit@20%**: {_format_value(hit_row[1])}", "",
        "## Decile calibration table", _markdown_table(deciles_columns, deciles_rows),
        "", "## Hit@K table", _markdown_table(["metric", "success_rate", "n"], _hit_table_rows(hit_row)), "",
    ]

    out_report.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"Wrote {out_report}")
    if out_deciles_csv:
        print(f"Wrote {out_deciles_csv}")

    print(f"\n=== V2 Backtest Results ({score_col}) ===")
    print(f"Gradient (d10 - d1): {_format_value(gradient)}")
    print(f"hit@10%: {_format_value(hit_row[0])}")
    print(f"Baseline: {_format_value(baseline_rate)}")
    return 0


# =============================================================================
# ML SUBCOMMAND
# =============================================================================


def cmd_ml(args: argparse.Namespace) -> int:
    """Build backtest report for ML predictions."""
    import numpy as np

    predictions_path = Path(args.predictions)
    score_col = args.score_col
    out_report = Path(args.out_report)
    out_deciles = Path(args.out_deciles_csv)
    out_errors = Path(args.out_error_buckets_csv)

    if not predictions_path.exists():
        raise SystemExit(f"Missing input: {predictions_path}")

    outputs = [out_report, out_deciles, out_errors]
    if not args.overwrite:
        for p in outputs:
            if p.exists():
                raise SystemExit(f"Output exists: {p}. Use --overwrite.")

    for p in outputs:
        p.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(":memory:")
    df = con.execute(f"""
        SELECT * FROM parquet_scan('{predictions_path}')
        WHERE label_ok = TRUE AND {score_col} IS NOT NULL
    """).df()

    print(f"Loaded {len(df):,} rows with score")
    if len(df) == 0:
        raise SystemExit("No data to evaluate.")

    model_version = df["model_version"].iloc[0] if "model_version" in df.columns else "unknown"
    train_max = df["train_max_launch_period_id"].iloc[0] if "train_max_launch_period_id" in df.columns else "unknown"
    model_hash = df["model_hash"].iloc[0] if "model_hash" in df.columns else "unknown"

    if isinstance(train_max, (int, float, np.integer, np.floating)):
        train_df = df[df["launch_period_id"] <= train_max]
        test_df = df[df["launch_period_id"] > train_max]
    else:
        train_df, test_df = pd.DataFrame(), df

    eval_df = test_df if len(test_df) > 0 else df
    eval_label = "Test" if len(test_df) > 0 else "Full"
    baseline = eval_df["success_h2"].mean()

    decile_table = _compute_decile_table_pd(eval_df, score_col)
    gradient = decile_table["success_rate"].iloc[-1] - decile_table["success_rate"].iloc[0]
    hit10, n10 = _compute_hit_at_k_pd(eval_df, score_col, 0.10)
    hit20, n20 = _compute_hit_at_k_pd(eval_df, score_col, 0.20)
    error_buckets = _compute_error_buckets_pd(eval_df, score_col)
    lag_table = _compute_lag_sensitivity_pd(eval_df, score_col)

    report_lines = [
        f"# Backtest ML - {date.today()}", "",
        "## Configuration", f"- score_col: `{score_col}`", f"- model_version: {model_version}",
        f"- model_hash: {model_hash}", f"- train_max_launch_period_id: {train_max}", "",
        "## Data Summary", f"- Total rows: {len(df):,}", f"- Train rows: {len(train_df):,}",
        f"- Test rows: {len(test_df):,}", f"- Evaluation set: {eval_label} ({len(eval_df):,} rows)",
        f"- Baseline success rate: {baseline:.3f}", "",
        "## Key Metrics", f"- **Gradient (d10 - d1)**: {gradient:.3f}",
        f"- **hit@10%**: {hit10:.3f}", f"- **hit@20%**: {hit20:.3f}", "",
        "## Decile Calibration Table", "| decile | n | success_rate | avg_score |", "| --- | --- | --- | --- |",
    ]
    for _, row in decile_table.iterrows():
        report_lines.append(f"| {int(row['decile'])} | {int(row['n'])} | {row['success_rate']:.3f} | {row['avg_score']:.3f} |")

    report_lines.extend(["", "## Hit@K Table", "| metric | success_rate | n |", "| --- | --- | --- |",
        f"| hit@10% | {hit10:.3f} | {n10} |", f"| hit@20% | {hit20:.3f} | {n20} |", "",
        "## Lag Sensitivity Table", "| lag | n | success_rate | avg_score | gradient | hit@10% |", "| --- | --- | --- | --- | --- | --- |"])
    for _, row in lag_table.iterrows():
        report_lines.append(f"| {row['decision_lag_q']} | {int(row['n'])} | {row['success_rate']:.3f} | {row['avg_score']:.3f} | {row['gradient']:.3f} | {row['hit10']:.3f} |")

    report_lines.extend(["", "## Error Buckets by Decile", "| decile | n | TP | FP | TN | FN | avg_score |", "| --- | --- | --- | --- | --- | --- | --- |"])
    for _, row in error_buckets.iterrows():
        report_lines.append(f"| {int(row['decile'])} | {int(row['n'])} | {int(row['tp'])} | {int(row['fp'])} | {int(row['tn'])} | {int(row['fn'])} | {row['avg_score']:.3f} |")

    conclusion = f"**Positive gradient (+{gradient:.3f})**: higher scores predict higher success rates." if gradient > 0 else f"**Negative gradient ({gradient:.3f})**: model may need improvement."
    report_lines.extend(["", "## Conclusion", conclusion])

    out_report.write_text("\n".join(report_lines), encoding="utf-8")
    decile_table.to_csv(out_deciles, index=False)
    error_buckets.to_csv(out_errors, index=False)

    print(f"Wrote {out_report}")
    print(f"Wrote {out_deciles}")
    print(f"Wrote {out_errors}")
    print(f"\n=== ML Backtest Summary ({eval_label} Set) ===")
    print(f"Gradient: {gradient:.3f}, hit@10%: {hit10:.3f}, Baseline: {baseline:.3f}")
    return 0


# =============================================================================
# HYBRID SUBCOMMAND
# =============================================================================


def cmd_hybrid(args: argparse.Namespace) -> int:
    """Build backtest report for ML v1 Hybrid with V2.2 comparison."""
    import numpy as np

    predictions_path = Path(args.predictions)
    score_col = args.score_col
    out_report = Path(args.out_report)
    out_deciles = Path(args.out_deciles_csv)
    out_errors = Path(args.out_error_buckets_csv)

    if not predictions_path.exists():
        raise SystemExit(f"Missing input: {predictions_path}")

    outputs = [out_report, out_deciles, out_errors]
    if not args.overwrite:
        for p in outputs:
            if p.exists():
                raise SystemExit(f"Output exists: {p}. Use --overwrite.")

    for p in outputs:
        p.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(":memory:")
    df = con.execute(f"""
        SELECT * FROM parquet_scan('{predictions_path}')
        WHERE label_ok = TRUE AND {score_col} IS NOT NULL
    """).df()

    print(f"Loaded {len(df):,} rows with score")
    if len(df) == 0:
        raise SystemExit("No data to evaluate.")

    model_version = df["model_version"].iloc[0] if "model_version" in df.columns else "unknown"
    train_max = df["train_max_launch_period_id"].iloc[0] if "train_max_launch_period_id" in df.columns else "unknown"
    model_hash = df["model_hash"].iloc[0] if "model_hash" in df.columns else "unknown"
    alpha = df["alpha"].iloc[0] if "alpha" in df.columns else "unknown"

    if isinstance(train_max, (int, float, np.integer, np.floating)):
        train_df = df[df["launch_period_id"] <= train_max]
        test_df = df[df["launch_period_id"] > train_max]
    else:
        train_df, test_df = pd.DataFrame(), df

    eval_df = test_df if len(test_df) > 0 else df
    eval_label = "Test" if len(test_df) > 0 else "Full"
    baseline = eval_df["success_h2"].mean()

    # V2.2 metrics for comparison
    v22_hit10, _ = _compute_hit_at_k_pd(eval_df, "route_score_v2_2", 0.10)
    v22_hit20, _ = _compute_hit_at_k_pd(eval_df, "route_score_v2_2", 0.20)
    v22_d1, v22_d10, v22_gradient = _compute_gradient_pd(eval_df, "route_score_v2_2")

    # Hybrid metrics
    hybrid_hit10, n10 = _compute_hit_at_k_pd(eval_df, score_col, 0.10)
    hybrid_hit20, n20 = _compute_hit_at_k_pd(eval_df, score_col, 0.20)
    hybrid_d1, hybrid_d10, hybrid_gradient = _compute_gradient_pd(eval_df, score_col)

    decile_table = _compute_decile_table_pd(eval_df, score_col)
    error_buckets = _compute_error_buckets_pd(eval_df, score_col)
    lag_table = _compute_lag_sensitivity_pd(eval_df, score_col)

    report_lines = [
        f"# Backtest Hybrid v1 - {date.today()}", "",
        "## Configuration", f"- score_col: `{score_col}`", f"- model_version: {model_version}",
        f"- model_hash: {model_hash}", f"- train_max_launch_period_id: {train_max}", f"- alpha: {alpha}", "",
        "## Delta vs V2.2 (Primary Metrics)", "",
        "| Metric | V2.2 | Hybrid v1 | Delta |", "| --- | --- | --- | --- |",
        f"| hit@10% | {v22_hit10:.3f} | {hybrid_hit10:.3f} | {hybrid_hit10 - v22_hit10:+.3f} |",
        f"| hit@20% | {v22_hit20:.3f} | {hybrid_hit20:.3f} | {hybrid_hit20 - v22_hit20:+.3f} |",
        f"| Gradient (d10-d1) | {v22_gradient:.3f} | {hybrid_gradient:.3f} | {hybrid_gradient - v22_gradient:+.3f} |",
        f"| Decile 1 | {v22_d1:.3f} | {hybrid_d1:.3f} | {hybrid_d1 - v22_d1:+.3f} |",
        f"| Decile 10 | {v22_d10:.3f} | {hybrid_d10:.3f} | {hybrid_d10 - v22_d10:+.3f} |", "",
        "## Data Summary", f"- Total rows: {len(df):,}", f"- Train rows: {len(train_df):,}",
        f"- Test rows: {len(test_df):,}", f"- Evaluation set: {eval_label} ({len(eval_df):,} rows)",
        f"- Baseline success rate: {baseline:.3f}", "",
        "## Key Metrics (Hybrid v1)", f"- **Gradient (d10 - d1)**: {hybrid_gradient:.3f}",
        f"- **hit@10%**: {hybrid_hit10:.3f}", f"- **hit@20%**: {hybrid_hit20:.3f}", "",
        "## Decile Calibration Table", "| decile | n | success_rate | avg_score |", "| --- | --- | --- | --- |",
    ]
    for _, row in decile_table.iterrows():
        report_lines.append(f"| {int(row['decile'])} | {int(row['n'])} | {row['success_rate']:.3f} | {row['avg_score']:.3f} |")

    report_lines.extend(["", "## Hit@K Table", "| metric | success_rate | n |", "| --- | --- | --- |",
        f"| hit@10% | {hybrid_hit10:.3f} | {n10} |", f"| hit@20% | {hybrid_hit20:.3f} | {n20} |", "",
        "## Lag Sensitivity Table", "| lag | n | success_rate | avg_score | gradient | hit@10% |", "| --- | --- | --- | --- | --- | --- |"])
    for _, row in lag_table.iterrows():
        report_lines.append(f"| {row['decision_lag_q']} | {int(row['n'])} | {row['success_rate']:.3f} | {row['avg_score']:.3f} | {row['gradient']:.3f} | {row['hit10']:.3f} |")

    report_lines.extend(["", "## Error Buckets by Decile", "| decile | n | TP | FP | TN | FN | avg_score |", "| --- | --- | --- | --- | --- | --- | --- |"])
    for _, row in error_buckets.iterrows():
        report_lines.append(f"| {int(row['decile'])} | {int(row['n'])} | {int(row['tp'])} | {int(row['fp'])} | {int(row['tn'])} | {int(row['fn'])} | {row['avg_score']:.3f} |")

    degraded = (hybrid_hit10 - v22_hit10) < -0.02 or hybrid_gradient < 0
    if degraded:
        conclusion = f"**Warning**: Hybrid score may degrade V2.2 (hit@10 delta: {hybrid_hit10 - v22_hit10:+.3f}, gradient: {hybrid_gradient:.3f})."
    elif hybrid_gradient > 0:
        conclusion = f"**Positive gradient (+{hybrid_gradient:.3f})**: Hybrid v1 maintains directional calibration."
    else:
        conclusion = f"**Flat/negative gradient ({hybrid_gradient:.3f})**: May need tuning."

    report_lines.extend(["", "## Conclusion", conclusion])

    out_report.write_text("\n".join(report_lines), encoding="utf-8")
    decile_table.to_csv(out_deciles, index=False)
    error_buckets.to_csv(out_errors, index=False)

    print(f"Wrote {out_report}")
    print(f"Wrote {out_deciles}")
    print(f"Wrote {out_errors}")
    print(f"\n=== Hybrid v1 Backtest Summary ({eval_label} Set) ===")
    print(f"V2.2 hit@10%: {v22_hit10:.3f} -> Hybrid: {hybrid_hit10:.3f} (delta: {hybrid_hit10 - v22_hit10:+.3f})")
    print(f"Baseline: {baseline:.3f}")
    return 0


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Consolidated backtest scripts.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # v1 subcommand
    p_v1 = subparsers.add_parser("v1", help="Build backtest v1 report (route_score_v1).")
    p_v1.add_argument("--snapshots", default="OUT/data/processed/decision_snapshots.parquet")
    p_v1.add_argument("--outcomes", default="OUT/data/processed/route_outcomes.parquet")
    p_v1.add_argument("--out-report", default="OUT/outputs/reports/backtest_v1.md")
    p_v1.add_argument("--out-deciles-csv", default="OUT/outputs/tables/backtest_deciles.csv")
    p_v1.add_argument("--out-error-buckets-csv", default="OUT/outputs/tables/backtest_error_buckets.csv")
    p_v1.add_argument("--no-deciles-csv", action="store_true")
    p_v1.add_argument("--no-error-buckets-csv", action="store_true")
    p_v1.add_argument("--error-limit", type=int, default=25)
    p_v1.add_argument("--overwrite", action="store_true")
    p_v1.set_defaults(func=cmd_v1)

    # v2 subcommand
    p_v2 = subparsers.add_parser("v2", help="Build backtest v2 report with configurable score column.")
    p_v2.add_argument("--snapshots", default="OUT/data/processed/decision_snapshots.parquet")
    p_v2.add_argument("--outcomes", default="OUT/data/processed/route_outcomes.parquet")
    p_v2.add_argument("--score-col", default="route_score_v2")
    p_v2.add_argument("--out-report", default="OUT/outputs/reports/backtest_v2.md")
    p_v2.add_argument("--out-deciles-csv", default="OUT/outputs/tables/backtest_v2_deciles.csv")
    p_v2.add_argument("--no-deciles-csv", action="store_true")
    p_v2.add_argument("--overwrite", action="store_true")
    p_v2.set_defaults(func=cmd_v2)

    # ml subcommand
    p_ml = subparsers.add_parser("ml", help="Build backtest report for ML predictions.")
    p_ml.add_argument("--predictions", default="OUT/data/processed/ml_predictions_v0.parquet")
    p_ml.add_argument("--score-col", default="route_score_ml_v0")
    p_ml.add_argument("--out-report", default="OUT/outputs/reports/backtest_ml_v0.md")
    p_ml.add_argument("--out-deciles-csv", default="OUT/outputs/tables/backtest_ml_v0_deciles.csv")
    p_ml.add_argument("--out-error-buckets-csv", default="OUT/outputs/tables/backtest_ml_v0_error_buckets.csv")
    p_ml.add_argument("--overwrite", action="store_true")
    p_ml.set_defaults(func=cmd_ml)

    # hybrid subcommand
    p_hybrid = subparsers.add_parser("hybrid", help="Build backtest report for Hybrid v1 with V2.2 comparison.")
    p_hybrid.add_argument("--predictions", default="OUT/data/processed/ml_predictions_v1_residual.parquet")
    p_hybrid.add_argument("--score-col", default="route_score_hybrid_v1")
    p_hybrid.add_argument("--out-report", default="OUT/outputs/reports/backtest_hybrid_v1.md")
    p_hybrid.add_argument("--out-deciles-csv", default="OUT/outputs/tables/backtest_hybrid_v1_deciles.csv")
    p_hybrid.add_argument("--out-error-buckets-csv", default="OUT/outputs/tables/backtest_hybrid_v1_error_buckets.csv")
    p_hybrid.add_argument("--overwrite", action="store_true")
    p_hybrid.set_defaults(func=cmd_hybrid)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
