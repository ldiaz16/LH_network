#!/usr/bin/env python3
"""Consolidated analysis scripts.

Subcommands:
  walkforward     - Walk-forward backtest comparing V2.2 vs Hybrid v1
  walkforward-v2  - Walk-forward backtest v2 with per-fold retrained Hybrid and production guardrails
  sensitivity     - Sensitivity checks for v1 thresholds
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ---------------------------------------------------------------------------
# Shared utilities
# ---------------------------------------------------------------------------

def _compute_hit_at_k(df: pd.DataFrame, score_col: str, k_pct: float) -> float:
    """Compute hit@k% on dataframe."""
    if len(df) == 0:
        return 0.0
    n_top = max(1, math.ceil(len(df) * k_pct))
    top_df = df.nlargest(n_top, score_col)
    return top_df["success_h2"].mean()


def _compute_decile_stats(df: pd.DataFrame, score_col: str) -> tuple[float, float, float]:
    """Compute decile 1, decile 10 success rates, and gradient."""
    if len(df) < 10:
        return 0.0, 0.0, 0.0
    df = df.copy()
    df["decile"] = pd.qcut(df[score_col], 10, labels=False, duplicates="drop") + 1
    decile_stats = df.groupby("decile")["success_h2"].mean()
    d1 = decile_stats.iloc[0] if len(decile_stats) > 0 else 0.0
    d10 = decile_stats.iloc[-1] if len(decile_stats) > 0 else 0.0
    gradient = d10 - d1
    return d1, d10, gradient


# ---------------------------------------------------------------------------
# Walkforward v1: V2.2 vs Hybrid v1
# ---------------------------------------------------------------------------

def _wf1_build_evaluation_df(
    con: duckdb.DuckDBPyConnection,
    snapshots_path: Path,
    outcomes_path: Path,
    hybrid_path: Path,
) -> pd.DataFrame:
    """Build evaluation dataframe joining all sources."""
    query = f"""
    WITH snap AS (
        SELECT carrier, orig, dest, launch_period, launch_period_id, route_score_v2_2
        FROM parquet_scan('{snapshots_path}')
        WHERE route_score_v2_2 IS NOT NULL
    ),
    out AS (
        SELECT carrier, orig, dest, launch_period, launch_period_id, success_h2, label_ok
        FROM parquet_scan('{outcomes_path}')
        WHERE label_ok = TRUE
    ),
    hyb AS (
        SELECT carrier, orig, dest, launch_period, launch_period_id,
               route_score_hybrid_v1, train_max_launch_period_id
        FROM parquet_scan('{hybrid_path}')
        WHERE route_score_hybrid_v1 IS NOT NULL
    )
    SELECT
        snap.carrier, snap.orig, snap.dest, snap.launch_period, snap.launch_period_id,
        snap.launch_period_id // 4 AS launch_year,
        snap.carrier || '|' || snap.orig || '|' || snap.dest || '|' || snap.launch_period AS launch_key,
        snap.route_score_v2_2,
        hyb.route_score_hybrid_v1,
        hyb.train_max_launch_period_id,
        out.success_h2
    FROM snap
    JOIN out
        ON UPPER(TRIM(snap.carrier)) = UPPER(TRIM(out.carrier))
       AND UPPER(TRIM(snap.orig)) = UPPER(TRIM(out.orig))
       AND UPPER(TRIM(snap.dest)) = UPPER(TRIM(out.dest))
       AND snap.launch_period = out.launch_period
    JOIN hyb
        ON UPPER(TRIM(snap.carrier)) = UPPER(TRIM(hyb.carrier))
       AND UPPER(TRIM(snap.orig)) = UPPER(TRIM(hyb.orig))
       AND UPPER(TRIM(snap.dest)) = UPPER(TRIM(hyb.dest))
       AND snap.launch_period = hyb.launch_period
    WHERE out.label_ok = TRUE
      AND snap.route_score_v2_2 IS NOT NULL
      AND hyb.route_score_hybrid_v1 IS NOT NULL
    """
    return con.execute(query).df()


def _wf1_compute_fold_metrics(df: pd.DataFrame, score_col: str, model_name: str, fold_name: str, test_year: int) -> dict:
    n_rows = len(df)
    n_launches = df["launch_key"].nunique()
    baseline_success = df["success_h2"].mean()

    hit10 = _compute_hit_at_k(df, score_col, 0.10)
    hit20 = _compute_hit_at_k(df, score_col, 0.20)
    d1, d10, gradient = _compute_decile_stats(df, score_col)

    return {
        "fold": fold_name,
        "test_year": test_year,
        "model": model_name,
        "n_rows": n_rows,
        "n_launches": n_launches,
        "baseline_success": baseline_success,
        "hit10": hit10,
        "hit20": hit20,
        "decile1": d1,
        "decile10": d10,
        "gradient": gradient,
    }


def cmd_walkforward(args: argparse.Namespace) -> int:
    snapshots_path = Path(args.snapshots)
    outcomes_path = Path(args.outcomes)
    hybrid_path = Path(args.hybrid)
    out_report = Path(args.out_report)
    out_folds_csv = Path(args.out_folds_csv)
    out_summary_csv = Path(args.out_summary_csv)
    test_years = [int(y.strip()) for y in args.years.split(",")]
    min_rows = args.min_rows

    for p in [snapshots_path, outcomes_path, hybrid_path]:
        if not p.exists():
            raise SystemExit(f"Missing input: {p}")

    if not args.overwrite:
        for p in [out_report, out_folds_csv, out_summary_csv]:
            if p.exists():
                raise SystemExit(f"Output exists: {p}. Use --overwrite to replace.")

    for p in [out_report, out_folds_csv, out_summary_csv]:
        p.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(":memory:")
    eval_df = _wf1_build_evaluation_df(con, snapshots_path, outcomes_path, hybrid_path)
    print(f"Loaded {len(eval_df):,} evaluation rows (label_ok=TRUE, both scores non-null)")

    if len(eval_df) == 0:
        raise SystemExit("No data to evaluate after joining and filtering.")

    train_max = eval_df["train_max_launch_period_id"].iloc[0] if "train_max_launch_period_id" in eval_df.columns else None
    train_max_year = train_max // 4 if train_max else None
    total_launches = eval_df["launch_key"].nunique()
    overall_baseline = eval_df["success_h2"].mean()

    print(f"Total launches: {total_launches:,}")
    print(f"Overall baseline success: {overall_baseline:.3f}")

    fold_results = []
    years_processed = []

    for test_year in test_years:
        fold_name = f"Fold {test_year}" if test_year < 2025 else "Fold 2025H1"
        year_df = eval_df[eval_df["launch_year"] == test_year]

        if len(year_df) < min_rows:
            print(f"Skipping {fold_name}: only {len(year_df)} rows (< {min_rows})")
            continue

        years_processed.append(test_year)
        print(f"Processing {fold_name}: {len(year_df):,} rows")

        fold_results.append(_wf1_compute_fold_metrics(year_df, "route_score_v2_2", "v2_2", fold_name, test_year))
        fold_results.append(_wf1_compute_fold_metrics(year_df, "route_score_hybrid_v1", "hybrid_v1", fold_name, test_year))

    if not fold_results:
        raise SystemExit("No folds had sufficient data.")

    folds_df = pd.DataFrame(fold_results)

    delta_rows = []
    for test_year in years_processed:
        fold_name = f"Fold {test_year}" if test_year < 2025 else "Fold 2025H1"
        v22_row = folds_df[(folds_df["test_year"] == test_year) & (folds_df["model"] == "v2_2")].iloc[0]
        hyb_row = folds_df[(folds_df["test_year"] == test_year) & (folds_df["model"] == "hybrid_v1")].iloc[0]

        delta_rows.append({
            "fold": fold_name,
            "test_year": test_year,
            "model": "delta_hybrid_minus_v22",
            "n_rows": v22_row["n_rows"],
            "n_launches": v22_row["n_launches"],
            "baseline_success": v22_row["baseline_success"],
            "hit10": hyb_row["hit10"] - v22_row["hit10"],
            "hit20": hyb_row["hit20"] - v22_row["hit20"],
            "decile1": hyb_row["decile1"] - v22_row["decile1"],
            "decile10": hyb_row["decile10"] - v22_row["decile10"],
            "gradient": hyb_row["gradient"] - v22_row["gradient"],
        })

    summary_rows = []
    for model in ["v2_2", "hybrid_v1"]:
        model_df = folds_df[folds_df["model"] == model]
        summary_rows.append({
            "model": model,
            "n_folds": len(model_df),
            "mean_baseline": model_df["baseline_success"].mean(),
            "mean_hit10": model_df["hit10"].mean(),
            "min_hit10": model_df["hit10"].min(),
            "max_hit10": model_df["hit10"].max(),
            "mean_hit20": model_df["hit20"].mean(),
            "mean_gradient": model_df["gradient"].mean(),
            "min_gradient": model_df["gradient"].min(),
            "max_gradient": model_df["gradient"].max(),
        })

    delta_df = pd.DataFrame(delta_rows)
    summary_rows.append({
        "model": "delta_hybrid_minus_v22",
        "n_folds": len(delta_df),
        "mean_baseline": 0.0,
        "mean_hit10": delta_df["hit10"].mean(),
        "min_hit10": delta_df["hit10"].min(),
        "max_hit10": delta_df["hit10"].max(),
        "mean_hit20": delta_df["hit20"].mean(),
        "mean_gradient": delta_df["gradient"].mean(),
        "min_gradient": delta_df["gradient"].min(),
        "max_gradient": delta_df["gradient"].max(),
    })

    summary_df = pd.DataFrame(summary_rows)

    # Build markdown report
    report_lines = [
        f"# Walk-forward Backtest: V2.2 vs Hybrid v1 - {date.today()}",
        "",
        "## Configuration",
        f"- Test years: {', '.join(str(y) for y in test_years)}",
        f"- Min rows per fold: {min_rows}",
        f"- Hybrid train_max_launch_period_id: {train_max}",
        "",
        "## Data Summary",
        f"- Total evaluation rows: {len(eval_df):,}",
        f"- Total distinct launches: {total_launches:,}",
        f"- Overall baseline success rate: {overall_baseline:.3f}",
        "",
        "## Fold-level Results",
        "",
        "| Fold | Year | Model | n_rows | n_launches | baseline | hit@10% | hit@20% | decile1 | decile10 | gradient |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    for _, row in folds_df.iterrows():
        report_lines.append(
            f"| {row['fold']} | {row['test_year']} | {row['model']} | "
            f"{row['n_rows']} | {row['n_launches']} | {row['baseline_success']:.3f} | "
            f"{row['hit10']:.3f} | {row['hit20']:.3f} | "
            f"{row['decile1']:.3f} | {row['decile10']:.3f} | {row['gradient']:.3f} |"
        )

    report_lines.extend([
        "",
        "## Deltas (Hybrid v1 minus V2.2)",
        "",
        "| Fold | Year | Δhit@10% | Δhit@20% | Δgradient |",
        "| --- | --- | --- | --- | --- |",
    ])

    for _, row in delta_df.iterrows():
        report_lines.append(
            f"| {row['fold']} | {row['test_year']} | {row['hit10']:+.3f} | {row['hit20']:+.3f} | {row['gradient']:+.3f} |"
        )

    report_lines.extend([
        "",
        "## Summary Statistics",
        "",
        "| Model | n_folds | mean_baseline | mean_hit@10% | mean_gradient |",
        "| --- | --- | --- | --- | --- |",
    ])

    for _, row in summary_df.iterrows():
        baseline_str = f"{row['mean_baseline']:.3f}" if row['model'] != "delta_hybrid_minus_v22" else "-"
        report_lines.append(
            f"| {row['model']} | {row['n_folds']} | {baseline_str} | {row['mean_hit10']:.3f} | {row['mean_gradient']:.3f} |"
        )

    out_report.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"Wrote {out_report}")

    folds_df.to_csv(out_folds_csv, index=False)
    print(f"Wrote {out_folds_csv}")

    summary_df.to_csv(out_summary_csv, index=False)
    print(f"Wrote {out_summary_csv}")

    return 0


# ---------------------------------------------------------------------------
# Walkforward v2: Per-fold retrained Hybrid with production guardrails
# ---------------------------------------------------------------------------

WF2_NUMERIC_FEATURES = [
    "route_score_v2_2",
    "market_num_carriers_t4q",
    "market_top_carrier_share_t4q",
    "market_pax_std_t4q",
    "orig_intl_dep_t4q",
    "dest_intl_dep_t4q",
    "alliance_support_score",
    "presence_effective",
    "demand_headroom_base",
]

WF2_BINARY_FEATURES = [
    "disruptor_flag",
]

WF2_CATEGORICAL_FEATURES = [
    "carrier_alliance",
    "decision_lag_q",
]

WF2_AUDIT_COLUMNS = [
    "carrier", "orig", "dest", "launch_period", "launch_period_id",
    "decision_lag_q", "decision_period_id",
    "success_h2", "label_tier",
    "route_score_v2_2",
    "residual_pred",
    "route_score_hybrid",
    "alliance_support_score",
    "presence_effective",
    "market_num_carriers_t4q",
    "market_top_carrier_share_t4q",
    "disruptor_flag",
    "demand_headroom_base",
    "orig_intl_dep_t4q",
    "dest_intl_dep_t4q",
]


def _wf2_build_eval_base(
    con: duckdb.DuckDBPyConnection,
    snapshots_path: Path,
    outcomes_path: Path,
) -> pd.DataFrame:
    query = f"""
    SELECT
        s.carrier, s.orig, s.dest, s.launch_period, s.launch_period_id,
        s.launch_period_id // 4 AS launch_year,
        s.decision_lag_q, s.decision_period_id,
        s.carrier || '|' || s.orig || '|' || s.dest || '|' || s.launch_period AS launch_key,
        o.success_h2, o.label_tier,
        COALESCE(s.route_score_v2_2, 0) AS route_score_v2_2,
        COALESCE(s.market_num_carriers_t4q, 0) AS market_num_carriers_t4q,
        COALESCE(s.market_top_carrier_share_t4q, 0) AS market_top_carrier_share_t4q,
        COALESCE(s.market_pax_std_t4q, 0) AS market_pax_std_t4q,
        COALESCE(s.orig_intl_dep_t4q, 0) AS orig_intl_dep_t4q,
        COALESCE(s.dest_intl_dep_t4q, 0) AS dest_intl_dep_t4q,
        COALESCE(s.alliance_support_score, 0) AS alliance_support_score,
        COALESCE(s.presence_effective, 0) AS presence_effective,
        COALESCE(s.demand_headroom_base, 0) AS demand_headroom_base,
        CASE WHEN s.disruptor_flag THEN 1 ELSE 0 END AS disruptor_flag,
        COALESCE(s.carrier_alliance, 'NONE') AS carrier_alliance,
        CAST(s.decision_lag_q AS VARCHAR) AS decision_lag_q_str
    FROM parquet_scan('{snapshots_path}') s
    JOIN parquet_scan('{outcomes_path}') o
        ON UPPER(TRIM(s.carrier)) = UPPER(TRIM(o.carrier))
       AND UPPER(TRIM(s.orig)) = UPPER(TRIM(o.orig))
       AND UPPER(TRIM(s.dest)) = UPPER(TRIM(o.dest))
       AND s.launch_period = o.launch_period
    WHERE o.label_ok = TRUE
      AND s.route_score_v2_2 IS NOT NULL
      AND o.success_h2 IS NOT NULL
    """
    return con.execute(query).df()


def _wf2_train_residual_model(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    numeric_cols: list[str],
    binary_cols: list[str],
    categorical_cols: list[str],
) -> Pipeline:
    transformers = []
    if numeric_cols:
        transformers.append(("num", StandardScaler(), numeric_cols))
    if binary_cols:
        transformers.append(("bin", "passthrough", binary_cols))
    if categorical_cols:
        transformers.append((
            "cat",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            categorical_cols,
        ))

    preprocessor = ColumnTransformer(transformers, remainder="drop")
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", GradientBoostingRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.8,
            random_state=42,
        )),
    ])

    X_train = train_df[feature_cols]
    y_residual = train_df["success_h2"].astype(float) - train_df["route_score_v2_2"]
    pipeline.fit(X_train, y_residual)
    return pipeline


def _wf2_compute_snapshot_metrics(df: pd.DataFrame, score_col: str) -> dict:
    n_rows = len(df)
    n_launches = df["launch_key"].nunique()
    baseline = df["success_h2"].mean()
    hit10 = _compute_hit_at_k(df, score_col, 0.10)
    hit20 = _compute_hit_at_k(df, score_col, 0.20)
    d1, d10, gradient = _compute_decile_stats(df, score_col)
    return {
        "n_rows": n_rows,
        "n_launches": n_launches,
        "baseline": baseline,
        "hit10": hit10,
        "hit20": hit20,
        "d1": d1,
        "d10": d10,
        "gradient": gradient,
    }


def _wf2_compute_launch_metrics(df: pd.DataFrame, score_col: str) -> dict:
    launch_df = df.groupby("launch_key").agg(
        success_h2=("success_h2", "first"),
        score=(score_col, "max"),
    ).reset_index()

    if len(launch_df) == 0:
        return {"n_launches": 0, "baseline": 0.0, "hit10": 0.0, "hit20": 0.0, "d1": 0.0, "d10": 0.0, "gradient": 0.0}

    baseline = launch_df["success_h2"].mean()
    hit10 = _compute_hit_at_k(launch_df, "score", 0.10)
    hit20 = _compute_hit_at_k(launch_df, "score", 0.20)
    d1, d10, gradient = _compute_decile_stats(launch_df, "score")
    return {"n_launches": len(launch_df), "baseline": baseline, "hit10": hit10, "hit20": hit20, "d1": d1, "d10": d10, "gradient": gradient}


def _wf2_compute_quantile_audit_flags(test_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    result_df = test_df.copy()
    result_df["audit_fp_risk"] = False
    result_df["audit_fn_risk"] = False

    if len(test_df) < 20:
        return result_df, {
            "fp_risk_n": 0, "fp_risk_success_rate": None,
            "fn_risk_n": 0, "fn_risk_success_rate": None,
            "unflagged_success_rate": test_df["success_h2"].mean() if len(test_df) > 0 else None,
        }

    p90_score = test_df["route_score_v2_2"].quantile(0.90)
    p10_score = test_df["route_score_v2_2"].quantile(0.10)
    p90_resid = test_df["residual_pred"].quantile(0.90)
    p10_resid = test_df["residual_pred"].quantile(0.10)

    result_df["audit_fp_risk"] = (result_df["route_score_v2_2"] >= p90_score) & (result_df["residual_pred"] <= p10_resid)
    result_df["audit_fn_risk"] = (result_df["route_score_v2_2"] <= p10_score) & (result_df["residual_pred"] >= p90_resid)

    fp_flagged = result_df[result_df["audit_fp_risk"]]
    fn_flagged = result_df[result_df["audit_fn_risk"]]
    unflagged = result_df[~result_df["audit_fp_risk"] & ~result_df["audit_fn_risk"]]

    return result_df, {
        "fp_risk_n": len(fp_flagged),
        "fp_risk_success_rate": fp_flagged["success_h2"].mean() if len(fp_flagged) > 0 else None,
        "fn_risk_n": len(fn_flagged),
        "fn_risk_success_rate": fn_flagged["success_h2"].mean() if len(fn_flagged) > 0 else None,
        "unflagged_success_rate": unflagged["success_h2"].mean() if len(unflagged) > 0 else None,
    }


def _wf2_write_audit_csv(
    test_df: pd.DataFrame,
    flag_col: str,
    sort_col: str,
    ascending: bool,
    limit: int,
    out_path: Path,
) -> int:
    flagged = test_df[test_df[flag_col]].copy()
    if len(flagged) == 0:
        return 0

    flagged = flagged.sort_values(sort_col, ascending=ascending).head(limit)
    available_cols = [c for c in WF2_AUDIT_COLUMNS if c in flagged.columns]
    flagged[available_cols].to_csv(out_path, index=False)
    return len(flagged)


def cmd_walkforward_v2(args: argparse.Namespace) -> int:
    snapshots_path = Path(args.snapshots)
    outcomes_path = Path(args.outcomes)
    out_report = Path(args.out_report)
    out_folds_csv = Path(args.out_folds_csv)
    out_summary_csv = Path(args.out_summary_csv)
    audit_out_dir = Path(args.audit_out_dir)
    test_years = [int(y.strip()) for y in args.years.split(",")]
    min_rows = args.min_rows
    min_launches = args.min_launches
    alpha_user = args.alpha
    min_train_rows = args.min_train_rows
    min_train_launches = args.min_train_launches
    shrink_rows = args.shrink_rows
    audit_limit = args.audit_limit
    write_audit_csv = not args.no_audit_csv

    for p in [snapshots_path, outcomes_path]:
        if not p.exists():
            raise SystemExit(f"Missing input: {p}")

    if not args.overwrite:
        for p in [out_report, out_folds_csv, out_summary_csv]:
            if p.exists():
                raise SystemExit(f"Output exists: {p}. Use --overwrite to replace.")

    for p in [out_report, out_folds_csv, out_summary_csv]:
        p.parent.mkdir(parents=True, exist_ok=True)
    audit_out_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(":memory:")
    eval_df = _wf2_build_eval_base(con, snapshots_path, outcomes_path)
    print(f"Loaded {len(eval_df):,} evaluation rows (label_ok=TRUE, v2_2 not null)")

    if len(eval_df) == 0:
        raise SystemExit("No data to evaluate.")

    all_features = WF2_NUMERIC_FEATURES + WF2_BINARY_FEATURES + ["carrier_alliance", "decision_lag_q_str"]
    feature_cols = [c for c in all_features if c in eval_df.columns]
    numeric_cols = [c for c in WF2_NUMERIC_FEATURES if c in eval_df.columns]
    binary_cols = [c for c in WF2_BINARY_FEATURES if c in eval_df.columns]
    categorical_cols = [c for c in ["carrier_alliance", "decision_lag_q_str"] if c in eval_df.columns]

    total_launches = eval_df["launch_key"].nunique()
    overall_baseline = eval_df["success_h2"].mean()
    print(f"Total launches: {total_launches:,}, Overall baseline: {overall_baseline:.3f}")

    fold_results = []
    years_processed = []
    audit_files_written = []

    for test_year in test_years:
        train_year_max = test_year - 1
        train_df = eval_df[eval_df["launch_year"] <= train_year_max].copy()
        test_df = eval_df[eval_df["launch_year"] == test_year].copy()

        n_train_rows = len(train_df)
        n_train_launches = train_df["launch_key"].nunique()
        n_test = len(test_df)
        n_test_launches = test_df["launch_key"].nunique()

        if n_test < min_rows or n_test_launches < min_launches or n_train_rows < 30:
            print(f"Skipping {test_year}: insufficient data")
            continue

        print(f"\n=== Fold {test_year} ===")
        print(f"  Train: {n_train_rows:,} rows, {n_train_launches} launches")
        print(f"  Test: {n_test:,} rows, {n_test_launches} launches")

        years_processed.append(test_year)

        hybrid_active = (n_train_rows >= min_train_rows) and (n_train_launches >= min_train_launches)
        shrink_factor = min(1.0, n_train_rows / shrink_rows) if shrink_rows > 0 else 1.0
        alpha_eff = alpha_user * shrink_factor if hybrid_active else 0.0

        print(f"  Hybrid active: {hybrid_active} (alpha_eff={alpha_eff:.3f})")

        pipeline = _wf2_train_residual_model(train_df, feature_cols, numeric_cols, binary_cols, categorical_cols)
        test_df["residual_pred"] = pipeline.predict(test_df[feature_cols])

        if hybrid_active:
            test_df["route_score_hybrid"] = np.clip(
                test_df["route_score_v2_2"] + alpha_eff * test_df["residual_pred"], 0.0, 1.0
            )
        else:
            test_df["route_score_hybrid"] = test_df["route_score_v2_2"]

        v2_snap = _wf2_compute_snapshot_metrics(test_df, "route_score_v2_2")
        hy_snap = _wf2_compute_snapshot_metrics(test_df, "route_score_hybrid")
        v2_launch = _wf2_compute_launch_metrics(test_df, "route_score_v2_2")
        hy_launch = _wf2_compute_launch_metrics(test_df, "route_score_hybrid")

        test_df_flagged, audit_stats = _wf2_compute_quantile_audit_flags(test_df)

        if write_audit_csv:
            if audit_stats["fp_risk_n"] > 0:
                fp_csv_path = audit_out_dir / f"walkforward_v2_audit_fp_{test_year}.csv"
                _wf2_write_audit_csv(test_df_flagged, "audit_fp_risk", "route_score_v2_2", False, audit_limit, fp_csv_path)
                audit_files_written.append(str(fp_csv_path))
            if audit_stats["fn_risk_n"] > 0:
                fn_csv_path = audit_out_dir / f"walkforward_v2_audit_fn_{test_year}.csv"
                _wf2_write_audit_csv(test_df_flagged, "audit_fn_risk", "route_score_v2_2", True, audit_limit, fn_csv_path)
                audit_files_written.append(str(fn_csv_path))

        fold_results.append({
            "fold_test_year": test_year,
            "train_year_max": train_year_max,
            "n_train_rows": n_train_rows,
            "n_train_launches": n_train_launches,
            "n_rows_test": n_test,
            "n_launches_test": n_test_launches,
            "baseline_success_test": test_df["success_h2"].mean(),
            "hybrid_active": hybrid_active,
            "alpha_eff": alpha_eff,
            "v2_hit10_snap": v2_snap["hit10"],
            "v2_grad_snap": v2_snap["gradient"],
            "hy_hit10_snap": hy_snap["hit10"],
            "hy_grad_snap": hy_snap["gradient"],
            "d_hit10_snap": hy_snap["hit10"] - v2_snap["hit10"],
            "d_grad_snap": hy_snap["gradient"] - v2_snap["gradient"],
            "v2_hit10_launch": v2_launch["hit10"],
            "v2_grad_launch": v2_launch["gradient"],
            "hy_hit10_launch": hy_launch["hit10"],
            "hy_grad_launch": hy_launch["gradient"],
            "d_hit10_launch": hy_launch["hit10"] - v2_launch["hit10"],
            "d_grad_launch": hy_launch["gradient"] - v2_launch["gradient"],
            "fp_risk_n": audit_stats["fp_risk_n"],
            "fn_risk_n": audit_stats["fn_risk_n"],
        })

        print(f"  V2.2 snap: hit10={v2_snap['hit10']:.3f}, grad={v2_snap['gradient']:.3f}")
        print(f"  Hybrid snap: hit10={hy_snap['hit10']:.3f}, grad={hy_snap['gradient']:.3f}")

    if not fold_results:
        raise SystemExit("No folds had sufficient data.")

    folds_df = pd.DataFrame(fold_results)

    summary_rows = [
        {"model": "v2_2", "level": "snapshot", "mean_hit10": folds_df["v2_hit10_snap"].mean(), "mean_gradient": folds_df["v2_grad_snap"].mean()},
        {"model": "hybrid", "level": "snapshot", "mean_hit10": folds_df["hy_hit10_snap"].mean(), "mean_gradient": folds_df["hy_grad_snap"].mean()},
        {"model": "delta", "level": "snapshot", "mean_hit10": folds_df["d_hit10_snap"].mean(), "mean_gradient": folds_df["d_grad_snap"].mean()},
        {"model": "v2_2", "level": "launch", "mean_hit10": folds_df["v2_hit10_launch"].mean(), "mean_gradient": folds_df["v2_grad_launch"].mean()},
        {"model": "hybrid", "level": "launch", "mean_hit10": folds_df["hy_hit10_launch"].mean(), "mean_gradient": folds_df["hy_grad_launch"].mean()},
        {"model": "delta", "level": "launch", "mean_hit10": folds_df["d_hit10_launch"].mean(), "mean_gradient": folds_df["d_grad_launch"].mean()},
    ]
    summary_df = pd.DataFrame(summary_rows)

    # Build markdown report
    report_lines = [
        f"# Walk-forward Backtest v2: V2.2 vs Hybrid (Production) - {date.today()}",
        "",
        "## Configuration",
        f"- Test years: {', '.join(str(y) for y in test_years)}",
        f"- Alpha: {alpha_user}, Min train rows: {min_train_rows}, Shrink rows: {shrink_rows}",
        "",
        "## Fold Results (Snapshot)",
        "",
        "| Year | hybrid | n_rows | V2.2 hit10 | Hy hit10 | Δhit10 | V2.2 grad | Hy grad | Δgrad |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    for _, row in folds_df.iterrows():
        report_lines.append(
            f"| {int(row['fold_test_year'])} | {'Y' if row['hybrid_active'] else 'N'} | "
            f"{int(row['n_rows_test'])} | {row['v2_hit10_snap']:.3f} | {row['hy_hit10_snap']:.3f} | "
            f"{row['d_hit10_snap']:+.3f} | {row['v2_grad_snap']:.3f} | {row['hy_grad_snap']:.3f} | {row['d_grad_snap']:+.3f} |"
        )

    report_lines.extend([
        "",
        "## Summary",
        "",
        "| Model | Level | Mean hit@10% | Mean Gradient |",
        "| --- | --- | --- | --- |",
    ])

    for _, row in summary_df.iterrows():
        report_lines.append(f"| {row['model']} | {row['level']} | {row['mean_hit10']:.3f} | {row['mean_gradient']:.3f} |")

    out_report.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"\nWrote {out_report}")

    folds_df.to_csv(out_folds_csv, index=False)
    print(f"Wrote {out_folds_csv}")

    summary_df.to_csv(out_summary_csv, index=False)
    print(f"Wrote {out_summary_csv}")

    return 0


# ---------------------------------------------------------------------------
# Sensitivity analysis
# ---------------------------------------------------------------------------

def _sensitivity_load_config(path: Path) -> dict[str, int | str]:
    if not path.exists():
        raise SystemExit(f"Missing config: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise SystemExit("Config JSON must be an object.")
    required = ["min_dep", "min_pax", "label_ok_h2_min", "label_ok_lf_min", "label_tier_a_h2", "label_tier_a_lf"]
    missing = [key for key in required if key not in data]
    if missing:
        raise SystemExit(f"Config missing keys: {', '.join(missing)}")
    return data


def _sensitivity_config_hash(config: dict[str, int | str]) -> str:
    payload = json.dumps(config, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def _sensitivity_compute_metrics(con: duckdb.DuckDBPyConnection, snapshots_path: Path, outcomes_path: Path) -> dict:
    base_query = f"""
        WITH bt AS (
          SELECT s.route_score_v1, o.success_h2
          FROM parquet_scan('{snapshots_path.as_posix()}') s
          JOIN parquet_scan('{outcomes_path.as_posix()}') o
            ON o.carrier = s.carrier AND o.orig = s.orig AND o.dest = s.dest AND o.launch_period = s.launch_period
          WHERE o.label_ok = TRUE
        ),
        ranked AS (
          SELECT *, NTILE(10) OVER (ORDER BY route_score_v1) AS decile, PERCENT_RANK() OVER (ORDER BY route_score_v1) AS p
          FROM bt
        )
        SELECT
          COUNT(*) AS n,
          AVG(CASE WHEN success_h2 THEN 1 ELSE 0 END) AS success_rate,
          AVG(CASE WHEN p >= 0.90 THEN CAST(success_h2 AS DOUBLE) ELSE NULL END) AS hit_at_10,
          AVG(CASE WHEN p >= 0.80 THEN CAST(success_h2 AS DOUBLE) ELSE NULL END) AS hit_at_20,
          AVG(CASE WHEN decile = 1 THEN CAST(success_h2 AS DOUBLE) ELSE NULL END) AS decile1,
          AVG(CASE WHEN decile = 10 THEN CAST(success_h2 AS DOUBLE) ELSE NULL END) AS decile10
        FROM ranked
    """.strip()
    row = con.execute(base_query).fetchone()
    label_ok_count = con.execute(f"SELECT COUNT(*) FROM parquet_scan('{outcomes_path.as_posix()}') WHERE label_ok").fetchone()[0]
    decile1 = row[4]
    decile10 = row[5]
    gradient = (decile10 - decile1) if decile1 is not None and decile10 is not None else None
    return {
        "snapshot_n": row[0],
        "label_ok_count": label_ok_count,
        "success_rate": row[1],
        "hit_at_10": row[2],
        "hit_at_20": row[3],
        "decile1": decile1,
        "decile10": decile10,
        "gradient": gradient,
    }


def cmd_sensitivity(args: argparse.Namespace) -> int:
    config_path = Path(args.config)
    base_config = _sensitivity_load_config(config_path)

    scenarios = [
        ("base", {}),
        ("min_pax_800", {"min_pax": 800}),
        ("min_pax_1200", {"min_pax": 1200}),
        ("min_dep_8", {"min_dep": 8}),
        ("min_dep_16", {"min_dep": 16}),
        ("label_ok_6_4", {"label_ok_h2_min": 6, "label_ok_lf_min": 4}),
    ]

    out_dir = Path(args.out_dir)
    outcomes_dir = out_dir / "data"
    reports_dir = out_dir / "reports"
    tables_dir = out_dir / "tables"
    outcomes_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(database=":memory:")
    results: list[dict[str, object]] = []

    for name, overrides in scenarios:
        config = dict(base_config)
        config.update(overrides)
        config_hash = _sensitivity_config_hash(config)

        outcomes_parquet = outcomes_dir / f"route_outcomes_{name}.parquet"
        outcomes_csv = tables_dir / f"route_outcomes_{name}.csv"
        build_cmd = [
            args.python,
            "MACHINE/build_route_outcomes.py",
            "--facts", str(args.facts),
            "--launches", str(args.launches),
            "--out-parquet", str(outcomes_parquet),
            "--out-csv", str(outcomes_csv),
            "--min-dep", str(config["min_dep"]),
            "--min-pax", str(config["min_pax"]),
            "--label-ok-h2-min", str(config["label_ok_h2_min"]),
            "--label-ok-lf-min", str(config["label_ok_lf_min"]),
            "--label-tier-a-h2", str(config["label_tier_a_h2"]),
            "--label-tier-a-lf", str(config["label_tier_a_lf"]),
            "--overwrite",
        ]
        print(f"\n==> Building outcomes for {name}")
        subprocess.run(build_cmd, check=True)

        metrics = _sensitivity_compute_metrics(con, Path(args.snapshots), outcomes_parquet)
        results.append({
            "scenario": name,
            "config_hash": config_hash,
            "min_dep": int(config["min_dep"]),
            "min_pax": int(config["min_pax"]),
            "label_ok_h2_min": int(config["label_ok_h2_min"]),
            "label_ok_lf_min": int(config["label_ok_lf_min"]),
            "label_ok_count": metrics["label_ok_count"],
            "snapshot_n": metrics["snapshot_n"],
            "success_rate": metrics["success_rate"],
            "hit_at_10": metrics["hit_at_10"],
            "hit_at_20": metrics["hit_at_20"],
            "decile1": metrics["decile1"],
            "decile10": metrics["decile10"],
            "gradient": metrics["gradient"],
        })

    # Write CSV
    csv_path = tables_dir / "sensitivity_v1.csv"
    headers = [
        "scenario", "config_hash", "min_dep", "min_pax", "label_ok_h2_min", "label_ok_lf_min",
        "label_ok_count", "snapshot_n", "success_rate", "hit_at_10", "hit_at_20", "decile1", "decile10", "gradient",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        f.write(",".join(headers) + "\n")
        for row in results:
            f.write(",".join(str(row.get(h, "")) for h in headers) + "\n")

    # Write markdown summary
    report_path = reports_dir / "sensitivity_v1.md"
    lines = [
        "# Sensitivity v1",
        "",
        "## Scenarios",
        "| scenario | min_dep | min_pax | label_ok_h2_min | label_ok_lf_min | label_ok_count | hit@10 | decile1 | decile10 | gradient |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in results:
        lines.append(
            "| {scenario} | {min_dep} | {min_pax} | {label_ok_h2_min} | {label_ok_lf_min} | "
            "{label_ok_count} | {hit_at_10:.3f} | {decile1:.3f} | {decile10:.3f} | {gradient:.3f} |".format(
                scenario=row["scenario"],
                min_dep=row["min_dep"],
                min_pax=row["min_pax"],
                label_ok_h2_min=row["label_ok_h2_min"],
                label_ok_lf_min=row["label_ok_lf_min"],
                label_ok_count=row["label_ok_count"],
                hit_at_10=row["hit_at_10"] or 0.0,
                decile1=row["decile1"] or 0.0,
                decile10=row["decile10"] or 0.0,
                gradient=row["gradient"] or 0.0,
            )
        )

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nWrote {csv_path}")
    print(f"Wrote {report_path}")
    return 0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Consolidated analysis scripts.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Walkforward v1 subcommand
    sp_wf1 = subparsers.add_parser("walkforward", help="Walk-forward backtest comparing V2.2 vs Hybrid v1.")
    sp_wf1.add_argument("--snapshots", default="OUT/data/processed/decision_snapshots.parquet", help="Decision snapshots parquet.")
    sp_wf1.add_argument("--outcomes", default="OUT/data/processed/route_outcomes.parquet", help="Route outcomes parquet.")
    sp_wf1.add_argument("--hybrid", default="OUT/data/processed/ml_predictions_v1_residual.parquet", help="Hybrid v1 predictions parquet.")
    sp_wf1.add_argument("--out-report", default="OUT/outputs/reports/walkforward_v2_vs_hybrid.md", help="Output markdown report.")
    sp_wf1.add_argument("--out-folds-csv", default="OUT/outputs/tables/walkforward_v2_vs_hybrid_folds.csv", help="Output folds CSV.")
    sp_wf1.add_argument("--out-summary-csv", default="OUT/outputs/tables/walkforward_v2_vs_hybrid_summary.csv", help="Output summary CSV.")
    sp_wf1.add_argument("--years", default="2022,2023,2024,2025", help="Comma-separated test years.")
    sp_wf1.add_argument("--min-rows", type=int, default=30, help="Minimum rows per fold.")
    sp_wf1.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs.")
    sp_wf1.set_defaults(func=cmd_walkforward)

    # Walkforward v2 subcommand
    sp_wf2 = subparsers.add_parser("walkforward-v2", help="Walk-forward backtest v2 with per-fold retrained Hybrid.")
    sp_wf2.add_argument("--snapshots", default="OUT/data/processed/decision_snapshots.parquet", help="Decision snapshots parquet.")
    sp_wf2.add_argument("--outcomes", default="OUT/data/processed/route_outcomes.parquet", help="Route outcomes parquet.")
    sp_wf2.add_argument("--out-report", default="OUT/outputs/reports/walkforward_v2_vs_hybrid_v2.md", help="Output markdown report.")
    sp_wf2.add_argument("--out-folds-csv", default="OUT/outputs/tables/walkforward_v2_vs_hybrid_v2_folds.csv", help="Output folds CSV.")
    sp_wf2.add_argument("--out-summary-csv", default="OUT/outputs/tables/walkforward_v2_vs_hybrid_v2_summary.csv", help="Output summary CSV.")
    sp_wf2.add_argument("--years", default="2022,2023,2024,2025", help="Comma-separated test years.")
    sp_wf2.add_argument("--min-rows", type=int, default=50, help="Minimum test rows per fold.")
    sp_wf2.add_argument("--min-launches", type=int, default=10, help="Minimum test launches per fold.")
    sp_wf2.add_argument("--alpha", type=float, default=0.5, help="Residual mixing coefficient.")
    sp_wf2.add_argument("--min-train-rows", type=int, default=200, help="Minimum train rows for Hybrid activation.")
    sp_wf2.add_argument("--min-train-launches", type=int, default=50, help="Minimum train launches for Hybrid activation.")
    sp_wf2.add_argument("--shrink-rows", type=int, default=300, help="Train rows threshold for full alpha.")
    sp_wf2.add_argument("--audit-limit", type=int, default=25, help="Max rows per audit queue CSV.")
    sp_wf2.add_argument("--audit-out-dir", default="OUT/outputs/tables", help="Directory for audit CSV outputs.")
    sp_wf2.add_argument("--no-audit-csv", action="store_true", help="Disable writing audit queue CSVs.")
    sp_wf2.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs.")
    sp_wf2.set_defaults(func=cmd_walkforward_v2)

    # Sensitivity subcommand
    sp_sens = subparsers.add_parser("sensitivity", help="Sensitivity checks for v1 thresholds.")
    sp_sens.add_argument("--config", default="IN/Information/v1_config.json", help="Base config JSON path.")
    sp_sens.add_argument("--facts", default="OUT/data/processed/route_quarter_facts.parquet", help="Route-quarter facts parquet path.")
    sp_sens.add_argument("--launches", default="OUT/data/processed/route_launch_events.parquet", help="Route launch events parquet path.")
    sp_sens.add_argument("--snapshots", default="OUT/data/processed/decision_snapshots.parquet", help="Decision snapshots parquet path.")
    sp_sens.add_argument("--out-dir", default="OUT/outputs/sensitivity", help="Output directory for sensitivity reports.")
    sp_sens.add_argument("--python", default="python3", help="Python executable for subprocess.")
    sp_sens.set_defaults(func=cmd_sensitivity)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
