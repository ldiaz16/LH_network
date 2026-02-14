#!/usr/bin/env python3
"""Walk-forward backtest v2: Per-fold retrained Hybrid with production guardrails."""
from __future__ import annotations

import argparse
import math
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# Feature definitions (same as ML v1 residual)
NUMERIC_FEATURES = [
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

BINARY_FEATURES = [
    "disruptor_flag",
]

CATEGORICAL_FEATURES = [
    "carrier_alliance",
    "decision_lag_q",
]

# Columns required for audit CSVs
AUDIT_COLUMNS = [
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


def _build_eval_base(
    con: duckdb.DuckDBPyConnection,
    snapshots_path: Path,
    outcomes_path: Path,
) -> pd.DataFrame:
    """Build canonical evaluation table from snapshots and outcomes."""
    query = f"""
    SELECT
        s.carrier,
        s.orig,
        s.dest,
        s.launch_period,
        s.launch_period_id,
        s.launch_period_id // 4 AS launch_year,
        s.decision_lag_q,
        s.decision_period_id,
        s.carrier || '|' || s.orig || '|' || s.dest || '|' || s.launch_period AS launch_key,
        -- Label
        o.success_h2,
        o.label_tier,
        -- Base score
        COALESCE(s.route_score_v2_2, 0) AS route_score_v2_2,
        -- Numeric features
        COALESCE(s.market_num_carriers_t4q, 0) AS market_num_carriers_t4q,
        COALESCE(s.market_top_carrier_share_t4q, 0) AS market_top_carrier_share_t4q,
        COALESCE(s.market_pax_std_t4q, 0) AS market_pax_std_t4q,
        COALESCE(s.orig_intl_dep_t4q, 0) AS orig_intl_dep_t4q,
        COALESCE(s.dest_intl_dep_t4q, 0) AS dest_intl_dep_t4q,
        COALESCE(s.alliance_support_score, 0) AS alliance_support_score,
        COALESCE(s.presence_effective, 0) AS presence_effective,
        COALESCE(s.demand_headroom_base, 0) AS demand_headroom_base,
        -- Binary features
        CASE WHEN s.disruptor_flag THEN 1 ELSE 0 END AS disruptor_flag,
        -- Categorical features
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


def _train_residual_model(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    numeric_cols: list[str],
    binary_cols: list[str],
    categorical_cols: list[str],
) -> Pipeline:
    """Train GradientBoostingRegressor for residual prediction."""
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


def _compute_snapshot_metrics(df: pd.DataFrame, score_col: str) -> dict:
    """Compute all snapshot-level metrics for a score column."""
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


def _compute_launch_metrics(df: pd.DataFrame, score_col: str) -> dict:
    """Compute launch-level metrics (max score per launch across lags)."""
    launch_df = df.groupby("launch_key").agg(
        success_h2=("success_h2", "first"),
        score=(score_col, "max"),
    ).reset_index()

    n_launches = len(launch_df)
    if n_launches == 0:
        return {
            "n_launches": 0,
            "baseline": 0.0,
            "hit10": 0.0,
            "hit20": 0.0,
            "d1": 0.0,
            "d10": 0.0,
            "gradient": 0.0,
        }

    baseline = launch_df["success_h2"].mean()
    hit10 = _compute_hit_at_k(launch_df, "score", 0.10)
    hit20 = _compute_hit_at_k(launch_df, "score", 0.20)
    d1, d10, gradient = _compute_decile_stats(launch_df, "score")

    return {
        "n_launches": n_launches,
        "baseline": baseline,
        "hit10": hit10,
        "hit20": hit20,
        "d1": d1,
        "d10": d10,
        "gradient": gradient,
    }


def _compute_quantile_audit_flags(test_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Compute quantile-based audit flags on test set. Returns flagged df and stats."""
    result_df = test_df.copy()
    result_df["audit_fp_risk"] = False
    result_df["audit_fn_risk"] = False

    if len(test_df) < 20:
        return result_df, {
            "fp_risk_n": 0,
            "fp_risk_success_rate": None,
            "fn_risk_n": 0,
            "fn_risk_success_rate": None,
            "unflagged_success_rate": test_df["success_h2"].mean() if len(test_df) > 0 else None,
        }

    # Compute quantiles
    p90_score = test_df["route_score_v2_2"].quantile(0.90)
    p10_score = test_df["route_score_v2_2"].quantile(0.10)
    p90_resid = test_df["residual_pred"].quantile(0.90)
    p10_resid = test_df["residual_pred"].quantile(0.10)

    # Flag definitions
    score_hi = result_df["route_score_v2_2"] >= p90_score
    score_lo = result_df["route_score_v2_2"] <= p10_score
    resid_hi = result_df["residual_pred"] >= p90_resid
    resid_lo = result_df["residual_pred"] <= p10_resid

    result_df["audit_fp_risk"] = score_hi & resid_lo
    result_df["audit_fn_risk"] = score_lo & resid_hi

    fp_flagged = result_df[result_df["audit_fp_risk"]]
    fn_flagged = result_df[result_df["audit_fn_risk"]]
    unflagged = result_df[~result_df["audit_fp_risk"] & ~result_df["audit_fn_risk"]]

    stats = {
        "fp_risk_n": len(fp_flagged),
        "fp_risk_success_rate": fp_flagged["success_h2"].mean() if len(fp_flagged) > 0 else None,
        "fn_risk_n": len(fn_flagged),
        "fn_risk_success_rate": fn_flagged["success_h2"].mean() if len(fn_flagged) > 0 else None,
        "unflagged_success_rate": unflagged["success_h2"].mean() if len(unflagged) > 0 else None,
    }

    return result_df, stats


def _write_audit_csv(
    test_df: pd.DataFrame,
    flag_col: str,
    sort_col: str,
    ascending: bool,
    limit: int,
    out_path: Path,
) -> int:
    """Write audit queue CSV. Returns number of rows written."""
    flagged = test_df[test_df[flag_col]].copy()
    if len(flagged) == 0:
        return 0

    flagged = flagged.sort_values(sort_col, ascending=ascending).head(limit)

    # Verify all required columns exist
    missing_cols = [c for c in AUDIT_COLUMNS if c not in flagged.columns]
    if missing_cols:
        raise SystemExit(f"Missing audit columns: {missing_cols}")

    flagged[AUDIT_COLUMNS].to_csv(out_path, index=False)
    return len(flagged)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Walk-forward backtest v2: Per-fold retrained Hybrid with production guardrails."
    )
    parser.add_argument(
        "--snapshots",
        default="OUT/data/processed/decision_snapshots.parquet",
        help="Decision snapshots parquet.",
    )
    parser.add_argument(
        "--outcomes",
        default="OUT/data/processed/route_outcomes.parquet",
        help="Route outcomes parquet.",
    )
    parser.add_argument(
        "--out-report",
        default="OUT/outputs/reports/walkforward_v2_vs_hybrid_v2.md",
        help="Output markdown report.",
    )
    parser.add_argument(
        "--out-folds-csv",
        default="OUT/outputs/tables/walkforward_v2_vs_hybrid_v2_folds.csv",
        help="Output folds CSV.",
    )
    parser.add_argument(
        "--out-summary-csv",
        default="OUT/outputs/tables/walkforward_v2_vs_hybrid_v2_summary.csv",
        help="Output summary CSV.",
    )
    parser.add_argument(
        "--years",
        default="2022,2023,2024,2025",
        help="Comma-separated test years.",
    )
    parser.add_argument(
        "--min-rows",
        type=int,
        default=50,
        help="Minimum snapshot rows per fold (test set).",
    )
    parser.add_argument(
        "--min-launches",
        type=int,
        default=10,
        help="Minimum launches per fold (test set).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.5,
        help="Residual mixing coefficient (0-1).",
    )
    # Production guardrails
    parser.add_argument(
        "--min-train-rows",
        type=int,
        default=200,
        help="Minimum train rows to activate Hybrid (hard safety).",
    )
    parser.add_argument(
        "--min-train-launches",
        type=int,
        default=50,
        help="Minimum train launches to activate Hybrid (hard safety).",
    )
    parser.add_argument(
        "--shrink-rows",
        type=int,
        default=300,
        help="Train rows threshold for full alpha (soft safety).",
    )
    # Audit options
    parser.add_argument(
        "--audit-limit",
        type=int,
        default=25,
        help="Max rows per audit queue CSV.",
    )
    parser.add_argument(
        "--audit-out-dir",
        default="OUT/outputs/tables",
        help="Directory for audit CSV outputs.",
    )
    parser.add_argument(
        "--no-audit-csv",
        action="store_true",
        help="Disable writing audit queue CSVs.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing outputs.",
    )
    args = parser.parse_args()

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

    # Check inputs
    for p in [snapshots_path, outcomes_path]:
        if not p.exists():
            raise SystemExit(f"Missing input: {p}")

    # Check outputs
    if not args.overwrite:
        for p in [out_report, out_folds_csv, out_summary_csv]:
            if p.exists():
                raise SystemExit(f"Output exists: {p}. Use --overwrite to replace.")

    # Create output dirs
    for p in [out_report, out_folds_csv, out_summary_csv]:
        p.parent.mkdir(parents=True, exist_ok=True)
    audit_out_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    con = duckdb.connect(":memory:")
    eval_df = _build_eval_base(con, snapshots_path, outcomes_path)
    print(f"Loaded {len(eval_df):,} evaluation rows (label_ok=TRUE, v2_2 not null)")

    if len(eval_df) == 0:
        raise SystemExit("No data to evaluate.")

    # Define feature columns
    all_features = NUMERIC_FEATURES + BINARY_FEATURES + ["carrier_alliance", "decision_lag_q_str"]
    feature_cols = [c for c in all_features if c in eval_df.columns]
    numeric_cols = [c for c in NUMERIC_FEATURES if c in eval_df.columns]
    binary_cols = [c for c in BINARY_FEATURES if c in eval_df.columns]
    categorical_cols = ["carrier_alliance", "decision_lag_q_str"]
    categorical_cols = [c for c in categorical_cols if c in eval_df.columns]

    print(f"Features: {len(numeric_cols)} numeric, {len(binary_cols)} binary, {len(categorical_cols)} categorical")
    print(f"Safety thresholds: min_train_rows={min_train_rows}, min_train_launches={min_train_launches}, shrink_rows={shrink_rows}")

    # Data summary
    total_launches = eval_df["launch_key"].nunique()
    overall_baseline = eval_df["success_h2"].mean()
    print(f"Total launches: {total_launches:,}")
    print(f"Overall baseline: {overall_baseline:.3f}")

    # Process folds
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

        # Check test set minimums
        if n_test < min_rows:
            print(f"Skipping {test_year}: only {n_test} test rows (< {min_rows})")
            continue
        if n_test_launches < min_launches:
            print(f"Skipping {test_year}: only {n_test_launches} test launches (< {min_launches})")
            continue
        if n_train_rows < 30:
            print(f"Skipping {test_year}: only {n_train_rows} train rows (< 30)")
            continue

        print(f"\n=== Fold {test_year} ===")
        print(f"  Train: {n_train_rows:,} rows, {n_train_launches} launches (years <= {train_year_max})")
        print(f"  Test: {n_test:,} rows, {n_test_launches} launches (year = {test_year})")

        years_processed.append(test_year)

        # Determine hybrid activation (hard safety)
        hybrid_active = (n_train_rows >= min_train_rows) and (n_train_launches >= min_train_launches)
        inactive_reason = None
        if not hybrid_active:
            reasons = []
            if n_train_rows < min_train_rows:
                reasons.append(f"train_rows={n_train_rows} < {min_train_rows}")
            if n_train_launches < min_train_launches:
                reasons.append(f"train_launches={n_train_launches} < {min_train_launches}")
            inactive_reason = "; ".join(reasons)

        # Compute alpha shrink (soft safety)
        shrink_factor = min(1.0, n_train_rows / shrink_rows) if shrink_rows > 0 else 1.0
        alpha_eff = alpha_user * shrink_factor if hybrid_active else 0.0

        print(f"  Hybrid active: {hybrid_active} (shrink={shrink_factor:.2f}, alpha_eff={alpha_eff:.3f})")
        if inactive_reason:
            print(f"  Inactive reason: {inactive_reason}")

        # Train residual model (always train for logging, even if inactive)
        pipeline = _train_residual_model(
            train_df, feature_cols, numeric_cols, binary_cols, categorical_cols
        )

        # Predict on test data
        X_test = test_df[feature_cols]
        test_df["residual_pred"] = pipeline.predict(X_test)

        # Compute hybrid score with safety
        if hybrid_active:
            test_df["route_score_hybrid"] = np.clip(
                test_df["route_score_v2_2"] + alpha_eff * test_df["residual_pred"],
                0.0,
                1.0,
            )
        else:
            # Fallback: hybrid equals V2.2
            test_df["route_score_hybrid"] = test_df["route_score_v2_2"]

        # Compute snapshot-level metrics
        v2_snap = _compute_snapshot_metrics(test_df, "route_score_v2_2")
        hy_snap = _compute_snapshot_metrics(test_df, "route_score_hybrid")

        # Compute launch-level metrics
        v2_launch = _compute_launch_metrics(test_df, "route_score_v2_2")
        hy_launch = _compute_launch_metrics(test_df, "route_score_hybrid")

        # Compute quantile audit flags
        test_df_flagged, audit_stats = _compute_quantile_audit_flags(test_df)

        # Write audit CSVs if enabled
        fp_csv_path = None
        fn_csv_path = None
        if write_audit_csv:
            if audit_stats["fp_risk_n"] > 0:
                fp_csv_path = audit_out_dir / f"walkforward_v2_audit_fp_{test_year}.csv"
                n_written = _write_audit_csv(
                    test_df_flagged, "audit_fp_risk", "route_score_v2_2", False, audit_limit, fp_csv_path
                )
                print(f"  Wrote {fp_csv_path} ({n_written} rows)")
                audit_files_written.append(str(fp_csv_path))

            if audit_stats["fn_risk_n"] > 0:
                fn_csv_path = audit_out_dir / f"walkforward_v2_audit_fn_{test_year}.csv"
                n_written = _write_audit_csv(
                    test_df_flagged, "audit_fn_risk", "route_score_v2_2", True, audit_limit, fn_csv_path
                )
                print(f"  Wrote {fn_csv_path} ({n_written} rows)")
                audit_files_written.append(str(fn_csv_path))

        # Build fold result row
        fold_row = {
            "fold_test_year": test_year,
            "train_year_max": train_year_max,
            "n_train_rows": n_train_rows,
            "n_train_launches": n_train_launches,
            "n_rows_test": n_test,
            "n_launches_test": n_test_launches,
            "baseline_success_test": test_df["success_h2"].mean(),
            # Safety columns
            "hybrid_active": hybrid_active,
            "alpha_user": alpha_user,
            "alpha_eff": alpha_eff,
            "shrink_factor": shrink_factor,
            # V2.2 snapshot
            "v2_hit10_snap": v2_snap["hit10"],
            "v2_hit20_snap": v2_snap["hit20"],
            "v2_d1_snap": v2_snap["d1"],
            "v2_d10_snap": v2_snap["d10"],
            "v2_grad_snap": v2_snap["gradient"],
            # Hybrid snapshot
            "hy_hit10_snap": hy_snap["hit10"],
            "hy_hit20_snap": hy_snap["hit20"],
            "hy_d1_snap": hy_snap["d1"],
            "hy_d10_snap": hy_snap["d10"],
            "hy_grad_snap": hy_snap["gradient"],
            # Delta snapshot
            "d_hit10_snap": hy_snap["hit10"] - v2_snap["hit10"],
            "d_grad_snap": hy_snap["gradient"] - v2_snap["gradient"],
            # V2.2 launch
            "v2_hit10_launch": v2_launch["hit10"],
            "v2_hit20_launch": v2_launch["hit20"],
            "v2_d1_launch": v2_launch["d1"],
            "v2_d10_launch": v2_launch["d10"],
            "v2_grad_launch": v2_launch["gradient"],
            # Hybrid launch
            "hy_hit10_launch": hy_launch["hit10"],
            "hy_hit20_launch": hy_launch["hit20"],
            "hy_d1_launch": hy_launch["d1"],
            "hy_d10_launch": hy_launch["d10"],
            "hy_grad_launch": hy_launch["gradient"],
            # Delta launch
            "d_hit10_launch": hy_launch["hit10"] - v2_launch["hit10"],
            "d_grad_launch": hy_launch["gradient"] - v2_launch["gradient"],
            # Audit
            "fp_risk_n": audit_stats["fp_risk_n"],
            "fp_risk_success_rate": audit_stats["fp_risk_success_rate"],
            "fn_risk_n": audit_stats["fn_risk_n"],
            "fn_risk_success_rate": audit_stats["fn_risk_success_rate"],
        }
        fold_results.append(fold_row)

        print(f"  V2.2 snap: hit10={v2_snap['hit10']:.3f}, grad={v2_snap['gradient']:.3f}")
        print(f"  Hybrid snap: hit10={hy_snap['hit10']:.3f}, grad={hy_snap['gradient']:.3f}")
        print(f"  Delta snap: hit10={fold_row['d_hit10_snap']:+.3f}, grad={fold_row['d_grad_snap']:+.3f}")
        print(f"  Audit: FP={audit_stats['fp_risk_n']}, FN={audit_stats['fn_risk_n']}")

    if not fold_results:
        raise SystemExit("No folds had sufficient data.")

    # Create folds DataFrame
    folds_df = pd.DataFrame(fold_results)

    # Compute summary statistics (only for active hybrid folds where meaningful)
    summary_rows = []

    # V2.2 summary (all folds)
    summary_rows.append({
        "model": "v2_2",
        "level": "snapshot",
        "n_folds": len(folds_df),
        "mean_baseline": folds_df["baseline_success_test"].mean(),
        "mean_hit10": folds_df["v2_hit10_snap"].mean(),
        "min_hit10": folds_df["v2_hit10_snap"].min(),
        "max_hit10": folds_df["v2_hit10_snap"].max(),
        "mean_gradient": folds_df["v2_grad_snap"].mean(),
        "min_gradient": folds_df["v2_grad_snap"].min(),
        "max_gradient": folds_df["v2_grad_snap"].max(),
    })

    summary_rows.append({
        "model": "v2_2",
        "level": "launch",
        "n_folds": len(folds_df),
        "mean_baseline": folds_df["baseline_success_test"].mean(),
        "mean_hit10": folds_df["v2_hit10_launch"].mean(),
        "min_hit10": folds_df["v2_hit10_launch"].min(),
        "max_hit10": folds_df["v2_hit10_launch"].max(),
        "mean_gradient": folds_df["v2_grad_launch"].mean(),
        "min_gradient": folds_df["v2_grad_launch"].min(),
        "max_gradient": folds_df["v2_grad_launch"].max(),
    })

    # Hybrid summary (all folds, but note inactive ones)
    summary_rows.append({
        "model": "hybrid",
        "level": "snapshot",
        "n_folds": len(folds_df),
        "mean_baseline": folds_df["baseline_success_test"].mean(),
        "mean_hit10": folds_df["hy_hit10_snap"].mean(),
        "min_hit10": folds_df["hy_hit10_snap"].min(),
        "max_hit10": folds_df["hy_hit10_snap"].max(),
        "mean_gradient": folds_df["hy_grad_snap"].mean(),
        "min_gradient": folds_df["hy_grad_snap"].min(),
        "max_gradient": folds_df["hy_grad_snap"].max(),
    })

    summary_rows.append({
        "model": "hybrid",
        "level": "launch",
        "n_folds": len(folds_df),
        "mean_baseline": folds_df["baseline_success_test"].mean(),
        "mean_hit10": folds_df["hy_hit10_launch"].mean(),
        "min_hit10": folds_df["hy_hit10_launch"].min(),
        "max_hit10": folds_df["hy_hit10_launch"].max(),
        "mean_gradient": folds_df["hy_grad_launch"].mean(),
        "min_gradient": folds_df["hy_grad_launch"].min(),
        "max_gradient": folds_df["hy_grad_launch"].max(),
    })

    # Delta summary
    summary_rows.append({
        "model": "delta_hy_minus_v2",
        "level": "snapshot",
        "n_folds": len(folds_df),
        "mean_baseline": 0.0,
        "mean_hit10": folds_df["d_hit10_snap"].mean(),
        "min_hit10": folds_df["d_hit10_snap"].min(),
        "max_hit10": folds_df["d_hit10_snap"].max(),
        "mean_gradient": folds_df["d_grad_snap"].mean(),
        "min_gradient": folds_df["d_grad_snap"].min(),
        "max_gradient": folds_df["d_grad_snap"].max(),
    })

    summary_rows.append({
        "model": "delta_hy_minus_v2",
        "level": "launch",
        "n_folds": len(folds_df),
        "mean_baseline": 0.0,
        "mean_hit10": folds_df["d_hit10_launch"].mean(),
        "min_hit10": folds_df["d_hit10_launch"].min(),
        "max_hit10": folds_df["d_hit10_launch"].max(),
        "mean_gradient": folds_df["d_grad_launch"].mean(),
        "min_gradient": folds_df["d_grad_launch"].min(),
        "max_gradient": folds_df["d_grad_launch"].max(),
    })

    summary_df = pd.DataFrame(summary_rows)

    # Identify notable findings
    v2_negative_grad_years = folds_df[folds_df["v2_grad_snap"] < 0]["fold_test_year"].tolist()
    inactive_years = folds_df[~folds_df["hybrid_active"]]["fold_test_year"].tolist()
    active_folds = folds_df[folds_df["hybrid_active"]]
    hybrid_improves_all_active = all(active_folds["d_hit10_snap"] >= 0) if len(active_folds) > 0 else True
    small_sample_years = folds_df[folds_df["n_launches_test"] < 30]["fold_test_year"].tolist()

    # Build markdown report
    report_lines = [
        f"# Walk-forward Backtest v2: V2.2 vs Hybrid (Production Guardrails) — {date.today()}",
        "",
        "## Configuration",
        f"- Test years: {', '.join(str(y) for y in test_years)}",
        f"- Min test rows: {min_rows}",
        f"- Min test launches: {min_launches}",
        f"- Alpha (user): {alpha_user}",
        "",
        "### Safety Thresholds",
        f"- Min train rows (hard): {min_train_rows}",
        f"- Min train launches (hard): {min_train_launches}",
        f"- Shrink rows (soft): {shrink_rows}",
        "",
        "## Hybrid Activation + Safety",
        "",
        "| Year | Train≤ | n_train_rows | n_train_launches | hybrid_active | shrink_factor | alpha_eff | Reason |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    for _, row in folds_df.iterrows():
        reason = "—"
        if not row["hybrid_active"]:
            reasons = []
            if row["n_train_rows"] < min_train_rows:
                reasons.append(f"rows<{min_train_rows}")
            if row["n_train_launches"] < min_train_launches:
                reasons.append(f"launches<{min_train_launches}")
            reason = "; ".join(reasons)
        report_lines.append(
            f"| {int(row['fold_test_year'])} | {int(row['train_year_max'])} | "
            f"{int(row['n_train_rows'])} | {int(row['n_train_launches'])} | "
            f"{'✓' if row['hybrid_active'] else '✗'} | {row['shrink_factor']:.2f} | "
            f"{row['alpha_eff']:.3f} | {reason} |"
        )

    report_lines.extend([
        "",
        "## Data Summary",
        f"- Total evaluation rows: {len(eval_df):,}",
        f"- Total distinct launches: {total_launches:,}",
        f"- Overall baseline success: {overall_baseline:.3f}",
        f"- Folds processed: {len(years_processed)}",
        f"- Folds with Hybrid active: {len(active_folds)}",
        "",
        "## Fold-level Results (Snapshot)",
        "",
        "| Year | hybrid | n_rows | n_launch | baseline | V2.2 hit10 | Hy hit10 | Δhit10 | V2.2 grad | Hy grad | Δgrad |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ])

    for _, row in folds_df.iterrows():
        report_lines.append(
            f"| {int(row['fold_test_year'])} | {'✓' if row['hybrid_active'] else '✗'} | "
            f"{int(row['n_rows_test'])} | {int(row['n_launches_test'])} | "
            f"{row['baseline_success_test']:.3f} | "
            f"{row['v2_hit10_snap']:.3f} | {row['hy_hit10_snap']:.3f} | {row['d_hit10_snap']:+.3f} | "
            f"{row['v2_grad_snap']:.3f} | {row['hy_grad_snap']:.3f} | {row['d_grad_snap']:+.3f} |"
        )

    report_lines.extend([
        "",
        "## Fold-level Results (Launch-level)",
        "",
        "| Year | hybrid | n_launch | baseline | V2.2 hit10 | Hy hit10 | Δhit10 | V2.2 grad | Hy grad | Δgrad |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ])

    for _, row in folds_df.iterrows():
        report_lines.append(
            f"| {int(row['fold_test_year'])} | {'✓' if row['hybrid_active'] else '✗'} | "
            f"{int(row['n_launches_test'])} | "
            f"{row['baseline_success_test']:.3f} | "
            f"{row['v2_hit10_launch']:.3f} | {row['hy_hit10_launch']:.3f} | {row['d_hit10_launch']:+.3f} | "
            f"{row['v2_grad_launch']:.3f} | {row['hy_grad_launch']:.3f} | {row['d_grad_launch']:+.3f} |"
        )

    report_lines.extend([
        "",
        "## Audit Flags (Quantile-based, per fold)",
        "",
        "| Year | FP-risk n | FP-risk success | FN-risk n | FN-risk success | Audit files |",
        "| --- | --- | --- | --- | --- | --- |",
    ])

    for _, row in folds_df.iterrows():
        year = int(row["fold_test_year"])
        fp_rate = f"{row['fp_risk_success_rate']:.3f}" if pd.notna(row['fp_risk_success_rate']) else "—"
        fn_rate = f"{row['fn_risk_success_rate']:.3f}" if pd.notna(row['fn_risk_success_rate']) else "—"
        files = []
        if row["fp_risk_n"] > 0 and write_audit_csv:
            files.append(f"fp_{year}.csv")
        if row["fn_risk_n"] > 0 and write_audit_csv:
            files.append(f"fn_{year}.csv")
        files_str = ", ".join(files) if files else "—"
        report_lines.append(
            f"| {year} | {int(row['fp_risk_n'])} | {fp_rate} | "
            f"{int(row['fn_risk_n'])} | {fn_rate} | {files_str} |"
        )

    report_lines.extend([
        "",
        "## Summary Statistics",
        "",
        "### Snapshot-level",
        "",
        "| Model | n_folds | mean_baseline | mean_hit10 | min_hit10 | max_hit10 | mean_grad | min_grad | max_grad |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ])

    for _, row in summary_df[summary_df["level"] == "snapshot"].iterrows():
        baseline_str = f"{row['mean_baseline']:.3f}" if row['model'] != "delta_hy_minus_v2" else "—"
        report_lines.append(
            f"| {row['model']} | {int(row['n_folds'])} | {baseline_str} | "
            f"{row['mean_hit10']:.3f} | {row['min_hit10']:.3f} | {row['max_hit10']:.3f} | "
            f"{row['mean_gradient']:.3f} | {row['min_gradient']:.3f} | {row['max_gradient']:.3f} |"
        )

    report_lines.extend([
        "",
        "### Launch-level",
        "",
        "| Model | n_folds | mean_baseline | mean_hit10 | min_hit10 | max_hit10 | mean_grad | min_grad | max_grad |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ])

    for _, row in summary_df[summary_df["level"] == "launch"].iterrows():
        baseline_str = f"{row['mean_baseline']:.3f}" if row['model'] != "delta_hy_minus_v2" else "—"
        report_lines.append(
            f"| {row['model']} | {int(row['n_folds'])} | {baseline_str} | "
            f"{row['mean_hit10']:.3f} | {row['min_hit10']:.3f} | {row['max_hit10']:.3f} | "
            f"{row['mean_gradient']:.3f} | {row['min_gradient']:.3f} | {row['max_gradient']:.3f} |"
        )

    report_lines.extend([
        "",
        "## Notes",
        "",
    ])

    if inactive_years:
        report_lines.append(
            f"- **Hybrid inactive** in years: {', '.join(str(y) for y in inactive_years)} "
            "(insufficient training support). In these folds, Hybrid = V2.2 (no correction applied)."
        )

    if v2_negative_grad_years:
        report_lines.append(
            f"- **V2.2 inverted (negative gradient)** in years: {', '.join(str(y) for y in v2_negative_grad_years)}"
        )
    else:
        report_lines.append("- V2.2 maintained positive gradient in all folds.")

    if len(active_folds) > 0:
        if hybrid_improves_all_active:
            report_lines.append("- **Hybrid improves or matches V2.2** in all active folds (snapshot-level).")
        else:
            worse_years = active_folds[active_folds["d_hit10_snap"] < 0]["fold_test_year"].tolist()
            report_lines.append(
                f"- Hybrid underperformed in active folds: {', '.join(str(y) for y in worse_years)}"
            )

    if small_sample_years:
        report_lines.append(
            f"- **Small sample sizes** (< 30 launches) in years: {', '.join(str(y) for y in small_sample_years)}. "
            "Interpret with caution."
        )

    report_lines.extend([
        "",
        "## Methodology",
        "",
        "- **Per-fold retraining**: For each test year Y, the Hybrid residual model is trained "
        "ONLY on data from years < Y. This ensures no leakage.",
        "- **Hard safety (fallback)**: If training data is below thresholds, Hybrid is disabled "
        "and falls back to V2.2 (no correction).",
        "- **Soft safety (alpha shrink)**: When training data is modest, alpha is scaled down "
        f"proportionally: `alpha_eff = alpha_user × min(1, n_train_rows / {shrink_rows})`.",
        "- **Snapshot-level**: Each decision snapshot (lag 2/3/4) is evaluated separately.",
        "- **Launch-level**: Scores are aggregated to max(score) per launch across all lags.",
        "- **Quantile audit flags**: FP-risk = (score ≥ P90) AND (residual ≤ P10); "
        "FN-risk = (score ≤ P10) AND (residual ≥ P90). Computed per fold.",
    ])

    if audit_files_written:
        report_lines.extend([
            "",
            "## Audit Files Written",
            "",
        ])
        for f in audit_files_written:
            report_lines.append(f"- `{f}`")

    report_text = "\n".join(report_lines)

    # Write outputs
    out_report.write_text(report_text, encoding="utf-8")
    print(f"\nWrote {out_report}")

    folds_df.to_csv(out_folds_csv, index=False)
    print(f"Wrote {out_folds_csv}")

    summary_df.to_csv(out_summary_csv, index=False)
    print(f"Wrote {out_summary_csv}")

    # Print summary
    print("\n=== Walk-forward v2 Summary (Production) ===")
    snap_v2 = summary_df[(summary_df["model"] == "v2_2") & (summary_df["level"] == "snapshot")].iloc[0]
    snap_hy = summary_df[(summary_df["model"] == "hybrid") & (summary_df["level"] == "snapshot")].iloc[0]
    snap_delta = summary_df[(summary_df["model"] == "delta_hy_minus_v2") & (summary_df["level"] == "snapshot")].iloc[0]

    print(f"Folds evaluated: {len(years_processed)}, Hybrid active: {len(active_folds)}")
    print(f"V2.2 (snap): mean hit10={snap_v2['mean_hit10']:.3f}, mean grad={snap_v2['mean_gradient']:.3f}")
    print(f"Hybrid (snap): mean hit10={snap_hy['mean_hit10']:.3f}, mean grad={snap_hy['mean_gradient']:.3f}")
    print(f"Delta (snap): mean hit10={snap_delta['mean_hit10']:+.3f}, mean grad={snap_delta['mean_gradient']:+.3f}")

    if inactive_years:
        print(f"Hybrid inactive in: {inactive_years} (fallback to V2.2)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
