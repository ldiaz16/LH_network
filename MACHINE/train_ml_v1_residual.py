#!/usr/bin/env python3
"""Train ML v1: Residual model on top of V2.2 heuristic."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# Feature definitions - small & orthogonal to V2.2
NUMERIC_FEATURES = [
    "route_score_v2_2",  # base score as feature
    "market_num_carriers_t4q",
    "market_top_carrier_share_t4q",
    "market_pax_std_t4q",
    "orig_intl_dep_t4q",
    "dest_intl_dep_t4q",
    "alliance_support_score",
    "presence_effective",  # chosen over presence_share_base
    "demand_headroom_base",
]

BINARY_FEATURES = [
    "disruptor_flag",
]

CATEGORICAL_FEATURES = [
    "carrier_alliance",
    "decision_lag_q",
]


def _compute_hit_at_k(df: pd.DataFrame, score_col: str, k_pct: float) -> tuple[float, int]:
    """Compute hit@k% on a dataframe with score_col and success_h2."""
    if len(df) == 0:
        return 0.0, 0
    n_top = max(1, int(len(df) * k_pct))
    top_df = df.nlargest(n_top, score_col)
    return top_df["success_h2"].mean(), n_top


def _compute_gradient(df: pd.DataFrame, score_col: str) -> tuple[float, float, float]:
    """Compute decile gradient (d10 - d1) and return d1, d10, gradient."""
    if len(df) < 10:
        return 0.0, 0.0, 0.0
    df = df.copy()
    df["decile"] = pd.qcut(df[score_col], 10, labels=False, duplicates="drop") + 1
    decile_stats = df.groupby("decile")["success_h2"].mean()
    d1 = decile_stats.iloc[0] if len(decile_stats) > 0 else 0.0
    d10 = decile_stats.iloc[-1] if len(decile_stats) > 0 else 0.0
    return d1, d10, d10 - d1


def _build_dataset(
    con: duckdb.DuckDBPyConnection,
    snapshots_path: Path,
    outcomes_path: Path,
) -> pd.DataFrame:
    """Join snapshots with outcomes, filter to label_ok=TRUE."""
    query = f"""
    SELECT
        s.carrier,
        s.orig,
        s.dest,
        s.launch_period,
        s.launch_period_id,
        s.decision_lag_q,
        s.decision_period_id,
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
        CAST(s.decision_lag_q AS VARCHAR) AS decision_lag_q,
        -- Labels
        o.success_h2,
        o.label_ok,
        o.label_tier
    FROM parquet_scan('{snapshots_path}') s
    JOIN parquet_scan('{outcomes_path}') o
        ON UPPER(TRIM(s.carrier)) = UPPER(TRIM(o.carrier))
       AND UPPER(TRIM(s.orig)) = UPPER(TRIM(o.orig))
       AND UPPER(TRIM(s.dest)) = UPPER(TRIM(o.dest))
       AND s.launch_period = o.launch_period
    WHERE o.label_ok = TRUE
      AND s.route_score_v2_2 IS NOT NULL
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
    # Build column transformer
    transformers = []

    # Numeric: standardize
    if numeric_cols:
        transformers.append(("num", StandardScaler(), numeric_cols))

    # Binary: pass through (already 0/1)
    if binary_cols:
        transformers.append(("bin", "passthrough", binary_cols))

    # Categorical: one-hot encode
    if categorical_cols:
        transformers.append((
            "cat",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            categorical_cols,
        ))

    preprocessor = ColumnTransformer(transformers, remainder="drop")

    # Build pipeline with GradientBoostingRegressor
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
    # Residual target: y - base_score
    y_residual = train_df["success_h2"].astype(float) - train_df["route_score_v2_2"]

    pipeline.fit(X_train, y_residual)
    return pipeline


def _get_feature_importances(
    pipeline: Pipeline,
    numeric_cols: list[str],
    binary_cols: list[str],
    categorical_cols: list[str],
) -> pd.DataFrame:
    """Extract feature importances from fitted pipeline."""
    regressor = pipeline.named_steps["regressor"]
    preprocessor = pipeline.named_steps["preprocessor"]

    feature_names = list(numeric_cols) + list(binary_cols)

    # Get categorical feature names
    if categorical_cols:
        cat_transformer = preprocessor.named_transformers_.get("cat")
        if cat_transformer is not None and hasattr(cat_transformer, "get_feature_names_out"):
            cat_names = cat_transformer.get_feature_names_out(categorical_cols)
            feature_names.extend(cat_names)

    importances = regressor.feature_importances_

    imp_df = pd.DataFrame({
        "feature": feature_names[:len(importances)],
        "importance": importances,
    })
    imp_df = imp_df.sort_values("importance", ascending=False)
    return imp_df


def _compute_model_hash(feature_list: list[str], train_max_period: int, alpha: float) -> str:
    """Compute hash of model configuration."""
    config_str = json.dumps({
        "features": sorted(feature_list),
        "train_max_launch_period_id": train_max_period,
        "alpha": alpha,
        "model": "GradientBoostingRegressor",
        "n_estimators": 300,
        "learning_rate": 0.05,
        "max_depth": 3,
    }, sort_keys=True)
    return hashlib.sha256(config_str.encode()).hexdigest()[:12]


def main() -> int:
    parser = argparse.ArgumentParser(description="Train ML v1 Residual model.")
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
        "--out-parquet",
        default="OUT/data/processed/ml_predictions_v1_residual.parquet",
        help="Output predictions parquet.",
    )
    parser.add_argument(
        "--out-csv",
        default="OUT/outputs/tables/ml_predictions_v1_residual.csv",
        help="Output predictions CSV.",
    )
    parser.add_argument(
        "--out-log",
        default="OUT/outputs/logs/ml_v1_residual_train_report.txt",
        help="Output training report.",
    )
    parser.add_argument(
        "--train-max-launch-period-id",
        type=int,
        default=8091,
        help="Max launch_period_id for training (inclusive).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.5,
        help="Residual mixing coefficient (0-1).",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs.")
    args = parser.parse_args()

    snapshots_path = Path(args.snapshots)
    outcomes_path = Path(args.outcomes)
    out_parquet = Path(args.out_parquet)
    out_csv = Path(args.out_csv)
    out_log = Path(args.out_log)
    train_max = args.train_max_launch_period_id
    alpha = args.alpha

    # Check inputs
    if not snapshots_path.exists():
        raise SystemExit(f"Missing input: {snapshots_path}")
    if not outcomes_path.exists():
        raise SystemExit(f"Missing input: {outcomes_path}")

    # Check outputs
    if not args.overwrite:
        for p in [out_parquet, out_csv, out_log]:
            if p.exists():
                raise SystemExit(f"Output exists: {p}. Use --overwrite to replace.")

    # Create output dirs
    for p in [out_parquet, out_csv, out_log]:
        p.parent.mkdir(parents=True, exist_ok=True)

    # Load data
    con = duckdb.connect(":memory:")
    df = _build_dataset(con, snapshots_path, outcomes_path)
    print(f"Loaded {len(df):,} rows (label_ok=TRUE, score not null)")

    # Define feature columns
    all_features = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES
    feature_cols = [c for c in all_features if c in df.columns]
    numeric_cols = [c for c in NUMERIC_FEATURES if c in df.columns]
    binary_cols = [c for c in BINARY_FEATURES if c in df.columns]
    categorical_cols = [c for c in CATEGORICAL_FEATURES if c in df.columns]

    print(f"Features: {len(numeric_cols)} numeric, {len(binary_cols)} binary, {len(categorical_cols)} categorical")

    # Split by time
    train_df = df[df["launch_period_id"] <= train_max].copy()
    test_df = df[df["launch_period_id"] > train_max].copy()
    print(f"Train: {len(train_df):,} rows (launch_period_id <= {train_max})")
    print(f"Test: {len(test_df):,} rows (launch_period_id > {train_max})")

    if len(train_df) == 0:
        raise SystemExit("No training data.")
    if len(test_df) == 0:
        raise SystemExit("No test data.")

    # Compute baselines
    train_baseline = train_df["success_h2"].mean()
    test_baseline = test_df["success_h2"].mean()

    # Train residual model
    pipeline = _train_residual_model(train_df, feature_cols, numeric_cols, binary_cols, categorical_cols)

    # Predict on all data
    X_all = df[feature_cols]
    df["residual_pred"] = pipeline.predict(X_all)

    # Compute hybrid score
    df["route_score_hybrid_v1"] = np.clip(
        df["route_score_v2_2"] + alpha * df["residual_pred"],
        0.0,
        1.0,
    )

    # Compute audit flags
    df["audit_fp_risk"] = (
        (df["route_score_v2_2"] >= 0.80) & (df["residual_pred"] < -0.15)
    )
    df["audit_fn_risk"] = (
        (df["route_score_v2_2"] <= 0.20) & (df["residual_pred"] > 0.15)
    )

    # Split predictions
    train_preds = df[df["launch_period_id"] <= train_max]
    test_preds = df[df["launch_period_id"] > train_max]

    # Residual metrics
    train_residual_true = train_preds["success_h2"].astype(float) - train_preds["route_score_v2_2"]
    train_residual_pred = train_preds["residual_pred"]
    train_rmse = np.sqrt(mean_squared_error(train_residual_true, train_residual_pred))
    train_mae = mean_absolute_error(train_residual_true, train_residual_pred)

    test_residual_true = test_preds["success_h2"].astype(float) - test_preds["route_score_v2_2"]
    test_residual_pred = test_preds["residual_pred"]
    test_rmse = np.sqrt(mean_squared_error(test_residual_true, test_residual_pred))
    test_mae = mean_absolute_error(test_residual_true, test_residual_pred)

    # Ranking metrics - V2.2 baseline
    v22_hit10_test, _ = _compute_hit_at_k(test_preds, "route_score_v2_2", 0.10)
    v22_hit20_test, _ = _compute_hit_at_k(test_preds, "route_score_v2_2", 0.20)
    v22_d1_test, v22_d10_test, v22_gradient_test = _compute_gradient(test_preds, "route_score_v2_2")

    # Ranking metrics - Hybrid
    hybrid_hit10_test, _ = _compute_hit_at_k(test_preds, "route_score_hybrid_v1", 0.10)
    hybrid_hit20_test, _ = _compute_hit_at_k(test_preds, "route_score_hybrid_v1", 0.20)
    hybrid_d1_test, hybrid_d10_test, hybrid_gradient_test = _compute_gradient(test_preds, "route_score_hybrid_v1")

    # Audit metrics on test
    fp_risk_flagged = test_preds[test_preds["audit_fp_risk"]]
    fp_risk_unflagged = test_preds[~test_preds["audit_fp_risk"]]
    fp_risk_count = len(fp_risk_flagged)
    fp_risk_success_rate = fp_risk_flagged["success_h2"].mean() if len(fp_risk_flagged) > 0 else None
    fp_unflagged_success_rate = fp_risk_unflagged["success_h2"].mean() if len(fp_risk_unflagged) > 0 else None

    fn_risk_flagged = test_preds[test_preds["audit_fn_risk"]]
    fn_risk_unflagged = test_preds[~test_preds["audit_fn_risk"]]
    fn_risk_count = len(fn_risk_flagged)
    fn_risk_success_rate = fn_risk_flagged["success_h2"].mean() if len(fn_risk_flagged) > 0 else None
    fn_unflagged_success_rate = fn_risk_unflagged["success_h2"].mean() if len(fn_risk_unflagged) > 0 else None

    # Feature importances
    imp_df = _get_feature_importances(pipeline, numeric_cols, binary_cols, categorical_cols)

    # Model hash
    model_hash = _compute_model_hash(feature_cols, train_max, alpha)

    # Build report
    report_lines = [
        "# ML v1 Residual Training Report",
        f"Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        "## Configuration",
        f"- Model: GradientBoostingRegressor (n_estimators=300, lr=0.05, depth=3)",
        f"- train_max_launch_period_id: {train_max}",
        f"- alpha (residual mixing): {alpha}",
        f"- model_hash: {model_hash}",
        f"- Features: {len(feature_cols)} total",
        "",
        "## Data Summary",
        f"- Total rows (label_ok=TRUE): {len(df):,}",
        f"- Train rows: {len(train_preds):,}",
        f"- Test rows: {len(test_preds):,}",
        f"- Train baseline success rate: {train_baseline:.3f}",
        f"- Test baseline success rate: {test_baseline:.3f}",
        "",
        "## Residual Regression Metrics",
        "",
        "### Train Set",
        f"- RMSE: {train_rmse:.4f}",
        f"- MAE: {train_mae:.4f}",
        "",
        "### Test Set",
        f"- RMSE: {test_rmse:.4f}",
        f"- MAE: {test_mae:.4f}",
        "",
        "## Ranking Comparison (Test Set)",
        "",
        "| Metric | V2.2 | Hybrid v1 | Delta |",
        "| --- | --- | --- | --- |",
        f"| hit@10% | {v22_hit10_test:.3f} | {hybrid_hit10_test:.3f} | {hybrid_hit10_test - v22_hit10_test:+.3f} |",
        f"| hit@20% | {v22_hit20_test:.3f} | {hybrid_hit20_test:.3f} | {hybrid_hit20_test - v22_hit20_test:+.3f} |",
        f"| Gradient (d10-d1) | {v22_gradient_test:.3f} | {hybrid_gradient_test:.3f} | {hybrid_gradient_test - v22_gradient_test:+.3f} |",
        f"| Decile 1 success | {v22_d1_test:.3f} | {hybrid_d1_test:.3f} | {hybrid_d1_test - v22_d1_test:+.3f} |",
        f"| Decile 10 success | {v22_d10_test:.3f} | {hybrid_d10_test:.3f} | {hybrid_d10_test - v22_d10_test:+.3f} |",
        "",
        "## Audit Flag Usefulness (Test Set)",
        "",
        "### FP Risk Flags (high score but model predicts failure)",
        f"- Flagged count: {fp_risk_count}",
        f"- Flagged success rate: {fp_risk_success_rate:.3f}" if fp_risk_success_rate is not None else "- Flagged success rate: N/A",
        f"- Unflagged success rate: {fp_unflagged_success_rate:.3f}" if fp_unflagged_success_rate is not None else "- Unflagged success rate: N/A",
        "",
        "### FN Risk Flags (low score but model predicts success)",
        f"- Flagged count: {fn_risk_count}",
        f"- Flagged success rate: {fn_risk_success_rate:.3f}" if fn_risk_success_rate is not None else "- Flagged success rate: N/A",
        f"- Unflagged success rate: {fn_unflagged_success_rate:.3f}" if fn_unflagged_success_rate is not None else "- Unflagged success rate: N/A",
        "",
        "## Feature Importances (GBR)",
        "| Rank | Feature | Importance |",
        "| --- | --- | --- |",
    ]

    for i, (_, row) in enumerate(imp_df.head(15).iterrows()):
        report_lines.append(f"| {i+1} | {row['feature']} | {row['importance']:.4f} |")

    report_lines.extend([
        "",
        "## Feature List",
        "```",
        json.dumps(feature_cols, indent=2),
        "```",
    ])

    report_text = "\n".join(report_lines)

    # Write report
    out_log.write_text(report_text, encoding="utf-8")
    print(f"Wrote {out_log}")

    # Prepare output dataframe
    output_df = df[[
        "carrier", "orig", "dest", "launch_period", "launch_period_id",
        "decision_lag_q", "decision_period_id",
        "success_h2", "label_ok", "label_tier",
        "route_score_v2_2", "residual_pred", "route_score_hybrid_v1",
        "audit_fp_risk", "audit_fn_risk",
    ]].copy()
    output_df["model_version"] = "ml_v1_residual"
    output_df["train_max_launch_period_id"] = train_max
    output_df["alpha"] = alpha
    output_df["feature_list_json"] = json.dumps(feature_cols)
    output_df["model_hash"] = model_hash

    # Write outputs
    con.execute("CREATE TABLE output AS SELECT * FROM output_df")
    con.execute(f"COPY output TO '{out_parquet}' (FORMAT PARQUET)")
    con.execute(f"COPY output TO '{out_csv}' (FORMAT CSV, HEADER TRUE)")
    print(f"Wrote {out_parquet} ({len(output_df):,} rows)")
    print(f"Wrote {out_csv}")

    # Print summary
    print("\n=== ML v1 Residual Training Summary ===")
    print(f"Test RMSE: {test_rmse:.4f}")
    print(f"Test MAE: {test_mae:.4f}")
    print(f"V2.2 hit@10%: {v22_hit10_test:.3f} -> Hybrid: {hybrid_hit10_test:.3f} (delta: {hybrid_hit10_test - v22_hit10_test:+.3f})")
    print(f"V2.2 gradient: {v22_gradient_test:.3f} -> Hybrid: {hybrid_gradient_test:.3f} (delta: {hybrid_gradient_test - v22_gradient_test:+.3f})")
    print(f"FP risk flags: {fp_risk_count}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
