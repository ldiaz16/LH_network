#!/usr/bin/env python3
"""Train ML v0: Logistic Regression baseline on decision snapshots."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# Feature definitions
NUMERIC_FEATURES = [
    "orig_carrier_dep_t4q",
    "dest_carrier_dep_t4q",
    "orig_carrier_pax_t4q",
    "dest_carrier_pax_t4q",
    "market_pax_t4q",
    "market_dep_t4q",
    "market_num_carriers_t4q",
    "market_top_carrier_share_t4q",
    "market_pax_std_t4q",
    "orig_total_dep_std_t4q",
    "orig_intl_dep_t4q",
    "dest_intl_dep_t4q",
    "demand_headroom_base",
    "presence_share_base",
    "alliance_support_score",
    "presence_effective",
]

BINARY_FEATURES = [
    "disruptor_flag",
]

CATEGORICAL_FEATURES = [
    "carrier_alliance",
    "decision_lag_q",
]


def _compute_hit_at_k(df: pd.DataFrame, score_col: str, k_pct: float) -> float:
    """Compute hit@k% on a dataframe with score_col and success_h2."""
    if len(df) == 0:
        return 0.0
    n_top = max(1, int(len(df) * k_pct))
    top_df = df.nlargest(n_top, score_col)
    return top_df["success_h2"].mean()


def _compute_gradient(df: pd.DataFrame, score_col: str) -> float:
    """Compute decile gradient (d10 - d1)."""
    if len(df) < 10:
        return 0.0
    df = df.copy()
    df["decile"] = pd.qcut(df[score_col], 10, labels=False, duplicates="drop") + 1
    decile_stats = df.groupby("decile")["success_h2"].mean()
    if 1 in decile_stats.index and decile_stats.index.max() in decile_stats.index:
        return decile_stats.iloc[-1] - decile_stats.iloc[0]
    return 0.0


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
        -- Numeric features
        COALESCE(s.orig_carrier_dep_t4q, 0) AS orig_carrier_dep_t4q,
        COALESCE(s.dest_carrier_dep_t4q, 0) AS dest_carrier_dep_t4q,
        COALESCE(s.orig_carrier_pax_t4q, 0) AS orig_carrier_pax_t4q,
        COALESCE(s.dest_carrier_pax_t4q, 0) AS dest_carrier_pax_t4q,
        COALESCE(s.market_pax_t4q, 0) AS market_pax_t4q,
        COALESCE(s.market_dep_t4q, 0) AS market_dep_t4q,
        COALESCE(s.market_num_carriers_t4q, 0) AS market_num_carriers_t4q,
        COALESCE(s.market_top_carrier_share_t4q, 0) AS market_top_carrier_share_t4q,
        COALESCE(s.market_pax_std_t4q, 0) AS market_pax_std_t4q,
        COALESCE(s.orig_total_dep_std_t4q, 0) AS orig_total_dep_std_t4q,
        COALESCE(s.orig_intl_dep_t4q, 0) AS orig_intl_dep_t4q,
        COALESCE(s.dest_intl_dep_t4q, 0) AS dest_intl_dep_t4q,
        COALESCE(s.demand_headroom_base, 0) AS demand_headroom_base,
        COALESCE(s.presence_share_base, 0) AS presence_share_base,
        COALESCE(s.alliance_support_score, 0) AS alliance_support_score,
        COALESCE(s.presence_effective, 0) AS presence_effective,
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
    """
    return con.execute(query).df()


def _train_model(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    numeric_cols: list[str],
    binary_cols: list[str],
    categorical_cols: list[str],
) -> Pipeline:
    """Train logistic regression pipeline."""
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

    # Build pipeline
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            solver="liblinear",
            class_weight="balanced",
            max_iter=1000,
            random_state=42,
        )),
    ])

    X_train = train_df[feature_cols]
    y_train = train_df["success_h2"].astype(int)

    pipeline.fit(X_train, y_train)
    return pipeline


def _get_feature_names(pipeline: Pipeline, numeric_cols: list[str], binary_cols: list[str], categorical_cols: list[str]) -> list[str]:
    """Extract feature names from fitted pipeline."""
    preprocessor = pipeline.named_steps["preprocessor"]
    feature_names = []

    # Numeric features
    feature_names.extend(numeric_cols)

    # Binary features
    feature_names.extend(binary_cols)

    # Categorical features (one-hot encoded)
    if categorical_cols:
        cat_transformer = preprocessor.named_transformers_.get("cat")
        if cat_transformer is not None and hasattr(cat_transformer, "get_feature_names_out"):
            cat_names = cat_transformer.get_feature_names_out(categorical_cols)
            feature_names.extend(cat_names)

    return feature_names


def _compute_model_hash(feature_list: list[str], train_max_period: int) -> str:
    """Compute hash of model configuration."""
    config_str = json.dumps({
        "features": sorted(feature_list),
        "train_max_launch_period_id": train_max_period,
        "model": "LogisticRegression",
        "solver": "liblinear",
        "class_weight": "balanced",
    }, sort_keys=True)
    return hashlib.sha256(config_str.encode()).hexdigest()[:12]


def main() -> int:
    parser = argparse.ArgumentParser(description="Train ML v0 (Logistic Regression).")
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
        default="OUT/data/processed/ml_predictions_v0.parquet",
        help="Output predictions parquet.",
    )
    parser.add_argument(
        "--out-csv",
        default="OUT/outputs/tables/ml_predictions_v0.csv",
        help="Output predictions CSV.",
    )
    parser.add_argument(
        "--out-log",
        default="OUT/outputs/logs/ml_v0_train_report.txt",
        help="Output training report.",
    )
    parser.add_argument(
        "--train-max-launch-period-id",
        type=int,
        default=8091,
        help="Max launch_period_id for training (inclusive). Test is everything after.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs.")
    args = parser.parse_args()

    snapshots_path = Path(args.snapshots)
    outcomes_path = Path(args.outcomes)
    out_parquet = Path(args.out_parquet)
    out_csv = Path(args.out_csv)
    out_log = Path(args.out_log)
    train_max = args.train_max_launch_period_id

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
    print(f"Loaded {len(df):,} rows (label_ok=TRUE)")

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
        raise SystemExit("No training data. Check --train-max-launch-period-id.")
    if len(test_df) == 0:
        raise SystemExit("No test data. Check --train-max-launch-period-id.")

    # Train model
    pipeline = _train_model(train_df, feature_cols, numeric_cols, binary_cols, categorical_cols)

    # Predict on all data
    X_all = df[feature_cols]
    df["route_score_ml_v0"] = pipeline.predict_proba(X_all)[:, 1]

    # Compute metrics
    train_preds = df[df["launch_period_id"] <= train_max]
    test_preds = df[df["launch_period_id"] > train_max]

    # Baseline
    train_baseline = train_preds["success_h2"].mean()
    test_baseline = test_preds["success_h2"].mean()
    full_baseline = df["success_h2"].mean()

    # AUC
    train_auc = roc_auc_score(train_preds["success_h2"], train_preds["route_score_ml_v0"])
    test_auc = roc_auc_score(test_preds["success_h2"], test_preds["route_score_ml_v0"])

    # Hit@K
    train_hit10 = _compute_hit_at_k(train_preds, "route_score_ml_v0", 0.10)
    train_hit20 = _compute_hit_at_k(train_preds, "route_score_ml_v0", 0.20)
    test_hit10 = _compute_hit_at_k(test_preds, "route_score_ml_v0", 0.10)
    test_hit20 = _compute_hit_at_k(test_preds, "route_score_ml_v0", 0.20)

    # Gradient
    train_gradient = _compute_gradient(train_preds, "route_score_ml_v0")
    test_gradient = _compute_gradient(test_preds, "route_score_ml_v0")

    # Calibration
    train_mean_pred_y1 = train_preds[train_preds["success_h2"] == True]["route_score_ml_v0"].mean()
    train_mean_pred_y0 = train_preds[train_preds["success_h2"] == False]["route_score_ml_v0"].mean()
    test_mean_pred_y1 = test_preds[test_preds["success_h2"] == True]["route_score_ml_v0"].mean()
    test_mean_pred_y0 = test_preds[test_preds["success_h2"] == False]["route_score_ml_v0"].mean()

    # Get coefficients
    classifier = pipeline.named_steps["classifier"]
    feature_names = _get_feature_names(pipeline, numeric_cols, binary_cols, categorical_cols)
    coefs = classifier.coef_[0]

    # Sort by absolute value
    coef_df = pd.DataFrame({"feature": feature_names, "coef": coefs})
    coef_df["abs_coef"] = coef_df["coef"].abs()
    coef_df = coef_df.sort_values("abs_coef", ascending=False)

    # Model hash
    model_hash = _compute_model_hash(feature_cols, train_max)

    # Build report
    report_lines = [
        "# ML v0 Training Report",
        f"Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        "## Configuration",
        f"- Model: LogisticRegression (liblinear, balanced)",
        f"- train_max_launch_period_id: {train_max}",
        f"- model_hash: {model_hash}",
        f"- Features: {len(feature_cols)} total ({len(numeric_cols)} numeric, {len(binary_cols)} binary, {len(categorical_cols)} categorical)",
        "",
        "## Data Summary",
        f"- Total rows (label_ok=TRUE): {len(df):,}",
        f"- Train rows: {len(train_preds):,}",
        f"- Test rows: {len(test_preds):,}",
        "",
        "## Metrics",
        "",
        "### Train Set",
        f"- Baseline success rate: {train_baseline:.3f}",
        f"- AUC: {train_auc:.3f}",
        f"- hit@10%: {train_hit10:.3f}",
        f"- hit@20%: {train_hit20:.3f}",
        f"- Gradient (d10-d1): {train_gradient:.3f}",
        f"- Mean pred (y=1): {train_mean_pred_y1:.3f}",
        f"- Mean pred (y=0): {train_mean_pred_y0:.3f}",
        "",
        "### Test Set",
        f"- Baseline success rate: {test_baseline:.3f}",
        f"- AUC: {test_auc:.3f}",
        f"- hit@10%: {test_hit10:.3f}",
        f"- hit@20%: {test_hit20:.3f}",
        f"- Gradient (d10-d1): {test_gradient:.3f}",
        f"- Mean pred (y=1): {test_mean_pred_y1:.3f}",
        f"- Mean pred (y=0): {test_mean_pred_y0:.3f}",
        "",
        "## Top Coefficients (by absolute value)",
        "| Rank | Feature | Coefficient |",
        "| --- | --- | --- |",
    ]

    for i, row in coef_df.head(15).iterrows():
        rank = coef_df.index.get_loc(i) + 1
        report_lines.append(f"| {rank} | {row['feature']} | {row['coef']:.4f} |")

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
        "route_score_ml_v0",
    ]].copy()
    output_df["model_version"] = "ml_v0"
    output_df["train_max_launch_period_id"] = train_max
    output_df["feature_list_json"] = json.dumps(feature_cols)
    output_df["model_hash"] = model_hash

    # Write outputs
    con.execute("CREATE TABLE output AS SELECT * FROM output_df")
    con.execute(f"COPY output TO '{out_parquet}' (FORMAT PARQUET)")
    con.execute(f"COPY output TO '{out_csv}' (FORMAT CSV, HEADER TRUE)")
    print(f"Wrote {out_parquet} ({len(output_df):,} rows)")
    print(f"Wrote {out_csv}")

    # Print summary
    print("\n=== ML v0 Training Summary ===")
    print(f"Test AUC: {test_auc:.3f}")
    print(f"Test hit@10%: {test_hit10:.3f}")
    print(f"Test Gradient: {test_gradient:.3f}")
    print(f"Test Baseline: {test_baseline:.3f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
