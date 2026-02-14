#!/usr/bin/env python3
"""Consolidated ML training scripts.

Subcommands:
    v0        Train ML v0 (Logistic Regression baseline)
    residual  Train ML v1 Residual model on top of V2.2 heuristic
"""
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# =============================================================================
# SHARED UTILITIES
# =============================================================================


def _compute_hit_at_k(df: pd.DataFrame, score_col: str, k_pct: float) -> tuple[float, int]:
    if len(df) == 0:
        return 0.0, 0
    n_top = max(1, int(len(df) * k_pct))
    top_df = df.nlargest(n_top, score_col)
    return top_df["success_h2"].mean(), n_top


def _compute_gradient(df: pd.DataFrame, score_col: str) -> tuple[float, float, float]:
    if len(df) < 10:
        return 0.0, 0.0, 0.0
    df = df.copy()
    df["decile"] = pd.qcut(df[score_col], 10, labels=False, duplicates="drop") + 1
    decile_stats = df.groupby("decile")["success_h2"].mean()
    d1 = decile_stats.iloc[0] if len(decile_stats) > 0 else 0.0
    d10 = decile_stats.iloc[-1] if len(decile_stats) > 0 else 0.0
    return d1, d10, d10 - d1


# =============================================================================
# V0 SUBCOMMAND - Logistic Regression
# =============================================================================


V0_NUMERIC_FEATURES = [
    "orig_carrier_dep_t4q", "dest_carrier_dep_t4q", "orig_carrier_pax_t4q", "dest_carrier_pax_t4q",
    "market_pax_t4q", "market_dep_t4q", "market_num_carriers_t4q", "market_top_carrier_share_t4q",
    "market_pax_std_t4q", "orig_total_dep_std_t4q", "orig_intl_dep_t4q", "dest_intl_dep_t4q",
    "demand_headroom_base", "presence_share_base", "alliance_support_score", "presence_effective",
]
V0_BINARY_FEATURES = ["disruptor_flag"]
V0_CATEGORICAL_FEATURES = ["carrier_alliance", "decision_lag_q"]


def _build_dataset_v0(con: duckdb.DuckDBPyConnection, snapshots_path: Path, outcomes_path: Path) -> pd.DataFrame:
    query = f"""
    SELECT s.carrier, s.orig, s.dest, s.launch_period, s.launch_period_id, s.decision_lag_q, s.decision_period_id,
        COALESCE(s.orig_carrier_dep_t4q, 0) AS orig_carrier_dep_t4q, COALESCE(s.dest_carrier_dep_t4q, 0) AS dest_carrier_dep_t4q,
        COALESCE(s.orig_carrier_pax_t4q, 0) AS orig_carrier_pax_t4q, COALESCE(s.dest_carrier_pax_t4q, 0) AS dest_carrier_pax_t4q,
        COALESCE(s.market_pax_t4q, 0) AS market_pax_t4q, COALESCE(s.market_dep_t4q, 0) AS market_dep_t4q,
        COALESCE(s.market_num_carriers_t4q, 0) AS market_num_carriers_t4q, COALESCE(s.market_top_carrier_share_t4q, 0) AS market_top_carrier_share_t4q,
        COALESCE(s.market_pax_std_t4q, 0) AS market_pax_std_t4q, COALESCE(s.orig_total_dep_std_t4q, 0) AS orig_total_dep_std_t4q,
        COALESCE(s.orig_intl_dep_t4q, 0) AS orig_intl_dep_t4q, COALESCE(s.dest_intl_dep_t4q, 0) AS dest_intl_dep_t4q,
        COALESCE(s.demand_headroom_base, 0) AS demand_headroom_base, COALESCE(s.presence_share_base, 0) AS presence_share_base,
        COALESCE(s.alliance_support_score, 0) AS alliance_support_score, COALESCE(s.presence_effective, 0) AS presence_effective,
        CASE WHEN s.disruptor_flag THEN 1 ELSE 0 END AS disruptor_flag,
        COALESCE(s.carrier_alliance, 'NONE') AS carrier_alliance, CAST(s.decision_lag_q AS VARCHAR) AS decision_lag_q,
        o.success_h2, o.label_ok, o.label_tier
    FROM parquet_scan('{snapshots_path}') s
    JOIN parquet_scan('{outcomes_path}') o ON UPPER(TRIM(s.carrier)) = UPPER(TRIM(o.carrier))
       AND UPPER(TRIM(s.orig)) = UPPER(TRIM(o.orig)) AND UPPER(TRIM(s.dest)) = UPPER(TRIM(o.dest))
       AND s.launch_period = o.launch_period
    WHERE o.label_ok = TRUE
    """
    return con.execute(query).df()


def _train_model_v0(train_df: pd.DataFrame, feature_cols: list[str], numeric_cols: list[str],
                    binary_cols: list[str], categorical_cols: list[str]) -> Pipeline:
    transformers = []
    if numeric_cols:
        transformers.append(("num", StandardScaler(), numeric_cols))
    if binary_cols:
        transformers.append(("bin", "passthrough", binary_cols))
    if categorical_cols:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols))
    preprocessor = ColumnTransformer(transformers, remainder="drop")
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(solver="liblinear", class_weight="balanced", max_iter=1000, random_state=42)),
    ])
    pipeline.fit(train_df[feature_cols], train_df["success_h2"].astype(int))
    return pipeline


def _get_feature_names_v0(pipeline: Pipeline, numeric_cols: list[str], binary_cols: list[str], categorical_cols: list[str]) -> list[str]:
    preprocessor = pipeline.named_steps["preprocessor"]
    feature_names = list(numeric_cols) + list(binary_cols)
    if categorical_cols:
        cat_transformer = preprocessor.named_transformers_.get("cat")
        if cat_transformer is not None and hasattr(cat_transformer, "get_feature_names_out"):
            feature_names.extend(cat_transformer.get_feature_names_out(categorical_cols))
    return feature_names


def cmd_v0(args: argparse.Namespace) -> int:
    """Train ML v0 (Logistic Regression)."""
    snapshots_path, outcomes_path = Path(args.snapshots), Path(args.outcomes)
    out_parquet, out_csv, out_log = Path(args.out_parquet), Path(args.out_csv), Path(args.out_log)
    train_max = args.train_max_launch_period_id

    for p in [snapshots_path, outcomes_path]:
        if not p.exists():
            raise SystemExit(f"Missing input: {p}")

    if not args.overwrite:
        for p in [out_parquet, out_csv, out_log]:
            if p.exists():
                raise SystemExit(f"Output exists: {p}. Use --overwrite.")

    for p in [out_parquet, out_csv, out_log]:
        p.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(":memory:")
    df = _build_dataset_v0(con, snapshots_path, outcomes_path)
    print(f"Loaded {len(df):,} rows (label_ok=TRUE)")

    all_features = V0_NUMERIC_FEATURES + V0_BINARY_FEATURES + V0_CATEGORICAL_FEATURES
    feature_cols = [c for c in all_features if c in df.columns]
    numeric_cols = [c for c in V0_NUMERIC_FEATURES if c in df.columns]
    binary_cols = [c for c in V0_BINARY_FEATURES if c in df.columns]
    categorical_cols = [c for c in V0_CATEGORICAL_FEATURES if c in df.columns]

    train_df = df[df["launch_period_id"] <= train_max].copy()
    test_df = df[df["launch_period_id"] > train_max].copy()
    print(f"Train: {len(train_df):,} rows, Test: {len(test_df):,} rows")

    if len(train_df) == 0 or len(test_df) == 0:
        raise SystemExit("Insufficient data.")

    pipeline = _train_model_v0(train_df, feature_cols, numeric_cols, binary_cols, categorical_cols)
    df["route_score_ml_v0"] = pipeline.predict_proba(df[feature_cols])[:, 1]

    train_preds = df[df["launch_period_id"] <= train_max]
    test_preds = df[df["launch_period_id"] > train_max]

    train_auc = roc_auc_score(train_preds["success_h2"], train_preds["route_score_ml_v0"])
    test_auc = roc_auc_score(test_preds["success_h2"], test_preds["route_score_ml_v0"])
    train_hit10, _ = _compute_hit_at_k(train_preds, "route_score_ml_v0", 0.10)
    test_hit10, _ = _compute_hit_at_k(test_preds, "route_score_ml_v0", 0.10)
    _, _, train_gradient = _compute_gradient(train_preds, "route_score_ml_v0")
    _, _, test_gradient = _compute_gradient(test_preds, "route_score_ml_v0")

    classifier = pipeline.named_steps["classifier"]
    feature_names = _get_feature_names_v0(pipeline, numeric_cols, binary_cols, categorical_cols)
    coef_df = pd.DataFrame({"feature": feature_names, "coef": classifier.coef_[0]})
    coef_df["abs_coef"] = coef_df["coef"].abs()
    coef_df = coef_df.sort_values("abs_coef", ascending=False)

    model_hash = hashlib.sha256(json.dumps({"features": sorted(feature_cols), "train_max": train_max}, sort_keys=True).encode()).hexdigest()[:12]

    report_lines = [
        "# ML v0 Training Report", f"Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}", "",
        "## Configuration", f"- Model: LogisticRegression", f"- train_max: {train_max}", f"- model_hash: {model_hash}", "",
        "## Metrics", f"### Train: AUC={train_auc:.3f}, hit@10%={train_hit10:.3f}, gradient={train_gradient:.3f}",
        f"### Test: AUC={test_auc:.3f}, hit@10%={test_hit10:.3f}, gradient={test_gradient:.3f}", "",
        "## Top Coefficients", "| Feature | Coefficient |", "| --- | --- |",
    ]
    for _, row in coef_df.head(15).iterrows():
        report_lines.append(f"| {row['feature']} | {row['coef']:.4f} |")

    out_log.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"Wrote {out_log}")

    output_df = df[["carrier", "orig", "dest", "launch_period", "launch_period_id", "decision_lag_q",
                    "decision_period_id", "success_h2", "label_ok", "label_tier", "route_score_ml_v0"]].copy()
    output_df["model_version"], output_df["train_max_launch_period_id"], output_df["model_hash"] = "ml_v0", train_max, model_hash

    con.execute("CREATE TABLE output AS SELECT * FROM output_df")
    con.execute(f"COPY output TO '{out_parquet}' (FORMAT PARQUET)")
    con.execute(f"COPY output TO '{out_csv}' (FORMAT CSV, HEADER TRUE)")
    print(f"Wrote {out_parquet} ({len(output_df):,} rows)")
    print(f"Wrote {out_csv}")

    print(f"\n=== ML v0 Summary === Test AUC: {test_auc:.3f}, hit@10%: {test_hit10:.3f}, gradient: {test_gradient:.3f}")
    return 0


# =============================================================================
# RESIDUAL SUBCOMMAND - GradientBoosting Residual
# =============================================================================


V1_NUMERIC_FEATURES = [
    "route_score_v2_2", "market_num_carriers_t4q", "market_top_carrier_share_t4q", "market_pax_std_t4q",
    "orig_intl_dep_t4q", "dest_intl_dep_t4q", "alliance_support_score", "presence_effective", "demand_headroom_base",
]
V1_BINARY_FEATURES = ["disruptor_flag"]
V1_CATEGORICAL_FEATURES = ["carrier_alliance", "decision_lag_q"]


def _build_dataset_residual(con: duckdb.DuckDBPyConnection, snapshots_path: Path, outcomes_path: Path) -> pd.DataFrame:
    query = f"""
    SELECT s.carrier, s.orig, s.dest, s.launch_period, s.launch_period_id, s.decision_lag_q, s.decision_period_id,
        COALESCE(s.route_score_v2_2, 0) AS route_score_v2_2,
        COALESCE(s.market_num_carriers_t4q, 0) AS market_num_carriers_t4q, COALESCE(s.market_top_carrier_share_t4q, 0) AS market_top_carrier_share_t4q,
        COALESCE(s.market_pax_std_t4q, 0) AS market_pax_std_t4q, COALESCE(s.orig_intl_dep_t4q, 0) AS orig_intl_dep_t4q,
        COALESCE(s.dest_intl_dep_t4q, 0) AS dest_intl_dep_t4q, COALESCE(s.alliance_support_score, 0) AS alliance_support_score,
        COALESCE(s.presence_effective, 0) AS presence_effective, COALESCE(s.demand_headroom_base, 0) AS demand_headroom_base,
        CASE WHEN s.disruptor_flag THEN 1 ELSE 0 END AS disruptor_flag,
        COALESCE(s.carrier_alliance, 'NONE') AS carrier_alliance, CAST(s.decision_lag_q AS VARCHAR) AS decision_lag_q,
        o.success_h2, o.label_ok, o.label_tier
    FROM parquet_scan('{snapshots_path}') s
    JOIN parquet_scan('{outcomes_path}') o ON UPPER(TRIM(s.carrier)) = UPPER(TRIM(o.carrier))
       AND UPPER(TRIM(s.orig)) = UPPER(TRIM(o.orig)) AND UPPER(TRIM(s.dest)) = UPPER(TRIM(o.dest))
       AND s.launch_period = o.launch_period
    WHERE o.label_ok = TRUE AND s.route_score_v2_2 IS NOT NULL
    """
    return con.execute(query).df()


def _train_residual_model(train_df: pd.DataFrame, feature_cols: list[str], numeric_cols: list[str],
                          binary_cols: list[str], categorical_cols: list[str]) -> Pipeline:
    transformers = []
    if numeric_cols:
        transformers.append(("num", StandardScaler(), numeric_cols))
    if binary_cols:
        transformers.append(("bin", "passthrough", binary_cols))
    if categorical_cols:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols))
    preprocessor = ColumnTransformer(transformers, remainder="drop")
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8, random_state=42)),
    ])
    y_residual = train_df["success_h2"].astype(float) - train_df["route_score_v2_2"]
    pipeline.fit(train_df[feature_cols], y_residual)
    return pipeline


def _get_feature_importances(pipeline: Pipeline, numeric_cols: list[str], binary_cols: list[str], categorical_cols: list[str]) -> pd.DataFrame:
    regressor = pipeline.named_steps["regressor"]
    preprocessor = pipeline.named_steps["preprocessor"]
    feature_names = list(numeric_cols) + list(binary_cols)
    if categorical_cols:
        cat_transformer = preprocessor.named_transformers_.get("cat")
        if cat_transformer and hasattr(cat_transformer, "get_feature_names_out"):
            feature_names.extend(cat_transformer.get_feature_names_out(categorical_cols))
    imp_df = pd.DataFrame({"feature": feature_names[:len(regressor.feature_importances_)], "importance": regressor.feature_importances_})
    return imp_df.sort_values("importance", ascending=False)


def cmd_residual(args: argparse.Namespace) -> int:
    """Train ML v1 Residual model."""
    snapshots_path, outcomes_path = Path(args.snapshots), Path(args.outcomes)
    out_parquet, out_csv, out_log = Path(args.out_parquet), Path(args.out_csv), Path(args.out_log)
    train_max, alpha = args.train_max_launch_period_id, args.alpha

    for p in [snapshots_path, outcomes_path]:
        if not p.exists():
            raise SystemExit(f"Missing input: {p}")

    if not args.overwrite:
        for p in [out_parquet, out_csv, out_log]:
            if p.exists():
                raise SystemExit(f"Output exists: {p}. Use --overwrite.")

    for p in [out_parquet, out_csv, out_log]:
        p.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(":memory:")
    df = _build_dataset_residual(con, snapshots_path, outcomes_path)
    print(f"Loaded {len(df):,} rows")

    all_features = V1_NUMERIC_FEATURES + V1_BINARY_FEATURES + V1_CATEGORICAL_FEATURES
    feature_cols = [c for c in all_features if c in df.columns]
    numeric_cols = [c for c in V1_NUMERIC_FEATURES if c in df.columns]
    binary_cols = [c for c in V1_BINARY_FEATURES if c in df.columns]
    categorical_cols = [c for c in V1_CATEGORICAL_FEATURES if c in df.columns]

    train_df = df[df["launch_period_id"] <= train_max].copy()
    test_df = df[df["launch_period_id"] > train_max].copy()
    print(f"Train: {len(train_df):,} rows, Test: {len(test_df):,} rows")

    if len(train_df) == 0 or len(test_df) == 0:
        raise SystemExit("Insufficient data.")

    pipeline = _train_residual_model(train_df, feature_cols, numeric_cols, binary_cols, categorical_cols)
    df["residual_pred"] = pipeline.predict(df[feature_cols])
    df["route_score_hybrid_v1"] = np.clip(df["route_score_v2_2"] + alpha * df["residual_pred"], 0.0, 1.0)
    df["audit_fp_risk"] = (df["route_score_v2_2"] >= 0.80) & (df["residual_pred"] < -0.15)
    df["audit_fn_risk"] = (df["route_score_v2_2"] <= 0.20) & (df["residual_pred"] > 0.15)

    test_preds = df[df["launch_period_id"] > train_max]

    test_residual_true = test_preds["success_h2"].astype(float) - test_preds["route_score_v2_2"]
    test_rmse = np.sqrt(mean_squared_error(test_residual_true, test_preds["residual_pred"]))
    test_mae = mean_absolute_error(test_residual_true, test_preds["residual_pred"])

    v22_hit10, _ = _compute_hit_at_k(test_preds, "route_score_v2_2", 0.10)
    hybrid_hit10, _ = _compute_hit_at_k(test_preds, "route_score_hybrid_v1", 0.10)
    _, _, v22_gradient = _compute_gradient(test_preds, "route_score_v2_2")
    _, _, hybrid_gradient = _compute_gradient(test_preds, "route_score_hybrid_v1")

    imp_df = _get_feature_importances(pipeline, numeric_cols, binary_cols, categorical_cols)
    model_hash = hashlib.sha256(json.dumps({"features": sorted(feature_cols), "train_max": train_max, "alpha": alpha}, sort_keys=True).encode()).hexdigest()[:12]

    report_lines = [
        "# ML v1 Residual Training Report", f"Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}", "",
        "## Configuration", f"- Model: GradientBoostingRegressor", f"- train_max: {train_max}", f"- alpha: {alpha}", f"- model_hash: {model_hash}", "",
        "## Test Metrics", f"- RMSE: {test_rmse:.4f}, MAE: {test_mae:.4f}",
        f"- V2.2 hit@10%: {v22_hit10:.3f} -> Hybrid: {hybrid_hit10:.3f} (delta: {hybrid_hit10 - v22_hit10:+.3f})",
        f"- V2.2 gradient: {v22_gradient:.3f} -> Hybrid: {hybrid_gradient:.3f}", "",
        "## Feature Importances", "| Feature | Importance |", "| --- | --- |",
    ]
    for _, row in imp_df.head(15).iterrows():
        report_lines.append(f"| {row['feature']} | {row['importance']:.4f} |")

    out_log.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"Wrote {out_log}")

    output_df = df[["carrier", "orig", "dest", "launch_period", "launch_period_id", "decision_lag_q", "decision_period_id",
                    "success_h2", "label_ok", "label_tier", "route_score_v2_2", "residual_pred", "route_score_hybrid_v1",
                    "audit_fp_risk", "audit_fn_risk"]].copy()
    output_df["model_version"], output_df["train_max_launch_period_id"], output_df["alpha"], output_df["model_hash"] = "ml_v1_residual", train_max, alpha, model_hash

    con.execute("CREATE TABLE output AS SELECT * FROM output_df")
    con.execute(f"COPY output TO '{out_parquet}' (FORMAT PARQUET)")
    con.execute(f"COPY output TO '{out_csv}' (FORMAT CSV, HEADER TRUE)")
    print(f"Wrote {out_parquet} ({len(output_df):,} rows)")
    print(f"Wrote {out_csv}")

    print(f"\n=== ML v1 Residual Summary === V2.2 hit@10%: {v22_hit10:.3f} -> Hybrid: {hybrid_hit10:.3f}")
    return 0


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================


def main() -> int:
    parser = argparse.ArgumentParser(description="Consolidated ML training scripts.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # v0 subcommand
    p_v0 = subparsers.add_parser("v0", help="Train ML v0 (Logistic Regression).")
    p_v0.add_argument("--snapshots", default="OUT/data/processed/decision_snapshots.parquet")
    p_v0.add_argument("--outcomes", default="OUT/data/processed/route_outcomes.parquet")
    p_v0.add_argument("--out-parquet", default="OUT/data/processed/ml_predictions_v0.parquet")
    p_v0.add_argument("--out-csv", default="OUT/outputs/tables/ml_predictions_v0.csv")
    p_v0.add_argument("--out-log", default="OUT/outputs/logs/ml_v0_train_report.txt")
    p_v0.add_argument("--train-max-launch-period-id", type=int, default=8091)
    p_v0.add_argument("--overwrite", action="store_true")
    p_v0.set_defaults(func=cmd_v0)

    # residual subcommand
    p_res = subparsers.add_parser("residual", help="Train ML v1 Residual model.")
    p_res.add_argument("--snapshots", default="OUT/data/processed/decision_snapshots.parquet")
    p_res.add_argument("--outcomes", default="OUT/data/processed/route_outcomes.parquet")
    p_res.add_argument("--out-parquet", default="OUT/data/processed/ml_predictions_v1_residual.parquet")
    p_res.add_argument("--out-csv", default="OUT/outputs/tables/ml_predictions_v1_residual.csv")
    p_res.add_argument("--out-log", default="OUT/outputs/logs/ml_v1_residual_train_report.txt")
    p_res.add_argument("--train-max-launch-period-id", type=int, default=8091)
    p_res.add_argument("--alpha", type=float, default=0.5, help="Residual mixing coefficient.")
    p_res.add_argument("--overwrite", action="store_true")
    p_res.set_defaults(func=cmd_residual)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
