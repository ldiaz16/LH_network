#!/usr/bin/env python3
"""Build backtest report for ML v1 Hybrid predictions with V2.2 comparison."""
from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd


def _compute_decile_table(df: pd.DataFrame, score_col: str) -> pd.DataFrame:
    """Compute decile calibration table."""
    df = df.copy()
    df["decile"] = pd.qcut(df[score_col], 10, labels=False, duplicates="drop") + 1

    decile_stats = df.groupby("decile").agg(
        n=("success_h2", "count"),
        success_rate=("success_h2", "mean"),
        avg_score=(score_col, "mean"),
    ).reset_index()

    return decile_stats


def _compute_hit_at_k(df: pd.DataFrame, score_col: str, k_pct: float) -> tuple[float, int]:
    """Compute hit@k% on dataframe."""
    if len(df) == 0:
        return 0.0, 0
    n_top = max(1, int(len(df) * k_pct))
    top_df = df.nlargest(n_top, score_col)
    return top_df["success_h2"].mean(), n_top


def _compute_gradient(df: pd.DataFrame, score_col: str) -> tuple[float, float, float]:
    """Compute decile gradient and return d1, d10, gradient."""
    if len(df) < 10:
        return 0.0, 0.0, 0.0
    df = df.copy()
    df["decile"] = pd.qcut(df[score_col], 10, labels=False, duplicates="drop") + 1
    decile_stats = df.groupby("decile")["success_h2"].mean()
    d1 = decile_stats.iloc[0] if len(decile_stats) > 0 else 0.0
    d10 = decile_stats.iloc[-1] if len(decile_stats) > 0 else 0.0
    return d1, d10, d10 - d1


def _compute_error_buckets(df: pd.DataFrame, score_col: str) -> pd.DataFrame:
    """Compute FP/FN error buckets by decile."""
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


def _compute_lag_sensitivity(df: pd.DataFrame, score_col: str) -> pd.DataFrame:
    """Compute metrics by decision_lag_q."""
    lag_stats = []
    for lag in sorted(df["decision_lag_q"].unique()):
        lag_df = df[df["decision_lag_q"] == lag]
        if len(lag_df) < 10:
            continue

        n = len(lag_df)
        success_rate = lag_df["success_h2"].mean()
        avg_score = lag_df[score_col].mean()

        _, _, gradient = _compute_gradient(lag_df, score_col)
        hit10, _ = _compute_hit_at_k(lag_df, score_col, 0.10)

        lag_stats.append({
            "decision_lag_q": lag,
            "n": n,
            "success_rate": success_rate,
            "avg_score": avg_score,
            "gradient": gradient,
            "hit10": hit10,
        })

    return pd.DataFrame(lag_stats)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build backtest report for ML v1 Hybrid.")
    parser.add_argument(
        "--predictions",
        default="OUT/data/processed/ml_predictions_v1_residual.parquet",
        help="ML v1 predictions parquet.",
    )
    parser.add_argument(
        "--score-col",
        default="route_score_hybrid_v1",
        help="Score column to evaluate.",
    )
    parser.add_argument(
        "--out-report",
        default="OUT/outputs/reports/backtest_hybrid_v1.md",
        help="Output markdown report.",
    )
    parser.add_argument(
        "--out-deciles-csv",
        default="OUT/outputs/tables/backtest_hybrid_v1_deciles.csv",
        help="Output deciles CSV.",
    )
    parser.add_argument(
        "--out-error-buckets-csv",
        default="OUT/outputs/tables/backtest_hybrid_v1_error_buckets.csv",
        help="Output error buckets CSV.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs.")
    args = parser.parse_args()

    predictions_path = Path(args.predictions)
    score_col = args.score_col
    out_report = Path(args.out_report)
    out_deciles = Path(args.out_deciles_csv)
    out_errors = Path(args.out_error_buckets_csv)

    # Check inputs
    if not predictions_path.exists():
        raise SystemExit(f"Missing input: {predictions_path}")

    # Check outputs
    if not args.overwrite:
        for p in [out_report, out_deciles, out_errors]:
            if p.exists():
                raise SystemExit(f"Output exists: {p}. Use --overwrite to replace.")

    # Create output dirs
    for p in [out_report, out_deciles, out_errors]:
        p.parent.mkdir(parents=True, exist_ok=True)

    # Load data
    con = duckdb.connect(":memory:")
    df = con.execute(f"""
        SELECT *
        FROM parquet_scan('{predictions_path}')
        WHERE label_ok = TRUE
          AND {score_col} IS NOT NULL
    """).df()

    print(f"Loaded {len(df):,} rows with score")

    if len(df) == 0:
        raise SystemExit("No data to evaluate.")

    # Get metadata
    model_version = df["model_version"].iloc[0] if "model_version" in df.columns else "unknown"
    train_max = df["train_max_launch_period_id"].iloc[0] if "train_max_launch_period_id" in df.columns else "unknown"
    model_hash = df["model_hash"].iloc[0] if "model_hash" in df.columns else "unknown"
    alpha = df["alpha"].iloc[0] if "alpha" in df.columns else "unknown"

    # Split into train/test (handle numpy types)
    import numpy as np
    if isinstance(train_max, (int, float, np.integer, np.floating)):
        train_df = df[df["launch_period_id"] <= train_max]
        test_df = df[df["launch_period_id"] > train_max]
    else:
        train_df = pd.DataFrame()
        test_df = df

    # Use test set for primary evaluation
    eval_df = test_df if len(test_df) > 0 else df
    eval_label = "Test" if len(test_df) > 0 else "Full"

    baseline = eval_df["success_h2"].mean()

    # Compute V2.2 metrics for comparison
    v22_hit10, _ = _compute_hit_at_k(eval_df, "route_score_v2_2", 0.10)
    v22_hit20, _ = _compute_hit_at_k(eval_df, "route_score_v2_2", 0.20)
    v22_d1, v22_d10, v22_gradient = _compute_gradient(eval_df, "route_score_v2_2")

    # Compute Hybrid metrics
    hybrid_hit10, n10 = _compute_hit_at_k(eval_df, score_col, 0.10)
    hybrid_hit20, n20 = _compute_hit_at_k(eval_df, score_col, 0.20)
    hybrid_d1, hybrid_d10, hybrid_gradient = _compute_gradient(eval_df, score_col)

    # Decile table
    decile_table = _compute_decile_table(eval_df, score_col)

    # Error buckets
    error_buckets = _compute_error_buckets(eval_df, score_col)

    # Lag sensitivity
    lag_table = _compute_lag_sensitivity(eval_df, score_col)

    # Audit flag analysis
    has_audit_flags = "audit_fp_risk" in eval_df.columns and "audit_fn_risk" in eval_df.columns

    if has_audit_flags:
        fp_flagged = eval_df[eval_df["audit_fp_risk"] == True]
        fp_unflagged = eval_df[eval_df["audit_fp_risk"] == False]
        fp_count = len(fp_flagged)
        fp_flagged_rate = fp_flagged["success_h2"].mean() if len(fp_flagged) > 0 else None
        fp_unflagged_rate = fp_unflagged["success_h2"].mean() if len(fp_unflagged) > 0 else None

        fn_flagged = eval_df[eval_df["audit_fn_risk"] == True]
        fn_unflagged = eval_df[eval_df["audit_fn_risk"] == False]
        fn_count = len(fn_flagged)
        fn_flagged_rate = fn_flagged["success_h2"].mean() if len(fn_flagged) > 0 else None
        fn_unflagged_rate = fn_unflagged["success_h2"].mean() if len(fn_unflagged) > 0 else None
    else:
        fp_count = fn_count = 0
        fp_flagged_rate = fp_unflagged_rate = None
        fn_flagged_rate = fn_unflagged_rate = None

    # Build report
    report_lines = [
        f"# Backtest Hybrid v1 - {date.today()}",
        "",
        "## Configuration",
        f"- score_col: `{score_col}`",
        f"- model_version: {model_version}",
        f"- model_hash: {model_hash}",
        f"- train_max_launch_period_id: {train_max}",
        f"- alpha: {alpha}",
        "",
        "## Delta vs V2.2 (Primary Metrics)",
        "",
        "| Metric | V2.2 | Hybrid v1 | Delta |",
        "| --- | --- | --- | --- |",
        f"| hit@10% | {v22_hit10:.3f} | {hybrid_hit10:.3f} | {hybrid_hit10 - v22_hit10:+.3f} |",
        f"| hit@20% | {v22_hit20:.3f} | {hybrid_hit20:.3f} | {hybrid_hit20 - v22_hit20:+.3f} |",
        f"| Gradient (d10-d1) | {v22_gradient:.3f} | {hybrid_gradient:.3f} | {hybrid_gradient - v22_gradient:+.3f} |",
        f"| Decile 1 | {v22_d1:.3f} | {hybrid_d1:.3f} | {hybrid_d1 - v22_d1:+.3f} |",
        f"| Decile 10 | {v22_d10:.3f} | {hybrid_d10:.3f} | {hybrid_d10 - v22_d10:+.3f} |",
        "",
        "## Data Summary",
        f"- Total rows (label_ok=TRUE, with score): {len(df):,}",
        f"- Train rows: {len(train_df):,}",
        f"- Test rows: {len(test_df):,}",
        f"- Evaluation set: {eval_label} ({len(eval_df):,} rows)",
        f"- Baseline success rate: {baseline:.3f}",
        "",
        "## Key Metrics (Hybrid v1)",
        f"- **Gradient (d10 - d1)**: {hybrid_gradient:.3f}",
        f"- **hit@10%**: {hybrid_hit10:.3f}",
        f"- **hit@20%**: {hybrid_hit20:.3f}",
        "",
        "## Decile Calibration Table",
        "| decile | n | success_rate | avg_score |",
        "| --- | --- | --- | --- |",
    ]

    for _, row in decile_table.iterrows():
        report_lines.append(
            f"| {int(row['decile'])} | {int(row['n'])} | {row['success_rate']:.3f} | {row['avg_score']:.3f} |"
        )

    report_lines.extend([
        "",
        "## Hit@K Table",
        "| metric | success_rate | n |",
        "| --- | --- | --- |",
        f"| hit@10% | {hybrid_hit10:.3f} | {n10} |",
        f"| hit@20% | {hybrid_hit20:.3f} | {n20} |",
        "",
        "## Lag Sensitivity Table",
        "| lag | n | success_rate | avg_score | gradient | hit@10% |",
        "| --- | --- | --- | --- | --- | --- |",
    ])

    for _, row in lag_table.iterrows():
        report_lines.append(
            f"| {row['decision_lag_q']} | {int(row['n'])} | {row['success_rate']:.3f} | {row['avg_score']:.3f} | {row['gradient']:.3f} | {row['hit10']:.3f} |"
        )

    report_lines.extend([
        "",
        "## Error Buckets by Decile",
        "| decile | n | TP | FP | TN | FN | avg_score |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ])

    for _, row in error_buckets.iterrows():
        report_lines.append(
            f"| {int(row['decile'])} | {int(row['n'])} | {int(row['tp'])} | {int(row['fp'])} | {int(row['tn'])} | {int(row['fn'])} | {row['avg_score']:.3f} |"
        )

    # Audit flags section
    if has_audit_flags:
        report_lines.extend([
            "",
            "## Audit Flags Analysis",
            "",
            "### FP Risk (high V2.2 score, ML predicts failure)",
            f"- Flagged count: {fp_count}",
            f"- Flagged success rate: {fp_flagged_rate:.3f}" if fp_flagged_rate is not None else "- Flagged success rate: N/A",
            f"- Unflagged success rate: {fp_unflagged_rate:.3f}" if fp_unflagged_rate is not None else "- Unflagged success rate: N/A",
            "",
            "### FN Risk (low V2.2 score, ML predicts success)",
            f"- Flagged count: {fn_count}",
            f"- Flagged success rate: {fn_flagged_rate:.3f}" if fn_flagged_rate is not None else "- Flagged success rate: N/A",
            f"- Unflagged success rate: {fn_unflagged_rate:.3f}" if fn_unflagged_rate is not None else "- Unflagged success rate: N/A",
        ])

    # Conclusion
    degraded = (hybrid_hit10 - v22_hit10) < -0.02 or hybrid_gradient < 0
    if degraded:
        conclusion = f"**Warning**: Hybrid score may degrade V2.2 (hit@10 delta: {hybrid_hit10 - v22_hit10:+.3f}, gradient: {hybrid_gradient:.3f})."
    elif hybrid_gradient > 0:
        conclusion = f"**Positive gradient (+{hybrid_gradient:.3f})**: Hybrid v1 maintains directional calibration."
    else:
        conclusion = f"**Flat/negative gradient ({hybrid_gradient:.3f})**: May need tuning."

    report_lines.extend([
        "",
        "## Conclusion",
        conclusion,
    ])

    report_text = "\n".join(report_lines)

    # Write outputs
    out_report.write_text(report_text, encoding="utf-8")
    print(f"Wrote {out_report}")

    decile_table.to_csv(out_deciles, index=False)
    print(f"Wrote {out_deciles}")

    error_buckets.to_csv(out_errors, index=False)
    print(f"Wrote {out_errors}")

    # Print summary
    print(f"\n=== Hybrid v1 Backtest Summary ({eval_label} Set) ===")
    print(f"V2.2 hit@10%: {v22_hit10:.3f} -> Hybrid: {hybrid_hit10:.3f} (delta: {hybrid_hit10 - v22_hit10:+.3f})")
    print(f"V2.2 gradient: {v22_gradient:.3f} -> Hybrid: {hybrid_gradient:.3f} (delta: {hybrid_gradient - v22_gradient:+.3f})")
    print(f"Baseline: {baseline:.3f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
