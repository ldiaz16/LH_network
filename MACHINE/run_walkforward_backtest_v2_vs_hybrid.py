#!/usr/bin/env python3
"""Walk-forward backtest comparing V2.2 heuristic vs Hybrid v1 across time folds."""
from __future__ import annotations

import argparse
import math
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd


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
    # NTILE(10) with decile 10 = highest score
    df["decile"] = pd.qcut(df[score_col], 10, labels=False, duplicates="drop") + 1
    decile_stats = df.groupby("decile")["success_h2"].mean()
    d1 = decile_stats.iloc[0] if len(decile_stats) > 0 else 0.0
    d10 = decile_stats.iloc[-1] if len(decile_stats) > 0 else 0.0
    gradient = d10 - d1
    return d1, d10, gradient


def _compute_fold_metrics(df: pd.DataFrame, score_col: str, model_name: str, fold_name: str, test_year: int) -> dict:
    """Compute all metrics for a single fold and model."""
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


def _build_evaluation_df(
    con: duckdb.DuckDBPyConnection,
    snapshots_path: Path,
    outcomes_path: Path,
    hybrid_path: Path,
) -> pd.DataFrame:
    """Build evaluation dataframe joining all sources."""
    query = f"""
    WITH snap AS (
        SELECT
            carrier, orig, dest, launch_period, launch_period_id,
            route_score_v2_2
        FROM parquet_scan('{snapshots_path}')
        WHERE route_score_v2_2 IS NOT NULL
    ),
    out AS (
        SELECT
            carrier, orig, dest, launch_period, launch_period_id,
            success_h2, label_ok
        FROM parquet_scan('{outcomes_path}')
        WHERE label_ok = TRUE
    ),
    hyb AS (
        SELECT
            carrier, orig, dest, launch_period, launch_period_id,
            route_score_hybrid_v1, train_max_launch_period_id
        FROM parquet_scan('{hybrid_path}')
        WHERE route_score_hybrid_v1 IS NOT NULL
    )
    SELECT
        snap.carrier,
        snap.orig,
        snap.dest,
        snap.launch_period,
        snap.launch_period_id,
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


def _format_pct(val: float) -> str:
    """Format as percentage string."""
    return f"{val:.1%}"


def _format_float(val: float, decimals: int = 3) -> str:
    """Format float with specified decimals."""
    return f"{val:.{decimals}f}"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Walk-forward backtest comparing V2.2 vs Hybrid v1."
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
        "--hybrid",
        default="OUT/data/processed/ml_predictions_v1_residual.parquet",
        help="Hybrid v1 predictions parquet.",
    )
    parser.add_argument(
        "--out-report",
        default="OUT/outputs/reports/walkforward_v2_vs_hybrid.md",
        help="Output markdown report.",
    )
    parser.add_argument(
        "--out-folds-csv",
        default="OUT/outputs/tables/walkforward_v2_vs_hybrid_folds.csv",
        help="Output folds CSV.",
    )
    parser.add_argument(
        "--out-summary-csv",
        default="OUT/outputs/tables/walkforward_v2_vs_hybrid_summary.csv",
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
        default=30,
        help="Minimum rows per fold to include.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing outputs.",
    )
    args = parser.parse_args()

    snapshots_path = Path(args.snapshots)
    outcomes_path = Path(args.outcomes)
    hybrid_path = Path(args.hybrid)
    out_report = Path(args.out_report)
    out_folds_csv = Path(args.out_folds_csv)
    out_summary_csv = Path(args.out_summary_csv)
    test_years = [int(y.strip()) for y in args.years.split(",")]
    min_rows = args.min_rows

    # Check inputs
    for p in [snapshots_path, outcomes_path, hybrid_path]:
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

    # Load and join data
    con = duckdb.connect(":memory:")
    eval_df = _build_evaluation_df(con, snapshots_path, outcomes_path, hybrid_path)
    print(f"Loaded {len(eval_df):,} evaluation rows (label_ok=TRUE, both scores non-null)")

    if len(eval_df) == 0:
        raise SystemExit("No data to evaluate after joining and filtering.")

    # Get hybrid model metadata
    train_max = eval_df["train_max_launch_period_id"].iloc[0] if "train_max_launch_period_id" in eval_df.columns else None
    train_max_year = train_max // 4 if train_max else None

    # Data summary
    total_launches = eval_df["launch_key"].nunique()
    overall_baseline = eval_df["success_h2"].mean()

    print(f"Total launches: {total_launches:,}")
    print(f"Overall baseline success: {overall_baseline:.3f}")
    print(f"Hybrid train_max_launch_period_id: {train_max} (year ~{train_max_year})")

    # Compute fold metrics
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

        # V2.2 metrics
        v22_metrics = _compute_fold_metrics(
            year_df, "route_score_v2_2", "v2_2", fold_name, test_year
        )
        fold_results.append(v22_metrics)

        # Hybrid v1 metrics
        hybrid_metrics = _compute_fold_metrics(
            year_df, "route_score_hybrid_v1", "hybrid_v1", fold_name, test_year
        )
        fold_results.append(hybrid_metrics)

    if not fold_results:
        raise SystemExit("No folds had sufficient data.")

    # Create folds DataFrame
    folds_df = pd.DataFrame(fold_results)

    # Compute deltas per fold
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

    # Compute summary stats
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
            "min_hit20": model_df["hit20"].min(),
            "max_hit20": model_df["hit20"].max(),
            "mean_gradient": model_df["gradient"].mean(),
            "min_gradient": model_df["gradient"].min(),
            "max_gradient": model_df["gradient"].max(),
        })

    # Compute delta summary
    delta_df = pd.DataFrame(delta_rows)
    summary_rows.append({
        "model": "delta_hybrid_minus_v22",
        "n_folds": len(delta_df),
        "mean_baseline": 0.0,  # N/A for delta
        "mean_hit10": delta_df["hit10"].mean(),
        "min_hit10": delta_df["hit10"].min(),
        "max_hit10": delta_df["hit10"].max(),
        "mean_hit20": delta_df["hit20"].mean(),
        "min_hit20": delta_df["hit20"].min(),
        "max_hit20": delta_df["hit20"].max(),
        "mean_gradient": delta_df["gradient"].mean(),
        "min_gradient": delta_df["gradient"].min(),
        "max_gradient": delta_df["gradient"].max(),
    })

    summary_df = pd.DataFrame(summary_rows)

    # Identify notable findings
    v22_negative_gradient_years = []
    hybrid_better_years = []

    for test_year in years_processed:
        v22_row = folds_df[(folds_df["test_year"] == test_year) & (folds_df["model"] == "v2_2")].iloc[0]
        hyb_row = folds_df[(folds_df["test_year"] == test_year) & (folds_df["model"] == "hybrid_v1")].iloc[0]

        if v22_row["gradient"] < 0:
            v22_negative_gradient_years.append(test_year)

        if hyb_row["hit10"] > v22_row["hit10"]:
            hybrid_better_years.append((test_year, hyb_row["hit10"] - v22_row["hit10"]))

    # Build markdown report
    report_lines = [
        f"# Walk-forward Backtest: V2.2 vs Hybrid v1 — {date.today()}",
        "",
        "## Configuration",
        f"- Test years: {', '.join(str(y) for y in test_years)}",
        f"- Min rows per fold: {min_rows}",
        f"- Hybrid train_max_launch_period_id: {train_max}",
        "",
        "## Data Summary",
        f"- Total evaluation rows (label_ok=TRUE, both scores): {len(eval_df):,}",
        f"- Total distinct launches: {total_launches:,}",
        f"- Overall baseline success rate: {overall_baseline:.3f}",
        "",
        "## Fold Definitions",
        "",
        "| Fold | Test Year | Description |",
        "| --- | --- | --- |",
    ]

    for year in years_processed:
        fold_name = f"Fold {year}" if year < 2025 else "Fold 2025H1"
        desc = f"Evaluate ranking performance on {year} launches"
        if train_max_year and year <= train_max_year:
            desc += " (in-sample for Hybrid)"
        else:
            desc += " (out-of-sample for Hybrid)"
        report_lines.append(f"| {fold_name} | {year} | {desc} |")

    report_lines.extend([
        "",
        "## Fold-level Results",
        "",
        "| Fold | Test Year | Model | n_rows | n_launches | baseline | hit@10% | hit@20% | decile1 | decile10 | gradient |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ])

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
        "| Fold | Test Year | Δhit@10% | Δhit@20% | Δgradient |",
        "| --- | --- | --- | --- | --- |",
    ])

    for _, row in delta_df.iterrows():
        report_lines.append(
            f"| {row['fold']} | {row['test_year']} | "
            f"{row['hit10']:+.3f} | {row['hit20']:+.3f} | {row['gradient']:+.3f} |"
        )

    report_lines.extend([
        "",
        "## Summary Statistics",
        "",
        "| Model | n_folds | mean_baseline | mean_hit@10% | min_hit@10% | max_hit@10% | mean_gradient | min_gradient | max_gradient |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ])

    for _, row in summary_df.iterrows():
        baseline_str = f"{row['mean_baseline']:.3f}" if row['model'] != "delta_hybrid_minus_v22" else "—"
        report_lines.append(
            f"| {row['model']} | {row['n_folds']} | {baseline_str} | "
            f"{row['mean_hit10']:.3f} | {row['min_hit10']:.3f} | {row['max_hit10']:.3f} | "
            f"{row['mean_gradient']:.3f} | {row['min_gradient']:.3f} | {row['max_gradient']:.3f} |"
        )

    report_lines.extend([
        "",
        "## Notes",
        "",
    ])

    if v22_negative_gradient_years:
        report_lines.append(
            f"- **V2.2 inverted (negative gradient)** in years: {', '.join(str(y) for y in v22_negative_gradient_years)}"
        )
    else:
        report_lines.append("- V2.2 maintained positive gradient in all folds.")

    if hybrid_better_years:
        best_year, best_delta = max(hybrid_better_years, key=lambda x: x[1])
        report_lines.append(
            f"- **Hybrid v1 improves hit@10%** in {len(hybrid_better_years)} of {len(years_processed)} folds. "
            f"Best improvement: {best_year} (+{best_delta:.3f})."
        )
    else:
        report_lines.append("- Hybrid v1 did not improve hit@10% over V2.2 in any fold.")

    # Note about sample sizes
    small_folds = folds_df[folds_df["n_rows"] < 100]["test_year"].unique()
    if len(small_folds) > 0:
        report_lines.append(
            f"- **Small sample sizes** (< 100 rows) in years: {', '.join(str(y) for y in small_folds)}. "
            "Interpret with caution."
        )

    report_text = "\n".join(report_lines)

    # Write outputs
    out_report.write_text(report_text, encoding="utf-8")
    print(f"Wrote {out_report}")

    folds_df.to_csv(out_folds_csv, index=False)
    print(f"Wrote {out_folds_csv}")

    summary_df.to_csv(out_summary_csv, index=False)
    print(f"Wrote {out_summary_csv}")

    # Print summary
    print("\n=== Walk-forward Backtest Summary ===")
    v22_summary = summary_df[summary_df["model"] == "v2_2"].iloc[0]
    hyb_summary = summary_df[summary_df["model"] == "hybrid_v1"].iloc[0]
    delta_summary = summary_df[summary_df["model"] == "delta_hybrid_minus_v22"].iloc[0]

    print(f"Folds evaluated: {len(years_processed)}")
    print(f"V2.2 mean hit@10%: {v22_summary['mean_hit10']:.3f}, mean gradient: {v22_summary['mean_gradient']:.3f}")
    print(f"Hybrid mean hit@10%: {hyb_summary['mean_hit10']:.3f}, mean gradient: {hyb_summary['mean_gradient']:.3f}")
    print(f"Delta mean hit@10%: {delta_summary['mean_hit10']:+.3f}, delta gradient: {delta_summary['mean_gradient']:+.3f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
