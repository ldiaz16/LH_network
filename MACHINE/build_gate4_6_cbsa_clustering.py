#!/usr/bin/env python3
"""
Gate 4.6: CBSA Profile Clustering

Two-axis clustering to classify CBSAs into strategic market types:
  - x: intl_share (international exposure)
  - y: composite business axis (business_services_share + median_household_income)

Outputs cluster assignments with confidence scores and borderline flags.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


class ClusterProfile(NamedTuple):
    cluster_id: int
    label: str
    centroid_intl_share: float
    centroid_composite_y: float
    size: int
    mean_intl_share: float
    mean_business_share: float
    mean_median_income: float


def zscore(series: pd.Series) -> pd.Series:
    """Standardize a series to z-scores."""
    mean = series.mean()
    std = series.std(ddof=0)  # population std for small N
    if std == 0:
        return pd.Series(0.0, index=series.index)
    return (series - mean) / std


def compute_composite_y(
    business_share: pd.Series, median_income: pd.Series, w_business: float = 0.6
) -> pd.Series:
    """
    Compute composite business axis:
    y = w_business * z(business_services_share) + (1-w_business) * z(median_household_income)
    """
    z_business = zscore(business_share)
    z_income = zscore(median_income)
    return w_business * z_business + (1 - w_business) * z_income


def run_kmeans_robust(X: np.ndarray, k: int, n_init: int = 200) -> KMeans:
    """Run K-means with multiple initializations for stability."""
    model = KMeans(n_clusters=k, n_init=n_init, random_state=42, algorithm="lloyd")
    model.fit(X)
    return model


def evaluate_k_range(X: np.ndarray, k_range: range, n_init: int = 200) -> dict:
    """Evaluate silhouette scores for a range of k values."""
    results = {}
    for k in k_range:
        if k >= len(X):
            continue
        model = run_kmeans_robust(X, k, n_init)
        if k > 1:
            sil = silhouette_score(X, model.labels_)
        else:
            sil = 0.0
        results[k] = {"model": model, "silhouette": sil, "inertia": model.inertia_}
    return results


def stability_test_seeds(
    X: np.ndarray, k: int, n_runs: int = 100
) -> tuple[np.ndarray, float]:
    """
    Test clustering stability across different random seeds.
    Returns co-clustering matrix and overall stability score.
    """
    n = len(X)
    co_cluster = np.zeros((n, n))

    for seed in range(n_runs):
        model = KMeans(n_clusters=k, n_init=10, random_state=seed)
        labels = model.fit_predict(X)
        for i in range(n):
            for j in range(i + 1, n):
                if labels[i] == labels[j]:
                    co_cluster[i, j] += 1
                    co_cluster[j, i] += 1

    co_cluster /= n_runs
    np.fill_diagonal(co_cluster, 1.0)

    # Stability score: mean of off-diagonal values above 0.8 or below 0.2
    mask = np.triu(np.ones((n, n), dtype=bool), k=1)
    off_diag = co_cluster[mask]
    stable_pairs = np.sum((off_diag > 0.8) | (off_diag < 0.2))
    stability_score = stable_pairs / len(off_diag) if len(off_diag) > 0 else 1.0

    return co_cluster, stability_score


def stability_test_perturbation(
    X: np.ndarray, k: int, n_runs: int = 200, sigma: float = 0.05
) -> np.ndarray:
    """
    Test stability under small perturbations.
    Returns flip rate per observation.
    """
    n = len(X)
    base_model = run_kmeans_robust(X, k, n_init=200)
    base_labels = base_model.labels_

    flip_counts = np.zeros(n)
    for run in range(n_runs):
        np.random.seed(run)
        X_pert = X + np.random.normal(0, sigma, X.shape)
        model = KMeans(n_clusters=k, n_init=10, random_state=run)
        pert_labels = model.fit_predict(X_pert)

        # Map perturbed labels to base labels by centroid distance
        from scipy.spatial.distance import cdist

        dist = cdist(model.cluster_centers_, base_model.cluster_centers_)
        label_map = dist.argmin(axis=1)
        mapped_labels = label_map[pert_labels]

        flip_counts += (mapped_labels != base_labels).astype(int)

    return flip_counts / n_runs


def assign_cluster_labels(
    df: pd.DataFrame, model: KMeans, X_std: np.ndarray
) -> list[ClusterProfile]:
    """
    Assign human-readable labels to clusters based on centroid characteristics.

    Rules:
    - Highest mean intl_share by wide margin -> "International gateway"
    - Else if highest composite y (business/income) -> "Business-leaning domestic"
    - Else -> "Leisure/seasonal domestic"
    """
    profiles = []
    k = model.n_clusters

    cluster_stats = []
    for c in range(k):
        mask = model.labels_ == c
        cluster_df = df[mask]
        stats = {
            "cluster_id": c,
            "size": mask.sum(),
            "mean_intl_share": cluster_df["intl_share"].mean(),
            "mean_business_share": cluster_df["business_services_share"].mean(),
            "mean_median_income": cluster_df["median_household_income"].mean(),
            "centroid_x": model.cluster_centers_[c, 0],
            "centroid_y": model.cluster_centers_[c, 1],
        }
        cluster_stats.append(stats)

    # Sort by intl_share descending
    sorted_by_intl = sorted(cluster_stats, key=lambda x: x["mean_intl_share"], reverse=True)

    # Check if top cluster is clearly international (2x the second)
    intl_gap = (
        sorted_by_intl[0]["mean_intl_share"] / sorted_by_intl[1]["mean_intl_share"]
        if sorted_by_intl[1]["mean_intl_share"] > 0
        else float("inf")
    )

    assigned_labels = {}

    if intl_gap > 1.5:  # Clear international gateway cluster
        assigned_labels[sorted_by_intl[0]["cluster_id"]] = "International gateway"
        remaining = sorted_by_intl[1:]
    else:
        # All are somewhat domestic; use intl_share as secondary factor
        assigned_labels[sorted_by_intl[0]["cluster_id"]] = "International gateway"
        remaining = sorted_by_intl[1:]

    # Sort remaining by composite business metric (z-scores of business+income)
    if len(remaining) >= 2:
        business_scores = [
            (
                s["cluster_id"],
                (s["mean_business_share"] - 40) / 10
                + (s["mean_median_income"] - 75000) / 15000,
            )
            for s in remaining
        ]
        business_scores.sort(key=lambda x: x[1], reverse=True)
        assigned_labels[business_scores[0][0]] = "Business-leaning domestic"
        for cid, _ in business_scores[1:]:
            assigned_labels[cid] = "Leisure/seasonal domestic"
    elif len(remaining) == 1:
        assigned_labels[remaining[0]["cluster_id"]] = "Domestic"

    for stats in cluster_stats:
        profiles.append(
            ClusterProfile(
                cluster_id=stats["cluster_id"],
                label=assigned_labels.get(stats["cluster_id"], "Unknown"),
                centroid_intl_share=stats["centroid_x"],
                centroid_composite_y=stats["centroid_y"],
                size=stats["size"],
                mean_intl_share=stats["mean_intl_share"],
                mean_business_share=stats["mean_business_share"],
                mean_median_income=stats["mean_median_income"],
            )
        )

    return profiles


def compute_confidence(
    X_std: np.ndarray, model: KMeans, borderline_threshold: float = 0.50
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute confidence scores and borderline flags.
    confidence = (d2 - d1) / d1 where d1=nearest, d2=second-nearest centroid

    Borderline threshold raised to 0.50 to catch markets at cluster boundaries.
    """
    from scipy.spatial.distance import cdist

    distances = cdist(X_std, model.cluster_centers_)
    sorted_dist = np.sort(distances, axis=1)
    d1 = sorted_dist[:, 0]
    d2 = sorted_dist[:, 1] if distances.shape[1] > 1 else d1

    with np.errstate(divide="ignore", invalid="ignore"):
        confidence = np.where(d1 > 0, (d2 - d1) / d1, np.inf)
        confidence = np.clip(confidence, 0, 10)  # Cap extreme values

    borderline = confidence < borderline_threshold

    return confidence, borderline


def compute_gateway_subtype(
    df: pd.DataFrame, label_map: dict[int, str], intl_threshold: float = 0.10
) -> pd.Series:
    """
    Refinement A: Derive explicit gateway subtype for nuanced international classification.

    Logic:
    - If cluster == "International gateway" -> "Premium international"
    - If intl_share >= intl_threshold (default 10%) AND cluster is not international -> "Leisure/VFR international"
    - Otherwise -> None (pure domestic)

    The intl_threshold ensures only markets with meaningful international exposure
    get the Leisure/VFR label (not markets with <1% international share).

    This surfaces the strategic distinction: not all international traffic is equal.
    """
    # Identify non-international cluster labels
    non_intl_labels = {"Leisure/seasonal domestic", "Business-leaning domestic", "Domestic"}

    def classify(row):
        cluster_label = label_map.get(row["cluster_id"], "")
        if cluster_label == "International gateway":
            return "Premium international"
        elif row["intl_share"] >= intl_threshold and cluster_label in non_intl_labels:
            return "Leisure/VFR international"
        else:
            return None

    return df.apply(classify, axis=1)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Gate 4.6: CBSA profile clustering for strategic market segmentation."
    )
    parser.add_argument(
        "--gateway",
        default="OUT/outputs/tables/cbsa_gateway_with_intl_context.csv",
        help="Gate 4 gateway context CSV.",
    )
    parser.add_argument(
        "--econ",
        default="OUT/outputs/tables/cbsa_economic_context.csv",
        help="Gate 4.5 economic context CSV.",
    )
    parser.add_argument(
        "--out",
        default="OUT/outputs/tables/cbsa_profile_clusters.csv",
        help="Output cluster assignments CSV.",
    )
    parser.add_argument(
        "--out-profiles",
        default="OUT/outputs/tables/cbsa_cluster_profiles.csv",
        help="Output cluster profile summary CSV.",
    )
    parser.add_argument(
        "--report",
        default="OUT/outputs/tables/gate4_6_clustering_report.txt",
        help="Output clustering report.",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=3,
        help="Force number of clusters (default: 3).",
    )
    parser.add_argument(
        "--w-business",
        type=float,
        default=0.6,
        help="Weight for business_services_share in composite y-axis (default: 0.6).",
    )
    parser.add_argument(
        "--borderline-threshold",
        type=float,
        default=0.50,
        help="Confidence threshold below which a CBSA is flagged as borderline (default: 0.50).",
    )
    args = parser.parse_args()

    gateway_path = Path(args.gateway)
    econ_path = Path(args.econ)
    out_path = Path(args.out)
    out_profiles_path = Path(args.out_profiles)
    report_path = Path(args.report)

    for path in [gateway_path, econ_path]:
        if not path.exists():
            raise SystemExit(f"Missing input: {path}")

    # Load and join data
    gateway = pd.read_csv(gateway_path)
    econ = pd.read_csv(econ_path)

    # Normalize join keys
    gateway["cbsa_geoid"] = gateway["cbsa_code"].astype(str)
    econ["cbsa_geoid"] = econ["cbsa_geoid"].astype(str)

    df = gateway.merge(econ, on="cbsa_geoid", how="inner", suffixes=("", "_econ"))

    if len(df) < 3:
        raise SystemExit(f"Need at least 3 CBSAs for clustering, got {len(df)}")

    # Validate required columns
    required = ["intl_share", "business_services_share", "median_household_income"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise SystemExit(f"Missing columns: {', '.join(missing)}")

    # Build features
    x = df["intl_share"].values
    composite_y = compute_composite_y(
        df["business_services_share"], df["median_household_income"], args.w_business
    )
    y = composite_y.values

    # Standardize
    x_std = zscore(pd.Series(x)).values
    y_std = zscore(composite_y).values
    X_std = np.column_stack([x_std, y_std])

    # Choose k
    report_lines = [
        "=" * 60,
        "Gate 4.6: CBSA Profile Clustering Report",
        "=" * 60,
        "",
        f"Input CBSAs: {len(df)}",
        f"Features: intl_share (x), composite_business (y)",
        f"Composite y weights: business_share={args.w_business}, income={1-args.w_business}",
        "",
    ]

    k_range = range(2, min(6, len(df)))
    k_eval = evaluate_k_range(X_std, k_range)

    report_lines.append("Silhouette scores by k:")
    for k, res in sorted(k_eval.items()):
        report_lines.append(f"  k={k}: silhouette={res['silhouette']:.3f}, inertia={res['inertia']:.1f}")

    if args.k is not None:
        k_chosen = args.k
        report_lines.append(f"\nUsing forced k={k_chosen}")
    else:
        # Choose k with best silhouette, prefer smaller k
        best_k = max(k_eval.keys(), key=lambda k: k_eval[k]["silhouette"] - 0.02 * k)
        k_chosen = best_k
        report_lines.append(f"\nAuto-selected k={k_chosen} (best silhouette with small-k preference)")

    # Final model
    model = run_kmeans_robust(X_std, k_chosen)
    report_lines.append(f"\nFinal model: k={k_chosen}, inertia={model.inertia_:.2f}")

    # Stability tests
    report_lines.append("\n" + "-" * 40)
    report_lines.append("Stability Tests")
    report_lines.append("-" * 40)

    co_cluster, seed_stability = stability_test_seeds(X_std, k_chosen)
    report_lines.append(f"Seed stability score: {seed_stability:.2%}")

    flip_rates = stability_test_perturbation(X_std, k_chosen)
    report_lines.append(f"Perturbation flip rate: mean={flip_rates.mean():.2%}, max={flip_rates.max():.2%}")

    # Assign labels
    df["composite_y"] = composite_y
    profiles = assign_cluster_labels(df, model, X_std)

    label_map = {p.cluster_id: p.label for p in profiles}
    df["cluster_id"] = model.labels_
    df["cluster_label"] = df["cluster_id"].map(label_map)

    # Compute confidence
    confidence, borderline = compute_confidence(X_std, model, args.borderline_threshold)
    df["confidence"] = confidence
    df["is_borderline"] = borderline

    # Refinement A: Compute gateway subtype for nuanced international classification
    df["intl_gateway_type"] = compute_gateway_subtype(df, label_map)

    # Add standardized coordinates for reference
    df["x_std"] = x_std
    df["y_std"] = y_std

    # Report cluster profiles
    report_lines.append("\n" + "-" * 40)
    report_lines.append("Cluster Profiles")
    report_lines.append("-" * 40)
    for p in sorted(profiles, key=lambda x: x.cluster_id):
        report_lines.append(f"\nCluster {p.cluster_id}: {p.label}")
        report_lines.append(f"  Size: {p.size} CBSAs")
        report_lines.append(f"  Mean intl_share: {p.mean_intl_share:.1%}")
        report_lines.append(f"  Mean business_services_share: {p.mean_business_share:.1f}%")
        report_lines.append(f"  Mean median_household_income: ${p.mean_median_income:,.0f}")

    # Report CBSA assignments
    report_lines.append("\n" + "-" * 40)
    report_lines.append("CBSA Assignments")
    report_lines.append("-" * 40)
    for _, row in df.sort_values(["cluster_id", "intl_share"], ascending=[True, False]).iterrows():
        border_flag = " [BORDERLINE]" if row["is_borderline"] else ""
        subtype = f" -> {row['intl_gateway_type']}" if pd.notna(row["intl_gateway_type"]) else ""
        report_lines.append(
            f"  {row['cbsa_name']}: {row['cluster_label']}{subtype} "
            f"(intl={row['intl_share']:.1%}, conf={row['confidence']:.2f}){border_flag}"
        )

    # Report borderline cases with strategic narrative
    borderline_df = df[df["is_borderline"]]
    if len(borderline_df) > 0:
        report_lines.append("\n" + "-" * 40)
        report_lines.append("Borderline Cases (Strategic Notes)")
        report_lines.append("-" * 40)
        for _, row in borderline_df.iterrows():
            cluster_label = row["cluster_label"]
            intl_share = row["intl_share"]
            subtype = row["intl_gateway_type"]

            # Generate strategic narrative based on context
            if subtype == "Leisure/VFR international" and intl_share >= 0.10:
                narrative = (
                    f"  {row['cbsa_name']}: Sits at the boundary between premium international "
                    f"and leisure-international profiles. High intl_share ({intl_share:.1%}) but "
                    f"lower business/income metrics suggest leisure-weighted traffic."
                )
            elif cluster_label == "International gateway" and row["confidence"] < 0.50:
                narrative = (
                    f"  {row['cbsa_name']}: Strong international gateway but confidence "
                    f"({row['confidence']:.2f}) suggests some domestic characteristics."
                )
            elif "Business" in cluster_label and "Leisure" in str(
                df[df["confidence"] < 1.0]["cluster_label"].unique()
            ):
                narrative = (
                    f"  {row['cbsa_name']}: Sits between business-leaning and leisure profiles "
                    f"(conf={row['confidence']:.2f}). Market characteristics are mixed."
                )
            else:
                narrative = (
                    f"  {row['cbsa_name']}: Borderline case (conf={row['confidence']:.2f}). "
                    f"Consider strategic context when positioning."
                )
            report_lines.append(narrative)

    # Prepare outputs
    output_cols = [
        "cbsa_geoid",
        "cbsa_name",
        "cluster_id",
        "cluster_label",
        "intl_gateway_type",
        "confidence",
        "is_borderline",
        "intl_share",
        "business_services_share",
        "median_household_income",
        "composite_y",
        "x_std",
        "y_std",
    ]
    # Use cbsa_name from gateway (without suffix)
    if "cbsa_name_econ" in df.columns:
        df["cbsa_name"] = df["cbsa_name_x"] if "cbsa_name_x" in df.columns else df["cbsa_name"]
    output_df = df[output_cols].copy()

    profiles_df = pd.DataFrame(
        [
            {
                "cluster_id": p.cluster_id,
                "cluster_label": p.label,
                "size": p.size,
                "centroid_intl_share_std": p.centroid_intl_share,
                "centroid_composite_y_std": p.centroid_composite_y,
                "mean_intl_share": p.mean_intl_share,
                "mean_business_services_share": p.mean_business_share,
                "mean_median_household_income": p.mean_median_income,
            }
            for p in profiles
        ]
    )

    # Write outputs
    out_path.parent.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(out_path, index=False)
    profiles_df.to_csv(out_profiles_path, index=False)
    report_path.write_text("\n".join(report_lines) + "\n")

    print(f"Wrote {out_path}")
    print(f"Wrote {out_profiles_path}")
    print(f"Wrote {report_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
