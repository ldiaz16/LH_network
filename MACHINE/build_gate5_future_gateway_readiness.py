#!/usr/bin/env python3
"""
Gate 5.2: Future Gateway Readiness Index (FGRI)

Scores CBSAs on forward-looking readiness for long-haul service development.
Uses bucketed scoring (0/1/2) across four components.

NOT a forecast - a directional readiness indicator.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def score_population_momentum(row: pd.Series) -> int:
    """
    Score population momentum (0-2).
    - 2 = accelerating (pop_acceleration > 0.002)
    - 1 = stable (-0.002 to +0.002)
    - 0 = decelerating (< -0.002)
    """
    accel = row.get("pop_acceleration")
    if pd.isna(accel):
        return 0

    if accel > 0.002:  # 0.2% acceleration
        return 2
    elif accel > -0.002:
        return 1
    else:
        return 0


def score_economic_upgrading(row: pd.Series) -> int:
    """
    Score economic upgrading (0-2).
    Based on income growth vs US average and business share.
    - 2 = strong (income outpacing US + high business share)
    - 1 = moderate (one positive signal)
    - 0 = weak
    """
    income_vs_us = row.get("income_vs_us_growth")
    business_share = row.get("business_share_recent")

    if pd.isna(income_vs_us) or pd.isna(business_share):
        return 0

    income_strong = income_vs_us > 0.01  # 1% above US average
    business_strong = business_share > 42  # Above median business share

    if income_strong and business_strong:
        return 2
    elif income_strong or business_strong:
        return 1
    else:
        return 0


def score_network_momentum(row: pd.Series) -> int:
    """
    Score domestic network momentum (0-2).
    Based on destination growth and gateway strength.
    - 2 = strong growth (dest_delta > 20)
    - 1 = moderate (10-20)
    - 0 = weak (< 10)
    """
    dest_delta = row.get("cbsa_dest_delta_5yr")
    gateway_airports = row.get("gateway_airports", 1)

    if pd.isna(dest_delta):
        return 0

    if dest_delta > 20:
        return 2
    elif dest_delta > 10:
        return 1
    else:
        return 0


def score_intl_gap(row: pd.Series) -> int:
    """
    Score international under-penetration (0-2).
    Lower intl_share = more opportunity.
    - 2 = highly underserved (intl_share < 0.05)
    - 1 = moderately underserved (0.05 - 0.20)
    - 0 = already served (> 0.20)
    """
    intl_share = row.get("intl_share")
    cluster_label = row.get("cluster_label", "")

    if pd.isna(intl_share):
        return 0

    # Business clusters with low intl = high opportunity
    is_business = "Business" in cluster_label

    if intl_share < 0.05:
        return 2 if is_business else 1
    elif intl_share < 0.20:
        return 1
    else:
        return 0  # Already has significant international


def compute_fgri_tier(total_score: int) -> str:
    """
    Convert total score to tier.
    Max possible = 8 (2+2+2+2)
    """
    if total_score >= 6:
        return "High"
    elif total_score >= 4:
        return "Medium"
    else:
        return "Monitor"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Gate 5.2: Compute Future Gateway Readiness Index."
    )
    parser.add_argument(
        "--forward",
        default="OUT/outputs/tables/cbsa_forward_indicators.csv",
        help="Gate 5.1 forward indicators.",
    )
    parser.add_argument(
        "--gateway",
        default="OUT/outputs/tables/cbsa_gateway_with_intl_context.csv",
        help="Gate 4 gateway context.",
    )
    parser.add_argument(
        "--clusters",
        default="OUT/outputs/tables/cbsa_profile_clusters.csv",
        help="Gate 4.6 cluster assignments.",
    )
    parser.add_argument(
        "--out",
        default="OUT/outputs/tables/cbsa_future_gateway_readiness.csv",
        help="Output FGRI CSV.",
    )
    args = parser.parse_args()

    forward_path = Path(args.forward)
    gateway_path = Path(args.gateway)
    clusters_path = Path(args.clusters)
    out_path = Path(args.out)

    for path in [forward_path, gateway_path, clusters_path]:
        if not path.exists():
            raise SystemExit(f"Missing input: {path}")

    # Load data
    forward = pd.read_csv(forward_path)
    gateway = pd.read_csv(gateway_path)
    clusters = pd.read_csv(clusters_path)

    # Normalize keys
    forward["cbsa_geoid"] = forward["cbsa_geoid"].astype(str)
    gateway["cbsa_geoid"] = gateway["cbsa_code"].astype(str)
    clusters["cbsa_geoid"] = clusters["cbsa_geoid"].astype(str)

    # Merge all data
    df = forward.merge(
        gateway[["cbsa_geoid", "intl_share", "cbsa_dest_delta_5yr", "gateway_airports"]],
        on="cbsa_geoid",
        how="left"
    )
    df = df.merge(
        clusters[["cbsa_geoid", "cluster_label", "intl_gateway_type"]],
        on="cbsa_geoid",
        how="left"
    )

    # Compute component scores
    df["population_momentum_score"] = df.apply(score_population_momentum, axis=1)
    df["economic_upgrading_score"] = df.apply(score_economic_upgrading, axis=1)
    df["network_momentum_score"] = df.apply(score_network_momentum, axis=1)
    df["intl_gap_score"] = df.apply(score_intl_gap, axis=1)

    # Compute weighted total
    # Weights: pop=30%, econ=25%, network=25%, intl=20%
    # Normalize to 0-100 scale for interpretability
    df["fgri_total_score"] = (
        df["population_momentum_score"] * 30 / 2 +
        df["economic_upgrading_score"] * 25 / 2 +
        df["network_momentum_score"] * 25 / 2 +
        df["intl_gap_score"] * 20 / 2
    )

    # Assign tier
    df["fgri_tier"] = df["fgri_total_score"].apply(
        lambda x: "High" if x >= 60 else ("Medium" if x >= 40 else "Monitor")
    )

    # Select output columns
    output = df[[
        "cbsa_geoid",
        "cbsa_name",
        "population_momentum_score",
        "economic_upgrading_score",
        "network_momentum_score",
        "intl_gap_score",
        "fgri_total_score",
        "fgri_tier",
        "cluster_label",
        "intl_gateway_type",
    ]].copy()

    # Write output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(out_path, index=False)

    # Summary
    print(f"Wrote {out_path}")
    print(f"\nFGRI Tier Distribution:")
    print(output["fgri_tier"].value_counts().to_string())
    print(f"\nTop Future-Ready CBSAs:")
    top = output.nlargest(5, "fgri_total_score")[["cbsa_name", "fgri_total_score", "fgri_tier"]]
    print(top.to_string(index=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
