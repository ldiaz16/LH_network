#!/usr/bin/env python3
"""
Gate 4.7: CBSA-Hub Fit Scoring

Determines which Lufthansa Group hub is structurally best positioned to serve
each CBSA based on demand match, network compatibility, risk alignment, and scale.

This is strategic fit scoring, not prediction.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass
class HubProfile:
    """Static profile for a Lufthansa Group hub."""

    code: str
    name: str
    # Demand preferences (0-1 scale)
    business_affinity: float  # Preference for business-heavy markets
    leisure_tolerance: float  # Willingness to serve leisure/VFR markets
    premium_focus: float  # Focus on high-yield passengers
    # Operational characteristics
    scale_capacity: float  # Ability to absorb new routes (slot availability)
    risk_tolerance: float  # Willingness to accept volatility/seasonality
    growth_appetite: float  # Interest in emerging vs established markets
    # Network characteristics
    connectivity_strength: float  # Hub connectivity/feed capability
    cargo_importance: float  # Cargo network relevance


# Lufthansa Group hub profiles (industry-accepted characteristics)
HUB_PROFILES = {
    "FRA": HubProfile(
        code="FRA",
        name="Frankfurt",
        business_affinity=0.9,
        leisure_tolerance=0.4,
        premium_focus=0.85,
        scale_capacity=0.5,  # Slot constrained
        risk_tolerance=0.5,
        growth_appetite=0.6,
        connectivity_strength=1.0,  # Global hub
        cargo_importance=0.9,
    ),
    "MUC": HubProfile(
        code="MUC",
        name="Munich",
        business_affinity=0.8,
        leisure_tolerance=0.6,
        premium_focus=0.8,
        scale_capacity=0.7,
        risk_tolerance=0.6,
        growth_appetite=0.8,
        connectivity_strength=0.8,
        cargo_importance=0.5,
    ),
    "ZRH": HubProfile(
        code="ZRH",
        name="Zurich",
        business_affinity=0.85,
        leisure_tolerance=0.5,
        premium_focus=0.95,  # Highest yield focus
        scale_capacity=0.4,  # Boutique scale
        risk_tolerance=0.3,  # Risk-averse
        growth_appetite=0.5,
        connectivity_strength=0.6,
        cargo_importance=0.4,
    ),
    "VIE": HubProfile(
        code="VIE",
        name="Vienna",
        business_affinity=0.5,
        leisure_tolerance=0.85,  # Leisure-friendly
        premium_focus=0.5,
        scale_capacity=0.8,
        risk_tolerance=0.7,
        growth_appetite=0.7,
        connectivity_strength=0.6,  # CEE feed
        cargo_importance=0.3,
    ),
    "BRU": HubProfile(
        code="BRU",
        name="Brussels",
        business_affinity=0.7,  # EU institutional
        leisure_tolerance=0.6,
        premium_focus=0.6,
        scale_capacity=0.7,
        risk_tolerance=0.6,
        growth_appetite=0.6,
        connectivity_strength=0.5,
        cargo_importance=0.4,
    ),
}


def compute_demand_fit(row: pd.Series, hub: HubProfile) -> tuple[float, list[str]]:
    """
    Score demand match between CBSA and hub (0-100).

    Based on:
    - Business intensity alignment
    - Leisure/VFR tolerance match
    - Premium demand compatibility
    """
    reasons = []
    score = 0.0

    # Normalize CBSA metrics
    business_intensity = row["business_services_share"] / 100  # 0-1
    income_level = min(row["median_household_income"] / 120000, 1.0)  # 0-1, cap at 120k
    intl_share = row["intl_share"]
    cluster_label = row.get("cluster_label", "")
    gateway_type = row.get("intl_gateway_type", "")

    # Determine CBSA demand character
    is_business_market = business_intensity > 0.42 and income_level > 0.65
    is_leisure_market = "Leisure" in cluster_label or gateway_type == "Leisure/VFR international"
    is_premium_intl = gateway_type == "Premium international"

    # Business fit component (0-40)
    if is_business_market:
        business_fit = hub.business_affinity * 40
        if hub.business_affinity > 0.7:
            reasons.append("strong business demand match")
    else:
        business_fit = (1 - hub.business_affinity) * 20 + hub.leisure_tolerance * 20
        if hub.leisure_tolerance > 0.7:
            reasons.append("leisure-friendly profile")
    score += business_fit

    # Premium fit component (0-30)
    if is_premium_intl:
        premium_fit = hub.premium_focus * 30
        if hub.premium_focus > 0.8:
            reasons.append("premium yield alignment")
    elif is_leisure_market:
        # Leisure markets penalize premium-focused hubs
        premium_fit = (1 - hub.premium_focus) * 15 + hub.leisure_tolerance * 15
    else:
        premium_fit = 15  # Neutral
    score += premium_fit

    # Income/yield fit (0-30)
    if income_level > 0.7:
        income_fit = hub.premium_focus * income_level * 30
    else:
        income_fit = hub.leisure_tolerance * (1 - income_level) * 30
    score += income_fit

    return min(score, 100), reasons


def compute_network_fit(row: pd.Series, hub: HubProfile) -> tuple[float, list[str]]:
    """
    Score network compatibility between CBSA and hub (0-100).

    Based on:
    - Hub connectivity strength
    - CBSA domestic network (feed potential)
    - Geographic logic
    """
    reasons = []
    score = 0.0

    # CBSA network metrics
    dom_pax = row.get("cbsa_dom_pax", 0)
    destinations = row.get("cbsa_destinations", 0)
    gateway_airports = row.get("gateway_airports", 1)

    # Normalize
    network_depth = min(destinations / 200, 1.0)  # 0-1
    pax_scale = min(dom_pax / 15_000_000, 1.0)  # 0-1

    # Connectivity value (0-50)
    # Larger domestic networks benefit from stronger hub connectivity
    connectivity_value = hub.connectivity_strength * network_depth * 50
    if hub.connectivity_strength > 0.8 and network_depth > 0.5:
        reasons.append("strong hub connectivity leverages domestic feed")
    score += connectivity_value

    # Scale match (0-30)
    # Small hubs prefer smaller markets; large hubs can handle any
    if pax_scale > 0.6:
        scale_match = hub.scale_capacity * 30
    else:
        scale_match = 30 - (hub.connectivity_strength - 0.5) * 20  # Smaller markets fit smaller hubs
        scale_match = max(scale_match, 10)
    score += scale_match

    # Multi-airport bonus (0-20)
    if gateway_airports > 1:
        multi_airport = hub.scale_capacity * 20
        reasons.append("multi-airport CBSA suits flexible hub")
    else:
        multi_airport = 15
    score += multi_airport

    return min(score, 100), reasons


def compute_risk_fit(row: pd.Series, hub: HubProfile) -> tuple[float, list[str]]:
    """
    Score risk alignment between CBSA and hub (0-100).

    Based on:
    - Volatility tolerance
    - Seasonality acceptance
    - Market maturity
    """
    reasons = []
    score = 0.0

    volatility = row.get("avg_volatility", 0.2)
    is_borderline = row.get("is_borderline", False)
    cluster_label = row.get("cluster_label", "")

    # Volatility alignment (0-60)
    # High volatility markets need risk-tolerant hubs
    if volatility > 0.25:
        # High volatility market
        risk_match = hub.risk_tolerance * 60
        if hub.risk_tolerance > 0.6:
            reasons.append("hub tolerates market volatility")
        elif hub.risk_tolerance < 0.4:
            reasons.append("volatility may concern this hub")
    else:
        # Stable market - all hubs OK
        risk_match = 45 + hub.risk_tolerance * 15
    score += risk_match

    # Borderline/uncertainty penalty (0-20)
    if is_borderline:
        uncertainty_score = hub.risk_tolerance * 20
    else:
        uncertainty_score = 20
    score += uncertainty_score

    # Seasonal market adjustment (0-20)
    if "Leisure" in cluster_label:
        seasonal_fit = hub.leisure_tolerance * 20
    else:
        seasonal_fit = 15
    score += seasonal_fit

    return min(score, 100), reasons


def compute_scale_fit(row: pd.Series, hub: HubProfile) -> tuple[float, list[str]]:
    """
    Score scale compatibility between CBSA and hub (0-100).

    Based on:
    - Market size vs hub capacity
    - Growth trajectory alignment
    """
    reasons = []
    score = 0.0

    dom_pax = row.get("cbsa_dom_pax", 0)
    dest_delta = row.get("cbsa_dest_delta_5yr", 0)
    max_airport_scale = row.get("max_airport_scale", 0)

    # Normalize
    market_size = min(dom_pax / 15_000_000, 1.0)
    growth_signal = min(dest_delta / 30, 1.0) if dest_delta > 0 else 0

    # Size-capacity match (0-50)
    # Slot-constrained hubs (low scale_capacity) prefer proven large markets
    # Flexible hubs can serve emerging markets
    if market_size > 0.5:
        # Large market
        size_fit = 50 - (1 - hub.scale_capacity) * 20  # Constrained hubs still OK for big markets
    else:
        # Smaller/emerging market
        size_fit = hub.scale_capacity * 40 + 10
        if hub.scale_capacity > 0.7:
            reasons.append("hub capacity suits emerging market")
    score += size_fit

    # Growth alignment (0-50)
    growth_fit = hub.growth_appetite * growth_signal * 40
    if growth_signal > 0.5 and hub.growth_appetite > 0.7:
        reasons.append("growth trajectory matches hub appetite")
        growth_fit += 10
    elif growth_signal < 0.3:
        growth_fit = 30  # Established market, neutral
    score += growth_fit

    return min(score, 100), reasons


def compute_strategic_fit(row: pd.Series, hub: HubProfile) -> tuple[float, list[str]]:
    """
    Score strategic optionality (0-100).

    Based on:
    - Underserved international potential
    - Cargo relevance
    - Competitive positioning
    """
    reasons = []
    score = 0.0

    intl_share = row["intl_share"]
    gateway_type = row.get("intl_gateway_type", "")
    cluster_label = row.get("cluster_label", "")

    # Underserved international opportunity (0-50)
    if intl_share < 0.15 and "Business" in cluster_label:
        # Business market with low international - opportunity
        opportunity_score = 50
        reasons.append("underserved international business market")
    elif gateway_type == "Leisure/VFR international":
        # Already has intl but leisure-weighted
        opportunity_score = hub.leisure_tolerance * 40
    elif gateway_type == "Premium international":
        # Already served premium - defensive play
        opportunity_score = hub.premium_focus * 30
    else:
        opportunity_score = 30
    score += opportunity_score

    # Cargo synergy (0-30)
    # Large markets with business focus have cargo potential
    if row.get("cbsa_dom_pax", 0) > 5_000_000 and row.get("business_services_share", 0) > 40:
        cargo_score = hub.cargo_importance * 30
        if hub.cargo_importance > 0.7:
            reasons.append("cargo network synergy")
    else:
        cargo_score = 15
    score += cargo_score

    # Differentiation value (0-20)
    # Unique positioning opportunity
    score += 15  # Base score

    return min(score, 100), reasons


def score_cbsa_hub_fit(row: pd.Series, hub: HubProfile) -> dict:
    """
    Compute total fit score for a CBSA-hub pair.

    Weighting:
    - 30% Demand fit
    - 25% Network fit
    - 20% Risk fit
    - 15% Scale fit
    - 10% Strategic fit
    """
    demand_score, demand_reasons = compute_demand_fit(row, hub)
    network_score, network_reasons = compute_network_fit(row, hub)
    risk_score, risk_reasons = compute_risk_fit(row, hub)
    scale_score, scale_reasons = compute_scale_fit(row, hub)
    strategic_score, strategic_reasons = compute_strategic_fit(row, hub)

    total_score = (
        0.30 * demand_score
        + 0.25 * network_score
        + 0.20 * risk_score
        + 0.15 * scale_score
        + 0.10 * strategic_score
    )

    # Collect top reasons
    all_reasons = demand_reasons + network_reasons + risk_reasons + scale_reasons + strategic_reasons
    top_reasons = all_reasons[:3] if all_reasons else ["general fit"]

    return {
        "hub": hub.code,
        "hub_name": hub.name,
        "demand_fit_score": round(demand_score, 1),
        "network_fit_score": round(network_score, 1),
        "risk_fit_score": round(risk_score, 1),
        "scale_fit_score": round(scale_score, 1),
        "strategic_fit_score": round(strategic_score, 1),
        "total_fit_score": round(total_score, 1),
        "primary_reasons": "; ".join(top_reasons),
    }


def generate_fit_narrative(cbsa_name: str, best_hub: dict, runner_up: dict | None) -> str:
    """Generate executive-ready narrative for best hub fit."""
    hub_name = best_hub["hub_name"]
    score = best_hub["total_fit_score"]
    reasons = best_hub["primary_reasons"]

    narrative = f"{cbsa_name} is best suited for service via {hub_name}"

    if reasons:
        narrative += f", where {reasons}."
    else:
        narrative += "."

    if runner_up and runner_up["total_fit_score"] > score - 10:
        narrative += f" {runner_up['hub_name']} is a viable alternative."

    return narrative


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Gate 4.7: Score CBSA-hub fit for Lufthansa Group hubs."
    )
    parser.add_argument(
        "--clusters",
        default="OUT/outputs/tables/cbsa_profile_clusters.csv",
        help="Gate 4.6 cluster assignments.",
    )
    parser.add_argument(
        "--gateway",
        default="OUT/outputs/tables/cbsa_gateway_with_intl_context.csv",
        help="Gate 4 gateway context.",
    )
    parser.add_argument(
        "--out",
        default="OUT/outputs/tables/cbsa_hub_fit_scores.csv",
        help="Output fit scores CSV.",
    )
    parser.add_argument(
        "--out-summary",
        default="OUT/outputs/tables/cbsa_hub_fit_summary.csv",
        help="Output best-fit summary CSV.",
    )
    parser.add_argument(
        "--report",
        default="OUT/outputs/tables/gate4_7_hub_fit_report.txt",
        help="Output report.",
    )
    args = parser.parse_args()

    clusters_path = Path(args.clusters)
    gateway_path = Path(args.gateway)
    out_path = Path(args.out)
    out_summary_path = Path(args.out_summary)
    report_path = Path(args.report)

    for path in [clusters_path, gateway_path]:
        if not path.exists():
            raise SystemExit(f"Missing input: {path}")

    # Load data
    clusters = pd.read_csv(clusters_path)
    gateway = pd.read_csv(gateway_path)

    # Join on cbsa_geoid
    gateway["cbsa_geoid"] = gateway["cbsa_code"].astype(str)
    clusters["cbsa_geoid"] = clusters["cbsa_geoid"].astype(str)

    df = clusters.merge(
        gateway[["cbsa_geoid", "cbsa_dom_pax", "cbsa_destinations", "cbsa_dest_delta_5yr",
                 "avg_volatility", "max_airport_scale", "gateway_airports"]],
        on="cbsa_geoid",
        how="left"
    )

    # Score each CBSA against each hub
    all_scores = []
    for _, row in df.iterrows():
        for hub_code, hub_profile in HUB_PROFILES.items():
            scores = score_cbsa_hub_fit(row, hub_profile)
            scores["cbsa_geoid"] = row["cbsa_geoid"]
            scores["cbsa_name"] = row["cbsa_name"]
            all_scores.append(scores)

    scores_df = pd.DataFrame(all_scores)

    # Find best hub for each CBSA
    summary_rows = []
    report_lines = [
        "=" * 70,
        "Gate 4.7: CBSA-Hub Fit Scoring Report",
        "=" * 70,
        "",
        "Methodology: Strategic fit scoring across 5 dimensions",
        "  - Demand fit (30%): Business/leisure/premium alignment",
        "  - Network fit (25%): Hub connectivity, feed potential",
        "  - Risk fit (20%): Volatility tolerance, market stability",
        "  - Scale fit (15%): Market size vs hub capacity",
        "  - Strategic fit (10%): Opportunity, cargo, differentiation",
        "",
        "-" * 70,
        "Hub Profiles (Lufthansa Group)",
        "-" * 70,
    ]

    for code, hub in HUB_PROFILES.items():
        report_lines.append(
            f"  {code} ({hub.name}): business={hub.business_affinity:.1f}, "
            f"leisure={hub.leisure_tolerance:.1f}, risk_tol={hub.risk_tolerance:.1f}"
        )

    report_lines.extend([
        "",
        "-" * 70,
        "CBSA-Hub Fit Results",
        "-" * 70,
    ])

    for cbsa_geoid in df["cbsa_geoid"].unique():
        cbsa_scores = scores_df[scores_df["cbsa_geoid"] == cbsa_geoid].copy()
        cbsa_scores = cbsa_scores.sort_values("total_fit_score", ascending=False)

        cbsa_name = cbsa_scores.iloc[0]["cbsa_name"]
        best = cbsa_scores.iloc[0].to_dict()
        runner_up = cbsa_scores.iloc[1].to_dict() if len(cbsa_scores) > 1 else None

        # Determine fit rating
        if best["total_fit_score"] >= 70:
            fit_rating = "Strong"
        elif best["total_fit_score"] >= 55:
            fit_rating = "Moderate"
        else:
            fit_rating = "Selective"

        narrative = generate_fit_narrative(cbsa_name, best, runner_up)

        summary_rows.append({
            "cbsa_geoid": cbsa_geoid,
            "cbsa_name": cbsa_name,
            "best_hub": best["hub"],
            "best_hub_score": best["total_fit_score"],
            "fit_rating": fit_rating,
            "runner_up_hub": runner_up["hub"] if runner_up else None,
            "runner_up_score": runner_up["total_fit_score"] if runner_up else None,
            "primary_reasons": best["primary_reasons"],
            "narrative": narrative,
        })

        report_lines.append(f"\n{cbsa_name}")
        report_lines.append(f"  Best: {best['hub']} ({best['total_fit_score']:.1f}) - {fit_rating}")
        report_lines.append(f"  Scores: demand={best['demand_fit_score']:.0f}, "
                          f"network={best['network_fit_score']:.0f}, "
                          f"risk={best['risk_fit_score']:.0f}, "
                          f"scale={best['scale_fit_score']:.0f}, "
                          f"strategic={best['strategic_fit_score']:.0f}")
        if runner_up:
            report_lines.append(f"  Runner-up: {runner_up['hub']} ({runner_up['total_fit_score']:.1f})")
        report_lines.append(f"  {narrative}")

    summary_df = pd.DataFrame(summary_rows)

    # Write outputs
    out_path.parent.mkdir(parents=True, exist_ok=True)
    scores_df.to_csv(out_path, index=False)
    summary_df.to_csv(out_summary_path, index=False)
    report_path.write_text("\n".join(report_lines) + "\n")

    print(f"Wrote {out_path}")
    print(f"Wrote {out_summary_path}")
    print(f"Wrote {report_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
