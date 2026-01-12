#!/usr/bin/env python3
"""
Refinement 1: Upside vs Stability Framework

Conceptually separates forward-looking indicators into two dimensions:

UPSIDE INDICATORS (Growth potential):
  - Population growth (pop_cagr_5yr, pop_acceleration)
  - Destination expansion (dom_dest_delta_5yr)
  - International gap (inverse of intl_share - more gap = more upside)
  - Housing momentum (hpi_cagr_5yr)

STABILITY INDICATORS (Operational resilience):
  - Business services share (higher = more stable corporate demand)
  - Income level (median_household_income)
  - Unemployment (lower = more stable)
  - Domestic volatility (lower = more stable load factors)

This framework explains:
  - Why high-stability markets can succeed without explosive growth
  - Why high-growth markets may need time to mature
  - Why some markets are excluded despite growth signals
"""
from __future__ import annotations

import pandas as pd
import numpy as np
from pathlib import Path


def compute_upside_score(row: pd.Series) -> float:
    """
    Compute upside score (0-100) from growth indicators.

    Components (equal weight):
      - Population momentum: pop_cagr_5yr + acceleration bonus
      - Network expansion: destination delta
      - International gap: 1 - intl_share (more gap = more upside)
      - Housing momentum: hpi_cagr_5yr (if available)
    """
    scores = []

    # Population momentum (0-25 points)
    pop_cagr = row.get('pop_cagr_5yr', 0) or 0
    pop_accel = row.get('pop_acceleration', 0) or 0
    # Normalize: 0% = 0, 3% = 25 (capped)
    pop_score = min(25, max(0, (pop_cagr * 100 / 3) * 20))
    # Bonus for acceleration
    if pop_accel > 0:
        pop_score = min(25, pop_score + 5)
    scores.append(pop_score)

    # Network expansion (0-25 points)
    dest_delta = row.get('cbsa_dest_delta_5yr', row.get('dom_dest_delta_5yr', 0)) or 0
    # Normalize: 0 = 0, 30+ = 25
    network_score = min(25, max(0, dest_delta / 30 * 25))
    scores.append(network_score)

    # International gap (0-25 points)
    intl_share = row.get('intl_share', 0) or 0
    # More gap = more upside: 0% intl = 25pts, 50%+ intl = 0pts
    gap_score = max(0, 25 - (intl_share * 50))
    scores.append(gap_score)

    # Housing momentum (0-25 points)
    hpi_cagr = row.get('hpi_cagr_5yr', None)
    if pd.notna(hpi_cagr):
        # Normalize: 0% = 0, 12%+ = 25
        hpi_score = min(25, max(0, (hpi_cagr * 100 / 12) * 25))
    else:
        # If no HPI data, use income growth as proxy
        income_cagr = row.get('income_cagr_5yr', 0) or 0
        hpi_score = min(25, max(0, (income_cagr * 100 / 8) * 25))
    scores.append(hpi_score)

    return sum(scores)


def compute_stability_score(row: pd.Series) -> float:
    """
    Compute stability score (0-100) from resilience indicators.

    Components (equal weight):
      - Business share: % in business services (higher = more stable)
      - Income level: median household income (higher = more stable)
      - Unemployment: rate (lower = more stable)
      - Volatility: 3yr CV (lower = more stable load factors)
    """
    scores = []

    # Business share (0-25 points)
    biz_share = row.get('business_services_share', row.get('business_share_recent', 0)) or 0
    # Normalize: 30% = 0, 55%+ = 25
    biz_score = min(25, max(0, (biz_share - 30) / 25 * 25))
    scores.append(biz_score)

    # Income level (0-25 points)
    income = row.get('median_household_income', 0) or 0
    # Normalize: $50k = 0, $100k+ = 25
    income_score = min(25, max(0, (income - 50000) / 50000 * 25))
    scores.append(income_score)

    # Unemployment (0-25 points) - INVERSE: lower is better
    unemp = row.get('unemployment_rate_2024', row.get('unemployment_latest', 5)) or 5
    # Normalize: 8%+ = 0, 2% = 25
    unemp_score = min(25, max(0, (8 - unemp) / 6 * 25))
    scores.append(unemp_score)

    # Volatility (0-25 points) - INVERSE: lower is better
    vol = row.get('avg_volatility', row.get('volatility_3yr', 0.15)) or 0.15
    # Normalize: 0.30+ = 0, 0.05 = 25
    vol_score = min(25, max(0, (0.30 - vol) / 0.25 * 25))
    scores.append(vol_score)

    return sum(scores)


def classify_quadrant(upside: float, stability: float) -> str:
    """Classify into 2x2 quadrant."""
    high_upside = upside >= 50
    high_stability = stability >= 50

    if high_upside and high_stability:
        return "STAR (High Growth + High Stability)"
    elif high_upside and not high_stability:
        return "GROWTH BET (High Growth, Lower Stability)"
    elif not high_upside and high_stability:
        return "STEADY PERFORMER (Lower Growth, High Stability)"
    else:
        return "WATCH LIST (Lower Growth + Lower Stability)"


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    tables_dir = repo_root / "OUT" / "outputs" / "tables"

    # Load all relevant data
    hub_fit = pd.read_csv(tables_dir / "cbsa_hub_fit_with_future_readiness.csv")
    forward = pd.read_csv(tables_dir / "cbsa_forward_indicators.csv")
    gateway = pd.read_csv(tables_dir / "cbsa_gateway_with_intl_context.csv")
    econ = pd.read_csv(tables_dir / "cbsa_economic_context.csv")

    # Merge all data
    # Standardize cbsa_name for joining
    forward['cbsa_name_short'] = forward['cbsa_name'].str.replace(' Metro Area', '', regex=False)
    econ['cbsa_name_short'] = econ['cbsa_name'].str.replace(' Metro Area', '', regex=False)

    df = hub_fit.copy()

    # Join forward indicators
    forward_cols = ['cbsa_name_short', 'pop_cagr_5yr', 'pop_acceleration',
                    'income_cagr_5yr', 'hpi_cagr_5yr', 'unemployment_latest']
    df = df.merge(
        forward[forward_cols].rename(columns={'cbsa_name_short': 'cbsa_name'}),
        on='cbsa_name', how='left'
    )

    # Join economic context
    econ_cols = ['cbsa_name_short', 'median_household_income', 'business_services_share',
                 'unemployment_rate_2024']
    df = df.merge(
        econ[econ_cols].rename(columns={'cbsa_name_short': 'cbsa_name'}),
        on='cbsa_name', how='left'
    )

    # Join gateway data for intl_share and volatility
    gateway_cols = ['cbsa_name', 'intl_share', 'avg_volatility', 'cbsa_dest_delta_5yr']
    df = df.merge(gateway[gateway_cols], on='cbsa_name', how='left')

    # Compute scores
    df['upside_score'] = df.apply(compute_upside_score, axis=1)
    df['stability_score'] = df.apply(compute_stability_score, axis=1)
    df['quadrant'] = df.apply(
        lambda r: classify_quadrant(r['upside_score'], r['stability_score']), axis=1
    )

    # Create output with key columns
    output_cols = [
        'cbsa_name', 'best_hub', 'best_hub_score', 'fit_rating',
        'fgri_total_score', 'fgri_tier',
        'upside_score', 'stability_score', 'quadrant',
        # Component details for transparency
        'pop_cagr_5yr', 'cbsa_dest_delta_5yr', 'intl_share', 'hpi_cagr_5yr',
        'business_services_share', 'median_household_income',
        'unemployment_rate_2024', 'avg_volatility'
    ]

    # Filter to columns that exist
    output_cols = [c for c in output_cols if c in df.columns]
    output = df[output_cols].copy()

    # Round numeric columns
    for col in output.columns:
        if output[col].dtype in ['float64', 'float32']:
            output[col] = output[col].round(3)

    # Sort by quadrant priority, then by combined score
    quadrant_order = {
        "STAR (High Growth + High Stability)": 0,
        "STEADY PERFORMER (Lower Growth, High Stability)": 1,
        "GROWTH BET (High Growth, Lower Stability)": 2,
        "WATCH LIST (Lower Growth + Lower Stability)": 3
    }
    output['_sort'] = output['quadrant'].map(quadrant_order)
    output['_combined'] = output['upside_score'] + output['stability_score']
    output = output.sort_values(['_sort', '_combined'], ascending=[True, False])
    output = output.drop(columns=['_sort', '_combined'])

    # Save output
    out_path = tables_dir / "cbsa_upside_stability_framework.csv"
    output.to_csv(out_path, index=False)
    print(f"Wrote {out_path}")

    # Generate report
    logs_dir = repo_root / "OUT" / "outputs" / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    report_path = logs_dir / "upside_stability_report.txt"

    with report_path.open("w") as f:
        f.write("=" * 70 + "\n")
        f.write("UPSIDE VS STABILITY FRAMEWORK\n")
        f.write("=" * 70 + "\n\n")

        f.write("CONCEPTUAL FRAMEWORK\n")
        f.write("-" * 70 + "\n")
        f.write("""
UPSIDE INDICATORS (Growth Potential):
  • Population growth (CAGR + acceleration)
  • Destination expansion (new routes added)
  • International gap (underserved = opportunity)
  • Housing momentum (wealth effect)

STABILITY INDICATORS (Operational Resilience):
  • Business services share (corporate travel base)
  • Income level (premium demand capacity)
  • Unemployment rate (economic health)
  • Load factor volatility (predictable operations)

INTERPRETATION GUIDANCE:
  - High stability markets can succeed without explosive growth
    (corporate demand provides reliable base load)
  - High growth markets may need time to mature
    (volatility creates scheduling risk)
  - Load-factor-relevant signals (volatility, business share)
    should be weighted upward in operational planning
""")
        f.write("\n")

        f.write("QUADRANT DISTRIBUTION\n")
        f.write("-" * 70 + "\n")
        for quadrant in quadrant_order.keys():
            markets = output[output['quadrant'] == quadrant]['cbsa_name'].tolist()
            f.write(f"\n{quadrant}:\n")
            if markets:
                for m in markets:
                    row = output[output['cbsa_name'] == m].iloc[0]
                    f.write(f"  • {m}\n")
                    f.write(f"    Upside: {row['upside_score']:.1f}, Stability: {row['stability_score']:.1f}\n")
                    f.write(f"    Hub: {row['best_hub']} ({row['fit_rating']})\n")
            else:
                f.write("  (none)\n")

        f.write("\n\n")
        f.write("2×2 CHART DATA (for visualization)\n")
        f.write("-" * 70 + "\n")
        f.write("\nX-axis: Upside Score (0-100)\n")
        f.write("Y-axis: Stability Score (0-100)\n")
        f.write("Center lines at 50\n\n")
        f.write(f"{'Market':<45} {'Upside':>8} {'Stability':>10}\n")
        f.write("-" * 65 + "\n")
        for _, row in output.iterrows():
            f.write(f"{row['cbsa_name']:<45} {row['upside_score']:>8.1f} {row['stability_score']:>10.1f}\n")

        f.write("\n\n")
        f.write("LOAD-FACTOR INTERPRETATION (Refinement 2)\n")
        f.write("-" * 70 + "\n")
        f.write("""
For operational planning, emphasize these signals:

1. VOLATILITY (Primary)
   Low volatility markets provide predictable load factors
   Critical for long-haul route profitability

2. BUSINESS SHARE (Secondary)
   Higher business share = more consistent weekly demand
   Less seasonal variation, better off-peak performance

3. UNEMPLOYMENT (Tertiary)
   Low unemployment signals strong local economy
   Reduces risk of sudden demand collapse

Markets ranking HIGH on these stability indicators can succeed
even without explosive growth metrics. This explains why mature
business markets outperform faster-growing leisure destinations.
""")

        f.write("\n" + "=" * 70 + "\n")
        f.write("END OF REPORT\n")
        f.write("=" * 70 + "\n")

    print(f"Wrote {report_path}")

    # Print summary
    print("\n" + "=" * 70)
    print("UPSIDE VS STABILITY SUMMARY")
    print("=" * 70)
    for quadrant in quadrant_order.keys():
        markets = output[output['quadrant'] == quadrant]
        print(f"\n{quadrant}:")
        for _, row in markets.iterrows():
            print(f"  {row['cbsa_name']}: U={row['upside_score']:.0f}, S={row['stability_score']:.0f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
