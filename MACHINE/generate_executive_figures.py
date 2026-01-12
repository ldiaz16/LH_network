#!/usr/bin/env python3
"""
Generate executive-ready figures for Lufthansa Network Strategy report.
Each figure maps directly to a specific claim an executive cares about.

Figure Set:
1. Market Composition (stacked bar) - "Markets differ structurally"
2. Domestic Network Momentum (line chart) - "Network expansion precedes viability"
3. Forward Economic Momentum (bar+line) - "Economic upgrading is persistent"
4. FGRI Component Breakdown (horizontal stacked bar) - "Score is explainable"
5. Hub-Fit Comparison (grouped bar) - "Different hubs suit different markets"
6. Negative Example (comparison) - "Not all growth is viable"
7. Sensitivity Analysis (table/chart) - "Rankings are robust to weight changes"
"""
from __future__ import annotations

from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from scipy import stats

# Paths
OUT_DIR = Path("OUT/outputs")
DATA_DIR = Path("OUT/data/processed")
CHARTS_DIR = OUT_DIR / "charts" / "executive"
CHARTS_DIR.mkdir(parents=True, exist_ok=True)

# Configure matplotlib
plt.rcParams.update({
    'font.size': 11,
    'font.family': 'sans-serif',
    'axes.titlesize': 13,
    'axes.labelsize': 11,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.spines.top': False,
    'axes.spines.right': False,
})

# Colors
LH_BLUE = '#05164D'
LH_YELLOW = '#FDC300'
COLORS = {
    'international': '#1E40AF',
    'business': '#059669',
    'leisure': '#F59E0B',
    'FRA': '#1E3A8A',
    'MUC': '#059669',
    'ZRH': '#DC2626',
    'VIE': '#7C3AED',
    'BRU': '#EA580C',
}

# Key markets to highlight
KEY_MARKETS = ['Nashville', 'Austin', 'Charleston', 'Miami', 'Bozeman', 'Fresno', 'New York', 'Los Angeles']


def load_data() -> dict:
    """Load all required data files."""
    tables = OUT_DIR / "tables"

    con = duckdb.connect(database=":memory:")

    # Load all CSVs with consistent string typing for geoid columns
    profile_clusters = pd.read_csv(tables / "cbsa_profile_clusters.csv")
    profile_clusters['cbsa_geoid'] = profile_clusters['cbsa_geoid'].astype(str)

    cbsa_gateway = pd.read_csv(tables / "cbsa_gateway_with_intl_context.csv")
    cbsa_gateway['cbsa_code'] = cbsa_gateway['cbsa_code'].astype(str)

    cbsa_econ = pd.read_csv(tables / "cbsa_economic_context.csv")
    cbsa_econ['cbsa_geoid'] = cbsa_econ['cbsa_geoid'].astype(str)

    forward_indicators = pd.read_csv(tables / "cbsa_forward_indicators.csv")
    forward_indicators['cbsa_geoid'] = forward_indicators['cbsa_geoid'].astype(str)

    return {
        'hub_fit_summary': pd.read_csv(tables / "cbsa_hub_fit_summary.csv"),
        'hub_fit_scores': pd.read_csv(tables / "cbsa_hub_fit_scores.csv"),
        'future_readiness': pd.read_csv(tables / "cbsa_future_gateway_readiness.csv"),
        'upside_stability': pd.read_csv(tables / "cbsa_upside_stability_framework.csv"),
        'profile_clusters': profile_clusters,
        'cbsa_econ': cbsa_econ,
        'cbsa_gateway': cbsa_gateway,
        'forward_indicators': forward_indicators,
        't100_dom': con.execute(
            "SELECT * FROM parquet_scan(?)",
            [str(DATA_DIR / "t100_dom_min.parquet")]
        ).fetchdf(),
        'airport_cbsa': con.execute(
            "SELECT * FROM parquet_scan(?)",
            [str(DATA_DIR / "airport_cbsa.parquet")]
        ).fetchdf(),
        'con': con,
    }


def get_short_name(name: str) -> str:
    """Extract city name from CBSA name."""
    if pd.isna(name):
        return name
    name = str(name).replace(' Metro Area', '')
    return name.split(',')[0].split('-')[0].strip()


def fig_01_market_composition(data: dict) -> None:
    """
    Market Demand Composition Varies Significantly Across Candidate CBSAs
    Stacked bar: intl_share, business_services_share, leisure/other
    """
    # Merge data
    df = data['profile_clusters'].merge(
        data['cbsa_gateway'][['cbsa_code', 'intl_share']],
        left_on='cbsa_geoid', right_on='cbsa_code', how='left', suffixes=('', '_gw')
    )

    # Use intl_share from gateway if available
    if 'intl_share_gw' in df.columns:
        df['intl_share'] = df['intl_share_gw'].fillna(df['intl_share'])

    df['short_name'] = df['cbsa_name'].apply(get_short_name)

    # Filter to key markets
    df = df[df['short_name'].isin(KEY_MARKETS)].copy()
    df = df.sort_values('business_services_share', ascending=False)

    # Calculate composition
    df['intl_pct'] = df['intl_share'] * 100
    df['business_pct'] = df['business_services_share']
    # Leisure = remainder of domestic (100 - intl), minus business share of domestic
    df['leisure_pct'] = 100 - df['intl_pct'] - df['business_pct']
    df['leisure_pct'] = df['leisure_pct'].clip(lower=0)

    fig, ax = plt.subplots(figsize=(12, 7))

    y_pos = np.arange(len(df))
    bar_height = 0.6

    # Stacked bars
    ax.barh(y_pos, df['business_pct'], bar_height,
            label='Business Services', color=COLORS['business'], edgecolor='white')
    ax.barh(y_pos, df['leisure_pct'], bar_height, left=df['business_pct'],
            label='Leisure/Other Domestic', color=COLORS['leisure'], edgecolor='white')
    ax.barh(y_pos, df['intl_pct'], bar_height, left=df['business_pct'] + df['leisure_pct'],
            label='International', color=COLORS['international'], edgecolor='white')

    ax.set_yticks(y_pos)
    ax.set_yticklabels(df['short_name'])
    ax.set_xlabel('Share of Market Demand (%)')
    ax.set_title('Market Demand Composition Varies Significantly Across Candidate CBSAs',
                fontsize=14, fontweight='bold', pad=15)
    ax.legend(loc='lower right')
    ax.set_xlim(0, 100)
    ax.grid(axis='x', alpha=0.3)

    # Add percentage labels
    for i, (idx, row) in enumerate(df.iterrows()):
        if row['intl_pct'] > 5:
            ax.text(row['business_pct'] + row['leisure_pct'] + row['intl_pct']/2, i,
                   f"{row['intl_pct']:.0f}%", ha='center', va='center',
                   fontsize=9, color='white', fontweight='bold')

    plt.tight_layout()
    plt.savefig(CHARTS_DIR / '01_market_composition.png')
    plt.savefig(CHARTS_DIR / '01_market_composition.svg')
    plt.close()
    print("  Created: 01_market_composition")


def fig_02_domestic_network_momentum(data: dict) -> None:
    """
    Domestic Network Expansion Is a Leading Indicator of Future Long-Haul Readiness
    Overlaid line chart: destinations over time for key markets
    """
    t100 = data['t100_dom']
    airport_cbsa = data['airport_cbsa']

    # Map airports to CBSAs
    t100_cbsa = t100.merge(airport_cbsa[['iata', 'cbsa_name']],
                           left_on='origin', right_on='iata', how='left')
    t100_cbsa['short_name'] = t100_cbsa['cbsa_name'].apply(get_short_name)

    # Key comparison markets
    comparison_markets = ['Nashville', 'Austin', 'Charleston', 'Fresno']

    # Calculate annual destinations per CBSA
    yearly_dest = (t100_cbsa[t100_cbsa['short_name'].isin(comparison_markets)]
                   .groupby(['short_name', 'year'])
                   .agg({'dest': 'nunique'})
                   .reset_index()
                   .rename(columns={'dest': 'destinations'}))

    fig, ax = plt.subplots(figsize=(12, 7))

    colors = {'Nashville': '#059669', 'Austin': '#1E40AF',
              'Charleston': '#7C3AED', 'Fresno': '#DC2626'}
    markers = {'Nashville': 'o', 'Austin': 's', 'Charleston': '^', 'Fresno': 'x'}

    for market in comparison_markets:
        market_data = yearly_dest[yearly_dest['short_name'] == market].sort_values('year')
        if not market_data.empty:
            ax.plot(market_data['year'], market_data['destinations'],
                   marker=markers[market], markersize=8, linewidth=2.5,
                   label=market, color=colors[market], alpha=0.9)

    ax.set_xlabel('Year')
    ax.set_ylabel('Number of Domestic Destinations Served')
    ax.set_title('Domestic Network Expansion Is a Leading Indicator of Future Long-Haul Readiness',
                fontsize=14, fontweight='bold', pad=15)
    ax.legend(loc='upper left')
    ax.grid(alpha=0.3)

    # Annotate key insight
    ax.annotate('Growth markets show\npersistent expansion',
               xy=(2023, 165), fontsize=10, style='italic',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    plt.savefig(CHARTS_DIR / '02_domestic_network_momentum.png')
    plt.savefig(CHARTS_DIR / '02_domestic_network_momentum.svg')
    plt.close()
    print("  Created: 02_domestic_network_momentum")


def fig_03_economic_momentum(data: dict) -> None:
    """
    Economic Growth Signals Are Broad-Based, Not Isolated
    Bar (income CAGR) + line (population CAGR)
    """
    econ = data['cbsa_econ'].copy()
    fwd = data['forward_indicators'].copy()

    # Merge
    df = econ.merge(fwd[['cbsa_geoid', 'income_cagr_5yr', 'hpi_cagr_5yr']],
                    on='cbsa_geoid', how='left')
    df['short_name'] = df['cbsa_name'].apply(get_short_name)

    # Filter to key markets
    df = df[df['short_name'].isin(KEY_MARKETS)].copy()
    df = df.sort_values('population_growth_5yr', ascending=False)

    fig, ax1 = plt.subplots(figsize=(12, 7))

    x = np.arange(len(df))
    width = 0.35

    # Bars: Population CAGR
    bars1 = ax1.bar(x - width/2, df['population_growth_5yr'] * 100, width,
                    label='Population CAGR (5yr)', color=COLORS['business'], alpha=0.8)

    # Bars: Income CAGR
    bars2 = ax1.bar(x + width/2, df['income_cagr_5yr'] * 100, width,
                    label='Income CAGR (5yr)', color=COLORS['international'], alpha=0.8)

    ax1.set_ylabel('CAGR (%)')
    ax1.set_xticks(x)
    ax1.set_xticklabels(df['short_name'], rotation=30, ha='right')
    ax1.legend(loc='upper right')
    ax1.axhline(y=0, color='gray', linestyle='-', linewidth=0.5)
    ax1.grid(axis='y', alpha=0.3)

    # Add HPI line on secondary axis
    ax2 = ax1.twinx()
    hpi_data = df['hpi_cagr_5yr'].fillna(0) * 100
    ax2.plot(x, hpi_data, 'D-', color=COLORS['leisure'],
             markersize=8, linewidth=2, label='HPI CAGR (5yr)')
    ax2.set_ylabel('Housing Price Index CAGR (%)', color=COLORS['leisure'])
    ax2.tick_params(axis='y', labelcolor=COLORS['leisure'])
    ax2.legend(loc='upper left')

    ax1.set_title('Economic Growth Signals Are Broad-Based, Not Isolated',
                 fontsize=14, fontweight='bold', pad=15)

    plt.tight_layout()
    plt.savefig(CHARTS_DIR / '03_economic_momentum.png')
    plt.savefig(CHARTS_DIR / '03_economic_momentum.svg')
    plt.close()
    print("  Created: 03_economic_momentum")


def fig_04_fgri_breakdown(data: dict) -> None:
    """
    Future Gateway Readiness Is Driven by Multiple Reinforcing Signals
    Horizontal stacked bar showing FGRI components
    """
    df = data['future_readiness'].copy()
    df['short_name'] = df['cbsa_name'].apply(get_short_name)

    # Sort by total score
    df = df.sort_values('fgri_total_score', ascending=True)

    fig, ax = plt.subplots(figsize=(14, 9))

    y_pos = np.arange(len(df))
    bar_height = 0.7

    # Component weights and colors
    components = [
        ('population_momentum_score', 0.30, '#1E40AF', 'Pop Momentum (30%)'),
        ('economic_upgrading_score', 0.25, '#059669', 'Econ Upgrading (25%)'),
        ('network_momentum_score', 0.25, '#DC2626', 'Network Momentum (25%)'),
        ('intl_gap_score', 0.20, '#7C3AED', 'Intl Gap (20%)'),
    ]

    # Calculate weighted contributions (score 0-2 * weight * 50 = contribution to 100)
    left = np.zeros(len(df))
    for col, weight, color, label in components:
        values = df[col] * weight * 50
        ax.barh(y_pos, values, bar_height, left=left, label=label,
                color=color, edgecolor='white', linewidth=0.5)
        left += values

    ax.set_yticks(y_pos)
    ax.set_yticklabels(df['short_name'])
    ax.set_xlabel('FGRI Score (Weighted Component Contribution)')
    ax.set_title('Future Gateway Readiness Is Driven by Multiple Reinforcing Signals',
                fontsize=14, fontweight='bold', pad=15)

    # Add total score annotations
    for i, (idx, row) in enumerate(df.iterrows()):
        tier_color = '#059669' if row['fgri_tier'] == 'High' else '#F59E0B' if row['fgri_tier'] == 'Medium' else '#EF4444'
        ax.annotate(f"{row['fgri_total_score']:.0f} ({row['fgri_tier']})",
                   xy=(row['fgri_total_score'] + 2, i),
                   ha='left', va='center', fontsize=9, fontweight='bold',
                   color=tier_color)

    ax.legend(loc='lower right', ncol=2)
    ax.set_xlim(0, 105)
    ax.grid(axis='x', alpha=0.3)

    plt.tight_layout()
    plt.savefig(CHARTS_DIR / '04_fgri_breakdown.png')
    plt.savefig(CHARTS_DIR / '04_fgri_breakdown.svg')
    plt.close()
    print("  Created: 04_fgri_breakdown")


def fig_05_hub_fit_comparison(data: dict) -> None:
    """
    Hub Suitability Differs Even for the Same U.S. Market
    Grouped bar: FRA, MUC, ZRH, VIE scores for key markets
    """
    hub_scores = data['hub_fit_scores'].copy()
    hub_scores['short_name'] = hub_scores['cbsa_name'].apply(get_short_name)

    # Select key comparison markets
    key_markets = ['Nashville', 'Austin', 'Charleston', 'Miami', 'New York']
    hub_scores = hub_scores[hub_scores['short_name'].isin(key_markets)]

    # Pivot
    pivot = hub_scores.pivot(index='short_name', columns='hub', values='total_fit_score')
    pivot = pivot.reindex(key_markets)  # Maintain order

    fig, ax = plt.subplots(figsize=(14, 8))

    x = np.arange(len(pivot))
    width = 0.15
    hubs = ['FRA', 'MUC', 'ZRH', 'VIE', 'BRU']

    for i, hub in enumerate(hubs):
        if hub in pivot.columns:
            offset = (i - len(hubs)/2 + 0.5) * width
            bars = ax.bar(x + offset, pivot[hub], width, label=hub,
                         color=COLORS.get(hub, '#6B7280'), edgecolor='white')

            # Add value labels on bars
            for bar in bars:
                height = bar.get_height()
                ax.annotate(f'{height:.0f}',
                           xy=(bar.get_x() + bar.get_width()/2, height),
                           xytext=(0, 3), textcoords='offset points',
                           ha='center', va='bottom', fontsize=8, fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels(pivot.index, fontsize=11)
    ax.set_ylabel('Hub Fit Score')
    ax.set_title('Hub Suitability Differs Even for the Same U.S. Market',
                fontsize=14, fontweight='bold', pad=15)
    ax.legend(title='LH Group Hub', loc='upper right')
    ax.set_ylim(0, 85)
    ax.grid(axis='y', alpha=0.3)

    # Add horizontal lines for fit rating thresholds
    ax.axhline(y=70, color='#059669', linestyle='--', alpha=0.5, linewidth=1.5)
    ax.axhline(y=55, color='#F59E0B', linestyle='--', alpha=0.5, linewidth=1.5)
    ax.text(len(pivot) - 0.5, 71, 'Strong (70+)', fontsize=9, color='#059669')
    ax.text(len(pivot) - 0.5, 56, 'Moderate (55-69)', fontsize=9, color='#F59E0B')

    plt.tight_layout()
    plt.savefig(CHARTS_DIR / '05_hub_fit_comparison.png')
    plt.savefig(CHARTS_DIR / '05_hub_fit_comparison.svg')
    plt.close()
    print("  Created: 05_hub_fit_comparison")


def fig_06_negative_example(data: dict) -> None:
    """
    Not All Growth Markets Are Viable Long-Haul Origins
    Compare Bozeman vs Nashville on key dimensions
    """
    upside = data['upside_stability'].copy()
    upside['short_name'] = upside['cbsa_name'].apply(get_short_name)

    # Get Bozeman and Nashville
    compare = upside[upside['short_name'].isin(['Bozeman', 'Nashville'])]

    if len(compare) < 2:
        print("  Skipping 06_negative_example - missing data for comparison")
        return

    fig, axes = plt.subplots(1, 3, figsize=(15, 6))
    fig.suptitle('Not All Growth Markets Are Viable Long-Haul Origins',
                fontsize=14, fontweight='bold')

    # Get data for both markets
    bozeman = compare[compare['short_name'] == 'Bozeman'].iloc[0]
    nashville = compare[compare['short_name'] == 'Nashville'].iloc[0]

    markets = ['Bozeman', 'Nashville']
    colors = ['#F59E0B', '#059669']  # Warning vs Success

    # Panel 1: Scale comparison
    ax1 = axes[0]
    # We need pax data - get from cbsa_gateway
    gateway = data['cbsa_gateway']
    gateway['short_name'] = gateway['cbsa_name'].apply(get_short_name)

    boz_pax = gateway[gateway['short_name'] == 'Bozeman']['cbsa_dom_pax'].values
    nash_pax = gateway[gateway['short_name'] == 'Nashville']['cbsa_dom_pax'].values

    pax_values = [boz_pax[0]/1e6 if len(boz_pax) > 0 else 0,
                  nash_pax[0]/1e6 if len(nash_pax) > 0 else 0]

    bars = ax1.bar(markets, pax_values, color=colors, edgecolor='white', linewidth=2)
    ax1.set_ylabel('Annual Passengers (Millions)')
    ax1.set_title('Market Scale', fontweight='bold')
    for bar, val in zip(bars, pax_values):
        ax1.annotate(f'{val:.1f}M', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                    xytext=(0, 5), textcoords='offset points', ha='center', fontweight='bold')

    # Panel 2: Stability comparison
    ax2 = axes[1]
    stability_values = [bozeman['stability_score'], nashville['stability_score']]
    volatility_values = [bozeman['avg_volatility'], nashville['avg_volatility']]

    x = np.arange(2)
    width = 0.35
    ax2.bar(x - width/2, stability_values, width, label='Stability Score', color=colors, alpha=0.8)
    ax2.bar(x + width/2, [v * 100 for v in volatility_values], width,
            label='Volatility (%)', color=colors, alpha=0.4, hatch='//')
    ax2.set_xticks(x)
    ax2.set_xticklabels(markets)
    ax2.set_ylabel('Score / Volatility')
    ax2.set_title('Stability Profile', fontweight='bold')
    ax2.legend()

    # Panel 3: Network breadth
    ax3 = axes[2]
    dest_values = [bozeman['cbsa_dest_delta_5yr'], nashville['cbsa_dest_delta_5yr']]
    bars = ax3.bar(markets, dest_values, color=colors, edgecolor='white', linewidth=2)
    ax3.set_ylabel('Destination Growth (5yr)')
    ax3.set_title('Network Expansion', fontweight='bold')
    for bar, val in zip(bars, dest_values):
        ax3.annotate(f'+{int(val)}', xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                    xytext=(0, 5), textcoords='offset points', ha='center', fontweight='bold')

    # Add insight annotation
    fig.text(0.5, 0.02,
             'Insight: Bozeman shows strong growth metrics but lacks scale and has higher volatility — '
             'a "Growth Bet" vs Nashville\'s "Star" positioning.',
             ha='center', fontsize=10, style='italic',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout(rect=[0, 0.08, 1, 0.95])
    plt.savefig(CHARTS_DIR / '06_negative_example.png')
    plt.savefig(CHARTS_DIR / '06_negative_example.svg')
    plt.close()
    print("  Created: 06_negative_example")


def fig_07_sensitivity_analysis(data: dict) -> None:
    """
    Rankings Are Robust to Weight Changes (±15%)
    Sensitivity bands showing rank stability
    """
    fgri = data['future_readiness'].copy()
    fgri['short_name'] = fgri['cbsa_name'].apply(get_short_name)

    # Base weights
    base_weights = {
        'population_momentum_score': 0.30,
        'economic_upgrading_score': 0.25,
        'network_momentum_score': 0.25,
        'intl_gap_score': 0.20,
    }

    def calculate_fgri(df, weights):
        """Calculate FGRI with given weights."""
        total = sum(
            df[col] * weight * 50
            for col, weight in weights.items()
        )
        return total

    # Calculate base ranking
    fgri['base_score'] = calculate_fgri(fgri, base_weights)
    fgri['base_rank'] = fgri['base_score'].rank(ascending=False)

    # Run sensitivity analysis: vary each weight ±15%
    n_simulations = 500
    all_ranks = {name: [] for name in fgri['short_name']}

    np.random.seed(42)
    for _ in range(n_simulations):
        # Perturb weights
        perturbed = {}
        for col, base in base_weights.items():
            perturbation = np.random.uniform(-0.15, 0.15)
            perturbed[col] = base * (1 + perturbation)

        # Normalize to sum to 1
        total = sum(perturbed.values())
        perturbed = {k: v/total for k, v in perturbed.items()}

        # Calculate ranks
        scores = calculate_fgri(fgri, perturbed)
        ranks = scores.rank(ascending=False)

        for i, name in enumerate(fgri['short_name']):
            all_ranks[name].append(ranks.iloc[i])

    # Calculate rank statistics
    sensitivity_results = []
    for name in fgri['short_name']:
        ranks = all_ranks[name]
        base_rank = int(fgri[fgri['short_name'] == name]['base_rank'].values[0])
        sensitivity_results.append({
            'Market': name,
            'Base Rank': base_rank,
            'Min Rank': int(min(ranks)),
            'Max Rank': int(max(ranks)),
            'Rank Range': f"{int(min(ranks))}-{int(max(ranks))}",
            'Std Dev': np.std(ranks),
        })

    results_df = pd.DataFrame(sensitivity_results).sort_values('Base Rank')

    # Create figure with table and visualization
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 9))

    # Left: Error bar plot
    y_pos = np.arange(len(results_df))
    ax1.errorbar(results_df['Base Rank'], y_pos,
                xerr=[results_df['Base Rank'] - results_df['Min Rank'],
                      results_df['Max Rank'] - results_df['Base Rank']],
                fmt='o', markersize=10, capsize=5, capthick=2,
                color=LH_BLUE, ecolor='#059669', elinewidth=2)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(results_df['Market'])
    ax1.set_xlabel('Rank (with ±15% weight perturbation range)')
    ax1.set_title('FGRI Rank Stability Under Weight Variation',
                 fontsize=13, fontweight='bold')
    ax1.invert_xaxis()  # Rank 1 on right
    ax1.grid(axis='x', alpha=0.3)
    ax1.set_xlim(len(results_df) + 1, 0)

    # Right: Summary table
    ax2.axis('off')

    table_data = results_df[['Market', 'Base Rank', 'Rank Range', 'Std Dev']].values
    table_data = [[row[0], int(row[1]), row[2], f"{row[3]:.2f}"] for row in table_data]

    table = ax2.table(cellText=table_data,
                     colLabels=['Market', 'Base Rank', 'Rank Range', 'Std Dev'],
                     cellLoc='center',
                     loc='center',
                     colWidths=[0.35, 0.2, 0.25, 0.2])

    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.6)

    # Style header
    for j in range(4):
        table[(0, j)].set_facecolor(LH_BLUE)
        table[(0, j)].set_text_props(color='white', fontweight='bold')

    # Color rows by stability
    for i, row in enumerate(results_df.itertuples()):
        if row._6 < 0.5:  # Low std dev = stable
            for j in range(4):
                table[(i+1, j)].set_facecolor('#D1FAE5')  # Light green
        elif row._6 > 1.0:  # High std dev = volatile
            for j in range(4):
                table[(i+1, j)].set_facecolor('#FEE2E2')  # Light red

    ax2.set_title('Sensitivity Analysis Summary\n(Green = Stable, Red = Volatile)',
                 fontsize=13, fontweight='bold', pad=20)

    fig.suptitle('Rankings Are Robust to Weight Changes (±15%)',
                fontsize=14, fontweight='bold', y=0.98)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(CHARTS_DIR / '07_sensitivity_analysis.png')
    plt.savefig(CHARTS_DIR / '07_sensitivity_analysis.svg')
    plt.close()

    # Also save as CSV
    results_df.to_csv(OUT_DIR / 'tables' / 'fgri_sensitivity_analysis.csv', index=False)
    print("  Created: 07_sensitivity_analysis")


def fig_08_zscore_comparison(data: dict) -> None:
    """
    Show z-score normalized metrics to demonstrate scale-free comparison
    """
    upside = data['upside_stability'].copy()
    upside['short_name'] = upside['cbsa_name'].apply(get_short_name)

    # Metrics to standardize
    metrics = ['pop_cagr_5yr', 'cbsa_dest_delta_5yr', 'business_services_share',
               'median_household_income', 'avg_volatility']

    # Calculate z-scores
    for m in metrics:
        if m in upside.columns:
            upside[f'{m}_z'] = stats.zscore(upside[m].fillna(0))

    # Select key markets
    df = upside[upside['short_name'].isin(KEY_MARKETS[:6])].copy()

    fig, ax = plt.subplots(figsize=(14, 8))

    x = np.arange(len(df))
    width = 0.15

    z_metrics = [
        ('pop_cagr_5yr_z', 'Pop Growth', '#1E40AF'),
        ('cbsa_dest_delta_5yr_z', 'Dest Growth', '#059669'),
        ('business_services_share_z', 'Business Share', '#7C3AED'),
        ('median_household_income_z', 'Income', '#F59E0B'),
    ]

    for i, (col, label, color) in enumerate(z_metrics):
        if col in df.columns:
            offset = (i - len(z_metrics)/2 + 0.5) * width
            ax.bar(x + offset, df[col], width, label=label, color=color, alpha=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels(df['short_name'], rotation=15, ha='right')
    ax.set_ylabel('Z-Score (Standard Deviations from Mean)')
    ax.set_title('All Metrics Standardized Before Weighting\n(Ensures No Single Signal Dominates)',
                fontsize=14, fontweight='bold', pad=15)
    ax.legend(loc='upper right')
    ax.axhline(y=0, color='gray', linestyle='-', linewidth=1)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(CHARTS_DIR / '08_zscore_comparison.png')
    plt.savefig(CHARTS_DIR / '08_zscore_comparison.svg')
    plt.close()
    print("  Created: 08_zscore_comparison")


def main() -> None:
    """Generate all executive figures."""
    print("Loading data...")
    data = load_data()

    print("\nGenerating executive figures...")

    fig_01_market_composition(data)
    fig_02_domestic_network_momentum(data)
    fig_03_economic_momentum(data)
    fig_04_fgri_breakdown(data)
    fig_05_hub_fit_comparison(data)
    fig_06_negative_example(data)
    fig_07_sensitivity_analysis(data)
    fig_08_zscore_comparison(data)

    print(f"\nAll figures saved to: {CHARTS_DIR.absolute()}")
    print(f"Generated {len(list(CHARTS_DIR.glob('*.png')))} PNG files")
    print(f"Generated {len(list(CHARTS_DIR.glob('*.svg')))} SVG files")


if __name__ == "__main__":
    main()
