#!/usr/bin/env python3
"""
Generate final suite of report figures for Lufthansa Network Strategy analysis.
Creates publication-ready charts and figures for strategic presentation.
"""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

# Set up output directories
OUT_DIR = Path("OUT/outputs")
CHARTS_DIR = OUT_DIR / "charts" / "final_report"
CHARTS_DIR.mkdir(parents=True, exist_ok=True)

# Configure matplotlib for professional output
plt.rcParams.update({
    'font.size': 11,
    'font.family': 'sans-serif',
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.titlesize': 16,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.spines.top': False,
    'axes.spines.right': False,
})

# Lufthansa brand-inspired colors
LH_BLUE = '#05164D'
LH_YELLOW = '#FDC300'
LH_LIGHT_BLUE = '#0066B3'
LH_GRAY = '#6B7280'

# Hub colors
HUB_COLORS = {
    'FRA': '#1E3A8A',  # Dark blue - Frankfurt
    'MUC': '#059669',  # Teal - Munich
    'ZRH': '#DC2626',  # Red - Zurich
    'VIE': '#7C3AED',  # Purple - Vienna
    'BRU': '#EA580C',  # Orange - Brussels
}

# Cluster colors
CLUSTER_COLORS = {
    'Business-leaning domestic': '#1E40AF',
    'Leisure/seasonal domestic': '#059669',
    'International gateway': '#DC2626',
}

# Quadrant colors
QUADRANT_COLORS = {
    'STAR (High Growth + High Stability)': '#059669',
    'GROWTH BET (High Growth, Lower Stability)': '#F59E0B',
    'STEADY PERFORMER (Lower Growth, High Stability)': '#3B82F6',
    'WATCH LIST (Lower Growth + Lower Stability)': '#EF4444',
}


def load_data() -> dict[str, pd.DataFrame]:
    """Load all required data files."""
    tables = OUT_DIR / "tables"

    return {
        'hub_fit_summary': pd.read_csv(tables / "cbsa_hub_fit_summary.csv"),
        'future_readiness': pd.read_csv(tables / "cbsa_future_gateway_readiness.csv"),
        'upside_stability': pd.read_csv(tables / "cbsa_upside_stability_framework.csv"),
        'profile_clusters': pd.read_csv(tables / "cbsa_profile_clusters.csv"),
        'screened_airports': pd.read_csv(tables / "us_gateway_airports_screened.csv"),
        'cbsa_econ': pd.read_csv(tables / "cbsa_economic_context.csv", dtype={'cbsa_geoid': str}),
        'cbsa_gateway': pd.read_csv(tables / "cbsa_gateway_with_intl_context.csv", dtype={'cbsa_code': str}),
    }


def fig_01_executive_summary_dashboard(data: dict[str, pd.DataFrame]) -> None:
    """Create executive summary dashboard with key metrics."""
    fig = plt.figure(figsize=(16, 10))
    fig.suptitle('Lufthansa Network Strategy: U.S. Gateway Market Analysis',
                 fontsize=18, fontweight='bold', y=0.98)

    # Create grid
    gs = fig.add_gridspec(2, 3, hspace=0.35, wspace=0.3, top=0.90)

    # 1. Hub Assignment Overview (pie)
    ax1 = fig.add_subplot(gs[0, 0])
    hub_counts = data['hub_fit_summary']['best_hub'].value_counts()
    colors = [HUB_COLORS.get(h, LH_GRAY) for h in hub_counts.index]
    wedges, texts, autotexts = ax1.pie(hub_counts.values, labels=hub_counts.index,
                                        autopct='%1.0f%%', colors=colors,
                                        startangle=90, explode=[0.02]*len(hub_counts))
    ax1.set_title('Best Hub Assignment\nby Market Count', fontweight='bold')

    # 2. FGRI Tier Distribution
    ax2 = fig.add_subplot(gs[0, 1])
    tier_order = ['High', 'Medium', 'Monitor']
    tier_colors = ['#059669', '#F59E0B', '#EF4444']
    tier_counts = data['future_readiness']['fgri_tier'].value_counts().reindex(tier_order, fill_value=0)
    bars = ax2.bar(tier_counts.index, tier_counts.values, color=tier_colors, edgecolor='white', linewidth=1.5)
    ax2.set_title('Future Gateway Readiness\nTier Distribution', fontweight='bold')
    ax2.set_ylabel('Number of Markets')
    for bar, val in zip(bars, tier_counts.values):
        ax2.annotate(str(val), xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                    ha='center', va='bottom', fontweight='bold', fontsize=12)

    # 3. Cluster Distribution
    ax3 = fig.add_subplot(gs[0, 2])
    cluster_counts = data['profile_clusters']['cluster_label'].value_counts()
    colors = [CLUSTER_COLORS.get(c, LH_GRAY) for c in cluster_counts.index]
    wedges, texts, autotexts = ax3.pie(cluster_counts.values, labels=None,
                                        autopct='%1.0f%%', colors=colors,
                                        startangle=90)
    ax3.legend(cluster_counts.index, loc='center left', bbox_to_anchor=(0.9, 0.5), fontsize=9)
    ax3.set_title('Market Cluster\nSegmentation', fontweight='bold')

    # 4. Fit Rating Distribution
    ax4 = fig.add_subplot(gs[1, 0])
    fit_order = ['Strong', 'Moderate', 'Selective']
    fit_colors = ['#059669', '#3B82F6', '#9CA3AF']
    fit_counts = data['hub_fit_summary']['fit_rating'].value_counts().reindex(fit_order, fill_value=0)
    bars = ax4.barh(fit_counts.index, fit_counts.values, color=fit_colors, edgecolor='white', linewidth=1.5)
    ax4.set_title('Hub Fit Rating\nDistribution', fontweight='bold')
    ax4.set_xlabel('Number of Markets')
    ax4.invert_yaxis()
    for bar, val in zip(bars, fit_counts.values):
        ax4.annotate(str(val), xy=(bar.get_width() + 0.2, bar.get_y() + bar.get_height()/2),
                    ha='left', va='center', fontweight='bold')

    # 5. Top Markets by Hub Fit Score
    ax5 = fig.add_subplot(gs[1, 1])
    top_markets = data['hub_fit_summary'].nlargest(8, 'best_hub_score')
    y_pos = range(len(top_markets))
    colors = [HUB_COLORS.get(h, LH_GRAY) for h in top_markets['best_hub']]
    bars = ax5.barh(y_pos, top_markets['best_hub_score'], color=colors, edgecolor='white', linewidth=1.5)
    ax5.set_yticks(y_pos)
    short_names = [n.split(',')[0] if ',' in n else n for n in top_markets['cbsa_name']]
    ax5.set_yticklabels(short_names, fontsize=9)
    ax5.set_title('Top Markets by\nHub Fit Score', fontweight='bold')
    ax5.set_xlabel('Hub Fit Score')
    ax5.set_xlim(0, 85)
    ax5.invert_yaxis()
    for bar, hub in zip(bars, top_markets['best_hub']):
        ax5.annotate(hub, xy=(bar.get_width() + 1, bar.get_y() + bar.get_height()/2),
                    ha='left', va='center', fontsize=9, fontweight='bold')

    # 6. Quadrant Summary
    ax6 = fig.add_subplot(gs[1, 2])
    quadrant_counts = data['upside_stability']['quadrant'].value_counts()
    quadrant_short = {
        'STAR (High Growth + High Stability)': 'Star',
        'GROWTH BET (High Growth, Lower Stability)': 'Growth Bet',
        'STEADY PERFORMER (Lower Growth, High Stability)': 'Steady',
        'WATCH LIST (Lower Growth + Lower Stability)': 'Watch List'
    }
    labels = [quadrant_short.get(q, q) for q in quadrant_counts.index]
    colors = [QUADRANT_COLORS.get(q, LH_GRAY) for q in quadrant_counts.index]
    bars = ax6.bar(labels, quadrant_counts.values, color=colors, edgecolor='white', linewidth=1.5)
    ax6.set_title('Strategic Positioning\nQuadrant Distribution', fontweight='bold')
    ax6.set_ylabel('Number of Markets')
    plt.setp(ax6.xaxis.get_majorticklabels(), rotation=15, ha='right')
    for bar, val in zip(bars, quadrant_counts.values):
        ax6.annotate(str(val), xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                    ha='center', va='bottom', fontweight='bold')

    plt.savefig(CHARTS_DIR / '01_executive_summary_dashboard.png')
    plt.savefig(CHARTS_DIR / '01_executive_summary_dashboard.svg')
    plt.close()
    print("  Created: 01_executive_summary_dashboard")


def fig_02_airport_screening_funnel(data: dict[str, pd.DataFrame]) -> None:
    """Create airport screening funnel visualization."""
    df = data['screened_airports']

    fig, ax = plt.subplots(figsize=(12, 8))

    # Calculate funnel stages
    total = len(df)
    with_5yr = df['has_5yr_history'].sum()
    passes_scale = df['passes_scale'].sum()
    passes_growth = df['passes_growth'].sum()
    passes_breadth = df['passes_breadth'].sum()
    scale_growth = ((df['passes_scale']) & (df['passes_growth'])).sum()
    scale_growth_breadth = ((df['passes_scale']) & (df['passes_growth']) & (df['passes_breadth'])).sum()
    candidates = df['gateway_candidate'].sum()

    stages = [
        ('All U.S. Airports', total),
        ('5-Year History', with_5yr),
        ('Scale (500K+ pax)', passes_scale),
        ('Growth (3%+ CAGR)', passes_growth),
        ('Breadth (+10 destinations)', passes_breadth),
        ('Scale + Growth', scale_growth),
        ('Scale + Growth + Breadth', scale_growth_breadth),
        ('Gateway Candidates', candidates),
    ]

    # Create funnel
    y_positions = range(len(stages))
    max_width = max(s[1] for s in stages)

    colors = plt.cm.Blues(np.linspace(0.3, 0.9, len(stages)))

    for i, (label, count) in enumerate(stages):
        width = count / max_width * 0.8
        left = (1 - width) / 2
        rect = plt.Rectangle((left, len(stages) - i - 0.8), width, 0.6,
                            facecolor=colors[i], edgecolor='white', linewidth=2)
        ax.add_patch(rect)

        # Label
        ax.text(0.5, len(stages) - i - 0.5, f'{label}\n({count:,})',
               ha='center', va='center', fontsize=11, fontweight='bold',
               color='white' if i > 2 else 'black')

    ax.set_xlim(0, 1)
    ax.set_ylim(0, len(stages))
    ax.axis('off')
    ax.set_title('Gateway Airport Screening Funnel\nFrom All U.S. Airports to Candidates',
                fontsize=14, fontweight='bold', pad=20)

    # Add conversion rate annotation
    conversion = candidates / total * 100
    ax.text(0.85, 0.5, f'Conversion\n{conversion:.1f}%',
           ha='center', va='center', fontsize=12, fontweight='bold',
           bbox=dict(boxstyle='round', facecolor=LH_YELLOW, alpha=0.8))

    plt.savefig(CHARTS_DIR / '02_airport_screening_funnel.png')
    plt.savefig(CHARTS_DIR / '02_airport_screening_funnel.svg')
    plt.close()
    print("  Created: 02_airport_screening_funnel")


def fig_03_hub_fit_comparison(data: dict[str, pd.DataFrame]) -> None:
    """Create hub fit score comparison chart."""
    df = data['hub_fit_summary'].copy()
    df['short_name'] = df['cbsa_name'].apply(lambda x: x.split(',')[0] if ',' in x else x)
    df = df.sort_values('best_hub_score', ascending=True)

    fig, ax = plt.subplots(figsize=(14, 10))

    y_pos = range(len(df))
    colors = [HUB_COLORS.get(h, LH_GRAY) for h in df['best_hub']]

    bars = ax.barh(y_pos, df['best_hub_score'], color=colors, edgecolor='white', linewidth=1)

    # Add runner-up as lighter bars
    for i, (idx, row) in enumerate(df.iterrows()):
        if pd.notna(row['runner_up_score']):
            ax.barh(i, row['runner_up_score'], color=HUB_COLORS.get(row['runner_up_hub'], LH_GRAY),
                   alpha=0.3, edgecolor='none')

    ax.set_yticks(y_pos)
    ax.set_yticklabels(df['short_name'])
    ax.set_xlabel('Hub Fit Score', fontsize=12)
    ax.set_title('Hub Fit Scores by CBSA Market\n(Darker = Best Hub, Lighter = Runner-Up)',
                fontsize=14, fontweight='bold')

    # Add hub labels
    for i, (idx, row) in enumerate(df.iterrows()):
        ax.annotate(row['best_hub'], xy=(row['best_hub_score'] + 0.5, i),
                   ha='left', va='center', fontsize=9, fontweight='bold')

    # Add fit rating zones
    ax.axvline(x=70, color='#059669', linestyle='--', alpha=0.5, linewidth=2, label='Strong (70+)')
    ax.axvline(x=55, color='#F59E0B', linestyle='--', alpha=0.5, linewidth=2, label='Moderate (55-69)')

    # Legend for hubs
    hub_patches = [mpatches.Patch(color=c, label=h) for h, c in HUB_COLORS.items()]
    ax.legend(handles=hub_patches, loc='lower right', title='LH Group Hubs')

    ax.set_xlim(0, 85)
    ax.grid(axis='x', alpha=0.3)

    plt.savefig(CHARTS_DIR / '03_hub_fit_comparison.png')
    plt.savefig(CHARTS_DIR / '03_hub_fit_comparison.svg')
    plt.close()
    print("  Created: 03_hub_fit_comparison")


def fig_04_future_readiness_breakdown(data: dict[str, pd.DataFrame]) -> None:
    """Create FGRI component breakdown chart."""
    df = data['future_readiness'].copy()
    df['short_name'] = df['cbsa_name'].str.replace(' Metro Area', '').apply(
        lambda x: x.split(',')[0] if ',' in x else x)
    df = df.sort_values('fgri_total_score', ascending=True)

    fig, ax = plt.subplots(figsize=(14, 10))

    components = ['population_momentum_score', 'economic_upgrading_score',
                  'network_momentum_score', 'intl_gap_score']
    component_labels = ['Population Momentum', 'Economic Upgrading',
                       'Network Momentum', 'Intl Gap Opportunity']
    component_colors = ['#1E40AF', '#059669', '#DC2626', '#7C3AED']
    weights = [0.30, 0.25, 0.25, 0.20]

    y_pos = np.arange(len(df))
    bar_width = 0.2

    for i, (comp, label, color, weight) in enumerate(zip(components, component_labels, component_colors, weights)):
        # Score is 0-2, weighted contribution to 100-point scale
        weighted_score = df[comp] * weight * 50  # Convert to contribution
        ax.barh(y_pos + i*bar_width, weighted_score, bar_width,
               label=f'{label} ({int(weight*100)}%)', color=color, alpha=0.8)

    ax.set_yticks(y_pos + bar_width * 1.5)
    ax.set_yticklabels(df['short_name'])
    ax.set_xlabel('Weighted Score Contribution', fontsize=12)
    ax.set_title('Future Gateway Readiness Index (FGRI) Component Breakdown',
                fontsize=14, fontweight='bold')

    # Add total score annotations
    for i, (idx, row) in enumerate(df.iterrows()):
        ax.annotate(f"{row['fgri_total_score']:.0f}",
                   xy=(row['fgri_total_score'] * 0.01 * 100 + 2, i + bar_width * 1.5),
                   ha='left', va='center', fontsize=10, fontweight='bold',
                   color='#059669' if row['fgri_tier'] == 'High' else
                         '#F59E0B' if row['fgri_tier'] == 'Medium' else '#EF4444')

    ax.legend(loc='lower right')
    ax.set_xlim(0, 55)
    ax.grid(axis='x', alpha=0.3)

    plt.savefig(CHARTS_DIR / '04_future_readiness_breakdown.png')
    plt.savefig(CHARTS_DIR / '04_future_readiness_breakdown.svg')
    plt.close()
    print("  Created: 04_future_readiness_breakdown")


def fig_05_upside_stability_quadrant(data: dict[str, pd.DataFrame]) -> None:
    """Create upside vs stability quadrant chart."""
    df = data['upside_stability'].copy()
    df['short_name'] = df['cbsa_name'].apply(lambda x: x.split(',')[0] if ',' in x else x)

    fig, ax = plt.subplots(figsize=(14, 10))

    # Add quadrant backgrounds
    ax.axhspan(50, 100, xmin=0.5, xmax=1, facecolor='#059669', alpha=0.1)  # Star
    ax.axhspan(50, 100, xmin=0, xmax=0.5, facecolor='#F59E0B', alpha=0.1)  # Growth bet
    ax.axhspan(0, 50, xmin=0.5, xmax=1, facecolor='#3B82F6', alpha=0.1)  # Steady
    ax.axhspan(0, 50, xmin=0, xmax=0.5, facecolor='#EF4444', alpha=0.1)  # Watch

    # Add quadrant lines
    ax.axhline(y=50, color='gray', linestyle='-', linewidth=1, alpha=0.5)
    ax.axvline(x=50, color='gray', linestyle='-', linewidth=1, alpha=0.5)

    # Scatter points
    for idx, row in df.iterrows():
        color = HUB_COLORS.get(row['best_hub'], LH_GRAY)
        ax.scatter(row['stability_score'], row['upside_score'],
                  s=row['best_hub_score'] * 3, c=color, alpha=0.7,
                  edgecolor='white', linewidth=1.5)
        ax.annotate(row['short_name'],
                   xy=(row['stability_score'], row['upside_score']),
                   xytext=(5, 5), textcoords='offset points',
                   fontsize=9, alpha=0.9)

    # Quadrant labels
    ax.text(75, 95, 'STAR\nHigh Growth + High Stability', ha='center', va='top',
           fontsize=11, fontweight='bold', color='#059669', alpha=0.8)
    ax.text(25, 95, 'GROWTH BET\nHigh Growth, Lower Stability', ha='center', va='top',
           fontsize=11, fontweight='bold', color='#B45309', alpha=0.8)
    ax.text(75, 5, 'STEADY PERFORMER\nLower Growth, High Stability', ha='center', va='bottom',
           fontsize=11, fontweight='bold', color='#1D4ED8', alpha=0.8)
    ax.text(25, 5, 'WATCH LIST\nLower Growth + Lower Stability', ha='center', va='bottom',
           fontsize=11, fontweight='bold', color='#DC2626', alpha=0.8)

    ax.set_xlabel('Stability Score', fontsize=12)
    ax.set_ylabel('Upside Score', fontsize=12)
    ax.set_title('Strategic Positioning: Upside vs Stability\n(Bubble size = Hub Fit Score)',
                fontsize=14, fontweight='bold')

    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)

    # Hub legend
    hub_handles = [Line2D([0], [0], marker='o', color='w', markerfacecolor=c,
                         markersize=10, label=h) for h, c in HUB_COLORS.items()]
    ax.legend(handles=hub_handles, loc='upper left', title='Best Hub')

    plt.savefig(CHARTS_DIR / '05_upside_stability_quadrant.png')
    plt.savefig(CHARTS_DIR / '05_upside_stability_quadrant.svg')
    plt.close()
    print("  Created: 05_upside_stability_quadrant")


def fig_06_cluster_positioning(data: dict[str, pd.DataFrame]) -> None:
    """Create cluster positioning scatter plot."""
    df = data['profile_clusters'].copy()
    df['short_name'] = df['cbsa_name'].apply(lambda x: x.split(',')[0] if ',' in x else x)

    fig, ax = plt.subplots(figsize=(14, 10))

    for cluster in df['cluster_label'].unique():
        mask = df['cluster_label'] == cluster
        cluster_df = df[mask]
        color = CLUSTER_COLORS.get(cluster, LH_GRAY)

        ax.scatter(cluster_df['intl_share'] * 100, cluster_df['composite_y'],
                  s=150, c=color, alpha=0.7, label=cluster,
                  edgecolor='white', linewidth=1.5)

        for idx, row in cluster_df.iterrows():
            ax.annotate(row['short_name'],
                       xy=(row['intl_share'] * 100, row['composite_y']),
                       xytext=(5, 5), textcoords='offset points',
                       fontsize=9, alpha=0.9)

    # Mark borderline cases
    borderline = df[df['is_borderline'] == True]
    if not borderline.empty:
        ax.scatter(borderline['intl_share'] * 100, borderline['composite_y'],
                  s=200, facecolors='none', edgecolors='red', linewidth=2,
                  label='Borderline')

    ax.set_xlabel('International Share (%)', fontsize=12)
    ax.set_ylabel('Business/Income Composite Score (Z-score)', fontsize=12)
    ax.set_title('CBSA Market Cluster Positioning\n(International Exposure vs Business Profile)',
                fontsize=14, fontweight='bold')

    ax.legend(loc='upper right', title='Market Cluster')
    ax.grid(alpha=0.3)
    ax.axhline(y=0, color='gray', linestyle='--', alpha=0.5)

    plt.savefig(CHARTS_DIR / '06_cluster_positioning.png')
    plt.savefig(CHARTS_DIR / '06_cluster_positioning.svg')
    plt.close()
    print("  Created: 06_cluster_positioning")


def fig_07_hub_market_matrix(data: dict[str, pd.DataFrame]) -> None:
    """Create hub-market fit matrix heatmap."""
    # Load full hub fit scores
    hub_scores = pd.read_csv(OUT_DIR / "tables" / "cbsa_hub_fit_scores.csv")

    # Pivot to matrix
    matrix = hub_scores.pivot(index='cbsa_name', columns='hub', values='total_fit_score')
    matrix.index = matrix.index.map(lambda x: x.split(',')[0] if ',' in x else x)

    # Sort by best hub fit
    matrix['max_score'] = matrix.max(axis=1)
    matrix = matrix.sort_values('max_score', ascending=False)
    matrix = matrix.drop('max_score', axis=1)

    fig, ax = plt.subplots(figsize=(12, 12))

    # Create heatmap
    im = ax.imshow(matrix.values, cmap='RdYlGn', aspect='auto', vmin=45, vmax=80)

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('Hub Fit Score', fontsize=11)

    # Labels
    ax.set_xticks(range(len(matrix.columns)))
    ax.set_xticklabels(matrix.columns, fontsize=11, fontweight='bold')
    ax.set_yticks(range(len(matrix.index)))
    ax.set_yticklabels(matrix.index, fontsize=10)

    # Add score annotations
    for i in range(len(matrix.index)):
        for j in range(len(matrix.columns)):
            score = matrix.iloc[i, j]
            color = 'white' if score > 65 or score < 50 else 'black'
            ax.text(j, i, f'{score:.0f}', ha='center', va='center',
                   fontsize=9, color=color, fontweight='bold')

    ax.set_title('Hub Fit Score Matrix\nCBSA Markets vs Lufthansa Group Hubs',
                fontsize=14, fontweight='bold', pad=20)

    plt.savefig(CHARTS_DIR / '07_hub_market_matrix.png')
    plt.savefig(CHARTS_DIR / '07_hub_market_matrix.svg')
    plt.close()
    print("  Created: 07_hub_market_matrix")


def fig_08_strategic_recommendations(data: dict[str, pd.DataFrame]) -> None:
    """Create strategic recommendations summary chart."""
    df = data['upside_stability'].copy()
    df['short_name'] = df['cbsa_name'].apply(lambda x: x.split(',')[0] if ',' in x else x)

    fig, axes = plt.subplots(1, 3, figsize=(18, 8))
    fig.suptitle('Strategic Recommendations by Priority Tier', fontsize=16, fontweight='bold', y=0.98)

    # Tier 1: Strong fit + High FGRI
    ax1 = axes[0]
    tier1 = df[(df['fit_rating'] == 'Strong') | (df['fgri_tier'] == 'High')].nlargest(6, 'best_hub_score')
    y_pos = range(len(tier1))
    colors = [HUB_COLORS.get(h, LH_GRAY) for h in tier1['best_hub']]
    ax1.barh(y_pos, tier1['best_hub_score'], color=colors, edgecolor='white')
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(tier1['short_name'])
    ax1.set_xlabel('Hub Fit Score')
    ax1.set_title('Priority Tier 1: Immediate Opportunities\n(Strong Fit or High Future Readiness)', fontweight='bold')
    ax1.invert_yaxis()
    ax1.set_xlim(0, 85)
    for i, (idx, row) in enumerate(tier1.iterrows()):
        ax1.annotate(f"{row['best_hub']}", xy=(row['best_hub_score'] + 1, i),
                    ha='left', va='center', fontsize=9, fontweight='bold')

    # Tier 2: Growth Bets
    ax2 = axes[1]
    tier2 = df[df['quadrant'].str.contains('GROWTH BET', na=False)].nlargest(6, 'upside_score')
    y_pos = range(len(tier2))
    colors = [HUB_COLORS.get(h, LH_GRAY) for h in tier2['best_hub']]
    ax2.barh(y_pos, tier2['upside_score'], color=colors, edgecolor='white')
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(tier2['short_name'])
    ax2.set_xlabel('Upside Score')
    ax2.set_title('Priority Tier 2: Growth Bets\n(High Upside, Monitor Stability)', fontweight='bold')
    ax2.invert_yaxis()
    ax2.set_xlim(0, 100)
    for i, (idx, row) in enumerate(tier2.iterrows()):
        ax2.annotate(f"{row['best_hub']}", xy=(row['upside_score'] + 1, i),
                    ha='left', va='center', fontsize=9, fontweight='bold')

    # Tier 3: Monitor/Watch
    ax3 = axes[2]
    tier3 = df[(df['fgri_tier'] == 'Monitor') | (df['quadrant'].str.contains('WATCH|STEADY', na=False))]
    tier3 = tier3.nlargest(6, 'stability_score')
    y_pos = range(len(tier3))
    colors = [HUB_COLORS.get(h, LH_GRAY) for h in tier3['best_hub']]
    ax3.barh(y_pos, tier3['stability_score'], color=colors, edgecolor='white')
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(tier3['short_name'])
    ax3.set_xlabel('Stability Score')
    ax3.set_title('Priority Tier 3: Monitor List\n(Lower Growth, Track for Changes)', fontweight='bold')
    ax3.invert_yaxis()
    ax3.set_xlim(0, 100)
    for i, (idx, row) in enumerate(tier3.iterrows()):
        ax3.annotate(f"{row['best_hub']}", xy=(row['stability_score'] + 1, i),
                    ha='left', va='center', fontsize=9, fontweight='bold')

    # Add hub legend
    hub_patches = [mpatches.Patch(color=c, label=h) for h, c in HUB_COLORS.items()]
    fig.legend(handles=hub_patches, loc='lower center', ncol=5, title='LH Group Hubs',
              bbox_to_anchor=(0.5, -0.02))

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(CHARTS_DIR / '08_strategic_recommendations.png')
    plt.savefig(CHARTS_DIR / '08_strategic_recommendations.svg')
    plt.close()
    print("  Created: 08_strategic_recommendations")


def fig_09_key_metrics_comparison(data: dict[str, pd.DataFrame]) -> None:
    """Create key metrics radar/comparison chart for top markets."""
    df = data['upside_stability'].merge(
        data['profile_clusters'][['cbsa_name', 'business_services_share', 'median_household_income']],
        left_on='cbsa_name', right_on='cbsa_name', how='left', suffixes=('', '_y')
    )

    # Use columns from upside_stability if they exist
    if 'business_services_share_y' in df.columns:
        df['business_services_share'] = df['business_services_share_y'].fillna(df['business_services_share'])
        df['median_household_income'] = df['median_household_income_y'].fillna(df['median_household_income'])
        df = df.drop(columns=['business_services_share_y', 'median_household_income_y'])

    df['short_name'] = df['cbsa_name'].apply(lambda x: x.split(',')[0] if ',' in x else x)

    # Select top 8 markets
    top_markets = df.nlargest(8, 'best_hub_score')

    fig, axes = plt.subplots(2, 4, figsize=(18, 10))
    fig.suptitle('Key Metrics Profile: Top 8 Markets', fontsize=16, fontweight='bold')

    metrics = [
        ('best_hub_score', 'Hub Fit Score', 0, 100),
        ('fgri_total_score', 'Future Readiness', 0, 100),
        ('upside_score', 'Upside Score', 0, 100),
        ('stability_score', 'Stability Score', 0, 100),
    ]

    for i, (idx, row) in enumerate(top_markets.iterrows()):
        ax = axes[i // 4, i % 4]

        values = [row[m[0]] for m in metrics]
        labels = [m[1] for m in metrics]

        bars = ax.barh(range(len(metrics)), values,
                      color=[HUB_COLORS.get(row['best_hub'], LH_BLUE)] * len(metrics),
                      alpha=0.8, edgecolor='white')

        ax.set_yticks(range(len(metrics)))
        ax.set_yticklabels(labels, fontsize=9)
        ax.set_xlim(0, 100)
        ax.set_title(f"{row['short_name']}\n({row['best_hub']})", fontsize=11, fontweight='bold')
        ax.invert_yaxis()

        for j, (bar, val) in enumerate(zip(bars, values)):
            ax.annotate(f'{val:.0f}', xy=(val + 2, j), ha='left', va='center', fontsize=9)

    plt.tight_layout()
    plt.savefig(CHARTS_DIR / '09_key_metrics_comparison.png')
    plt.savefig(CHARTS_DIR / '09_key_metrics_comparison.svg')
    plt.close()
    print("  Created: 09_key_metrics_comparison")


def fig_10_candidate_airports_detail(data: dict[str, pd.DataFrame]) -> None:
    """Create detailed view of gateway candidate airports."""
    df = data['screened_airports']
    candidates = df[df['gateway_candidate'] == True].copy()
    candidates = candidates.sort_values('dom_pax_latest', ascending=False)

    fig, axes = plt.subplots(1, 2, figsize=(16, 10))

    # Left: Passenger volume vs CAGR
    ax1 = axes[0]
    scatter = ax1.scatter(candidates['dom_pax_cagr_5yr'] * 100,
                         candidates['dom_pax_latest'] / 1e6,
                         s=candidates['dom_dest_delta_5yr'] * 5,
                         c=candidates['volatility_3yr'],
                         cmap='RdYlGn_r', alpha=0.7,
                         edgecolor='white', linewidth=1)

    for idx, row in candidates.iterrows():
        ax1.annotate(row['airport'],
                    xy=(row['dom_pax_cagr_5yr'] * 100, row['dom_pax_latest'] / 1e6),
                    xytext=(3, 3), textcoords='offset points', fontsize=9)

    ax1.set_xlabel('5-Year Passenger CAGR (%)', fontsize=12)
    ax1.set_ylabel('Annual Passengers (Millions)', fontsize=12)
    ax1.set_title('Gateway Candidates: Scale vs Growth\n(Size = Destination Growth, Color = Volatility)',
                 fontsize=13, fontweight='bold')

    cbar = plt.colorbar(scatter, ax=ax1, shrink=0.8)
    cbar.set_label('Volatility (3yr)')
    ax1.grid(alpha=0.3)

    # Right: Top candidates table-style
    ax2 = axes[1]
    ax2.axis('off')

    top_candidates = candidates.head(15)
    table_data = []
    for idx, row in top_candidates.iterrows():
        table_data.append([
            row['airport'],
            f"{row['dom_pax_latest']/1e6:.1f}M",
            f"{row['dom_pax_cagr_5yr']*100:.1f}%",
            f"+{int(row['dom_dest_delta_5yr'])}",
            f"{row['volatility_3yr']:.2f}"
        ])

    table = ax2.table(cellText=table_data,
                     colLabels=['Airport', 'Passengers', 'CAGR', 'Dest +/-', 'Volatility'],
                     cellLoc='center',
                     loc='center',
                     colWidths=[0.15, 0.2, 0.15, 0.15, 0.15])

    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.8)

    # Style header
    for j in range(5):
        table[(0, j)].set_facecolor(LH_BLUE)
        table[(0, j)].set_text_props(color='white', fontweight='bold')

    ax2.set_title('Top 15 Gateway Candidate Airports', fontsize=13, fontweight='bold', pad=20)

    plt.tight_layout()
    plt.savefig(CHARTS_DIR / '10_candidate_airports_detail.png')
    plt.savefig(CHARTS_DIR / '10_candidate_airports_detail.svg')
    plt.close()
    print("  Created: 10_candidate_airports_detail")


def main() -> None:
    """Generate all report figures."""
    print("Loading data...")
    data = load_data()

    print("\nGenerating report figures...")

    fig_01_executive_summary_dashboard(data)
    fig_02_airport_screening_funnel(data)
    fig_03_hub_fit_comparison(data)
    fig_04_future_readiness_breakdown(data)
    fig_05_upside_stability_quadrant(data)
    fig_06_cluster_positioning(data)
    fig_07_hub_market_matrix(data)
    fig_08_strategic_recommendations(data)
    fig_09_key_metrics_comparison(data)
    fig_10_candidate_airports_detail(data)

    print(f"\nAll figures saved to: {CHARTS_DIR.absolute()}")
    print(f"Generated {len(list(CHARTS_DIR.glob('*.png')))} PNG files")
    print(f"Generated {len(list(CHARTS_DIR.glob('*.svg')))} SVG files")


if __name__ == "__main__":
    main()
