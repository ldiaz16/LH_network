# Transatlantic Route Scoring Methodology

> A comprehensive guide to understanding route scores, metrics, and recommendations

---

## Table of Contents

1. [Overview](#overview)
2. [Data Scope](#data-scope)
3. [Success Definition](#success-definition)
4. [Score Evolution](#score-evolution)
5. [V2.2 Heuristic Score](#v22-heuristic-score-detailed)
6. [Hybrid ML Score](#hybrid-ml-score)
7. [Alliance Effects](#alliance-effects)
8. [Feature Glossary](#feature-glossary)
9. [Interpreting Recommendations](#interpreting-recommendations)
10. [Historical Performance](#historical-performance)
11. [Audit Flags](#audit-flags)
12. [Production Safety](#production-safety)

---

## Overview

This scoring system evaluates transatlantic route opportunities by combining:

1. **Heuristic scoring (V2.2)**: Rule-based formula using market and carrier features
2. **ML correction (Hybrid)**: Gradient boosting model that learns from historical success/failure patterns

```
┌─────────────────────────────────────────────────────────────────────┐
│                        SCORING PIPELINE                              │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│   Route Quarter Facts ──► Decision Snapshots ──► V2.2 Score         │
│         (raw data)         (features @ t)        (heuristic)        │
│                                   │                   │              │
│                                   ▼                   ▼              │
│                            ML Residual Model ──► Hybrid Score       │
│                           (learns V2.2 errors)    (final rank)      │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Data Scope

| Dimension | Coverage |
|-----------|----------|
| **Geography** | Transatlantic (North America ↔ Europe) |
| **Carriers** | 30 airlines across all alliances |
| **Markets** | 284 distinct city-pairs |
| **Time Period** | 2019Q2 – 2024Q2 (route launches) |
| **Labeled Outcomes** | 323 route launches with success labels |

### Carriers by Alliance

| Alliance | Carriers |
|----------|----------|
| **Star Alliance** | UA, LH, SK, TK, TP, LO, OS, LX, AC, 4Y, EW |
| **Oneworld** | AA, BA, IB, AY |
| **SkyTeam** | DL, AF, KL, VS, AZ |
| **Unaligned** | B6, EI, FI, N0, BY, OG, Z0, BF, DY, DE, and others |

---

## Success Definition

A route is labeled **successful** (`success_h2 = TRUE`) if it meets ALL criteria:

```
┌─────────────────────────────────────────────────────────────────────┐
│  SUCCESS CRITERIA (H2 = Second Half-Year After Launch)              │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  1. SURVIVAL: Route still operating in quarters 3-6 after launch    │
│                                                                      │
│  2. LOAD FACTOR: Average LF in Q3-6 meets carrier's median          │
│     (route performing at or above carrier's typical efficiency)     │
│                                                                      │
│  3. DATA QUALITY: Sufficient quarters with data to evaluate         │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

**Overall baseline success rate: 53.6%**

---

## Score Evolution

The scoring system evolved through four versions, each addressing limitations discovered in the previous:

### Version Comparison

| Version | Key Innovation | Components |
|---------|----------------|------------|
| **V1** | Baseline | 4 equal factors: demand, network, competition, stability |
| **V2** | Reweighting | Same 4 factors with optimized weights |
| **V2.1** | New concepts | Demand headroom, presence share (drops network) |
| **V2.2** | Alliance + LCC | Alliance-amplified presence, disruptor bonus |
| **Hybrid** | ML correction | V2.2 + learned residuals |

### What Each Version Learned

```
V1 → V2:   "Demand matters more than we thought, network less"
V2 → V2.1: "Big markets aren't good if crowded — use headroom"
V2.1→V2.2: "Alliance partners at endpoints boost your chances"
V2.2→Hybrid: "Some patterns are non-linear — let ML find them"
```

---

## V2.2 Heuristic Score (Detailed)

### Formula

```
route_score_v2_2 = MIN(1.0,
    0.30 × demand_score_v2
  + 0.30 × presence_effective
  + 0.20 × competition_score
  + 0.20 × stability_score
  + disruption_bonus
)
```

### Component Breakdown

#### 1. Demand Score V2 (30% weight)

**Concept**: Big markets are only valuable if not proportionally crowded.

```
demand_headroom_base = LN(1 + market_pax) - LN(1 + market_carriers)

demand_score_v2 = min-max normalize(demand_headroom_base)
```

| Scenario | Market Pax | Carriers | Headroom | Interpretation |
|----------|------------|----------|----------|----------------|
| Large, uncrowded | 500,000 | 2 | High | Excellent opportunity |
| Large, crowded | 500,000 | 8 | Medium | Competitive pressure |
| Small, empty | 50,000 | 1 | Low | Limited upside |

#### 2. Presence Effective (30% weight)

**Concept**: Your endpoint presence, amplified by alliance partners.

```
Step 1: Base presence
presence_share_base = 0.5 × (carrier_dep_orig / intl_dep_orig)
                    + 0.5 × (carrier_dep_dest / intl_dep_dest)

Step 2: Alliance amplifier
alliance_support_raw = (alliance_dep_orig + alliance_dep_dest)
                      / (1 + intl_dep_orig + intl_dep_dest)

alliance_support_score = min-max normalize(alliance_support_raw)

Step 3: Amplified presence
presence_effective = MIN(1.0, presence_share_base × (1 + alliance_support_score))
```

**Example**:
- United at EWR-FCO
- UA's base presence: 0.297
- Star Alliance support at endpoints: 0.228
- Effective presence: 0.297 × 1.228 = 0.410 (+38% boost)

#### 3. Competition Score (20% weight)

**Concept**: Fewer competitors = better (inverted).

```
competition_base = LN(1 + market_num_carriers)

competition_score = 1 - min-max normalize(competition_base)
```

| Carriers in Market | Competition Score | Interpretation |
|--------------------|-------------------|----------------|
| 0-1 | ~0.90 | Wide open |
| 2-3 | ~0.70 | Manageable |
| 5+ | ~0.30 | Highly contested |

#### 4. Stability Score (20% weight)

**Concept**: Lower volatility = better (inverted).

```
stability_base = LN(1 + market_pax_std + orig_dep_std)

stability_score = 1 - min-max normalize(stability_base)
```

Penalizes markets with high passenger count swings (seasonal/unstable demand).

#### 5. Disruption Bonus (+10% max)

**Concept**: Reward LCCs for entering competitive markets.

```
IF carrier_alliance = 'NONE'
   AND presence_share_base < 0.05
   AND competition_base > 0:

   disruption_bonus = 0.10
ELSE:
   disruption_bonus = 0.00
```

This rewards airlines like B6, N0, FI for taking on established routes.

---

## Hybrid ML Score

### Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                      HYBRID SCORE FORMULA                           │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│   residual_pred = GradientBoostingRegressor.predict(features)       │
│                                                                      │
│   hybrid_score = CLIP(v2_2 + α × residual_pred, 0, 1)              │
│                                                                      │
│   where α = 0.5 (default, adjustable)                               │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

### What the ML Learns

The model learns the **residual** (error) of V2.2:

```
target = actual_success - v2_2_predicted

If residual > 0: V2.2 underestimated this route → ML boosts score
If residual < 0: V2.2 overestimated this route → ML reduces score
```

### ML Features (12 total)

| Category | Features |
|----------|----------|
| **Numeric (9)** | route_score_v2_2, market_num_carriers, market_top_carrier_share, market_pax_std, orig_intl_dep, dest_intl_dep, alliance_support_score, presence_effective, demand_headroom_base |
| **Binary (1)** | disruptor_flag |
| **Categorical (2)** | carrier_alliance, decision_lag_q |

### Model Specification

```python
GradientBoostingRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=3,
    subsample=0.8,
    random_state=42
)
```

---

## Alliance Effects

### How Alliances Boost Scores

```
┌─────────────────────────────────────────────────────────────────────┐
│  YOUR SCORE GETS BOOSTED BY ALLIANCE PARTNERS AT ENDPOINTS          │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  Formula:                                                            │
│  presence_effective = presence_base × (1 + alliance_support_score)  │
│                                                                      │
│  Example: Delta (SkyTeam) at MSP-FCO                                │
│  ├── DL's base presence: 0.477                                      │
│  ├── AF, KL departures at endpoints boost: 0.266                    │
│  └── Effective presence: 0.679 (+42% lift)                          │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

### Alliance Boost by Group

| Alliance | Avg Base Presence | Avg Alliance Boost | Avg Final Presence | Lift |
|----------|-------------------|--------------------|--------------------|------|
| **Oneworld** | 0.353 | 0.091 | 0.427 | +21% |
| **Star** | 0.286 | 0.246 | 0.383 | +34% |
| **SkyTeam** | 0.301 | 0.177 | 0.394 | +31% |
| **Unaligned** | 0.165 | 0.000 | 0.185 | +12%* |

*Unaligned carriers get disruptor bonus instead of alliance boost.

### The Alliance Paradox

**Alliances boost V2.2 scores but have LOWER actual success rates:**

| Alliance | V2.2 Score Boost | Actual Success Rate |
|----------|------------------|---------------------|
| **Unaligned (LCCs)** | None | **68.4%** |
| **Oneworld** | +21% | 55.7% |
| **Star** | +34% | 46.3% |
| **SkyTeam** | +31% | 41.7% |

**Why?** The Hybrid ML model learns this pattern and adjusts accordingly, often boosting unaligned carriers and tempering alliance carrier scores.

---

## Feature Glossary

### Market-Level Features

| Feature | Description | Source |
|---------|-------------|--------|
| `market_pax_t4q` | Total passengers in market (trailing 4Q) | T-100 |
| `market_dep_t4q` | Total departures in market (trailing 4Q) | T-100 |
| `market_num_carriers_t4q` | Count of distinct carriers serving market | T-100 |
| `market_top_carrier_share_t4q` | Market share of largest carrier | T-100 |
| `market_pax_std_t4q` | Std dev of quarterly passengers (volatility) | T-100 |

### Carrier-Level Features

| Feature | Description | Source |
|---------|-------------|--------|
| `orig_carrier_dep_t4q` | Carrier's departures from origin | T-100 |
| `dest_carrier_dep_t4q` | Carrier's departures from destination | T-100 |
| `presence_share_base` | Carrier's share of endpoint international capacity | Derived |
| `presence_effective` | Alliance-amplified presence | Derived |

### International Context Features

| Feature | Description | Source |
|---------|-------------|--------|
| `orig_intl_dep_t4q` | All international departures from origin | T-100 |
| `dest_intl_dep_t4q` | All international departures from destination | T-100 |
| `orig_alliance_dep_t4q` | Alliance partner departures from origin | T-100 + alliances.json |
| `dest_alliance_dep_t4q` | Alliance partner departures from destination | T-100 + alliances.json |

### Derived Scores

| Feature | Formula | Range |
|---------|---------|-------|
| `demand_headroom_base` | LN(pax) - LN(carriers) | ~0-15 |
| `alliance_support_score` | Normalized alliance presence | 0-1 |
| `demand_score_v2` | Normalized demand headroom | 0-1 |
| `competition_score` | 1 - normalized(LN(carriers)) | 0-1 |
| `stability_score` | 1 - normalized(volatility) | 0-1 |

### Flags

| Flag | Condition | Effect |
|------|-----------|--------|
| `disruptor_flag` | Unaligned carrier with <5% presence | +0.10 bonus in V2.2 |
| `audit_fp_risk` | High V2.2 + low ML residual | Caution flag |
| `audit_fn_risk` | Low V2.2 + high ML residual | Hidden gem flag |

---

## Interpreting Recommendations

### Score Ranges

| Hybrid Score | Interpretation | Action |
|--------------|----------------|--------|
| **0.70+** | Strong opportunity | Priority evaluation |
| **0.50-0.70** | Promising | Standard evaluation |
| **0.35-0.50** | Marginal | Selective consideration |
| **<0.35** | Weak | Generally avoid |

### Key Signals

```
┌─────────────────────────────────────────────────────────────────────┐
│  POSITIVE SIGNALS                                                    │
├─────────────────────────────────────────────────────────────────────┤
│  • High hybrid score (>0.55)                                        │
│  • Positive delta (hybrid > v2_2) — ML sees opportunity             │
│  • High demand headroom (>8)                                        │
│  • Strong presence at endpoints (>0.3)                              │
│  • FN-risk flag — hidden gem V2.2 missed                            │
├─────────────────────────────────────────────────────────────────────┤
│  CAUTION SIGNALS                                                     │
├─────────────────────────────────────────────────────────────────────┤
│  • FP-risk flag — V2.2 may be overconfident                         │
│  • Negative delta (hybrid < v2_2) — ML sees risk                    │
│  • Very high alliance boost but low actual presence                 │
│  • High competition (>5 carriers in market)                         │
│  • High volatility (market_pax_std elevated)                        │
└─────────────────────────────────────────────────────────────────────┘
```

### Reading the Delta

| V2.2 → Hybrid | Interpretation |
|---------------|----------------|
| 0.40 → 0.55 (+0.15) | ML strongly endorses — learned pattern suggests success |
| 0.55 → 0.55 (+0.00) | Neutral — ML agrees with heuristic |
| 0.55 → 0.40 (-0.15) | ML skeptical — historical patterns suggest caution |

---

## Historical Performance

### Success Rate by Carrier (≥5 routes)

| Carrier | Alliance | Routes | Success Rate |
|---------|----------|--------|--------------|
| TK | Star | 8 | **87.5%** |
| B6 | None | 18 | **83.3%** |
| N0 | None | 10 | **80.0%** |
| 4Y | Star | 10 | 70.0% |
| BY | None | 10 | 70.0% |
| AA | Oneworld | 30 | 66.7% |
| VS | SkyTeam | 8 | 62.5% |
| EI | None | 16 | 56.3% |
| UA | Star | 40 | 50.0% |
| DL | SkyTeam | 53 | 43.4% |
| SK | Star | 8 | 37.5% |
| BA | Oneworld | 17 | 29.4% |
| AF | SkyTeam | 8 | 12.5% |
| LH | Star | 10 | 0.0% |

### V2.2 Score vs Actual Success (Decile Analysis)

| Decile | Avg V2.2 Score | Success Rate | Notes |
|--------|----------------|--------------|-------|
| 1 (lowest) | 0.349 | 47.4% | |
| 2 | 0.391 | 53.6% | |
| 3 | 0.419 | 55.7% | |
| 4 | 0.435 | **61.9%** | |
| 5 | 0.458 | 55.7% | |
| 6 | 0.479 | 43.3% | ← Anomaly |
| 7 | 0.499 | 40.2% | ← Anomaly |
| 8 | 0.523 | **64.9%** | |
| 9 | 0.554 | 55.7% | |
| 10 (highest) | 0.618 | 57.3% | |

**Key insight**: V2.2 gradient is weak in middle deciles — this is where Hybrid ML adds value.

---

## Audit Flags

### FP-Risk (False Positive Risk)

**Definition**: V2.2 scores high, but ML predicts failure.

```
Condition: route_score_v2_2 ≥ P90  AND  residual_pred ≤ P10

Interpretation: "V2.2 likes this route, but historical patterns
                suggest similar routes often fail."

Action: Investigate why ML is skeptical. Check:
        - Is alliance boost masking weak fundamentals?
        - Is market saturated despite good scores?
        - Is carrier historically weak in this region?
```

### FN-Risk (False Negative Risk)

**Definition**: V2.2 scores low, but ML predicts success.

```
Condition: route_score_v2_2 ≤ P10  AND  residual_pred ≥ P90

Interpretation: "V2.2 dismisses this route, but historical patterns
                suggest similar routes often succeed."

Action: Hidden gem — evaluate despite low heuristic score. Check:
        - Is this an LCC with strong track record?
        - Is there unrecognized demand headroom?
        - Has carrier succeeded in similar markets?
```

---

## Production Safety

### Hard Safety (Fallback Policy)

When training data is insufficient, Hybrid falls back to V2.2:

```
IF n_train_rows < 200 OR n_train_launches < 50:
    hybrid_active = FALSE
    hybrid_score = v2_2_score  (no ML correction applied)
```

**Rationale**: ML needs sufficient examples to learn reliable patterns.

### Soft Safety (Alpha Shrink)

When training data is modest, ML correction is dampened:

```
shrink_factor = MIN(1.0, n_train_rows / 300)
alpha_effective = alpha_user × shrink_factor

hybrid_score = v2_2 + alpha_effective × residual_pred
```

**Example**:
- 150 training rows → shrink_factor = 0.5 → alpha = 0.25 (half strength)
- 300+ training rows → shrink_factor = 1.0 → alpha = 0.50 (full strength)

### Walk-Forward Validation

All metrics are computed using strict temporal separation:

```
For test year Y:
    Train on years < Y only
    Evaluate on year Y

This ensures no data leakage and realistic performance estimates.
```

---

## Quick Reference

### Score Formula (V2.2)
```
route_score_v2_2 = 0.30 × demand_headroom
                 + 0.30 × presence_effective
                 + 0.20 × (1 - competition)
                 + 0.20 × (1 - volatility)
                 + disruptor_bonus
```

### Hybrid Formula
```
hybrid_score = CLIP(v2_2 + 0.5 × ML_residual, 0, 1)
```

### Key Thresholds

| Metric | Strong | Moderate | Weak |
|--------|--------|----------|------|
| Hybrid Score | >0.60 | 0.45-0.60 | <0.45 |
| Demand Headroom | >10 | 5-10 | <5 |
| Presence Effective | >0.40 | 0.20-0.40 | <0.20 |
| Alliance Boost | >0.20 | 0.10-0.20 | <0.10 |

---
x
