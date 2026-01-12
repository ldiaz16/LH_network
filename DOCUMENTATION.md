# Lufthansa Network Strategy Pipeline Documentation

## Overview

This project identifies and evaluates emerging U.S. gateway markets for potential Lufthansa Group long-haul service. The pipeline processes DOT aviation data, Census economic data, and proprietary metrics to produce strategic recommendations.

**Key Outputs:**
- Which U.S. markets are ready for long-haul service today
- Which Lufthansa hub should serve each market
- Which markets should be monitored for future development

---

## Pipeline Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           RAW DATA SOURCES                                   │
├─────────────────────────────────────────────────────────────────────────────┤
│  DOT T100 Segment    │  DOT Form 41    │  DOT DB1B    │  Census/BEA/BLS    │
│  (domestic/intl)     │  (financials)   │  (tickets)   │  (demographics)    │
└──────────┬───────────┴────────┬────────┴──────┬───────┴────────┬───────────┘
           │                    │               │                │
           ▼                    ▼               ▼                │
┌──────────────────────────────────────────────────────────────┐ │
│              PHASE 1: DATA INGESTION (MACHINE/)              │ │
│  ingest_t100.py → t100 parquets                              │ │
│  ingest_form41.py → form41 parquets                          │ │
│  convert_db1b_*.py → db1b parquets                           │ │
└──────────────────────────┬───────────────────────────────────┘ │
                           │                                     │
                           ▼                                     │
┌──────────────────────────────────────────────────────────────┐ │
│              PHASE 2: T100 MINIMAL TABLES                    │ │
│  build_t100_min.py                                           │ │
│  → t100_dom_min.parquet (domestic flights)                   │ │
│  → t100_int_min.parquet (international flights)              │ │
└──────────────────────────┬───────────────────────────────────┘ │
                           │                                     │
                           ▼                                     │
┌──────────────────────────────────────────────────────────────┐ │
│              PHASE 3: AIRPORT-CBSA MAPPING                   │ │
│  build_airport_cbsa.py                                       │ │
│  → airport_cbsa.parquet (spatial join)                       │ │
└──────────────────────────┬───────────────────────────────────┘ │
                           │                                     │
                           ▼                                     │
┌──────────────────────────────────────────────────────────────┐ │
│              GATE 3: AIRPORT METRICS                         │ │
│  build_gate3_airport_metrics.py                              │ │
│  → us_airport_gateway_metrics.csv                            │ │
│                                                              │ │
│  build_gate3_5_screened.py                                   │ │
│  → us_gateway_airports_screened.csv (candidate airports)     │ │
└──────────────────────────┬───────────────────────────────────┘ │
                           │                                     │
                           ▼                                     │
┌──────────────────────────────────────────────────────────────┐ │
│              GATE 4: CBSA OPPORTUNITIES                      │ │
│  build_gate4_cbsa_opportunities.py                           │ │
│  → cbsa_gateway_with_intl_context.csv                        │◄┘
│  → lh_hub_cbsa_opportunities.csv                             │
│                                                              │
│  build_gate4_5_cbsa_econ.py ◄── ACS/BEA/BLS                  │
│  → cbsa_economic_context.csv                                 │
│                                                              │
│  build_gate4_6_cbsa_clustering.py                            │
│  → cbsa_profile_clusters.csv (market segmentation)           │
│                                                              │
│  build_gate4_7_hub_fit.py                                    │
│  → cbsa_hub_fit_summary.csv (hub recommendations)            │
└──────────────────────────┬───────────────────────────────────┘
                           │
                           ▼
┌──────────────────────────────────────────────────────────────┐
│              GATE 5: FUTURE READINESS                        │
│  build_gate5_cbsa_forward_indicators.py                      │
│  → cbsa_forward_indicators.csv                               │
│                                                              │
│  build_gate5_future_gateway_readiness.py                     │
│  → cbsa_future_gateway_readiness.csv (FGRI scores)           │
│  → cbsa_hub_fit_with_future_readiness.csv (integrated)       │
└──────────────────────────────────────────────────────────────┘
```

---

## Directory Structure

```
LH_network_strategy/
├── IN/                              # Input data
│   ├── Datasets/
│   │   ├── domestic/               # T100 domestic segment CSVs
│   │   ├── international/          # T100 international segment CSVs
│   │   ├── Form 41 Datasets/       # DOT Form 41 financial data
│   │   ├── db1b/                   # DB1B ticket data
│   │   ├── CAINC1/                 # BEA income data
│   │   ├── DP03/                   # ACS economic data
│   │   ├── DP5/                    # ACS demographic data
│   │   └── LAUS Labor Force/       # BLS unemployment data
│   └── Information/
│       ├── CBSA/cbsa.geojson       # CBSA boundaries
│       ├── airports.json           # Airport reference data
│       └── hpi_at_metro.xlsx       # FHFA housing price index
│
├── OUT/                             # Output data
│   ├── data/processed/             # Intermediate parquet files
│   │   ├── t100_dom_min.parquet
│   │   ├── t100_int_min.parquet
│   │   └── airport_cbsa.parquet
│   └── outputs/
│       ├── tables/                 # Final CSV outputs
│       └── logs/                   # Reports and validation
│
├── MACHINE/                         # Core pipeline scripts
│   ├── ingest_*.py                 # Data ingestion
│   ├── build_*.py                  # Pipeline stages
│   └── run_validation_suite.py     # Data quality checks
│
└── scripts/                         # Analysis scripts
    └── build_gate5_*.py            # Forward-looking analysis
```

---

## Script Reference

### Phase 1: Data Ingestion

#### `MACHINE/ingest_t100.py`
Converts T100 segment CSV files to Parquet format.

```bash
python3 MACHINE/ingest_t100.py [--domestic-only] [--international-only] [--overwrite]
```

| Input | Output |
|-------|--------|
| `Datasets/domestic/t100d_segment_*.csv` | `Datasets/domestic/processed/*.parquet` |
| `Datasets/international/t100i_segment_*.csv` | `Datasets/international/processed/*.parquet` |

---

#### `MACHINE/ingest_form41.py`
Converts Form 41 schedule CSVs to combined Parquet files.

```bash
python3 MACHINE/ingest_form41.py [--overwrite]
```

| Input | Output |
|-------|--------|
| `Datasets/Form 41 Datasets/*.csv` | `Datasets/Form 41 Datasets/processed/*.parquet` |

---

### Phase 2: T100 Minimal Tables

#### `MACHINE/build_t100_min.py`
Creates cleaned, minimal T100 tables with calculated metrics.

```bash
python3 MACHINE/build_t100_min.py [--start-year 2017] [--overwrite]
```

| Input | Output |
|-------|--------|
| `Datasets/domestic/t100d_segment_*.csv` | `OUT/data/processed/t100_dom_min.parquet` |
| `Datasets/international/t100i_segment_*.csv` | `OUT/data/processed/t100_int_min.parquet` |

**Columns produced:**
- `year`, `month`, `origin`, `dest`, `carrier`
- `passengers`, `seats`, `departures_performed`
- `lf` (load factor, capped at 1.2)

---

### Phase 3: Airport-CBSA Mapping

#### `MACHINE/build_airport_cbsa.py`
Creates spatial mapping between airports and CBSAs using point-in-polygon matching.

```bash
python3 MACHINE/build_airport_cbsa.py
```

| Input | Output |
|-------|--------|
| `airports.csv` (iata, lat, lon) | `OUT/data/processed/airport_cbsa.parquet` |
| `cbsa.geojson` (CBSA polygons) | `OUT/outputs/tables/unmapped_airports.csv` |
| `t100_dom_min.parquet` | `OUT/outputs/logs/cbsa_mapping_report.txt` |

**Output columns:** `iata`, `cbsa_code`, `cbsa_name`, `source`, `lat`, `lon`

---

### Gate 3: Airport Metrics & Screening

#### `MACHINE/build_gate3_airport_metrics.py`
Calculates performance metrics for each U.S. airport.

```bash
python3 MACHINE/build_gate3_airport_metrics.py
```

| Input | Output |
|-------|--------|
| `t100_dom_min.parquet` | `OUT/outputs/tables/us_airport_gateway_metrics.csv` |
| `airport_cbsa.parquet` | |

**Metrics calculated:**
| Metric | Description |
|--------|-------------|
| `dom_pax_latest` | Domestic passengers (latest year) |
| `dom_pax_cagr_5yr` | 5-year passenger CAGR |
| `dom_destinations_latest` | Number of destinations served |
| `dom_dest_delta_5yr` | Change in destinations over 5 years |
| `volatility_3yr` | Coefficient of variation (StdDev/Mean) |
| `momentum` | 2yr CAGR minus 5yr CAGR |

---

#### `MACHINE/build_gate3_5_screened.py`
Applies screening thresholds to identify gateway candidates.

```bash
python3 MACHINE/build_gate3_5_screened.py \
  [--min-pax 500000] \
  [--min-cagr 0.03] \
  [--min-dest-delta 10] \
  [--max-volatility 0.6]
```

| Input | Output |
|-------|--------|
| `us_airport_gateway_metrics.csv` | `OUT/outputs/tables/us_gateway_airports_screened.csv` |

**Screening criteria (default):**
| Flag | Threshold |
|------|-----------|
| `passes_scale` | dom_pax_latest ≥ 500,000 |
| `passes_growth` | dom_pax_cagr_5yr ≥ 3% |
| `passes_breadth` | dom_dest_delta_5yr ≥ 10 |
| `passes_stability` | volatility_3yr ≤ 0.6 |
| `gateway_candidate` | All of above (stability optional) |

---

### Gate 4: CBSA Opportunities & Analysis

#### `MACHINE/build_gate4_cbsa_opportunities.py`
Aggregates airport metrics to CBSA level and creates LH hub opportunity matrix.

```bash
python3 MACHINE/build_gate4_cbsa_opportunities.py
```

| Input | Output |
|-------|--------|
| `us_gateway_airports_screened.csv` | `cbsa_gateway_strength.csv` |
| `airport_cbsa.parquet` | `cbsa_gateway_with_intl_context.csv` |
| `t100_dom_min.parquet` | `lh_hub_cbsa_opportunities.csv` |
| `t100_int_min.parquet` | |

**CBSA metrics:**
- `gateway_airports`: Count of candidate airports in CBSA
- `cbsa_dom_pax`: Sum of domestic passengers
- `intl_share`: International / (Domestic + International)

---

#### `MACHINE/build_gate4_5_cbsa_econ.py`
Enriches CBSA data with economic indicators from Census/BEA/BLS.

```bash
python3 MACHINE/build_gate4_5_cbsa_econ.py
```

| Input | Output |
|-------|--------|
| `ACSDP5Y2023.DP05-Data.csv` (population) | `cbsa_economic_context.csv` |
| `ACSDP5Y2023.DP03-Data.csv` (income/employment) | |
| `CAINC1_MSA_1969_2023.csv` (BEA income) | |
| `LAUS.xlsx` (unemployment) | |

**Economic metrics:**
| Metric | Source |
|--------|--------|
| `population` | ACS DP05 |
| `population_growth_5yr` | BEA CAINC1 (2018→2023 CAGR) |
| `population_growth_2yr` | BEA CAINC1 (2021→2023 CAGR) |
| `population_acceleration` | 2yr - 5yr CAGR |
| `median_household_income` | ACS DP03 |
| `business_services_share` | ACS DP03 (DP03_0027PE) |
| `unemployment_rate_2024` | BLS LAUS |

---

#### `MACHINE/build_gate4_6_cbsa_clustering.py`
Classifies CBSAs into strategic market types using K-means clustering.

```bash
python3 MACHINE/build_gate4_6_cbsa_clustering.py [--k 3]
```

| Input | Output |
|-------|--------|
| `cbsa_gateway_with_intl_context.csv` | `cbsa_profile_clusters.csv` |
| `cbsa_economic_context.csv` | `cbsa_cluster_profiles.csv` |
| | `gate4_6_clustering_report.txt` |

**Clustering methodology:**
- **X-axis:** `intl_share` (international exposure)
- **Y-axis:** Composite = 0.6×z(business_share) + 0.4×z(median_income)
- **Algorithm:** K-means (default k=3; override with `--k`)
- **Stability:** 100 seed runs + 200 perturbation runs

**Cluster labels:**
| Label | Characteristics |
|-------|-----------------|
| International gateway | High intl_share (NY, LA) |
| Business-leaning domestic | High business share, low intl |
| Leisure/seasonal domestic | Lower business/income profile |

**Gateway subtypes (derived):**
| Subtype | Logic |
|---------|-------|
| Premium international | Cluster = International gateway |
| Leisure/VFR international | intl_share ≥ 10% but leisure cluster |

---

#### `MACHINE/build_gate4_7_hub_fit.py`
Scores fit between each CBSA and each Lufthansa Group hub.

```bash
python3 MACHINE/build_gate4_7_hub_fit.py
```

| Input | Output |
|-------|--------|
| `cbsa_profile_clusters.csv` | `cbsa_hub_fit_scores.csv` (all pairs) |
| `cbsa_gateway_with_intl_context.csv` | `cbsa_hub_fit_summary.csv` (best per CBSA) |
| | `gate4_7_hub_fit_report.txt` |

**Hub profiles (hardcoded):**
| Hub | Business | Leisure | Premium | Scale | Risk Tol |
|-----|----------|---------|---------|-------|----------|
| FRA | 0.9 | 0.4 | 0.85 | 0.5 | 0.5 |
| MUC | 0.8 | 0.6 | 0.8 | 0.7 | 0.6 |
| ZRH | 0.85 | 0.5 | 0.95 | 0.4 | 0.3 |
| VIE | 0.5 | 0.85 | 0.5 | 0.8 | 0.7 |
| BRU | 0.7 | 0.6 | 0.6 | 0.7 | 0.6 |

**Fit scoring (weighted 0-100):**
| Component | Weight | Factors |
|-----------|--------|---------|
| Demand fit | 30% | Business/leisure/premium alignment |
| Network fit | 25% | Hub connectivity, domestic feed |
| Risk fit | 20% | Volatility tolerance, seasonality |
| Scale fit | 15% | Market size vs hub capacity |
| Strategic fit | 10% | Underserved opportunity, cargo |

**Fit rating:**
- Strong: ≥ 70
- Moderate: 55-69
- Selective: < 55

---

### Gate 5: Future Readiness

#### `scripts/build_gate5_cbsa_forward_indicators.py`
Builds forward-looking economic indicators.

```bash
python3 scripts/build_gate5_cbsa_forward_indicators.py
```

| Input | Output |
|-------|--------|
| `cbsa_economic_context.csv` | `cbsa_forward_indicators.csv` |
| `CAINC1_MSA_1969_2023.csv` | |
| `LAUS.xlsx` | |
| `hpi_at_metro.xlsx` | |

**Forward indicators:**
| Category | Metrics |
|----------|---------|
| Population | pop_cagr_5yr, pop_cagr_2yr, pop_acceleration |
| Income | income_cagr_5yr, income_vs_us_growth |
| Housing | hpi_cagr_5yr, hpi_cagr_2yr, hpi_acceleration |
| Labor | unemployment_latest, unemployment_trend |

---

#### `scripts/build_gate5_future_gateway_readiness.py`
Computes Future Gateway Readiness Index (FGRI).

```bash
python3 scripts/build_gate5_future_gateway_readiness.py
```

| Input | Output |
|-------|--------|
| `cbsa_forward_indicators.csv` | `cbsa_future_gateway_readiness.csv` |
| `cbsa_gateway_with_intl_context.csv` | |
| `cbsa_profile_clusters.csv` | |

**FGRI scoring (bucketed 0-2 per component):**
| Component | Weight | Score 2 | Score 1 | Score 0 |
|-----------|--------|---------|---------|---------|
| Population momentum | 30% | Accelerating | Stable | Decelerating |
| Economic upgrading | 25% | Strong signals | One signal | Weak |
| Network momentum | 25% | dest_delta > 20 | 10-20 | < 10 |
| Intl gap | 20% | intl < 5% | 5-20% | > 20% |

**FGRI tiers:**
- High: ≥ 60 points
- Medium: 40-59 points
- Monitor: < 40 points

---

### Validation

#### `MACHINE/run_validation_suite.py`
Comprehensive data quality checks.

```bash
python3 MACHINE/run_validation_suite.py
```

| Input | Output |
|-------|--------|
| `us_gateway_airports_screened.csv` | `validation_suite.txt` |
| `cbsa_economic_context.csv` | |
| `cbsa_gateway_with_intl_context.csv` | |

**Checks performed:**
- One row per entity (airport/CBSA)
- No impossible values (negative passengers, CAGR < -100%)
- Referential integrity (CBSA codes match)
- Income hierarchy (per_capita < median < personal/pop)
- Logical consistency (high growth + declining population flagged)

---

## Full Pipeline Execution

Run the complete pipeline in order:

```bash
# Phase 1: Ingest raw data
python3 MACHINE/ingest_t100.py
python3 MACHINE/ingest_form41.py

# Phase 2: Build minimal T100 tables
python3 MACHINE/build_t100_min.py

# Phase 3: Map airports to CBSAs
python3 MACHINE/build_airport_cbsa.py

# Gate 3: Airport metrics and screening
python3 MACHINE/build_gate3_airport_metrics.py
python3 MACHINE/build_gate3_5_screened.py

# Gate 4: CBSA analysis
python3 MACHINE/build_gate4_cbsa_opportunities.py
python3 MACHINE/build_gate4_5_cbsa_econ.py
python3 MACHINE/build_gate4_6_cbsa_clustering.py --k 3
python3 MACHINE/build_gate4_7_hub_fit.py

# Gate 5: Future readiness
python3 scripts/build_gate5_cbsa_forward_indicators.py
python3 scripts/build_gate5_future_gateway_readiness.py

# Validation
python3 MACHINE/run_validation_suite.py
```

---

## Output Files Reference

### Primary Outputs (for analysis)

| File | Description | Key Columns |
|------|-------------|-------------|
| `cbsa_hub_fit_summary.csv` | Best hub per CBSA | cbsa_name, best_hub, best_hub_score, narrative |
| `cbsa_future_gateway_readiness.csv` | FGRI scores | cbsa_name, fgri_total_score, fgri_tier |
| `cbsa_hub_fit_with_future_readiness.csv` | Integrated view | All hub fit + FGRI fields |
| `cbsa_profile_clusters.csv` | Market segmentation | cluster_label, intl_gateway_type, is_borderline |

### Intermediate Outputs

| File | Description |
|------|-------------|
| `t100_dom_min.parquet` | Cleaned domestic T100 data |
| `t100_int_min.parquet` | Cleaned international T100 data |
| `airport_cbsa.parquet` | Airport to CBSA mapping |
| `us_gateway_airports_screened.csv` | Candidate airports |
| `cbsa_gateway_with_intl_context.csv` | CBSA gateway metrics |
| `cbsa_economic_context.csv` | CBSA economic indicators |
| `cbsa_forward_indicators.csv` | Forward-looking metrics |

### Reports

| File | Description |
|------|-------------|
| `gate4_6_clustering_report.txt` | Clustering methodology and results |
| `gate4_7_hub_fit_report.txt` | Hub fit scoring details |
| `gate5_future_readiness_report.txt` | FGRI summary |
| `validation_suite.txt` | Data quality check results |

---

## Dependencies

```
pandas
numpy
duckdb
scikit-learn
scipy
shapely
pyproj
openpyxl (for Excel files)
```

---

## Data Sources

| Source | Agency | Data |
|--------|--------|------|
| T100 Domestic/International | DOT BTS | Passenger and flight data |
| Form 41 | DOT BTS | Airline financial data |
| DB1B | DOT BTS | Ticket sample data |
| ACS DP03/DP05 | Census Bureau | Economic/demographic data |
| CAINC1 | BEA | Personal income by metro |
| LAUS | BLS | Unemployment rates |
| HPI | FHFA | Housing price index |
| CBSA boundaries | Census Bureau | Geographic definitions |

---

## Strategic Questions Answered

1. **What can be served today?**
   → Gate 4.7: `cbsa_hub_fit_summary.csv`

2. **Who should serve it?**
   → Gate 4.7: Hub fit scores with reasoning

3. **What should be monitored for future?**
   → Gate 5: `cbsa_future_gateway_readiness.csv`
