# DB1B (TranStats) data

This folder keeps DB1B-related inputs/outputs out of the repo root.

## Layout

- `raw/market/zips/`: DB1BMarket `.zip` downloads.
- `raw/market/csv/`: extracted DB1BMarket `.csv` files (often huge).
- `raw/lookup_tables/`: TranStats lookup tables used to interpret DB1B columns.
- `processed/`: generated Parquet outputs used by the app:
  - `processed/db1b.parquet` (combined; auto-loaded by the app if present)
  - `processed/market_parquet/` (per-quarter Parquet files)
  - `processed/coupon_parquet/` (per-quarter DB1BCoupon Parquet files)

## Convert to Parquet

From the repo root:

```bash
python3 scripts/convert_db1b_market_zips.py --domestic-only
```

To convert DB1BCoupon CSVs (and delete the CSVs after successful conversion). This scans
recursively under `db1b/` for CSVs (and ZIPs with a single CSV):

```bash
python3 scripts/convert_db1b_coupon_csvs.py
```

Add `--keep-csv` to retain the source CSVs.

The market converter scans `db1b/raw/market/` recursively for DB1BMarket CSVs and ZIPs,
prefers ZIPs when both exist for the same quarter, and deletes source CSVs after a
successful conversion (use `--keep-csv` to retain).

## Domestic Demand Mart (canonical)

Once `processed/db1b.parquet` exists, build the quarterly domestic O&D demand/yield mart:

```bash
python3 scripts/build_domestic_demand_mart.py \
  --db1b-path datasets/db1b/processed/db1b.parquet \
  --out datasets/db1b/processed/domestic_demand_mart.parquet
```

## Market ranking & stability (Phase 2)

Generate top markets, concentration, and stability classifications (writes to `reports/`):

```bash
python3 scripts/demand_market_analysis.py --since-year 2022 --top-n 50
```
