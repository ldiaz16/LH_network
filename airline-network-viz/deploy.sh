#!/bin/bash
rsync -avz --progress \
  --exclude='node_modules' \
  --exclude='.git' \
  --exclude='DB1C Parquets' \
  --exclude='notebooks' \
  --exclude='backend/models/demand_regression.joblib' \
  --exclude='backend/models/fleet_assignment.joblib' \
  --exclude='backend/models/route_classification.joblib' \
  --exclude='backend/models/demand_forecast_carrier.joblib' \
  --exclude='backend/models/demand_newroute.joblib' \
  --exclude='backend/models/demand_diversion.joblib' \
  --exclude='backend/models/od_connecting_demand.json' \
  --exclude='scripts/' \
  --exclude='data/processed/coupon_parquet' \
  --exclude='data/processed/market_parquet' \
  --exclude='data/processed/db1b.parquet' \
  --exclude='data/processed/demographics' \
  --exclude='data/processed/financial_eda' \
  --exclude='data/processed/form41' \
  --exclude='data/processed/t100_domestic.parquet' \
  --exclude='data/processed/t100_international.parquet' \
  --exclude='data/processed/phase2/competitive_entry_dataset.parquet' \
  --exclude='data/processed/phase2/fleet_assignment_dataset.parquet' \
  --exclude='data/processed/phase2/route_suggestion_dataset.parquet' \
  --exclude='data/processed/phase2/demand_regression_predictions.parquet' \
  --exclude='data/processed/phase2/fleet_assignment_predictions.parquet' \
  --exclude='data/processed/phase2/model_comparison.parquet' \
  --exclude='data/processed/phase2/route_profitability_tiers.parquet' \
  --exclude='data/raw/t100/domestic/*.csv' \
  --exclude='data/raw/t100/international/*.csv' \
  ~/personalprojects/MLProj/airline-network-viz/ \
  root@178.156.210.1:/opt/airline-viz/
