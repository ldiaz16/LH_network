"""Export Phase 2 model predictions to Power BI-friendly formats.

Writes:
  data/powerbi/airline_models.db   – SQLite database (5 tables)
  data/powerbi/competitive_entry_top.csv – denormalized CSV of top entry predictions
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PHASE2_DIR = ROOT / "data" / "processed" / "phase2"
CROSSWALKS_DIR = ROOT / "data" / "crosswalks"
POWERBI_DIR = ROOT / "data" / "powerbi"

ENTRY_PROB_THRESHOLD = 0.10


# ---------------------------------------------------------------------------
# Lookup helpers
# ---------------------------------------------------------------------------

def _split_airport_description(text: str) -> tuple[str | None, str | None, str | None]:
    """Parse 'City, ST: Airport Name' into (city, state, airport_name)."""
    value = str(text)
    left, _, right = value.partition(":")
    airport_name = right.strip() if right else None
    city = None
    state = None
    if "," in left:
        city_part, state_part = left.split(",", 1)
        city = city_part.strip() or None
        state = state_part.strip() or None
    else:
        city = left.strip() or None
    return city, state, airport_name


def load_airport_lookup() -> pd.DataFrame:
    """Load L_AIRPORT.csv and parse into code/city/state/airport_name."""
    path = CROSSWALKS_DIR / "L_AIRPORT.csv"
    raw = pd.read_csv(path, dtype=str)
    records = []
    for _, row in raw.iterrows():
        code = str(row["Code"]).strip()
        desc = str(row.get("Description", ""))
        city, state, airport_name = _split_airport_description(desc)
        records.append(
            {"code": code, "city": city, "state": state, "airport_name": airport_name}
        )
    return pd.DataFrame(records)


def load_carrier_lookup() -> pd.DataFrame:
    """Load L_UNIQUE_CARRIERS.csv into code/carrier_name."""
    path = CROSSWALKS_DIR / "L_UNIQUE_CARRIERS.csv"
    raw = pd.read_csv(path, dtype=str)
    return pd.DataFrame(
        {
            "code": raw["Code"].str.strip(),
            "carrier_name": raw["Description"].str.strip(),
        }
    )


# ---------------------------------------------------------------------------
# Join helpers
# ---------------------------------------------------------------------------

def join_airport_names(
    df: pd.DataFrame,
    airports: pd.DataFrame,
    origin_col: str = "origin",
    dest_col: str = "destination",
) -> pd.DataFrame:
    """Add origin/dest city, state, airport columns."""
    origin_lkp = airports.rename(
        columns={
            "city": "origin_city",
            "state": "origin_state",
            "airport_name": "origin_airport",
        }
    )
    dest_lkp = airports.rename(
        columns={
            "city": "dest_city",
            "state": "dest_state",
            "airport_name": "dest_airport",
        }
    )
    df = df.merge(
        origin_lkp, left_on=origin_col, right_on="code", how="left"
    ).drop(columns=["code"])
    df = df.merge(
        dest_lkp, left_on=dest_col, right_on="code", how="left"
    ).drop(columns=["code"])
    return df


def join_carrier_name(
    df: pd.DataFrame,
    carriers: pd.DataFrame,
    carrier_col: str = "carrier",
) -> pd.DataFrame:
    """Add carrier_name column."""
    return df.merge(
        carriers, left_on=carrier_col, right_on="code", how="left"
    ).drop(columns=["code"])


# ---------------------------------------------------------------------------
# Table builders
# ---------------------------------------------------------------------------

def build_competitive_entry(
    airports: pd.DataFrame, carriers: pd.DataFrame
) -> pd.DataFrame:
    path = PHASE2_DIR / "competitive_entry_scores.parquet"
    df = pd.read_parquet(path)
    df = df[df["entry_probability"] >= ENTRY_PROB_THRESHOLD].copy()
    df = join_carrier_name(df, carriers)
    df = join_airport_names(df, airports)
    keep = [
        "year", "quarter", "origin", "destination", "carrier", "carrier_name",
        "origin_city", "origin_state", "origin_airport",
        "dest_city", "dest_state", "dest_airport",
        "entry_probability", "entry_flag", "passengers", "distance",
        "prev_route_passengers", "prev_route_hhi", "prev_route_carrier_count",
    ]
    return df[[c for c in keep if c in df.columns]]


def build_demand_forecast(airports: pd.DataFrame) -> pd.DataFrame:
    path = PHASE2_DIR / "demand_regression_predictions.parquet"
    df = pd.read_parquet(path)
    df = join_airport_names(df, airports)
    df = df.rename(
        columns={
            "passengers": "passengers_actual",
            "pred_random_forest": "passengers_predicted",
        }
    )
    keep = [
        "year", "quarter", "origin", "destination",
        "origin_city", "origin_state", "dest_city", "dest_state",
        "passengers_actual", "passengers_predicted",
    ]
    return df[[c for c in keep if c in df.columns]]


def build_route_classification(airports: pd.DataFrame) -> pd.DataFrame:
    path = PHASE2_DIR / "route_classification_predictions.parquet"
    df = pd.read_parquet(path)
    df = join_airport_names(df, airports)
    df = df.rename(
        columns={
            "profitability_tier": "profitability_tier",
            "pred_random_forest": "profitability_predicted",
        }
    )
    keep = [
        "year", "quarter", "origin", "destination",
        "origin_city", "origin_state", "dest_city", "dest_state",
        "profitability_tier", "profitability_predicted",
    ]
    return df[[c for c in keep if c in df.columns]]


def build_fleet_recommendation(airports: pd.DataFrame) -> pd.DataFrame:
    path = PHASE2_DIR / "fleet_assignment_predictions.parquet"
    df = pd.read_parquet(path)
    df = join_airport_names(df, airports)
    df = df.rename(
        columns={
            "gauge": "gauge_actual",
            "pred_random_forest": "gauge_predicted",
        }
    )
    keep = [
        "year", "quarter", "origin", "destination",
        "origin_city", "origin_state", "dest_city", "dest_state",
        "gauge_actual", "gauge_predicted",
    ]
    return df[[c for c in keep if c in df.columns]]


def build_model_summary() -> pd.DataFrame:
    path = PHASE2_DIR / "model_comparison.parquet"
    return pd.read_parquet(path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Export Phase 2 predictions for Power BI")
    parser.add_argument(
        "--rebuild", action="store_true",
        help="Force regeneration of upstream parquets (runs phase2 pipeline first)",
    )
    args = parser.parse_args()

    if args.rebuild:
        print("--rebuild: re-running Phase 2 pipeline ...")
        import subprocess
        subprocess.check_call(
            [sys.executable, str(ROOT / "scripts" / "run_phase2.py"), "--rebuild"],
        )

    # Verify inputs exist
    required = [
        PHASE2_DIR / "competitive_entry_scores.parquet",
        PHASE2_DIR / "demand_regression_predictions.parquet",
        PHASE2_DIR / "route_classification_predictions.parquet",
        PHASE2_DIR / "fleet_assignment_predictions.parquet",
        PHASE2_DIR / "model_comparison.parquet",
    ]
    missing = [p for p in required if not p.exists()]
    if missing:
        print("Missing input files:")
        for p in missing:
            print(f"  {p}")
        print("\nRun `python scripts/run_phase2.py` first, or use --rebuild.")
        sys.exit(1)

    POWERBI_DIR.mkdir(parents=True, exist_ok=True)

    # Load lookups
    print("Loading lookup tables ...")
    airports = load_airport_lookup()
    carriers = load_carrier_lookup()

    # Build tables
    tables: dict[str, pd.DataFrame] = {}

    print("Building competitive_entry ...")
    tables["competitive_entry"] = build_competitive_entry(airports, carriers)

    print("Building demand_forecast ...")
    tables["demand_forecast"] = build_demand_forecast(airports)

    print("Building route_classification ...")
    tables["route_classification"] = build_route_classification(airports)

    print("Building fleet_recommendation ...")
    tables["fleet_recommendation"] = build_fleet_recommendation(airports)

    print("Building model_summary ...")
    tables["model_summary"] = build_model_summary()

    # Write SQLite
    db_path = POWERBI_DIR / "airline_models.db"
    print(f"\nWriting SQLite database: {db_path}")
    with sqlite3.connect(db_path) as conn:
        for name, df in tables.items():
            df.to_sql(name, conn, if_exists="replace", index=False)

    # Write CSV
    csv_path = POWERBI_DIR / "competitive_entry_top.csv"
    print(f"Writing CSV: {csv_path}")
    tables["competitive_entry"].to_csv(csv_path, index=False)

    # Summary
    print("\n--- Export Summary ---")
    for name, df in tables.items():
        print(f"  {name:30s} {len(df):>10,} rows")
    print(f"\n  SQLite: {db_path}")
    print(f"  CSV:    {csv_path}")
    print("Done.")


if __name__ == "__main__":
    main()
