from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend.app.core.config import Settings

CLUSTER_LABEL_MAP: dict[int, str] = {
    0: "premium_longhaul_niche",
    1: "high_volume_competitive",
    2: "mid_tier_underloaded",
    3: "thin_route_concentrated",
}


def to_snake(text: str) -> str:
    text = re.sub(r"[^0-9a-zA-Z]+", "_", str(text).strip())
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", text)
    text = re.sub(r"_+", "_", text)
    return text.strip("_").lower()


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [to_snake(c) for c in out.columns]
    return out


def read_parquet_optional(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_parquet(path)
    except Exception:
        return pd.DataFrame()


def split_airport_description(text: str) -> tuple[str | None, str | None, str | None]:
    # Format example: "Seattle, WA: Seattle-Tacoma International"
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


@dataclass
class DataService:
    settings: Settings

    route_features: pd.DataFrame = field(default_factory=pd.DataFrame)
    market_carrier_quarter: pd.DataFrame = field(default_factory=pd.DataFrame)
    market_clusters: pd.DataFrame = field(default_factory=pd.DataFrame)
    competitive_scores: pd.DataFrame = field(default_factory=pd.DataFrame)
    t100_latest_routes: pd.DataFrame = field(default_factory=pd.DataFrame)
    # T100 carrier-route-quarter: all years, actual passengers+seats for LF computation
    t100_carrier_routes: pd.DataFrame = field(default_factory=pd.DataFrame)
    # T100 international carrier-route-quarter (same schema as domestic)
    t100_intl_carrier_routes: pd.DataFrame = field(default_factory=pd.DataFrame)
    # Global airport coordinates (IATA → lat/lng) from OurAirports
    airport_coords: dict = field(default_factory=dict)
    # T100 aircraft type by carrier-route-quarter (for route-specific equipment)
    t100_aircraft_routes: pd.DataFrame = field(default_factory=pd.DataFrame)
    # T100 intl aircraft type — latest year only (for per-region fleet age)
    t100_intl_aircraft: pd.DataFrame = field(default_factory=pd.DataFrame)
    # Aircraft type code → description lookup
    aircraft_type_lookup: dict = field(default_factory=dict)
    # DB1B coupon routing summary (nonstop vs connecting via hub)
    routing_summary: pd.DataFrame = field(default_factory=pd.DataFrame)

    p7: pd.DataFrame = field(default_factory=pd.DataFrame)
    p12a: pd.DataFrame = field(default_factory=pd.DataFrame)
    p52: pd.DataFrame = field(default_factory=pd.DataFrame)
    b43: pd.DataFrame = field(default_factory=pd.DataFrame)

    cluster_profiles: pd.DataFrame = field(default_factory=pd.DataFrame)
    carrier_lookup: pd.DataFrame = field(default_factory=pd.DataFrame)
    airports_lookup: pd.DataFrame = field(default_factory=pd.DataFrame)

    # DB1C enriched data (purchase window, connecting flag, op carrier)
    db1c_enriched: pd.DataFrame = field(default_factory=pd.DataFrame)
    db1c_op_carrier_map: pd.DataFrame = field(default_factory=pd.DataFrame)

    # Booking profile percentages from DB1C (pct_21ap, pct_2_20, pct_0_1 per carrier-route-quarter)
    db1c_booking_profile: pd.DataFrame = field(default_factory=pd.DataFrame)

    # Metro Observatory datasets (CBSA-level aggregation)
    airport_cbsa_crosswalk: pd.DataFrame = field(default_factory=pd.DataFrame)
    metro_demand: pd.DataFrame = field(default_factory=pd.DataFrame)
    metro_supply: pd.DataFrame = field(default_factory=pd.DataFrame)
    metro_market_summary: pd.DataFrame = field(default_factory=pd.DataFrame)
    metro_airport_shares: pd.DataFrame = field(default_factory=pd.DataFrame)

    # ML prediction datasets (raw airport-pair level)
    route_profitability_preds: pd.DataFrame = field(default_factory=pd.DataFrame)
    competitive_entry_preds: pd.DataFrame = field(default_factory=pd.DataFrame)

    # CBSA demographics (real census/BEA population + income)
    cbsa_demographics: pd.DataFrame = field(default_factory=pd.DataFrame)

    # Route suggestion candidates (connecting-only routes scored by two-stage model)
    route_suggestion_candidates: pd.DataFrame = field(default_factory=pd.DataFrame)

    # Pre-computed ML feature importances (from export_feature_importances.py)
    feature_importances: dict[str, Any] = field(default_factory=dict)

    # Hub strength scores (per carrier-hub-quarter) and airline aggregation
    hub_strength_scores: pd.DataFrame = field(default_factory=pd.DataFrame)
    hub_strength_airline: pd.DataFrame = field(default_factory=pd.DataFrame)

    # Hub strategy profiles (per carrier-airport-quarter) and network baselines
    hub_strategy_profiles: pd.DataFrame = field(default_factory=pd.DataFrame)
    carrier_network_baselines: pd.DataFrame = field(default_factory=pd.DataFrame)

    # Route contribution (Q3 2025, DB1C-based profitability proxy)
    route_contribution: pd.DataFrame = field(default_factory=pd.DataFrame)

    # Hub-level P&L (Q3 2025, carrier-hub aggregation of route contribution)
    hub_contribution: pd.DataFrame = field(default_factory=pd.DataFrame)

    # Pre-computed hub archetype assignments (carrier, hub, year, quarter, archetype)
    hub_archetype_assignments: pd.DataFrame = field(default_factory=pd.DataFrame)

    # Hub intensity matrix (domestic connectivity, intl allocation, meta)
    hub_intensity_domestic: pd.DataFrame = field(default_factory=pd.DataFrame)
    hub_intensity_intl: pd.DataFrame = field(default_factory=pd.DataFrame)
    hub_intensity_meta: pd.DataFrame = field(default_factory=pd.DataFrame)
    hub_intensity_system: pd.DataFrame = field(default_factory=pd.DataFrame)

    # Per-origin feeder detail for runtime captive threshold
    hub_feeder_detail: pd.DataFrame = field(default_factory=pd.DataFrame)

    # OD connecting demand lookup (pre-aggregated JSON for demand forecast v2)
    od_connecting_demand: dict = field(default_factory=dict)

    def load_all(self) -> None:
        self.route_features = normalize_columns(
            read_parquet_optional(self.settings.phase2_dir / "route_quarter_features.parquet")
        )
        self.market_carrier_quarter = normalize_columns(
            read_parquet_optional(self.settings.phase2_dir / "market_carrier_quarter.parquet")
        )
        # Append DB1C data if present and not already included in MCQ
        db1c_mcq = normalize_columns(
            read_parquet_optional(self.settings.phase2_dir / "db1c_market_carrier_quarter.parquet")
        )
        if not db1c_mcq.empty and not self.market_carrier_quarter.empty:
            existing_yq = self.market_carrier_quarter[["year", "quarter"]].drop_duplicates()
            merged = db1c_mcq.merge(existing_yq, on=["year", "quarter"], how="left", indicator=True)
            db1c_new = db1c_mcq[merged["_merge"] == "left_only"]
            if not db1c_new.empty:
                self.market_carrier_quarter = pd.concat(
                    [self.market_carrier_quarter, db1c_new], ignore_index=True
                )
        self.market_clusters = normalize_columns(
            read_parquet_optional(self.settings.data_processed_dir / "market_clusters.parquet")
        )
        self.competitive_scores = normalize_columns(
            read_parquet_optional(self.settings.phase2_dir / "competitive_entry_scores.parquet")
        )

        self.p7 = normalize_columns(read_parquet_optional(self.settings.data_processed_dir / "T_F41SCHEDULE_P7.parquet"))
        self.p12a = normalize_columns(read_parquet_optional(self.settings.data_processed_dir / "T_F41SCHEDULE_P12A.parquet"))
        self.p52 = normalize_columns(read_parquet_optional(self.settings.data_processed_dir / "T_F41SCHEDULE_P52.parquet"))
        self.b43 = normalize_columns(read_parquet_optional(self.settings.data_processed_dir / "T_F41SCHEDULE_B43.parquet"))

        self.cluster_profiles = normalize_columns(
            read_parquet_optional(self.settings.phase2_dir / "market_cluster_profiles.parquet")
        )
        self.carrier_lookup = self._load_carrier_lookup()

        self.t100_latest_routes = self._load_t100_latest_routes()
        self.t100_carrier_routes = self._load_t100_carrier_routes()
        self.t100_intl_carrier_routes = self._load_t100_carrier_routes(international=True)
        self.t100_aircraft_routes = self._load_t100_aircraft_by_route()
        self.t100_intl_aircraft = self._load_t100_intl_aircraft()
        self.aircraft_type_lookup = self._load_aircraft_type_lookup()
        self.airports_lookup = self._load_airports_lookup()
        self.airport_coords = self._load_airport_coords()
        self.routing_summary = self._load_routing_summary()

        # DB1C enriched data
        self.db1c_enriched = normalize_columns(
            read_parquet_optional(self.settings.phase2_dir / "db1c_enriched.parquet")
        )
        self.db1c_op_carrier_map = normalize_columns(
            read_parquet_optional(self.settings.phase2_dir / "db1c_op_carrier_map.parquet")
        )

        # Metro Observatory datasets
        self.airport_cbsa_crosswalk = normalize_columns(
            read_parquet_optional(self.settings.phase2_dir / "airport_cbsa_crosswalk.parquet")
        )
        self.metro_demand = normalize_columns(
            read_parquet_optional(self.settings.phase2_dir / "metro_demand.parquet")
        )
        self.metro_supply = normalize_columns(
            read_parquet_optional(self.settings.phase2_dir / "metro_supply.parquet")
        )
        self.metro_market_summary = normalize_columns(
            read_parquet_optional(self.settings.phase2_dir / "metro_market_summary.parquet")
        )
        self.metro_airport_shares = normalize_columns(
            read_parquet_optional(self.settings.phase2_dir / "metro_airport_shares.parquet")
        )

        # ML prediction datasets
        self.route_profitability_preds = normalize_columns(
            read_parquet_optional(self.settings.phase2_dir / "route_classification_predictions.parquet")
        )
        self.competitive_entry_preds = normalize_columns(
            read_parquet_optional(self.settings.phase2_dir / "competitive_entry_predictions.parquet")
        )

        # Route suggestion candidates
        self.route_suggestion_candidates = normalize_columns(
            read_parquet_optional(self.settings.phase2_dir / "route_suggestion_candidates.parquet")
        )

        # CBSA demographics
        self.cbsa_demographics = normalize_columns(
            read_parquet_optional(self.settings.phase2_dir / "cbsa_demographics.parquet")
        )

        # Feature importances JSON (pre-computed by scripts/export_feature_importances.py)
        fi_path = self.settings.phase2_dir / "feature_importances.json"
        if fi_path.exists():
            with open(fi_path) as f:
                self.feature_importances = json.load(f)

        # Hub strength datasets
        self.hub_strength_scores = self._load_hub_strength_scores()
        self.hub_strength_airline = self._load_hub_strength_airline()

        # Hub strategy profiles + network baselines
        self.hub_strategy_profiles = self._load_hub_strategy_profiles()
        self.carrier_network_baselines = self._load_carrier_network_baselines()

        # Route contribution (Q3 2025)
        self.route_contribution = self._load_route_contribution()
        self.hub_contribution = self._load_hub_contribution()

        # Hub archetype assignments (pre-computed by train_hub_archetypes.py)
        self.hub_archetype_assignments = normalize_columns(
            read_parquet_optional(self.settings.phase2_dir / "hub_archetype_assignments.parquet")
        )

        # Hub DNA clusters (pre-computed by train_hub_dna_clustering.py)
        self.hub_dna_clusters = self._load_hub_dna_clusters()
        self.hub_dna_centroids = self._load_hub_dna_centroids()

        # Hub intensity matrix (pre-computed by scripts/build_hub_intensity.py)
        self.hub_intensity_domestic = normalize_columns(
            read_parquet_optional(self.settings.phase2_dir / "hub_intensity_domestic.parquet")
        )
        self.hub_intensity_intl = normalize_columns(
            read_parquet_optional(self.settings.phase2_dir / "hub_intensity_intl.parquet")
        )
        self.hub_intensity_meta = normalize_columns(
            read_parquet_optional(self.settings.phase2_dir / "hub_intensity_meta.parquet")
        )
        self.hub_intensity_system = normalize_columns(
            read_parquet_optional(self.settings.phase2_dir / "hub_intensity_system.parquet")
        )
        self.hub_feeder_detail = normalize_columns(
            read_parquet_optional(self.settings.phase2_dir / "hub_feeder_detail.parquet")
        )

        # OD connecting demand lookup (pre-aggregated JSON for demand forecast v2)
        od_conn_path = self.settings.models_dir / "od_connecting_demand.json"
        if od_conn_path.exists():
            try:
                with open(od_conn_path) as f:
                    self.od_connecting_demand = json.load(f)
            except Exception:
                self.od_connecting_demand = {}

        self._patch_cluster_labels()
        self._patch_yoy_growth()
        self._coerce_carrier_count()
        self._patch_yield_premium()
        self._build_booking_profile()
        self._patch_airport_coords()
        self._build_ml_metro_predictions()

    def _load_t100_carrier_routes(self, international: bool = False) -> pd.DataFrame:
        """Load T100 carrier-route-quarter for all available years.

        Returns actual passengers + seats from T100 (supply-side data).
        Used by the API to compute load_factor = passengers_t100 / seats_t100
        per carrier-route-quarter.  DB1B passengers are a 10% sample and cannot
        be divided by T100 seats to yield a meaningful load factor.
        """
        cols = ["YEAR", "QUARTER", "ORIGIN", "DEST", "UNIQUE_CARRIER", "PASSENGERS", "SEATS", "DEPARTURES_PERFORMED", "RAMP_TO_RAMP", "AIR_TIME", "DISTANCE"]
        frames: list[pd.DataFrame] = []
        src_dir = self.settings.t100_international_dir if international else self.settings.t100_domestic_dir
        pattern = "t100i_segment_*.parquet" if international else "t100d_segment_*.parquet"
        for path in sorted(src_dir.glob(pattern)):
            try:
                df = pd.read_parquet(path, columns=cols)
            except Exception:
                try:
                    df = pd.read_parquet(path)
                    df = df[[c for c in cols if c in df.columns]]
                except Exception:
                    continue
            frames.append(df)

        if not frames:
            return pd.DataFrame(
                columns=["year", "quarter", "origin", "destination", "carrier",
                         "passengers_t100", "seats_t100", "departures_t100", "load_factor"]
            )

        t100 = pd.concat(frames, ignore_index=True)
        t100 = normalize_columns(t100)

        for col in ["year", "quarter", "passengers", "seats", "departures_performed", "ramp_to_ramp", "air_time", "distance"]:
            if col in t100.columns:
                t100[col] = pd.to_numeric(t100[col], errors="coerce")

        t100["origin"] = t100["origin"].astype(str).str.strip().str.upper()
        t100["dest"] = t100["dest"].astype(str).str.strip().str.upper()
        t100["unique_carrier"] = t100["unique_carrier"].astype(str).str.strip().str.upper()

        agg: dict[str, tuple[str, str]] = {}
        if "passengers" in t100.columns:
            agg["passengers_t100"] = ("passengers", "sum")
        if "seats" in t100.columns:
            agg["seats_t100"] = ("seats", "sum")
        if "departures_performed" in t100.columns:
            agg["departures_t100"] = ("departures_performed", "sum")
        if "ramp_to_ramp" in t100.columns:
            agg["block_time_total"] = ("ramp_to_ramp", "sum")
        if "air_time" in t100.columns:
            agg["air_time_total"] = ("air_time", "sum")
        if "distance" in t100.columns:
            agg["distance_t100"] = ("distance", "first")

        if not agg:
            return pd.DataFrame()

        out = (
            t100.groupby(["year", "quarter", "origin", "dest", "unique_carrier"], as_index=False)
            .agg(**agg)
            .rename(columns={"dest": "destination", "unique_carrier": "carrier"})
        )

        if "passengers_t100" in out.columns and "seats_t100" in out.columns:
            out["load_factor"] = np.where(
                out["seats_t100"] > 0,
                out["passengers_t100"] / out["seats_t100"],
                np.nan,
            )

        return out

    def _load_t100_aircraft_by_route(self) -> pd.DataFrame:
        """Load T100 aircraft type data per carrier-route-quarter.

        Used to find the most-departed aircraft type per carrier on a specific
        route over a rolling window, replacing the fleet-wide B-43 approach.
        """
        cols = ["YEAR", "QUARTER", "ORIGIN", "DEST", "UNIQUE_CARRIER", "AIRCRAFT_TYPE", "DEPARTURES_PERFORMED"]
        frames: list[pd.DataFrame] = []
        for path in sorted(self.settings.t100_domestic_dir.glob("t100d_segment_*.parquet")):
            try:
                df = pd.read_parquet(path, columns=cols)
            except Exception:
                try:
                    df = pd.read_parquet(path)
                    df = df[[c for c in cols if c in df.columns]]
                except Exception:
                    continue
            frames.append(df)

        if not frames:
            return pd.DataFrame(
                columns=["year", "quarter", "origin", "destination", "carrier",
                         "aircraft_type", "departures"]
            )

        t100 = pd.concat(frames, ignore_index=True)
        t100 = normalize_columns(t100)

        for col in ["year", "quarter", "departures_performed"]:
            if col in t100.columns:
                t100[col] = pd.to_numeric(t100[col], errors="coerce")

        t100["origin"] = t100["origin"].astype(str).str.strip().str.upper()
        t100["dest"] = t100["dest"].astype(str).str.strip().str.upper()
        t100["unique_carrier"] = t100["unique_carrier"].astype(str).str.strip().str.upper()
        t100["aircraft_type"] = t100["aircraft_type"].astype(str).str.strip()

        out = (
            t100.groupby(
                ["year", "quarter", "origin", "dest", "unique_carrier", "aircraft_type"],
                as_index=False,
            )
            .agg(departures=("departures_performed", "sum"))
            .rename(columns={"dest": "destination", "unique_carrier": "carrier"})
        )
        return out

    def _load_t100_intl_aircraft(self) -> pd.DataFrame:
        """Load latest T100 international file with aircraft type + WAC for per-region fleet age.

        Only reads the most recent year file to keep startup fast (~3MB vs ~40MB for all years).
        """
        cols = ["YEAR", "QUARTER", "ORIGIN", "ORIGIN_COUNTRY", "DEST_WAC",
                "UNIQUE_CARRIER", "AIRCRAFT_TYPE", "DEPARTURES_PERFORMED"]
        files = sorted(self.settings.t100_international_dir.glob("t100i_segment_*.parquet"))
        if not files:
            return pd.DataFrame(
                columns=["year", "quarter", "origin", "dest_wac", "carrier",
                         "aircraft_type", "departures"]
            )

        # Only load the latest file
        path = files[-1]
        try:
            t100 = pd.read_parquet(path, columns=cols)
        except Exception:
            try:
                t100 = pd.read_parquet(path)
                t100 = t100[[c for c in cols if c in t100.columns]]
            except Exception:
                return pd.DataFrame()

        t100 = normalize_columns(t100)

        # Keep only US-origin flights so dest_wac = international destination region
        if "origin_country" in t100.columns:
            t100 = t100[t100["origin_country"] == "US"]

        for col in ["year", "quarter", "departures_performed", "dest_wac"]:
            if col in t100.columns:
                t100[col] = pd.to_numeric(t100[col], errors="coerce")

        t100["origin"] = t100["origin"].astype(str).str.strip().str.upper()
        t100["unique_carrier"] = t100["unique_carrier"].astype(str).str.strip().str.upper()
        t100["aircraft_type"] = t100["aircraft_type"].astype(str).str.strip()

        out = (
            t100.groupby(
                ["year", "quarter", "origin", "dest_wac", "unique_carrier", "aircraft_type"],
                as_index=False,
            )
            .agg(departures=("departures_performed", "sum"))
            .rename(columns={"unique_carrier": "carrier"})
        )
        return out

    def _load_aircraft_type_lookup(self) -> dict[str, str]:
        """Load L_AIRCRAFT_TYPE.csv as a code → description mapping."""
        path = self.settings.crosswalks_dir / "L_AIRCRAFT_TYPE.csv"
        if not path.exists():
            return {}
        try:
            df = pd.read_csv(path, dtype=str)
            df = normalize_columns(df)
            if {"code", "description"}.issubset(df.columns):
                df["code"] = df["code"].str.strip()
                return dict(zip(df["code"], df["description"]))
        except Exception:
            pass
        return {}

    def _load_routing_summary(self) -> pd.DataFrame:
        """Load pre-aggregated routing summary (nonstop vs connecting hubs)."""
        df = read_parquet_optional(self.settings.phase2_dir / "routing_summary.parquet")
        if df.empty:
            return pd.DataFrame(
                columns=["year", "quarter", "origin", "destination", "carrier", "hub", "passengers"]
            )
        df = normalize_columns(df)
        for col in ["year", "quarter", "passengers"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        for col in ["origin", "destination", "carrier", "hub"]:
            if col in df.columns:
                df[col] = df[col].astype(str).str.strip().str.upper()
        return df

    def _patch_yoy_growth(self) -> None:
        """Compute YoY passenger growth (same quarter, prior year) from route_features
        and join it onto market_clusters so the search endpoint can serve it."""
        rf = self.route_features
        needed = {"origin", "destination", "year", "quarter", "passengers"}
        if rf.empty or not needed.issubset(rf.columns):
            return

        rf = rf.sort_values(["origin", "destination", "year", "quarter"]).copy()
        rf["lag4_passengers"] = rf.groupby(["origin", "destination"])["passengers"].shift(4)
        rf["passenger_growth_yoy"] = np.where(
            rf["lag4_passengers"] > 0,
            (rf["passengers"] - rf["lag4_passengers"]) / rf["lag4_passengers"],
            np.nan,
        )

        # Take the latest period's YoY growth per route
        latest_yoy = (
            rf.sort_values(["year", "quarter"])
            .groupby(["origin", "destination"], as_index=False)
            .last()[["origin", "destination", "passenger_growth_yoy"]]
        )

        if not self.market_clusters.empty and {"origin", "destination"}.issubset(
            self.market_clusters.columns
        ):
            self.market_clusters = self.market_clusters.merge(
                latest_yoy, on=["origin", "destination"], how="left"
            )

    def _load_carrier_lookup(self) -> pd.DataFrame:
        path = self.settings.crosswalks_dir / "carrier_codes.csv"
        if not path.exists():
            return pd.DataFrame(columns=["carrier_code", "carrier_name"])
        try:
            df = pd.read_csv(path, usecols=["carrier_code", "carrier_name"])
            df["carrier_code"] = df["carrier_code"].astype(str).str.strip().str.upper()
            return df.drop_duplicates(subset=["carrier_code"])
        except Exception:
            return pd.DataFrame(columns=["carrier_code", "carrier_name"])

    def _coerce_carrier_count(self) -> None:
        """Ensure carrier_count is always a whole integer, not a float average."""
        for df in [self.market_clusters, self.cluster_profiles]:
            if not df.empty and "carrier_count" in df.columns:
                df["carrier_count"] = (
                    pd.to_numeric(df["carrier_count"], errors="coerce")
                    .fillna(0).round().astype(int)
                )

    def _patch_cluster_labels(self) -> None:
        for df in [self.market_clusters, self.cluster_profiles]:
            if not df.empty and "cluster_id" in df.columns:
                df["cluster_label"] = df["cluster_id"].map(CLUSTER_LABEL_MAP).fillna(df.get("cluster_label", "unknown"))

    def _load_t100_latest_routes(self) -> pd.DataFrame:
        files = sorted(self.settings.t100_domestic_dir.glob("t100d_segment_*.parquet"))
        if not files:
            return pd.DataFrame()

        latest = files[-1]
        cols = [
            "YEAR",
            "QUARTER",
            "ORIGIN",
            "DEST",
            "UNIQUE_CARRIER",
            "PASSENGERS",
            "SEATS",
            "DEPARTURES_PERFORMED",
            "DISTANCE",
        ]

        try:
            df = pd.read_parquet(latest, columns=cols)
        except Exception:
            return pd.DataFrame()

        df = normalize_columns(df)

        for col in ["year", "quarter", "passengers", "seats", "departures_performed", "distance"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        df["origin"] = df["origin"].astype(str).str.strip().str.upper()
        df["dest"] = df["dest"].astype(str).str.strip().str.upper()
        df["unique_carrier"] = df["unique_carrier"].astype(str).str.strip().str.upper()

        out = (
            df.groupby(["year", "quarter", "origin", "dest", "unique_carrier"], as_index=False)
            .agg(
                passengers=("passengers", "sum"),
                seats=("seats", "sum"),
                departures=("departures_performed", "sum"),
                distance=("distance", "median"),
            )
            .rename(columns={"dest": "destination", "unique_carrier": "carrier"})
        )
        out["load_factor"] = np.where(out["seats"] > 0, out["passengers"] / out["seats"], np.nan)
        return out

    def _load_airports_lookup(self) -> pd.DataFrame:
        path = self.settings.crosswalks_dir / "L_AIRPORT.csv"
        if not path.exists():
            return pd.DataFrame(columns=["code", "city", "state", "airport_name", "description", "latitude", "longitude"])

        raw = pd.read_csv(path)
        raw = normalize_columns(raw)
        if not {"code", "description"}.issubset(raw.columns):
            return pd.DataFrame(columns=["code", "city", "state", "airport_name", "description", "latitude", "longitude"])

        raw["code"] = raw["code"].astype(str).str.strip().str.upper()

        parsed = raw["description"].apply(split_airport_description)
        raw["city"] = parsed.apply(lambda x: x[0])
        raw["state"] = parsed.apply(lambda x: x[1])
        raw["airport_name"] = parsed.apply(lambda x: x[2])

        raw = raw.assign(latitude=None, longitude=None)

        # Keep typical IATA-style 3-letter airport codes for API list.
        raw = raw[raw["code"].str.len() == 3]
        raw = raw.drop_duplicates(subset=["code"])

        return raw[["code", "city", "state", "airport_name", "description", "latitude", "longitude"]].copy()

    def _load_airport_coords(self) -> dict:
        """Load global airport coordinates from OurAirports cache CSV.

        Returns dict mapping IATA code → {"lat": float, "lng": float, "name": str}.
        Falls back to CBSA crosswalk for US airports if OurAirports unavailable.
        """
        coords: dict[str, dict] = {}

        # Primary source: OurAirports cache (global coverage)
        oa_path = self.settings.crosswalks_dir / "ourairports_cache.csv"
        if oa_path.exists():
            oa = pd.read_csv(oa_path)
            for _, r in oa.iterrows():
                code = str(r.get("iata_code", "")).strip().upper()
                lat = r.get("latitude_deg")
                lng = r.get("longitude_deg")
                if len(code) == 3 and pd.notna(lat) and pd.notna(lng):
                    coords[code] = {
                        "lat": float(lat),
                        "lng": float(lng),
                        "name": str(r.get("name", "")) if pd.notna(r.get("name")) else None,
                    }

        # Overlay CBSA crosswalk coords (more precise for US airports, includes CBSA info)
        cw = self.airport_cbsa_crosswalk
        if not cw.empty and {"airport_code", "latitude", "longitude"}.issubset(cw.columns):
            for _, r in cw.iterrows():
                code = str(r["airport_code"])
                if pd.notna(r["latitude"]) and pd.notna(r["longitude"]):
                    entry = coords.get(code, {})
                    entry.update({
                        "lat": float(r["latitude"]),
                        "lng": float(r["longitude"]),
                        "cbsa_code": str(r["cbsa_code"]) if pd.notna(r.get("cbsa_code")) else None,
                        "cbsa_name": str(r["cbsa_name"]) if pd.notna(r.get("cbsa_name")) else None,
                    })
                    coords[code] = entry

        return coords

    def _patch_yield_premium(self) -> None:
        """Compute yield_premium, pax_share, and revenue_per_pax on MCQ."""
        mcq = self.market_carrier_quarter
        needed = {"origin", "destination", "year", "quarter", "carrier", "passengers", "fare"}
        if mcq.empty or not needed.issubset(mcq.columns):
            return

        # Passenger-weighted market average fare per (origin, dest, year, quarter)
        mkt = mcq.groupby(["origin", "destination", "year", "quarter"], as_index=False).apply(
            lambda g: pd.Series({
                "market_avg_fare": np.average(g["fare"], weights=g["passengers"]) if g["passengers"].sum() > 0 else np.nan,
                "market_total_passengers": g["passengers"].sum(),
            }),
            include_groups=False,
        )

        mcq = mcq.merge(mkt, on=["origin", "destination", "year", "quarter"], how="left")
        mcq["yield_premium"] = np.where(
            mcq["market_avg_fare"] > 0,
            mcq["fare"] / mcq["market_avg_fare"],
            np.nan,
        )
        mcq["pax_share"] = np.where(
            mcq["market_total_passengers"] > 0,
            mcq["passengers"] / mcq["market_total_passengers"],
            np.nan,
        )
        mcq["revenue_per_pax"] = mcq["fare"]

        self.market_carrier_quarter = mcq

    def _build_booking_profile(self) -> None:
        """Pivot DB1C purchase_window into percentage columns per carrier-route-quarter."""
        db1c = self.db1c_enriched
        if db1c.empty or "purchase_window" not in db1c.columns:
            return

        needed = {"year", "quarter", "origin", "destination", "carrier", "purchase_window", "passengers"}
        if not needed.issubset(db1c.columns):
            return

        grp = db1c.groupby(
            ["year", "quarter", "origin", "destination", "carrier", "purchase_window"],
            as_index=False,
        )["passengers"].sum()

        pivot = grp.pivot_table(
            index=["year", "quarter", "origin", "destination", "carrier"],
            columns="purchase_window",
            values="passengers",
            fill_value=0,
        ).reset_index()

        # Map raw categories to clean column names
        rename = {"21AP": "pax_21ap", "2290": "pax_2_20", "91UP": "pax_0_1"}
        pivot = pivot.rename(columns=rename)

        for col in ["pax_21ap", "pax_2_20", "pax_0_1"]:
            if col not in pivot.columns:
                pivot[col] = 0

        pivot["total_passengers"] = pivot["pax_21ap"] + pivot["pax_2_20"] + pivot["pax_0_1"]
        pivot["pct_21ap"] = np.where(pivot["total_passengers"] > 0, pivot["pax_21ap"] / pivot["total_passengers"], 0)
        pivot["pct_2_20"] = np.where(pivot["total_passengers"] > 0, pivot["pax_2_20"] / pivot["total_passengers"], 0)
        pivot["pct_0_1"] = np.where(pivot["total_passengers"] > 0, pivot["pax_0_1"] / pivot["total_passengers"], 0)

        self.db1c_booking_profile = pivot[
            ["year", "quarter", "origin", "destination", "carrier",
             "pct_21ap", "pct_2_20", "pct_0_1", "total_passengers"]
        ].copy()

    def _patch_airport_coords(self) -> None:
        """Populate lat/lon on airports_lookup from the CBSA crosswalk."""
        cw = self.airport_cbsa_crosswalk
        al = self.airports_lookup
        if cw.empty or al.empty:
            return
        if not {"airport_code", "latitude", "longitude"}.issubset(cw.columns):
            return
        coords = cw[["airport_code", "latitude", "longitude"]].rename(columns={"airport_code": "code"})
        al = al.drop(columns=["latitude", "longitude"], errors="ignore")
        self.airports_lookup = al.merge(coords, on="code", how="left")

    def _build_ml_metro_predictions(self) -> None:
        """Aggregate ML predictions from airport-pair to CBSA metro-pair level.

        Creates two internal DataFrames:
        - _metro_pct_profitable: share of routes predicted profitable per metro pair
        - _metro_entry_threat: max competitive-entry probability per metro pair
        """
        self._metro_pct_profitable = pd.DataFrame()
        self._metro_entry_threat = pd.DataFrame()

        cw = self.airport_cbsa_crosswalk
        if cw.empty or "airport_code" not in cw.columns or "cbsa_code" not in cw.columns:
            return

        cbsa_map = cw[cw["cbsa_code"].notna()].set_index("airport_code")["cbsa_code"].to_dict()

        # --- Pct Profitable (from route classification predictions) ---
        prof = self.route_profitability_preds
        if not prof.empty and {"year", "quarter", "origin", "destination"}.issubset(prof.columns):
            p = prof.copy()
            p["origin_cbsa"] = p["origin"].map(cbsa_map)
            p["dest_cbsa"] = p["destination"].map(cbsa_map)
            p = p[p["origin_cbsa"].notna() & p["dest_cbsa"].notna()].copy()
            # Use continuous probability if available; fall back to binary pred
            if "proba_random_forest" in p.columns:
                p["profitable_score"] = pd.to_numeric(p["proba_random_forest"], errors="coerce").fillna(0.5)
            elif "pred_random_forest" in p.columns:
                p["profitable_score"] = (p["pred_random_forest"] == "profitable").astype(float)
            else:
                p["profitable_score"] = 0.5
            self._metro_pct_profitable = (
                p.groupby(["year", "quarter", "origin_cbsa", "dest_cbsa"], as_index=False)
                .agg(pct_profitable=("profitable_score", "mean"))
            )

        # --- Entry Threat (from competitive entry predictions) ---
        entry = self.competitive_entry_preds
        if not entry.empty and {"year", "quarter", "origin", "destination", "carrier"}.issubset(entry.columns):
            e = entry.copy()
            # Prefer RF probability; fall back to GB for backward compat
            if "proba_random_forest" in e.columns:
                proba_col = "proba_random_forest"
            elif "proba_gradient_boosting" in e.columns:
                proba_col = "proba_gradient_boosting"
            else:
                proba_col = None

            if proba_col:
                e["origin_cbsa"] = e["origin"].map(cbsa_map)
                e["dest_cbsa"] = e["destination"].map(cbsa_map)
                e = e[e["origin_cbsa"].notna() & e["dest_cbsa"].notna()].copy()
                # Max across carriers per airport-pair, then max across airport-pairs per CBSA-pair
                airport_max = (
                    e.groupby(["year", "quarter", "origin", "destination", "origin_cbsa", "dest_cbsa"], as_index=False)
                    [proba_col].max()
                )
                self._metro_entry_threat = (
                    airport_max.groupby(["year", "quarter", "origin_cbsa", "dest_cbsa"], as_index=False)
                    .agg(entry_threat=(proba_col, "max"))
                )

    def _load_hub_strength_scores(self) -> pd.DataFrame:
        df = read_parquet_optional(self.settings.phase2_dir / "hub_strength_scores.parquet")
        if df.empty:
            return pd.DataFrame(
                columns=["year", "quarter", "carrier", "hub", "composite_score"]
            )
        df = normalize_columns(df)
        for col in ["year", "quarter", "connecting_pax", "nonstop_pax",
                     "nonstop_destinations", "total_seats", "total_departures",
                     "load_factor", "seat_share", "population", "personal_income",
                     "composite_score", "predicted_score", "projected_score_4q",
                     "ml_predicted_score",
                     "cat_operational_strength", "cat_economic_foundation",
                     "cat_competitive_position"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        for col in ["carrier", "hub"]:
            if col in df.columns:
                df[col] = df[col].astype(str).str.strip().str.upper()
        return df

    def _load_hub_strength_airline(self) -> pd.DataFrame:
        df = read_parquet_optional(self.settings.phase2_dir / "hub_strength_airline.parquet")
        if df.empty:
            return pd.DataFrame(
                columns=["year", "quarter", "carrier", "composite_score"]
            )
        df = normalize_columns(df)
        for col in ["year", "quarter", "composite_score", "hub_count",
                     "total_connecting_pax", "score_change_qoq", "predicted_score"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        for col in ["carrier", "top_hub"]:
            if col in df.columns:
                df[col] = df[col].astype(str).str.strip().str.upper()
        return df

    def _load_hub_strategy_profiles(self) -> pd.DataFrame:
        df = read_parquet_optional(self.settings.phase2_dir / "hub_strategy_profiles.parquet")
        if df.empty:
            return pd.DataFrame(
                columns=["year", "quarter", "carrier", "airport", "avg_stage_length",
                         "avg_gauge", "avg_load_factor", "avg_yield"]
            )
        df = normalize_columns(df)
        num_cols = [
            "year", "quarter", "period_idx",
            "avg_stage_length", "avg_gauge", "avg_load_factor",
            "pct_intl_departures",
            "nonstop_destinations_dom", "nonstop_destinations_intl", "nonstop_destinations_total",
            "total_departures", "total_seats", "dom_departures", "intl_departures",
            "t100_passengers", "dom_seats",
            "avg_yield", "avg_fare", "mcq_passengers",
        ]
        for col in num_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        for col in ["carrier", "airport"]:
            if col in df.columns:
                df[col] = df[col].astype(str).str.strip().str.upper()
        return df

    def _load_carrier_network_baselines(self) -> pd.DataFrame:
        df = read_parquet_optional(self.settings.phase2_dir / "carrier_network_baselines.parquet")
        if df.empty:
            return pd.DataFrame(
                columns=["year", "quarter", "carrier", "net_avg_stage_length",
                         "net_avg_gauge", "net_avg_load_factor", "net_avg_yield"]
            )
        df = normalize_columns(df)
        for col in df.columns:
            if col not in ("carrier",):
                df[col] = pd.to_numeric(df[col], errors="coerce")
        if "carrier" in df.columns:
            df["carrier"] = df["carrier"].astype(str).str.strip().str.upper()
        return df

    def _load_route_contribution(self) -> pd.DataFrame:
        df = read_parquet_optional(self.settings.phase2_dir / "route_contribution.parquet")
        if df.empty:
            return pd.DataFrame(
                columns=["carrier", "origin", "destination",
                         "prorated_base_revenue", "prorated_gross_revenue",
                         "segment_pax", "median_distance", "route_distance",
                         "route_asm", "avg_stage_length", "casm", "adj_casm",
                         "est_cost", "est_contribution", "contribution_margin",
                         "est_cost_flat", "est_contribution_flat", "contribution_margin_flat"]
            )
        df = normalize_columns(df)
        for col in ["prorated_base_revenue", "prorated_gross_revenue", "segment_pax",
                     "median_distance", "route_distance", "route_asm", "avg_stage_length",
                     "casm", "adj_casm", "est_cost", "est_contribution", "contribution_margin",
                     "est_cost_flat", "est_contribution_flat", "contribution_margin_flat"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        for col in ["carrier", "origin", "destination"]:
            if col in df.columns:
                df[col] = df[col].astype(str).str.strip().str.upper()
        return df

    def _load_hub_contribution(self) -> pd.DataFrame:
        df = read_parquet_optional(self.settings.phase2_dir / "hub_contribution.parquet")
        if df.empty:
            return pd.DataFrame(
                columns=["carrier", "hub",
                         "hub_revenue", "hub_cost", "hub_cost_flat", "hub_asm",
                         "hub_contribution", "hub_contribution_flat",
                         "rasm", "casm", "casm_flat",
                         "net_spread", "net_spread_flat",
                         "contribution_margin", "contribution_margin_flat",
                         "is_ulcc", "hub_revenue_adj", "rasm_adj",
                         "net_spread_adj", "hub_contribution_adj", "contribution_margin_adj",
                         "net_spread_adj_flat", "hub_contribution_adj_flat",
                         "contribution_margin_adj_flat"]
            )
        df = normalize_columns(df)
        for col in ["hub_revenue", "hub_gross_revenue", "hub_cost", "hub_cost_flat", "hub_asm",
                     "hub_contribution", "hub_contribution_flat", "hub_pax", "route_count",
                     "rasm", "casm", "casm_flat", "net_spread", "net_spread_flat",
                     "contribution_margin", "contribution_margin_flat",
                     "hub_revenue_adj", "rasm_adj",
                     "net_spread_adj", "hub_contribution_adj", "contribution_margin_adj",
                     "net_spread_adj_flat", "hub_contribution_adj_flat",
                     "contribution_margin_adj_flat"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        for col in ["carrier", "hub"]:
            if col in df.columns:
                df[col] = df[col].astype(str).str.strip().str.upper()
        if "is_ulcc" in df.columns:
            df["is_ulcc"] = df["is_ulcc"].astype(bool)
        return df

    def _load_hub_dna_clusters(self) -> pd.DataFrame:
        df = read_parquet_optional(self.settings.phase2_dir / "hub_dna_clusters.parquet")
        if df.empty:
            return pd.DataFrame(
                columns=["carrier", "hub", "year", "quarter",
                         "cluster_id", "cluster_label", "pca_x", "pca_y"]
            )
        df = normalize_columns(df)
        for col in ["year", "quarter", "cluster_id", "pca_x", "pca_y",
                     "pct_intl_departures", "nonstop_destinations_intl",
                     "dominant_region_share", "pct_europe", "pct_mexico",
                     "pct_caribbean_centam", "pct_south_america", "pct_latam",
                     "pct_asiapac", "pct_canada", "dominant_dom_region_share",
                     "connecting_share", "seat_share", "stage_length_ratio",
                     "gauge_ratio", "departure_rank", "non_hub_destinations",
                     "fleet_age_proxy", "yield_index", "airport_hhi"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        for col in ["carrier", "hub"]:
            if col in df.columns:
                df[col] = df[col].astype(str).str.strip().str.upper()
        return df

    def _load_hub_dna_centroids(self) -> dict:
        path = self.settings.models_dir / "hub_dna_centroids.json"
        if not path.exists():
            return {}
        try:
            with open(path) as f:
                return json.load(f)
        except Exception:
            return {}

    def dataset_counts(self) -> dict[str, int]:
        return {
            "route_features": int(len(self.route_features)),
            "market_carrier_quarter": int(len(self.market_carrier_quarter)),
            "market_clusters": int(len(self.market_clusters)),
            "cluster_profiles": int(len(self.cluster_profiles)),
            "carrier_lookup": int(len(self.carrier_lookup)),
            "competitive_scores": int(len(self.competitive_scores)),
            "t100_latest_routes": int(len(self.t100_latest_routes)),
            "t100_carrier_routes": int(len(self.t100_carrier_routes)),
            "p7": int(len(self.p7)),
            "p12a": int(len(self.p12a)),
            "p52": int(len(self.p52)),
            "b43": int(len(self.b43)),
            "airports_lookup": int(len(self.airports_lookup)),
            "routing_summary": int(len(self.routing_summary)),
            "db1c_booking_profile": int(len(self.db1c_booking_profile)),
            "airport_cbsa_crosswalk": int(len(self.airport_cbsa_crosswalk)),
            "metro_demand": int(len(self.metro_demand)),
            "metro_supply": int(len(self.metro_supply)),
            "metro_market_summary": int(len(self.metro_market_summary)),
            "metro_airport_shares": int(len(self.metro_airport_shares)),
            "route_profitability_preds": int(len(self.route_profitability_preds)),
            "competitive_entry_preds": int(len(self.competitive_entry_preds)),
            "cbsa_demographics": int(len(self.cbsa_demographics)),
            "hub_strength_scores": int(len(self.hub_strength_scores)),
            "hub_strength_airline": int(len(self.hub_strength_airline)),
            "hub_strategy_profiles": int(len(self.hub_strategy_profiles)),
            "carrier_network_baselines": int(len(self.carrier_network_baselines)),
            "route_contribution": int(len(self.route_contribution)),
            "hub_contribution": int(len(self.hub_contribution)),
            "hub_dna_clusters": int(len(self.hub_dna_clusters)),
            "od_connecting_demand": int(len(self.od_connecting_demand)),
        }
