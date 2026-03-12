from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import json as _json

import math
import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse

from backend.app.services.data_service import DataService
from backend.app.services.model_service import ModelService

router = APIRouter(prefix="/api", tags=["api"])

# Regional carriers and the mainline brand(s) they operate on behalf of.
# Reported separately in T100/DB1B under their own IATA code; shown as-is in
# market share but annotated so analysts know whose network they feed.
REGIONAL_PARENT_BRAND: dict[str, str] = {
    "OO": "Delta Connection / United Express / Alaska",
    "9E": "Delta Connection",
    "MQ": "American Eagle",
    "YV": "American Eagle / United Express",
    "OH": "American Eagle",
    "QX": "Alaska Airlines",
    "YX": "American Airlines",
    "ZW": "United Express",
    "G7": "United Express",
    "PT": "American Eagle",
    "EV": "United Express",
}

# Mainline code → set of regional codes that operate on their behalf in T100.
# OO (SkyWest) flies for DL, UA, and AS — listed under all three.
_MAINLINE_REGIONALS: dict[str, set[str]] = {
    "DL": {"9E", "OO"},
    "AA": {"MQ", "OH", "YX", "PT"},
    "UA": {"YV", "ZW", "G7", "EV", "OO"},
    "AS": {"QX", "OO"},
}

_CARRIER_NAME_STRIP = [" Inc.", " LLC", " Corp.", " Corp", " L.P.", " LP", " Ltd.", " Ltd"]


def _clean_carrier_name(name: str | None) -> str | None:
    """Strip legal suffixes and d/b/a aliases for compact display."""
    if not name or not isinstance(name, str):
        return None
    # Drop everything from d/b/a onward
    if " d/b/a " in name:
        name = name.split(" d/b/a ")[0]
    for suffix in _CARRIER_NAME_STRIP:
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    return name.strip() or None


def get_data_service(request: Request) -> DataService:
    return request.app.state.data_service


def get_model_service(request: Request) -> ModelService:
    return request.app.state.model_service


def _safe_float(val: Any) -> float | None:
    """Convert a value to float, returning None for NaN/None/invalid."""
    if val is None:
        return None
    try:
        f = float(val)
        return None if np.isnan(f) else f
    except (TypeError, ValueError):
        return None


def _to_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    if df.empty:
        return []
    out = df.replace({np.nan: None})
    return out.to_dict(orient="records")


def _carrier_column(df: pd.DataFrame) -> str | None:
    for col in ["unique_carrier", "carrier"]:
        if col in df.columns:
            return col
    return None


# ── CASM(d) = V + F/d  distance-adjusted cost curve ──────────────────────────

_MIN_LOCAL_ROUTES = 10  # need ≥10 routes for a stable local fit


def _fit_casm_curve(
    distances: np.ndarray, casm_values: np.ndarray, weights: np.ndarray | None = None
) -> tuple[float, float] | None:
    """Fit CASM = V + F/d via weighted least-squares.

    Returns (V, F) or None if the fit fails / produces nonsensical results.
    X matrix: [1, 1/d] for each observation.
    """
    mask = (distances > 0) & np.isfinite(casm_values)
    if weights is not None:
        mask &= np.isfinite(weights) & (weights > 0)
    if mask.sum() < 3:
        return None
    d = distances[mask]
    c = casm_values[mask]
    w = weights[mask] if weights is not None else np.ones(len(d))
    X = np.column_stack([np.ones(len(d)), 1.0 / d])
    try:
        W = np.diag(w)
        XtW = X.T @ W
        beta = np.linalg.solve(XtW @ X, XtW @ c)
    except np.linalg.LinAlgError:
        return None
    V, F = float(beta[0]), float(beta[1])
    # V (variable cost) should be positive; F (fixed cost) should be positive
    if V <= 0 or F < 0:
        return None
    return (V, F)


def _build_casm_predictor(
    rc: pd.DataFrame, airport: str
) -> tuple[dict | None, callable]:
    """Build a CASM(distance) predictor for an airport.

    Returns (curve_params_dict_or_None, predict_fn).
    predict_fn(distance) → float CASM estimate.
    """
    required = {"route_distance", "casm", "route_asm"}
    if rc.empty or not required.issubset(rc.columns):
        return None, lambda d: None

    # Prepare local data (routes from this airport)
    local = rc[rc["origin"] == airport].dropna(subset=["route_distance", "casm"])
    local = local[local["route_distance"] > 0]

    # Prepare global data (all routes nationally)
    globe = rc.dropna(subset=["route_distance", "casm"])
    globe = globe[globe["route_distance"] > 0]

    # Fit global curve (ASM-weighted)
    g_weights = globe["route_asm"].values if "route_asm" in globe.columns else None
    global_fit = _fit_casm_curve(globe["route_distance"].values, globe["casm"].values, g_weights)

    if len(local) >= _MIN_LOCAL_ROUTES:
        # Local fit with ASM weighting
        l_weights = local["route_asm"].values if "route_asm" in local.columns else None
        local_fit = _fit_casm_curve(local["route_distance"].values, local["casm"].values, l_weights)
        if local_fit is not None:
            V, F = local_fit
            params = {"V": round(V, 6), "F": round(F, 2), "method": "local",
                      "n_routes": len(local)}

            def predict(d, _V=V, _F=F):
                return _V + _F / d if d and d > 0 else None
            return params, predict

    # Fallback: scale the global curve by the airport's avg deviation
    if global_fit is not None and len(local) >= 1:
        gV, gF = global_fit
        # Compute airport's actual avg CASM vs what the global curve predicts
        local_dists = local["route_distance"].values
        local_casm = local["casm"].values
        local_asm = local["route_asm"].values if "route_asm" in local.columns else np.ones(len(local))
        predicted_global = gV + gF / local_dists
        # ASM-weighted ratio: actual / predicted
        ratio = np.average(local_casm / predicted_global, weights=local_asm)
        sV, sF = gV * ratio, gF * ratio
        params = {"V": round(sV, 6), "F": round(sF, 2), "method": "scaled_global",
                  "scale_factor": round(ratio, 4), "n_routes": len(local)}

        def predict(d, _V=sV, _F=sF):
            return _V + _F / d if d and d > 0 else None
        return params, predict

    # Pure global fallback (no local routes at all)
    if global_fit is not None:
        gV, gF = global_fit
        params = {"V": round(gV, 6), "F": round(gF, 2), "method": "global",
                  "n_routes": 0}

        def predict(d, _V=gV, _F=gF):
            return _V + _F / d if d and d > 0 else None
        return params, predict

    return None, lambda d: None


def _filter_carriers(df: pd.DataFrame, carriers: list[str]) -> pd.DataFrame:
    if df.empty:
        return df
    col = _carrier_column(df)
    if col is None:
        return df.iloc[0:0]
    carriers_u = [c.upper() for c in carriers]
    return df[df[col].astype(str).str.upper().isin(carriers_u)].copy()


def _parse_market(market: str) -> tuple[str, str]:
    value = market.strip().upper()
    for sep in ["-", "_", "/", ":", "|"]:
        if sep in value:
            left, right = value.split(sep, 1)
            left = left.strip()
            right = right.strip()
            if len(left) == 3 and len(right) == 3:
                return left, right
    if len(value) == 6:
        return value[:3], value[3:]
    raise HTTPException(status_code=400, detail="Market must look like JFK-LAX or JFKLAX.")


def _period_label(year: Any, quarter: Any) -> str:
    if year is None or quarter is None:
        return "unknown"
    return f"{int(year)}Q{int(quarter)}"


@router.get("/health")
async def health(request: Request):
    data = get_data_service(request)
    models = get_model_service(request)

    payload = {
        "status": "ok",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "datasets_loaded": data.dataset_counts(),
        "models_loaded": models.names(),
    }
    return jsonable_encoder(payload)


@router.get("/routes")
async def get_routes(
    request: Request,
    origin: str | None = None,
    dest: str | None = None,
    carrier: str | None = None,
    year: int | None = None,
    quarter: int | None = Query(default=None, ge=1, le=4),
    min_passengers: float | None = Query(default=None, ge=0),
    limit: int = Query(default=100, ge=1, le=2000),
    offset: int = Query(default=0, ge=0),
):
    data = get_data_service(request)

    source_name = "market_carrier_quarter"
    df = data.market_carrier_quarter.copy()

    if df.empty:
        source_name = "t100_latest_routes"
        df = data.t100_latest_routes.copy()

    if df.empty:
        return {"data": [], "total": 0, "source": "none"}

    if origin and "origin" in df.columns:
        df = df[df["origin"] == origin.strip().upper()]
    if dest and "destination" in df.columns:
        df = df[df["destination"] == dest.strip().upper()]
    if carrier and "carrier" in df.columns:
        df = df[df["carrier"] == carrier.strip().upper()]
    if year is not None and "year" in df.columns:
        df = df[df["year"] == year]
    if quarter is not None and "quarter" in df.columns:
        df = df[df["quarter"] == quarter]
    if min_passengers is not None and "passengers" in df.columns:
        df = df[df["passengers"] >= min_passengers]

    if df.empty:
        return {"data": [], "total": 0, "source": source_name}

    group_cols = [c for c in ["year", "quarter", "origin", "destination", "carrier"] if c in df.columns]
    agg_map: dict[str, str] = {}
    for c, agg in [
        ("passengers", "sum"),
        ("fare", "mean"),
        ("distance", "median"),
        ("seats", "sum"),
        ("departures", "sum"),
    ]:
        if c in df.columns:
            agg_map[c] = agg

    if group_cols and agg_map:
        df = df.groupby(group_cols, as_index=False).agg(agg_map)

    sort_cols = [c for c in ["year", "quarter", "passengers"] if c in df.columns]
    if sort_cols:
        ascending = [False] * len(sort_cols)
        df = df.sort_values(sort_cols, ascending=ascending)

    total = int(len(df))
    page = df.iloc[offset : offset + limit].copy()

    payload = {
        "data": _to_records(page),
        "total": total,
        "source": source_name,
    }
    return jsonable_encoder(payload)


@router.get("/routes/{origin}/{dest}")
async def get_route_detail(request: Request, origin: str, dest: str):
    data = get_data_service(request)
    o = origin.strip().upper()
    d = dest.strip().upper()

    route_hist = pd.DataFrame()
    if {"origin", "destination"}.issubset(data.route_features.columns):
        route_hist = data.route_features[
            (data.route_features["origin"] == o) & (data.route_features["destination"] == d)
        ].copy()

    route_hist = route_hist.sort_values(["year", "quarter"]) if not route_hist.empty else route_hist

    latest_route = route_hist.iloc[-1] if not route_hist.empty else None

    carrier_view = pd.DataFrame()
    if {"origin", "destination"}.issubset(data.market_carrier_quarter.columns):
        carrier_view = data.market_carrier_quarter[
            (data.market_carrier_quarter["origin"] == o)
            & (data.market_carrier_quarter["destination"] == d)
        ].copy()

    if carrier_view.empty and {"origin", "destination"}.issubset(data.t100_latest_routes.columns):
        carrier_view = data.t100_latest_routes[
            (data.t100_latest_routes["origin"] == o)
            & (data.t100_latest_routes["destination"] == d)
        ].copy()

    latest_carriers: list[dict[str, Any]] = []
    carrier_codes: list[str] = []
    competition_period: str | None = None
    competition_window: list[dict[str, int]] = []
    annual_carrier_count: int | None = None
    rolling_df: pd.DataFrame | None = None

    if not carrier_view.empty and {"year", "quarter"}.issubset(carrier_view.columns):
        # Build a rolling 4-quarter window ending at the latest available (year, quarter)
        # so seasonal carriers that only fly in Q3/Q4 are captured even when viewing mid-year.
        max_year = int(carrier_view["year"].max())
        max_quarter = int(carrier_view[carrier_view["year"] == max_year]["quarter"].max())

        rolling: list[tuple[int, int]] = []
        y, q = max_year, max_quarter
        for _ in range(4):
            rolling.append((y, q))
            q -= 1
            if q == 0:
                q = 4
                y -= 1
        rolling.sort()  # chronological: oldest first

        rolling_df = pd.DataFrame(rolling, columns=["year", "quarter"])
        year_data = carrier_view.merge(
            rolling_df.assign(_keep=True),
            on=["year", "quarter"],
            how="inner",
        ).drop(columns=["_keep"])

        competition_period = f"{max_year}Q{max_quarter}"
        competition_window = [{"year": ry, "quarter": rq} for ry, rq in rolling]

        if not year_data.empty and "carrier" in year_data.columns:
            # n_quarters = distinct (year, quarter) pairs that actually have data in the window
            actual_periods = set(zip(year_data["year"].astype(int), year_data["quarter"].astype(int)))
            n_quarters = len(actual_periods)

            agg_kwargs: dict[str, Any] = {}
            for col, func in [("passengers", "sum"), ("seats", "sum"), ("departures", "sum")]:
                if col in year_data.columns:
                    agg_kwargs[col] = (col, func)

            carrier_agg = (
                year_data.groupby("carrier", as_index=False).agg(**agg_kwargs)
                if agg_kwargs
                else year_data[["carrier"]].drop_duplicates().reset_index(drop=True)
            )

            if "passengers" in carrier_agg.columns:
                total_pax = float(carrier_agg["passengers"].sum())
                carrier_agg["market_share"] = np.where(total_pax > 0, carrier_agg["passengers"] / total_pax, np.nan)
            if "seats" in carrier_agg.columns:
                total_seats = float(carrier_agg["seats"].sum())
                carrier_agg["seat_share"] = np.where(total_seats > 0, carrier_agg["seats"] / total_seats, np.nan)

            # Passenger-weighted average fare per carrier across rolling window quarters
            if "fare" in year_data.columns and "passengers" in year_data.columns:
                fare_wt = (
                    year_data.assign(_pf=year_data["fare"] * year_data["passengers"])
                    .groupby("carrier")
                    .apply(lambda g: g["_pf"].sum() / g["passengers"].sum() if g["passengers"].sum() > 0 else np.nan)
                    .reset_index()
                    .rename(columns={0: "fare"})
                )
                carrier_agg = carrier_agg.merge(fare_wt, on="carrier", how="left")

            # Yield in cents per mile (fare / distance * 100)
            _route_dist: float | None = None
            if latest_route is not None and "distance" in latest_route.index:
                _dv = latest_route["distance"]
                if pd.notna(_dv) and float(_dv) > 0:
                    _route_dist = float(_dv)
            if _route_dist is not None and "fare" in carrier_agg.columns:
                carrier_agg["yield_cpm"] = carrier_agg["fare"] / _route_dist * 100

            # Load factor from T100 nonstop data (only carriers with direct service)
            tcr = data.t100_carrier_routes
            if not tcr.empty and {"year", "quarter", "origin", "destination", "carrier", "seats_t100", "passengers_t100"}.issubset(tcr.columns):
                t100_match = tcr[
                    (tcr["origin"] == o) & (tcr["destination"] == d)
                ].merge(rolling_df, on=["year", "quarter"], how="inner")
                if not t100_match.empty:
                    t100_agg = t100_match.groupby("carrier", as_index=False).agg(
                        seats_t100=("seats_t100", "sum"),
                        passengers_t100=("passengers_t100", "sum"),
                    )
                    t100_agg["load_factor"] = np.where(
                        t100_agg["seats_t100"] > 0,
                        t100_agg["passengers_t100"] / t100_agg["seats_t100"],
                        np.nan,
                    )
                    carrier_agg = carrier_agg.merge(t100_agg, on="carrier", how="left")

            # Compute seat_share from T100 seats so the table column is consistent
            # with the seat-share-over-time chart (both use T100 nonstop data).
            if "seats_t100" in carrier_agg.columns:
                total_t100_seats = carrier_agg["seats_t100"].sum()
                if total_t100_seats > 0:
                    carrier_agg["seat_share"] = np.where(
                        carrier_agg["seats_t100"].notna(),
                        carrier_agg["seats_t100"] / total_t100_seats,
                        np.nan,
                    )

            # Per-carrier list of [year, quarter] pairs present in the rolling window
            carrier_qmap: dict[str, list[list[int]]] = {}
            for carrier_code, grp in year_data.groupby("carrier"):
                pairs = sorted(set(zip(grp["year"].astype(int), grp["quarter"].astype(int))))
                carrier_qmap[str(carrier_code)] = [[ry, rq] for ry, rq in pairs]

            carrier_agg["quarters_present"] = carrier_agg["carrier"].map(
                lambda c: carrier_qmap.get(str(c), [])
            )
            carrier_agg["seasonal"] = carrier_agg["quarters_present"].apply(
                lambda qs: len(qs) < n_quarters if isinstance(qs, list) else True
            )

            if "passengers" in carrier_agg.columns:
                carrier_agg = carrier_agg.sort_values("passengers", ascending=False)

            # Build records manually to preserve the quarters_present list field
            latest_carriers = []
            for _, row in carrier_agg.iterrows():
                rec: dict[str, Any] = {}
                for col in ["carrier", "passengers", "seats", "departures", "fare", "market_share", "seat_share", "yield_cpm", "load_factor", "seats_t100", "passengers_t100"]:
                    if col in row.index:
                        val = row[col]
                        rec[col] = None if (isinstance(val, float) and np.isnan(val)) else val
                qs = row.get("quarters_present")
                rec["quarters_present"] = list(qs) if isinstance(qs, list) else []
                rec["seasonal"] = bool(row.get("seasonal", False))
                latest_carriers.append(rec)

            carrier_codes = sorted(carrier_agg["carrier"].dropna().astype(str).str.upper().unique().tolist())
            annual_carrier_count = len(carrier_codes)

    # Annotate each carrier record with human-readable name + regional brand
    _carrier_name_map: dict[str, str] = {}
    if not data.carrier_lookup.empty and {"carrier_code", "carrier_name"}.issubset(data.carrier_lookup.columns):
        _carrier_name_map = dict(zip(data.carrier_lookup["carrier_code"], data.carrier_lookup["carrier_name"]))
    for item in latest_carriers:
        code = str(item.get("carrier", "")).upper()
        item["carrier_name"] = _clean_carrier_name(_carrier_name_map.get(code))
        item["parent_brand"] = REGIONAL_PARENT_BRAND.get(code)

    # Route contribution per carrier (Q3 2025 profitability proxy)
    contribution_by_carrier: dict[str, dict[str, Any]] = {}
    rc = data.route_contribution
    if not rc.empty and {"carrier", "origin", "destination"}.issubset(rc.columns):
        rc_route = rc[
            (rc["origin"] == o) & (rc["destination"] == d)
        ]
        for _, rc_row in rc_route.iterrows():
            c_code = str(rc_row["carrier"]).upper()
            contribution_by_carrier[c_code] = {
                "est_contribution": _safe_float(rc_row.get("est_contribution")),
                "contribution_margin": _safe_float(rc_row.get("contribution_margin")),
                "est_contribution_flat": _safe_float(rc_row.get("est_contribution_flat")),
                "contribution_margin_flat": _safe_float(rc_row.get("contribution_margin_flat")),
            }
    for item in latest_carriers:
        if "carrier" in item and item["carrier"]:
            contrib = contribution_by_carrier.get(str(item["carrier"]).upper())
            if contrib:
                for k, v in contrib.items():
                    item[k] = v

    # Top aircraft model per carrier from T100 route-specific data
    aircraft_by_carrier: dict[str, str] = {}
    tar = data.t100_aircraft_routes
    if not tar.empty and {"origin", "destination", "carrier", "aircraft_type", "departures"}.issubset(tar.columns):
        tar_route = tar[
            (tar["origin"] == o) & (tar["destination"] == d)
        ]
        if not tar_route.empty and "year" in tar_route.columns and "quarter" in tar_route.columns:
            # Filter to rolling 4-quarter window
            tar_window = tar_route.merge(rolling_df, on=["year", "quarter"], how="inner") if rolling_df is not None else tar_route
            if not tar_window.empty:
                # Sum departures per carrier-aircraft across the window
                ac_agg = (
                    tar_window.groupby(["carrier", "aircraft_type"], as_index=False)
                    .agg(total_deps=("departures", "sum"))
                )
                # Pick aircraft with most departures per carrier
                for carrier_code in carrier_codes:
                    sub = ac_agg[ac_agg["carrier"] == carrier_code]
                    if not sub.empty:
                        best = sub.loc[sub["total_deps"].idxmax()]
                        ac_code = str(best["aircraft_type"])
                        # Look up human-readable name
                        ac_name = data.aircraft_type_lookup.get(ac_code, ac_code)
                        aircraft_by_carrier[carrier_code] = ac_name
    for item in latest_carriers:
        if "carrier" in item and item["carrier"]:
            item["top_aircraft"] = aircraft_by_carrier.get(str(item["carrier"]).upper())

    p7_filtered = _filter_carriers(data.p7, carrier_codes)
    financial_summary = None
    if not p7_filtered.empty and {"year", "quarter", "total_op_expense"}.issubset(p7_filtered.columns):
        grouped = (
            p7_filtered.groupby(["year", "quarter"], as_index=False)
            .agg(total_op_expense=("total_op_expense", "sum"))
            .sort_values(["year", "quarter"])
        )
        latest_fin = grouped.iloc[-1]
        financial_summary = {
            "period": _period_label(latest_fin["year"], latest_fin["quarter"]),
            "total_op_expense": float(latest_fin["total_op_expense"]),
        }

    # Seat share history per carrier over all available quarters (from T100)
    # Include ALL carriers that ever flew this route so shares sum to 100%.
    carrier_seat_share_history: list[dict[str, Any]] = []
    tcr = data.t100_carrier_routes
    if not tcr.empty and {"year", "quarter", "origin", "destination", "carrier", "seats_t100"}.issubset(tcr.columns):
        t100_route = tcr[
            (tcr["origin"] == o) & (tcr["destination"] == d)
        ].copy()
        if not t100_route.empty:
            # Total seats per quarter across all carriers on this route
            route_totals = t100_route.groupby(["year", "quarter"], as_index=False).agg(
                total_seats=("seats_t100", "sum")
            )

            carrier_seats = t100_route.groupby(["year", "quarter", "carrier"], as_index=False).agg(
                seats=("seats_t100", "sum")
            )
            carrier_seats = carrier_seats.merge(route_totals, on=["year", "quarter"], how="left")
            carrier_seats["seat_share"] = np.where(
                carrier_seats["total_seats"] > 0,
                carrier_seats["seats"] / carrier_seats["total_seats"],
                np.nan,
            )
            carrier_seats = carrier_seats.sort_values(["year", "quarter", "carrier"])
            for _, row in carrier_seats.iterrows():
                carrier_seat_share_history.append({
                    "year": int(row["year"]),
                    "quarter": int(row["quarter"]),
                    "carrier": str(row["carrier"]),
                    "seat_share": None if (isinstance(row["seat_share"], float) and np.isnan(row["seat_share"])) else float(row["seat_share"]),
                })

    # Pax share history per carrier over all available quarters (from DB1B, ×10)
    # Includes connecting itineraries — useful for smaller/connecting markets.
    carrier_pax_share_history: list[dict[str, Any]] = []
    if not carrier_view.empty and {"year", "quarter", "carrier", "passengers"}.issubset(carrier_view.columns):
        pax_by_cq = carrier_view.groupby(["year", "quarter", "carrier"], as_index=False).agg(
            passengers=("passengers", "sum")
        )
        pax_totals = pax_by_cq.groupby(["year", "quarter"], as_index=False).agg(
            total_pax=("passengers", "sum")
        )
        pax_by_cq = pax_by_cq.merge(pax_totals, on=["year", "quarter"], how="left")
        pax_by_cq["pax_share"] = np.where(
            pax_by_cq["total_pax"] > 0,
            pax_by_cq["passengers"] / pax_by_cq["total_pax"],
            np.nan,
        )
        pax_by_cq = pax_by_cq.sort_values(["year", "quarter", "carrier"])
        for _, row in pax_by_cq.iterrows():
            carrier_pax_share_history.append({
                "year": int(row["year"]),
                "quarter": int(row["quarter"]),
                "carrier": str(row["carrier"]),
                "pax_share": None if (isinstance(row["pax_share"], float) and np.isnan(row["pax_share"])) else float(row["pax_share"]),
            })

    response = {
        "origin": o,
        "dest": d,
        "latest_period": _period_label(latest_route["year"], latest_route["quarter"]) if latest_route is not None else None,
        "competition_period": competition_period,
        "competition_window": competition_window,
        "demand": {
            "passengers": _safe_float(latest_route["passengers"]) if latest_route is not None and "passengers" in latest_route else None,
            "avg_fare": _safe_float(latest_route["fare"]) if latest_route is not None and "fare" in latest_route else None,
            "distance": _safe_float(latest_route["distance"]) if latest_route is not None and "distance" in latest_route else None,
        },
        "supply": {
            "carrier_count": annual_carrier_count if annual_carrier_count is not None else (int(latest_route["carrier_count"]) if latest_route is not None and "carrier_count" in latest_route and pd.notna(latest_route["carrier_count"]) else None),
            "seats": _safe_float(latest_route["seats_t100"]) if latest_route is not None and "seats_t100" in latest_route else None,
            "passengers": _safe_float(latest_route["passengers_t100"]) if latest_route is not None and "passengers_t100" in latest_route else None,
        },
        "competition": {
            "hhi": _safe_float(latest_route["hhi"]) if latest_route is not None and "hhi" in latest_route else None,
            "carriers": latest_carriers,
        },
        "financials": financial_summary,
        "carrier_seat_share_history": carrier_seat_share_history,
        "carrier_pax_share_history": carrier_pax_share_history,
        "history": _to_records(
            route_hist[
                [
                    c
                    for c in [
                        "year",
                        "quarter",
                        "passengers",
                        "fare",
                        "distance",
                        "carrier_count",
                        "hhi",
                        "seats_t100",
                        "passengers_t100",
                    ]
                    if c in route_hist.columns
                ]
            ].tail(24)
            if not route_hist.empty
            else pd.DataFrame()
        ),
    }
    return jsonable_encoder(response)


@router.get("/routes/{origin}/{dest}/profile")
async def get_route_profile(request: Request, origin: str, dest: str):
    """Passenger-friendly route profile: flight time, distance, carriers, aircraft, fares, trends."""
    ds = get_data_service(request)
    o = origin.strip().upper()
    d = dest.strip().upper()

    coords = ds.airport_coords
    o_info = coords.get(o, {})
    d_info = coords.get(d, {})

    # Airport names from lookup
    al = ds.airports_lookup
    o_name = d_name = None
    o_city = d_city = o_state = d_state = None
    if not al.empty and "code" in al.columns:
        o_row = al[al["code"] == o]
        d_row = al[al["code"] == d]
        if not o_row.empty:
            o_name = str(o_row.iloc[0].get("airport_name", ""))
            o_city = str(o_row.iloc[0].get("city", ""))
            o_state = str(o_row.iloc[0].get("state", ""))
        if not d_row.empty:
            d_name = str(d_row.iloc[0].get("airport_name", ""))
            d_city = str(d_row.iloc[0].get("city", ""))
            d_state = str(d_row.iloc[0].get("state", ""))

    # --- Flight time & distance from T100 (latest 4Q, weighted by departures) ---
    t100 = ds.t100_carrier_routes
    block_time_min = None
    air_time_min = None
    distance_miles = None
    if not t100.empty:
        route_t100 = t100[
            ((t100["origin"] == o) & (t100["destination"] == d))
            | ((t100["origin"] == d) & (t100["destination"] == o))
        ].copy()
        if not route_t100.empty:
            # Latest 4 quarters
            qkeys = route_t100[["year", "quarter"]].drop_duplicates().sort_values(["year", "quarter"]).tail(4)
            route_ttm = route_t100.merge(qkeys, on=["year", "quarter"])

            if "distance_t100" in route_ttm.columns:
                valid_dist = route_ttm[route_ttm["distance_t100"].notna() & (route_ttm["distance_t100"] > 0)]
                if not valid_dist.empty:
                    distance_miles = float(valid_dist["distance_t100"].iloc[0])

            deps = route_ttm["departures_t100"].fillna(0)
            if deps.sum() > 0:
                if "block_time_total" in route_ttm.columns:
                    bt = route_ttm["block_time_total"].fillna(0)
                    total_bt = bt.sum()
                    total_deps = deps.sum()
                    if total_bt > 0 and total_deps > 0:
                        block_time_min = round(total_bt / total_deps)
                if "air_time_total" in route_ttm.columns:
                    at = route_ttm["air_time_total"].fillna(0)
                    total_at = at.sum()
                    total_deps = deps.sum()
                    if total_at > 0 and total_deps > 0:
                        air_time_min = round(total_at / total_deps)

    # Fallback: estimate from great-circle distance
    if distance_miles is None and o_info.get("lat") and d_info.get("lat"):
        import math
        lat1, lon1 = math.radians(o_info["lat"]), math.radians(o_info["lng"])
        lat2, lon2 = math.radians(d_info["lat"]), math.radians(d_info["lng"])
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
        distance_miles = round(3959 * 2 * math.asin(math.sqrt(a)))

    if block_time_min is None and distance_miles:
        block_time_min = round(distance_miles / 500 * 60 + 30)
        air_time_min = round(distance_miles / 500 * 60)

    # --- Carrier breakdown (latest 4Q from T100) ---
    carriers_out = []
    carrier_period = None
    if not t100.empty:
        route_t100_dir = t100[
            (t100["origin"] == o) & (t100["destination"] == d)
        ].copy()
        if not route_t100_dir.empty:
            qkeys = route_t100_dir[["year", "quarter"]].drop_duplicates().sort_values(["year", "quarter"]).tail(4)
            if not qkeys.empty:
                q_first = qkeys.iloc[0]
                q_last = qkeys.iloc[-1]
                carrier_period = f"{int(q_first['year'])} Q{int(q_first['quarter'])} – {int(q_last['year'])} Q{int(q_last['quarter'])}"
            ttm = route_t100_dir.merge(qkeys, on=["year", "quarter"])
            c_agg = ttm.groupby("carrier", as_index=False).agg(
                passengers=("passengers_t100", "sum"),
                seats=("seats_t100", "sum"),
                departures=("departures_t100", "sum"),
                block_total=("block_time_total", "sum") if "block_time_total" in ttm.columns else ("departures_t100", "size"),
                air_total=("air_time_total", "sum") if "air_time_total" in ttm.columns else ("departures_t100", "size"),
            )
            # Drop carriers with no nonstop service (codeshare/marketing-only entries)
            c_agg["departures"] = c_agg["departures"].fillna(0)
            c_agg["seats"] = c_agg["seats"].fillna(0)
            c_agg = c_agg[(c_agg["departures"] > 0) & (c_agg["seats"] > 0)].copy()
            c_agg["load_factor"] = np.where(c_agg["seats"] > 0, c_agg["passengers"] / c_agg["seats"], np.nan)
            c_agg["block_min"] = np.where(c_agg["departures"] > 0, (c_agg["block_total"] / c_agg["departures"]).round(), np.nan)
            c_agg = c_agg.sort_values("passengers", ascending=False)

            # Aircraft type per carrier
            aircraft_df = ds.t100_aircraft_routes
            acl = ds.aircraft_type_lookup  # dict: code → description
            cl = ds.carrier_lookup
            carrier_name_map = {}
            if not cl.empty and "carrier_code" in cl.columns:
                carrier_name_map = dict(zip(cl["carrier_code"], cl["carrier_name"].apply(_clean_carrier_name)))

            total_seats = c_agg["seats"].sum()
            for _, cr in c_agg.iterrows():
                cc = cr["carrier"]
                aircraft_name = None
                if not aircraft_df.empty:
                    ac_rows = aircraft_df[
                        (aircraft_df["origin"] == o)
                        & (aircraft_df["destination"] == d)
                        & (aircraft_df["carrier"] == cc)
                    ]
                    if not ac_rows.empty:
                        ac_code = str(ac_rows.sort_values("departures", ascending=False).iloc[0].get("aircraft_type", ""))
                        aircraft_name = acl.get(ac_code, ac_code) if acl else ac_code

                carriers_out.append({
                    "carrier": cc,
                    "carrier_name": carrier_name_map.get(cc) or cc,
                    "passengers": int(cr["passengers"]),
                    "seats": int(cr["seats"]),
                    "departures": int(cr["departures"]),
                    "load_factor": _safe_float(cr["load_factor"]),
                    "seat_share": _safe_float(cr["seats"] / total_seats) if total_seats > 0 else None,
                    "block_time_min": _safe_float(cr["block_min"]),
                    "aircraft": aircraft_name,
                })

    # --- Fare data from MCQ (latest 4Q) ---
    mcq = ds.market_carrier_quarter
    avg_fare = None
    fare_range = None
    fare_period = None
    if not mcq.empty and {"origin", "destination"}.issubset(mcq.columns):
        route_mcq = mcq[
            (mcq["origin"] == o) & (mcq["destination"] == d)
        ]
        if not route_mcq.empty:
            qkeys = route_mcq[["year", "quarter"]].drop_duplicates().sort_values(["year", "quarter"]).tail(4)
            if not qkeys.empty:
                qf = qkeys.iloc[0]
                ql = qkeys.iloc[-1]
                fare_period = f"{int(qf['year'])} Q{int(qf['quarter'])} – {int(ql['year'])} Q{int(ql['quarter'])}"
            ttm_mcq = route_mcq.merge(qkeys, on=["year", "quarter"])
            if "fare" in ttm_mcq.columns and "passengers" in ttm_mcq.columns:
                valid = ttm_mcq[ttm_mcq["fare"].notna() & (ttm_mcq["passengers"] > 0)]
                if not valid.empty:
                    avg_fare = float((valid["fare"] * valid["passengers"]).sum() / valid["passengers"].sum())
                    carrier_fares = valid.groupby("carrier").apply(
                        lambda g: (g["fare"] * g["passengers"]).sum() / g["passengers"].sum()
                    )
                    fare_range = {"low": round(float(carrier_fares.min())), "high": round(float(carrier_fares.max()))}

    # --- Quarterly trend (history) ---
    # Combine route_features (has fare from DB1B) with T100 for latest quarters
    history = []
    rf = ds.route_features
    hist_map: dict[tuple, dict] = {}
    if not rf.empty and {"origin", "destination"}.issubset(rf.columns):
        rh = rf[(rf["origin"] == o) & (rf["destination"] == d)].sort_values(["year", "quarter"])
        for _, row in rh.iterrows():
            key = (int(row["year"]), int(row["quarter"]))
            hist_map[key] = {
                "year": key[0],
                "quarter": key[1],
                "passengers": _safe_float(row.get("passengers")),
                "fare": _safe_float(row.get("fare")),
                "seats_t100": _safe_float(row.get("seats_t100")),
                "passengers_t100": _safe_float(row.get("passengers_t100")),
                "load_factor": _safe_float(row.get("load_factor_t100")),
            }
    # Fill in any quarters present in T100/MCQ but missing from route_features
    if not t100.empty:
        rt100 = t100[(t100["origin"] == o) & (t100["destination"] == d)]
        if not rt100.empty:
            t100_q = rt100.groupby(["year", "quarter"], as_index=False).agg(
                passengers_t100=("passengers_t100", "sum"),
                seats_t100=("seats_t100", "sum"),
                departures_t100=("departures_t100", "sum"),
            )
            t100_q["load_factor"] = np.where(
                t100_q["seats_t100"] > 0,
                t100_q["passengers_t100"] / t100_q["seats_t100"],
                np.nan,
            )
            for _, row in t100_q.iterrows():
                key = (int(row["year"]), int(row["quarter"]))
                if key not in hist_map:
                    hist_map[key] = {
                        "year": key[0],
                        "quarter": key[1],
                        "passengers": None,
                        "fare": None,
                        "seats_t100": _safe_float(row["seats_t100"]),
                        "passengers_t100": _safe_float(row["passengers_t100"]),
                        "load_factor": _safe_float(row["load_factor"]),
                    }
    # Backfill fare + pax from MCQ for quarters missing that data
    if not mcq.empty and {"origin", "destination", "fare", "passengers"}.issubset(mcq.columns):
        route_mcq_all = mcq[(mcq["origin"] == o) & (mcq["destination"] == d)]
        if not route_mcq_all.empty:
            mcq_q = route_mcq_all.groupby(["year", "quarter"], as_index=False).apply(
                lambda g: pd.Series({
                    "passengers": g["passengers"].sum(),
                    "fare": (g["fare"] * g["passengers"]).sum() / g["passengers"].sum()
                    if g["passengers"].sum() > 0 else np.nan,
                })
            )
            for _, row in mcq_q.iterrows():
                key = (int(row["year"]), int(row["quarter"]))
                if key in hist_map and hist_map[key]["fare"] is None:
                    hist_map[key]["fare"] = _safe_float(row["fare"])
                    hist_map[key]["passengers"] = _safe_float(row["passengers"])
    history = [v for _, v in sorted(hist_map.items())][-20:]

    return jsonable_encoder({
        "origin": {
            "code": o,
            "name": o_name,
            "city": o_city,
            "state": o_state,
            "latitude": o_info.get("lat"),
            "longitude": o_info.get("lng"),
        },
        "destination": {
            "code": d,
            "name": d_name,
            "city": d_city,
            "state": d_state,
            "latitude": d_info.get("lat"),
            "longitude": d_info.get("lng"),
        },
        "distance_miles": distance_miles,
        "block_time_min": block_time_min,
        "air_time_min": air_time_min,
        "avg_fare": round(avg_fare) if avg_fare else None,
        "fare_range": fare_range,
        "fare_period": fare_period,
        "carrier_period": carrier_period,
        "carriers": carriers_out,
        "history": history,
    })


@router.get("/routes/{origin}/{dest}/carrier/{carrier_code}")
async def get_carrier_route_history(request: Request, origin: str, dest: str, carrier_code: str):
    data = get_data_service(request)
    o = origin.strip().upper()
    d = dest.strip().upper()
    c = carrier_code.strip().upper()

    mcq = data.market_carrier_quarter
    needed = {"origin", "destination", "carrier", "year", "quarter"}
    if mcq.empty or not needed.issubset(mcq.columns):
        return jsonable_encoder({"origin": o, "dest": d, "carrier": c, "history": [], "distance": None})

    carrier_rows = mcq[
        (mcq["origin"] == o) & (mcq["destination"] == d) & (mcq["carrier"] == c)
    ].copy()
    if carrier_rows.empty:
        return jsonable_encoder({"origin": o, "dest": d, "carrier": c, "history": [], "distance": None})

    market_rows = mcq[(mcq["origin"] == o) & (mcq["destination"] == d)].copy()

    agg_kwargs: dict[str, Any] = {}
    for col, func in [("passengers", "sum"), ("seats", "sum"), ("departures", "sum")]:
        if col in carrier_rows.columns:
            agg_kwargs[col] = (col, func)

    carrier_ts = (
        carrier_rows.groupby(["year", "quarter"], as_index=False).agg(**agg_kwargs)
        if agg_kwargs
        else carrier_rows[["year", "quarter"]].drop_duplicates()
    )

    # Passenger-weighted fare per quarter
    if "fare" in carrier_rows.columns and "passengers" in carrier_rows.columns:
        fare_wt = (
            carrier_rows.groupby(["year", "quarter"])
            .apply(lambda g: (g["fare"] * g["passengers"]).sum() / g["passengers"].sum() if g["passengers"].sum() > 0 else np.nan)
            .reset_index()
            .rename(columns={0: "fare"})
        )
        carrier_ts = carrier_ts.merge(fare_wt, on=["year", "quarter"], how="left")

    # Per-quarter market totals: passenger base for market share + passenger-weighted market avg fare
    mkt_agg: dict[str, Any] = {}
    if "passengers" in market_rows.columns:
        mkt_agg["mkt_passengers"] = ("passengers", "sum")
    mkt_ts = market_rows.groupby(["year", "quarter"], as_index=False).agg(**mkt_agg) if mkt_agg else None
    if "fare" in market_rows.columns and "passengers" in market_rows.columns:
        mkt_fare_wt = (
            market_rows.groupby(["year", "quarter"])
            .apply(lambda g: (g["fare"] * g["passengers"]).sum() / g["passengers"].sum() if g["passengers"].sum() > 0 else np.nan)
            .reset_index()
            .rename(columns={0: "market_avg_fare"})
        )
        mkt_ts = mkt_ts.merge(mkt_fare_wt, on=["year", "quarter"], how="left") if mkt_ts is not None else mkt_fare_wt
    if mkt_ts is not None:
        carrier_ts = carrier_ts.merge(mkt_ts, on=["year", "quarter"], how="left")

    if "passengers" in carrier_ts.columns and "mkt_passengers" in carrier_ts.columns:
        carrier_ts["market_share"] = np.where(
            carrier_ts["mkt_passengers"] > 0,
            carrier_ts["passengers"] / carrier_ts["mkt_passengers"],
            np.nan,
        )

    # T100 join: departures, gauge — nonstop routes only.
    tcr = data.t100_carrier_routes
    if not tcr.empty and {"year", "quarter", "origin", "destination", "carrier", "seats_t100"}.issubset(tcr.columns):
        t100_pull = [c2 for c2 in ["year", "quarter", "seats_t100", "passengers_t100", "departures_t100"] if c2 in tcr.columns]
        t100_match = tcr[
            (tcr["origin"] == o) & (tcr["destination"] == d) & (tcr["carrier"] == c)
        ][t100_pull]
        if not t100_match.empty:
            carrier_ts = carrier_ts.merge(t100_match, on=["year", "quarter"], how="left")
            if "departures_t100" in carrier_ts.columns:
                carrier_ts["departures"] = carrier_ts["departures_t100"]
                carrier_ts["gauge"] = np.where(
                    carrier_ts["departures_t100"] > 0,
                    carrier_ts["seats_t100"] / carrier_ts["departures_t100"],
                    np.nan,
                )
                # Deps per day: departures_t100 / days in quarter
                _days_map = {1: 90, 2: 91, 3: 92, 4: 92}
                carrier_ts["deps_per_day"] = carrier_ts.apply(
                    lambda r: r["departures_t100"] / _days_map.get(int(r["quarter"]), 91)
                    if pd.notna(r["departures_t100"]) and r["departures_t100"] > 0 else np.nan,
                    axis=1,
                )
            if "seats_t100" in carrier_ts.columns and "passengers_t100" in carrier_ts.columns:
                carrier_ts["load_factor"] = np.where(
                    carrier_ts["seats_t100"] > 0,
                    carrier_ts["passengers_t100"] / carrier_ts["seats_t100"],
                    np.nan,
                )

    # Seat share: this carrier's T100 seats / route total T100 seats per quarter
    tcr = data.t100_carrier_routes
    if not tcr.empty and {"year", "quarter", "origin", "destination", "carrier", "seats_t100", "passengers_t100"}.issubset(tcr.columns):
        t100_route_all = tcr[
            (tcr["origin"] == o) & (tcr["destination"] == d)
        ]
        if not t100_route_all.empty:
            # Route total seats per quarter (all carriers)
            route_totals = t100_route_all.groupby(["year", "quarter"], as_index=False).agg(
                route_seats_t100=("seats_t100", "sum"),
            )
            # This carrier's seats per quarter
            carrier_t100 = t100_route_all[t100_route_all["carrier"] == c].groupby(
                ["year", "quarter"], as_index=False
            ).agg(carrier_seats_t100=("seats_t100", "sum"))
            seat_df = carrier_t100.merge(route_totals, on=["year", "quarter"], how="left")
            seat_df["seat_share"] = np.where(
                seat_df["route_seats_t100"] > 0,
                seat_df["carrier_seats_t100"] / seat_df["route_seats_t100"],
                np.nan,
            )
            carrier_ts = carrier_ts.merge(
                seat_df[["year", "quarter", "seat_share"]],
                on=["year", "quarter"], how="left",
            )

    # Nonstop pax from T100 (census data, available through latest T100 quarter)
    if "passengers_t100" in carrier_ts.columns:
        carrier_ts["nonstop_pax"] = carrier_ts["passengers_t100"].where(carrier_ts["passengers_t100"].notna())

    # Connecting pax from routing_summary (DB1B 10% sample → ×10)
    rs = data.routing_summary
    if not rs.empty and {"year", "quarter", "origin", "destination", "carrier", "hub", "passengers"}.issubset(rs.columns):
        rs_carrier = rs[
            (rs["origin"] == o) & (rs["destination"] == d) & (rs["carrier"] == c)
        ].copy()
        if not rs_carrier.empty:
            rs_carrier["_is_nonstop"] = rs_carrier["hub"].astype(str).str.upper() == "NONSTOP"
            conn_pax = (
                rs_carrier[~rs_carrier["_is_nonstop"]]
                .groupby(["year", "quarter"], as_index=False)
                .agg(connecting_pax=("passengers", "sum"))
            )
            conn_pax["connecting_pax"] = conn_pax["connecting_pax"] * 10
            carrier_ts = carrier_ts.merge(conn_pax, on=["year", "quarter"], how="left")

    # Route distance for yield
    distance: float | None = None
    if not data.route_features.empty and {"origin", "destination", "distance"}.issubset(data.route_features.columns):
        rf_row = data.route_features[
            (data.route_features["origin"] == o) & (data.route_features["destination"] == d)
        ]
        if not rf_row.empty:
            dv = pd.to_numeric(rf_row["distance"].iloc[0], errors="coerce")
            if pd.notna(dv) and float(dv) > 0:
                distance = float(dv)

    if distance and "fare" in carrier_ts.columns:
        carrier_ts["yield_cpm"] = carrier_ts["fare"] / distance * 100

    # Yield premium: carrier fare / market average fare per quarter
    if "fare" in carrier_ts.columns and "market_avg_fare" in carrier_ts.columns:
        carrier_ts["yield_premium"] = np.where(
            carrier_ts["market_avg_fare"] > 0,
            carrier_ts["fare"] / carrier_ts["market_avg_fare"],
            np.nan,
        )

    carrier_ts = carrier_ts.sort_values(["year", "quarter"]).reset_index(drop=True)

    # YoY deltas: shift by 4 quarters (same quarter, prior year)
    if "market_share" in carrier_ts.columns:
        carrier_ts["pax_share_yoy"] = carrier_ts["market_share"] - carrier_ts["market_share"].shift(4)
    if "seat_share" in carrier_ts.columns:
        carrier_ts["seat_share_yoy"] = carrier_ts["seat_share"] - carrier_ts["seat_share"].shift(4)
    if "yield_premium" in carrier_ts.columns:
        carrier_ts["yield_premium_yoy"] = carrier_ts["yield_premium"] - carrier_ts["yield_premium"].shift(4)

    # Growth Capture Ratio: pax_share_yoy / seat_share_yoy
    if "pax_share_yoy" in carrier_ts.columns and "seat_share_yoy" in carrier_ts.columns:
        carrier_ts["gcr"] = np.where(
            carrier_ts["seat_share_yoy"].abs() > 0.001,
            carrier_ts["pax_share_yoy"] / carrier_ts["seat_share_yoy"],
            np.nan,
        )

    # Growth Health Category per quarter
    if "pax_share_yoy" in carrier_ts.columns and "yield_premium_yoy" in carrier_ts.columns:
        labels = []
        for _, row in carrier_ts.iterrows():
            psy = row.get("pax_share_yoy")
            ypy = row.get("yield_premium_yoy")
            if psy is None or ypy is None or (isinstance(psy, float) and np.isnan(psy)) or (isinstance(ypy, float) and np.isnan(ypy)):
                labels.append(None)
                continue
            if psy <= 0:
                labels.append("Declining")
            elif ypy > 0:
                # Check for Fragile Growth: any competitor LF > 90% on this route
                yr, qt = int(row["year"]), int(row["quarter"])
                fragile = False
                if not tcr.empty and {"year", "quarter", "origin", "destination", "carrier", "seats_t100", "passengers_t100"}.issubset(tcr.columns):
                    comp = tcr[
                        (tcr["origin"] == o) & (tcr["destination"] == d)
                        & (tcr["year"] == yr) & (tcr["quarter"] == qt)
                        & (tcr["carrier"] != c)
                    ]
                    if not comp.empty:
                        comp_agg = comp.groupby("carrier", as_index=False).agg(
                            s=("seats_t100", "sum"), p=("passengers_t100", "sum")
                        )
                        comp_agg["lf"] = np.where(comp_agg["s"] > 0, comp_agg["p"] / comp_agg["s"], 0)
                        if (comp_agg["lf"] > 0.90).any():
                            fragile = True
                labels.append("Fragile Growth" if fragile else "True Growth")
            else:
                labels.append("Bought Growth")
        carrier_ts["growth_health"] = labels

    # Build growth_summary from latest non-null values
    growth_summary: dict[str, Any] = {}
    for col, key in [("gcr", "latest_gcr"), ("yield_premium", "latest_yield_premium"), ("growth_health", "latest_growth_health")]:
        if col in carrier_ts.columns:
            valid = carrier_ts[carrier_ts[col].notna() & (carrier_ts[col] != np.nan)] if col != "growth_health" else carrier_ts[carrier_ts[col].notna()]
            if not valid.empty:
                val = valid.iloc[-1][col]
                if isinstance(val, float) and np.isnan(val):
                    growth_summary[key] = None
                else:
                    growth_summary[key] = _safe_float(val) if isinstance(val, (int, float, np.floating, np.integer)) else val

    if "latest_gcr" in growth_summary and growth_summary["latest_gcr"] is not None:
        growth_summary["latest_gcr_label"] = "Sustainable Growth" if growth_summary["latest_gcr"] > 1.0 else "Dilutive Growth"

    # Competitor spill risk: any competitor LF > 90% in latest quarter
    spill_risk = False
    if not carrier_ts.empty and not tcr.empty and {"year", "quarter", "origin", "destination", "carrier", "seats_t100", "passengers_t100"}.issubset(tcr.columns):
        last_row = carrier_ts.iloc[-1]
        lr_yr, lr_qt = int(last_row["year"]), int(last_row["quarter"])
        comp_latest = tcr[
            (tcr["origin"] == o) & (tcr["destination"] == d)
            & (tcr["year"] == lr_yr) & (tcr["quarter"] == lr_qt)
            & (tcr["carrier"] != c)
        ]
        if not comp_latest.empty:
            cl_agg = comp_latest.groupby("carrier", as_index=False).agg(
                s=("seats_t100", "sum"), p=("passengers_t100", "sum")
            )
            cl_agg["lf"] = np.where(cl_agg["s"] > 0, cl_agg["p"] / cl_agg["s"], 0)
            spill_risk = bool((cl_agg["lf"] > 0.90).any())
    growth_summary["competitor_spill_risk"] = spill_risk

    # Route contribution (Q3 2025 only, DB1C-based profitability proxy)
    rc = data.route_contribution
    contribution_summary: dict[str, Any] | None = None
    if not rc.empty and {"carrier", "origin", "destination"}.issubset(rc.columns):
        rc_match = rc[
            (rc["carrier"] == c) & (rc["origin"] == o) & (rc["destination"] == d)
        ]
        if not rc_match.empty:
            rc_row = rc_match.iloc[0]
            contribution_summary = {
                "prorated_base_revenue": _safe_float(rc_row.get("prorated_base_revenue")),
                "prorated_gross_revenue": _safe_float(rc_row.get("prorated_gross_revenue")),
                "est_cost": _safe_float(rc_row.get("est_cost")),
                "est_cost_flat": _safe_float(rc_row.get("est_cost_flat")),
                "est_contribution": _safe_float(rc_row.get("est_contribution")),
                "contribution_margin": _safe_float(rc_row.get("contribution_margin")),
                "est_contribution_flat": _safe_float(rc_row.get("est_contribution_flat")),
                "contribution_margin_flat": _safe_float(rc_row.get("contribution_margin_flat")),
                "casm": _safe_float(rc_row.get("casm")),
                "adj_casm": _safe_float(rc_row.get("adj_casm")),
                "route_asm": _safe_float(rc_row.get("route_asm")),
                "route_distance": _safe_float(rc_row.get("route_distance")),
                "avg_stage_length": _safe_float(rc_row.get("avg_stage_length")),
                "segment_pax": _safe_float(rc_row.get("segment_pax")),
            }

            # Inject contribution fields into Q3 2025 history rows
            q3_mask = (carrier_ts["year"] == 2025) & (carrier_ts["quarter"] == 3)
            if q3_mask.any():
                for fld in ["est_contribution", "contribution_margin",
                            "est_contribution_flat", "contribution_margin_flat"]:
                    carrier_ts.loc[q3_mask, fld] = _safe_float(rc_row.get(fld))

    keep_cols = [
        col for col in
        ["year", "quarter", "passengers", "fare", "market_avg_fare", "market_share",
         "departures", "gauge", "yield_cpm", "seat_share", "gcr", "yield_premium", "growth_health",
         "nonstop_pax", "connecting_pax", "load_factor", "deps_per_day",
         "est_contribution", "contribution_margin",
         "est_contribution_flat", "contribution_margin_flat"]
        if col in carrier_ts.columns
    ]
    return jsonable_encoder({
        "origin": o,
        "dest": d,
        "carrier": c,
        "distance": distance,
        "growth_summary": growth_summary,
        "contribution_summary": contribution_summary,
        "history": _to_records(carrier_ts[keep_cols]),
    })


@router.get("/routes/{origin}/{dest}/connections")
async def get_route_connections(request: Request, origin: str, dest: str, carrier: str | None = None):
    """Connection routing breakdown: nonstop vs connecting traffic, hub analysis."""
    data = get_data_service(request)
    o = origin.strip().upper()
    d = dest.strip().upper()
    c = carrier.strip().upper() if carrier else None

    rs = data.routing_summary
    if rs.empty or not {"year", "quarter", "origin", "destination", "carrier", "hub", "passengers"}.issubset(rs.columns):
        return jsonable_encoder({
            "origin": o, "dest": d,
            "overview": None, "hubs": [], "carrier_routing": [], "time_series": [],
        })

    # Both directions for bidirectional market
    route_data = rs[
        ((rs["origin"] == o) & (rs["destination"] == d))
        | ((rs["origin"] == d) & (rs["destination"] == o))
    ].copy()

    # Optional carrier filter
    if c:
        route_data = route_data[route_data["carrier"] == c]

    if route_data.empty:
        return jsonable_encoder({
            "origin": o, "dest": d,
            "overview": None, "hubs": [], "carrier_routing": [], "time_series": [],
        })

    # --- Rolling 4-quarter window (same pattern as get_route_detail) ---
    max_year = int(route_data["year"].max())
    max_quarter = int(route_data[route_data["year"] == max_year]["quarter"].max())

    rolling: list[tuple[int, int]] = []
    y, q = max_year, max_quarter
    for _ in range(4):
        rolling.append((y, q))
        q -= 1
        if q == 0:
            q = 4
            y -= 1
    rolling.sort()

    rolling_df = pd.DataFrame(rolling, columns=["year", "quarter"])
    window_data = route_data.merge(rolling_df, on=["year", "quarter"], how="inner")

    # All passengers ×10 (DB1B is 10% sample)
    SCALE = 10

    # --- Overview ---
    nonstop_pax = int(window_data[window_data["hub"] == "NONSTOP"]["passengers"].sum()) * SCALE
    connecting_pax = int(window_data[window_data["hub"] != "NONSTOP"]["passengers"].sum()) * SCALE
    total_pax = nonstop_pax + connecting_pax

    overview = {
        "nonstop_pax": nonstop_pax,
        "connecting_pax": connecting_pax,
        "total_pax": total_pax,
        "nonstop_share": round(nonstop_pax / total_pax, 3) if total_pax > 0 else None,
    }

    # --- Top connection hubs ---
    connecting = window_data[
        ~window_data["hub"].isin(["NONSTOP", "MULTI"])
    ]
    hub_agg = (
        connecting.groupby("hub", as_index=False)
        .agg(passengers=("passengers", "sum"))
    )
    hub_agg["passengers"] = hub_agg["passengers"] * SCALE
    total_conn = hub_agg["passengers"].sum()
    hub_agg["share"] = np.where(total_conn > 0, hub_agg["passengers"] / total_conn, 0)
    hub_agg = hub_agg.sort_values("passengers", ascending=False)

    hubs = []
    for _, row in hub_agg.head(15).iterrows():
        hub_code = str(row["hub"])
        hub_carriers = (
            connecting[connecting["hub"] == hub_code]
            .groupby("carrier", as_index=False)
            .agg(passengers=("passengers", "sum"))
        )
        hub_carriers["passengers"] = hub_carriers["passengers"] * SCALE
        hub_carriers = hub_carriers.sort_values("passengers", ascending=False)
        top_carriers = [
            {"carrier": str(r["carrier"]), "passengers": int(r["passengers"])}
            for _, r in hub_carriers.head(3).iterrows()
        ]
        hubs.append({
            "hub": hub_code,
            "passengers": int(row["passengers"]),
            "share": round(float(row["share"]), 3),
            "top_carriers": top_carriers,
        })

    # --- Carrier routing breakdown ---
    carrier_agg_ns = (
        window_data[window_data["hub"] == "NONSTOP"]
        .groupby("carrier", as_index=False)
        .agg(nonstop_pax=("passengers", "sum"))
    )
    carrier_agg_conn = (
        window_data[window_data["hub"] != "NONSTOP"]
        .groupby("carrier", as_index=False)
        .agg(connecting_pax=("passengers", "sum"))
    )
    all_carriers = sorted(window_data["carrier"].unique())
    carrier_routing = pd.DataFrame({"carrier": all_carriers})
    carrier_routing = carrier_routing.merge(carrier_agg_ns, on="carrier", how="left")
    carrier_routing = carrier_routing.merge(carrier_agg_conn, on="carrier", how="left")
    carrier_routing["nonstop_pax"] = carrier_routing["nonstop_pax"].fillna(0).astype(int) * SCALE
    carrier_routing["connecting_pax"] = carrier_routing["connecting_pax"].fillna(0).astype(int) * SCALE
    carrier_routing["total"] = carrier_routing["nonstop_pax"] + carrier_routing["connecting_pax"]
    carrier_routing["nonstop_share"] = np.where(
        carrier_routing["total"] > 0,
        carrier_routing["nonstop_pax"] / carrier_routing["total"],
        None,
    )
    carrier_routing = carrier_routing.sort_values("total", ascending=False)

    carrier_routing_list = []
    for _, row in carrier_routing.iterrows():
        c_code = str(row["carrier"])
        # Top hubs for this carrier's connecting traffic
        c_conn = connecting[connecting["carrier"] == c_code]
        c_hubs = (
            c_conn.groupby("hub", as_index=False)
            .agg(passengers=("passengers", "sum"))
        )
        c_hubs["passengers"] = c_hubs["passengers"] * SCALE
        c_hubs = c_hubs.sort_values("passengers", ascending=False)
        top_hubs = [
            {"hub": str(r["hub"]), "passengers": int(r["passengers"])}
            for _, r in c_hubs.head(3).iterrows()
        ]
        carrier_routing_list.append({
            "carrier": c_code,
            "nonstop_pax": int(row["nonstop_pax"]),
            "connecting_pax": int(row["connecting_pax"]),
            "nonstop_share": round(float(row["nonstop_share"]), 3) if pd.notna(row["nonstop_share"]) else None,
            "top_hubs": top_hubs,
        })

    # --- Time series (full history, not just rolling window) ---
    ts_ns = (
        route_data[route_data["hub"] == "NONSTOP"]
        .groupby(["year", "quarter"], as_index=False)
        .agg(nonstop_pax=("passengers", "sum"))
    )
    ts_conn = (
        route_data[route_data["hub"] != "NONSTOP"]
        .groupby(["year", "quarter"], as_index=False)
        .agg(connecting_pax=("passengers", "sum"))
    )
    ts = ts_ns.merge(ts_conn, on=["year", "quarter"], how="outer").fillna(0)
    ts["nonstop_pax"] = ts["nonstop_pax"].astype(int) * SCALE
    ts["connecting_pax"] = ts["connecting_pax"].astype(int) * SCALE
    ts["total"] = ts["nonstop_pax"] + ts["connecting_pax"]
    ts["nonstop_share"] = np.where(ts["total"] > 0, ts["nonstop_pax"] / ts["total"], None)
    ts = ts.sort_values(["year", "quarter"])

    time_series = []
    for _, row in ts.iterrows():
        time_series.append({
            "year": int(row["year"]),
            "quarter": int(row["quarter"]),
            "nonstop_pax": int(row["nonstop_pax"]),
            "connecting_pax": int(row["connecting_pax"]),
            "nonstop_share": round(float(row["nonstop_share"]), 3) if pd.notna(row["nonstop_share"]) else None,
        })

    # Window label for the UI (e.g. "2024 Q3 – 2025 Q2")
    win_start = rolling[0]
    win_end = rolling[-1]
    window_label = f"{win_start[0]} Q{win_start[1]} – {win_end[0]} Q{win_end[1]}"

    return jsonable_encoder({
        "origin": o,
        "dest": d,
        "window": window_label,
        "overview": overview,
        "hubs": hubs,
        "carrier_routing": carrier_routing_list,
        "time_series": time_series,
    })


_VALID_SORT_COLS = {
    "passengers", "passenger_growth_yoy", "passenger_growth_total",
    "passenger_growth_qoq", "fare", "hhi", "distance", "carrier_count",
}


def _aggregate_to_pairs(df: pd.DataFrame) -> pd.DataFrame:
    """Combine directional segments into bidirectional market pairs.

    Creates a normalized pair key (alphabetical), aggregates passengers/fare/
    distance/carrier_count/HHI, and tracks the dominant (higher-traffic) direction.
    """
    if df.empty or not {"origin", "destination", "passengers"}.issubset(df.columns):
        return df

    df = df.copy()

    # Normalized pair key — alphabetical
    df["airport_1"] = df[["origin", "destination"]].min(axis=1)
    df["airport_2"] = df[["origin", "destination"]].max(axis=1)

    # Track dominant direction (higher passengers) for detail card navigation
    dom = (
        df.sort_values("passengers", ascending=False)
        .drop_duplicates(subset=["airport_1", "airport_2"], keep="first")
        [["airport_1", "airport_2", "origin", "destination"]]
        .rename(columns={"origin": "dominant_origin", "destination": "dominant_destination"})
    )

    agg_map: dict[str, Any] = {
        "passengers": ("passengers", "sum"),
    }
    if "fare" in df.columns:
        # Passenger-weighted average fare
        df["_fare_wt"] = df["fare"] * df["passengers"]
        agg_map["_fare_wt"] = ("_fare_wt", "sum")
        agg_map["_fare_pax"] = ("passengers", "sum")
    if "distance" in df.columns:
        agg_map["distance"] = ("distance", "max")
    if "carrier_count" in df.columns:
        agg_map["carrier_count"] = ("carrier_count", "max")
    if "hhi" in df.columns:
        # Passenger-weighted average HHI (close approximation)
        df["_hhi_wt"] = df["hhi"] * df["passengers"]
        agg_map["_hhi_wt"] = ("_hhi_wt", "sum")
    if "passenger_growth_yoy" in df.columns:
        # Passenger-weighted average growth
        valid = df["passenger_growth_yoy"].notna()
        df.loc[valid, "_yoy_wt"] = df.loc[valid, "passenger_growth_yoy"] * df.loc[valid, "passengers"]
        df.loc[~valid, "_yoy_wt"] = np.nan
        agg_map["_yoy_wt"] = ("_yoy_wt", "sum")
        agg_map["_yoy_pax"] = ("passengers", "sum")
    if "passenger_growth_total" in df.columns:
        valid = df["passenger_growth_total"].notna()
        df.loc[valid, "_total_wt"] = df.loc[valid, "passenger_growth_total"] * df.loc[valid, "passengers"]
        df.loc[~valid, "_total_wt"] = np.nan
        agg_map["_total_wt"] = ("_total_wt", "sum")

    # Preserve cluster from dominant direction
    cluster_cols = [c for c in ["cluster_id", "cluster_label"] if c in df.columns]

    paired = df.groupby(["airport_1", "airport_2"], as_index=False).agg(**agg_map)

    # Compute weighted fare
    if "_fare_wt" in paired.columns:
        paired["fare"] = np.where(
            paired["_fare_pax"] > 0, paired["_fare_wt"] / paired["_fare_pax"], np.nan
        )
        paired.drop(columns=["_fare_wt", "_fare_pax"], inplace=True, errors="ignore")

    # Compute weighted HHI
    if "_hhi_wt" in paired.columns:
        paired["hhi"] = np.where(
            paired["passengers"] > 0, paired["_hhi_wt"] / paired["passengers"], np.nan
        )
        paired.drop(columns=["_hhi_wt"], inplace=True, errors="ignore")

    # Compute weighted YoY growth
    if "_yoy_wt" in paired.columns:
        paired["passenger_growth_yoy"] = np.where(
            paired["_yoy_pax"] > 0, paired["_yoy_wt"] / paired["_yoy_pax"], np.nan
        )
        paired.drop(columns=["_yoy_wt", "_yoy_pax"], inplace=True, errors="ignore")

    # Compute weighted total growth
    if "_total_wt" in paired.columns:
        paired["passenger_growth_total"] = np.where(
            paired["passengers"] > 0, paired["_total_wt"] / paired["passengers"], np.nan
        )
        paired.drop(columns=["_total_wt"], inplace=True, errors="ignore")

    # Join dominant direction + cluster info
    paired = paired.merge(dom, on=["airport_1", "airport_2"], how="left")
    if cluster_cols:
        cluster_from_dom = (
            df.sort_values("passengers", ascending=False)
            .drop_duplicates(subset=["airport_1", "airport_2"], keep="first")
            [["airport_1", "airport_2"] + cluster_cols]
        )
        paired = paired.merge(cluster_from_dom, on=["airport_1", "airport_2"], how="left")

    # Map back to origin/destination for consistent API shape
    paired["origin"] = paired["airport_1"]
    paired["destination"] = paired["airport_2"]
    paired["is_pair"] = True

    paired.drop(columns=["airport_1", "airport_2"], inplace=True)

    return paired


def _build_all_years_markets(data: DataService) -> pd.DataFrame:
    """Build per-route aggregated stats across ALL years from route_features.

    Sums passengers across all quarters/years instead of using market_clusters
    (which stores quarterly averages).
    """
    rf = data.route_features
    needed = {"origin", "destination", "year", "quarter", "passengers"}
    if rf.empty or not needed.issubset(rf.columns):
        return data.market_clusters.copy()

    agg_map: dict[str, Any] = {
        "passengers": ("passengers", "sum"),
    }
    for col, func in [("fare", "mean"), ("distance", "median"), ("hhi", "mean")]:
        if col in rf.columns:
            agg_map[col] = (col, func)
    if "carrier_count" in rf.columns:
        agg_map["carrier_count"] = ("carrier_count", "mean")

    df = rf.groupby(["origin", "destination"], as_index=False).agg(**agg_map)

    if "carrier_count" in df.columns:
        df["carrier_count"] = df["carrier_count"].round().astype(int)

    # Join cluster info + YoY growth from market_clusters
    mc = data.market_clusters
    if not mc.empty and {"origin", "destination"}.issubset(mc.columns):
        join_cols = ["origin", "destination"]
        extras = [c for c in ["cluster_id", "cluster_label", "passenger_growth_yoy"] if c in mc.columns]
        if extras:
            cluster_cols = mc[join_cols + extras].drop_duplicates(subset=join_cols)
            df = df.merge(cluster_cols, on=join_cols, how="left")

    if "passenger_growth_yoy" not in df.columns:
        df["passenger_growth_yoy"] = np.nan

    return df


def _build_year_markets(data: DataService, year: int) -> pd.DataFrame:
    """Build per-route aggregated stats for a specific year from route_features.

    Computes YoY growth (vs same quarters in prior year) and total growth
    (vs earliest available year, typically 2022).
    """
    rf = data.route_features
    needed = {"origin", "destination", "year", "quarter", "passengers"}
    if rf.empty or not needed.issubset(rf.columns):
        return pd.DataFrame()

    # Aggregate selected year by route
    yr_df = rf[rf["year"] == year].copy()
    if yr_df.empty:
        return pd.DataFrame()

    agg_map: dict[str, Any] = {
        "passengers": ("passengers", "sum"),
        "carrier_count": ("carrier_count", "mean") if "carrier_count" in yr_df.columns else ("passengers", "size"),
    }
    for col, func in [("fare", "mean"), ("distance", "median"), ("hhi", "mean")]:
        if col in yr_df.columns:
            agg_map[col] = (col, func)

    df = yr_df.groupby(["origin", "destination"], as_index=False).agg(**agg_map)

    if "carrier_count" in df.columns:
        df["carrier_count"] = df["carrier_count"].round().astype(int)

    # YoY growth: compare to same quarters in prior year
    prior_df = rf[rf["year"] == year - 1].copy()
    if not prior_df.empty:
        # Only compare quarters that exist in both years
        yr_quarters = set(yr_df["quarter"].unique())
        prior_df = prior_df[prior_df["quarter"].isin(yr_quarters)]

        if not prior_df.empty:
            prior_agg = prior_df.groupby(["origin", "destination"], as_index=False).agg(
                prior_passengers=("passengers", "sum")
            )
            df = df.merge(prior_agg, on=["origin", "destination"], how="left")
            df["passenger_growth_yoy"] = np.where(
                df["prior_passengers"].notna() & (df["prior_passengers"] > 0),
                (df["passengers"] - df["prior_passengers"]) / df["prior_passengers"],
                np.nan,
            )
            df.drop(columns=["prior_passengers"], inplace=True)

    if "passenger_growth_yoy" not in df.columns:
        df["passenger_growth_yoy"] = np.nan

    # Total growth: compare selected year to earliest available year
    all_years = sorted(rf["year"].unique())
    earliest = int(all_years[0]) if len(all_years) > 0 else year
    if earliest != year:
        # Match same quarters in earliest year as exist in selected year
        yr_quarters = set(yr_df["quarter"].unique())
        earliest_df = rf[(rf["year"] == earliest) & (rf["quarter"].isin(yr_quarters))].copy()
        if not earliest_df.empty:
            earliest_agg = earliest_df.groupby(["origin", "destination"], as_index=False).agg(
                earliest_passengers=("passengers", "sum")
            )
            df = df.merge(earliest_agg, on=["origin", "destination"], how="left")
            df["passenger_growth_total"] = np.where(
                df["earliest_passengers"].notna() & (df["earliest_passengers"] > 0),
                (df["passengers"] - df["earliest_passengers"]) / df["earliest_passengers"],
                np.nan,
            )
            df.drop(columns=["earliest_passengers"], inplace=True)

    if "passenger_growth_total" not in df.columns:
        df["passenger_growth_total"] = np.nan

    # Join cluster info from market_clusters
    mc = data.market_clusters
    if not mc.empty and {"origin", "destination", "cluster_id", "cluster_label"}.issubset(mc.columns):
        cluster_cols = mc[["origin", "destination", "cluster_id", "cluster_label"]].drop_duplicates(
            subset=["origin", "destination"]
        )
        df = df.merge(cluster_cols, on=["origin", "destination"], how="left")

    return df


@router.get("/markets/search")
async def search_markets(
    request: Request,
    q: str | None = None,
    cluster_id: int | None = None,
    cluster_label: str | None = None,
    min_passengers: float | None = Query(default=None, ge=0),
    max_hhi: float | None = Query(default=None, ge=0),
    year: int | None = None,
    group_by_pair: bool = Query(default=False),
    sort_by: str = Query(default="passengers"),
    sort_dir: str = Query(default="desc"),
    limit: int = Query(default=100, ge=1, le=2000),
    offset: int = Query(default=0, ge=0),
):
    data = get_data_service(request)

    if year is not None:
        df = _build_year_markets(data, year)
    else:
        df = _build_all_years_markets(data)

    if df.empty:
        return {"data": [], "total": 0}

    if q and {"origin", "destination"}.issubset(df.columns):
        needle = q.strip().upper()
        df = df[
            df["origin"].astype(str).str.upper().str.contains(needle)
            | df["destination"].astype(str).str.upper().str.contains(needle)
        ]

    if cluster_id is not None and "cluster_id" in df.columns:
        df = df[df["cluster_id"] == cluster_id]

    if cluster_label and "cluster_label" in df.columns:
        df = df[df["cluster_label"].astype(str).str.lower() == cluster_label.strip().lower()]

    # Aggregate to bidirectional pairs before passenger/HHI filters
    if group_by_pair:
        df = _aggregate_to_pairs(df)

    if min_passengers is not None and "passengers" in df.columns:
        df = df[df["passengers"] >= min_passengers]

    if max_hhi is not None and "hhi" in df.columns:
        df = df[df["hhi"] <= max_hhi]

    sort_col = sort_by if sort_by in _VALID_SORT_COLS and sort_by in df.columns else "passengers"
    ascending = sort_dir.lower() == "asc"
    if sort_col in df.columns:
        df = df.sort_values(sort_col, ascending=ascending, na_position="last" if not ascending else "first")
    elif "passengers" in df.columns:
        df = df.sort_values("passengers", ascending=False)

    total = int(len(df))
    page = df.iloc[offset : offset + limit].copy()

    return jsonable_encoder({"data": _to_records(page), "total": total})


@router.get("/markets/quarterly-compare")
async def quarterly_compare(
    request: Request,
    quarter: int = Query(..., ge=1, le=4),
    q: str | None = None,
    min_passengers: float | None = Query(default=None, ge=0),
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
):
    data = get_data_service(request)
    mcq = data.market_carrier_quarter
    needed = {"year", "quarter", "origin", "destination", "carrier", "passengers", "fare"}
    if mcq.empty or not needed.issubset(mcq.columns):
        return jsonable_encoder({"quarter": quarter, "years": [], "data": [], "total": 0})

    df = mcq[mcq["quarter"] == quarter].copy()

    if q:
        needle = q.strip().upper()
        df = df[
            df["origin"].astype(str).str.upper().str.contains(needle)
            | df["destination"].astype(str).str.upper().str.contains(needle)
        ]

    if df.empty:
        return jsonable_encoder({"quarter": quarter, "years": [], "data": [], "total": 0})

    # Aggregate by (year, origin, destination)
    agg_map: dict[str, Any] = {
        "passengers": ("passengers", "sum"),
        "fare": ("fare", "mean"),
        "carrier_count": ("carrier", "nunique"),
    }
    if "distance" in df.columns:
        agg_map["distance"] = ("distance", "median")

    agg = df.groupby(["year", "origin", "destination"], as_index=False).agg(**agg_map)
    years = sorted(int(y) for y in agg["year"].unique())

    # Build wide format: one row per O-D pair
    od = agg[["origin", "destination"]].drop_duplicates().reset_index(drop=True)

    for y in years:
        yd = agg[agg["year"] == y][["origin", "destination", "passengers", "fare", "carrier_count"]].copy()
        yd = yd.rename(columns={
            "passengers": f"pax_{y}",
            "fare": f"fare_{y}",
            "carrier_count": f"carriers_{y}",
        })
        od = od.merge(yd, on=["origin", "destination"], how="left")

    # Distance: median across all years (should be constant)
    if "distance" in agg.columns:
        dist = agg.groupby(["origin", "destination"], as_index=False).agg(distance=("distance", "median"))
        od = od.merge(dist, on=["origin", "destination"], how="left")

    # YoY growth between consecutive years
    for i in range(len(years) - 1):
        y1, y2 = years[i], years[i + 1]
        col = f"yoy_{y1}_{y2}"
        p1 = od[f"pax_{y1}"]
        p2 = od[f"pax_{y2}"]
        od[col] = np.where(
            p1.notna() & (p1 > 0) & p2.notna(),
            (p2 - p1) / p1,
            np.nan,
        )

    # Min passengers filter: use the latest year's data, fall back to any year
    latest_year = max(years) if years else None
    if min_passengers is not None and latest_year is not None:
        pax_col = f"pax_{latest_year}"
        if pax_col in od.columns:
            od = od[od[pax_col].fillna(0) >= min_passengers]

    # Sort by latest year passengers descending
    if latest_year:
        sort_col = f"pax_{latest_year}"
        if sort_col in od.columns:
            od = od.sort_values(sort_col, ascending=False, na_position="last")

    total = int(len(od))
    page = od.iloc[offset: offset + limit].copy()
    return jsonable_encoder({"quarter": quarter, "years": years, "data": _to_records(page), "total": total})


@router.get("/markets/clusters")
async def get_market_clusters(
    request: Request,
    cluster_label: str | None = None,
    limit: int = Query(default=200, ge=1, le=5000),
    offset: int = Query(default=0, ge=0),
):
    data = get_data_service(request)
    df = data.market_clusters.copy()

    if df.empty:
        return {"clusters": [], "distribution": [], "total": 0}

    if cluster_label:
        df = df[df["cluster_label"].astype(str).str.lower() == cluster_label.strip().lower()]

    if {"cluster_id", "cluster_label"}.issubset(df.columns):
        distribution = (
            df.groupby(["cluster_id", "cluster_label"], as_index=False)
            .size()
            .rename(columns={"size": "market_count"})
            .sort_values("market_count", ascending=False)
        )
    else:
        distribution = pd.DataFrame(columns=["cluster_id", "cluster_label", "market_count"])

    total = int(len(df))
    page = df.iloc[offset : offset + limit].copy()

    payload = {
        "clusters": _to_records(page),
        "distribution": _to_records(distribution),
        "total": total,
    }
    return jsonable_encoder(payload)


@router.get("/markets/cluster-profiles")
async def get_cluster_profiles(request: Request):
    data = get_data_service(request)
    df = data.cluster_profiles.copy()
    if df.empty:
        return {"profiles": []}
    cols = [c for c in [
        "cluster_id", "cluster_label", "passengers", "fare", "distance",
        "carrier_count", "hhi", "passenger_growth_qoq",
    ] if c in df.columns]
    return jsonable_encoder({"profiles": _to_records(df[cols].sort_values("cluster_id"))})


@router.get("/markets/airline-summary")
async def get_airline_summary(
    request: Request,
    carrier: str | None = None,
    cluster_id: int | None = None,
    year: int | None = None,
    quarter: int | None = Query(default=None, ge=1, le=4),
):
    data = get_data_service(request)
    mcq = data.market_carrier_quarter.copy()
    clusters = data.market_clusters.copy()

    if mcq.empty:
        return {"airlines": []}

    if year is not None and "year" in mcq.columns:
        mcq = mcq[mcq["year"] == year]
    if quarter is not None and "quarter" in mcq.columns:
        mcq = mcq[mcq["quarter"] == quarter]
    if carrier and "carrier" in mcq.columns:
        mcq = mcq[mcq["carrier"] == carrier.strip().upper()]

    # Join cluster info onto carrier-quarter data
    if not clusters.empty and {"origin", "destination", "cluster_id", "cluster_label"}.issubset(clusters.columns):
        mcq = mcq.merge(
            clusters[["origin", "destination", "cluster_id", "cluster_label"]],
            on=["origin", "destination"],
            how="left",
        )

    if cluster_id is not None and "cluster_id" in mcq.columns:
        mcq = mcq[mcq["cluster_id"] == cluster_id]

    if mcq.empty:
        return {"airlines": []}

    # Per-carrier aggregation
    agg = mcq.groupby("carrier", as_index=False).agg(
        total_passengers=("passengers", "sum"),
        total_markets=("origin", "nunique"),
        avg_fare=("fare", "mean"),
        avg_distance=("distance", "mean"),
    )

    # Cluster breakdown per carrier
    if "cluster_id" in mcq.columns:
        breakdown = (
            mcq.groupby(["carrier", "cluster_id"], as_index=False)
            .agg(cluster_passengers=("passengers", "sum"))
        )
        pivot = breakdown.pivot_table(
            index="carrier", columns="cluster_id",
            values="cluster_passengers", fill_value=0,
        ).reset_index()
        pivot.columns = ["carrier"] + [f"cluster_{int(c)}_pax" for c in pivot.columns[1:]]
        agg = agg.merge(pivot, on="carrier", how="left")

    # Join carrier names
    if not data.carrier_lookup.empty:
        agg = agg.merge(
            data.carrier_lookup[["carrier_code", "carrier_name"]],
            left_on="carrier",
            right_on="carrier_code",
            how="left",
        ).drop(columns=["carrier_code"], errors="ignore")

    agg = agg.sort_values("total_passengers", ascending=False)

    return jsonable_encoder({"airlines": _to_records(agg)})


@router.get("/demand/predict")
async def predict_demand(
    request: Request,
    origin: str = Query(...),
    dest: str = Query(...),
    distance: float = Query(..., gt=0),
    population_origin: float = Query(default=500000, ge=0),
    population_dest: float = Query(default=500000, ge=0),
    income_origin: float = Query(default=50000, ge=0),
    income_dest: float = Query(default=50000, ge=0),
):
    models = get_model_service(request)
    model = models.models.get("demand_regression")

    features = pd.DataFrame(
        [
            {
                "distance": distance,
                "population_origin": population_origin,
                "population_dest": population_dest,
                "income_origin": income_origin,
                "income_dest": income_dest,
            }
        ]
    )

    if model is None:
        gravity = (population_origin * population_dest) / max(distance, 1.0)
        pred = max(gravity / 5_000_000.0, 0.0)
        source = "heuristic"
    else:
        pred = float(model.predict(features)[0])
        pred = max(pred, 0.0)
        source = "ml_model"

    payload = {
        "origin": origin.strip().upper(),
        "dest": dest.strip().upper(),
        "predicted_passengers_quarterly": round(pred, 2),
        "source": source,
    }
    return jsonable_encoder(payload)


@router.get("/fleet/recommend")
async def recommend_fleet(
    request: Request,
    distance: float = Query(..., gt=0),
    daily_demand: float = Query(..., ge=0),
):
    models = get_model_service(request)
    model = models.models.get("fleet_assignment")

    if model is None:
        if distance < 500 and daily_demand < 100:
            recommendation = "Regional Jet"
        elif distance < 1500 and daily_demand < 200:
            recommendation = "Narrowbody"
        elif distance < 3000:
            recommendation = "Large Narrowbody"
        else:
            recommendation = "Widebody"

        return jsonable_encoder(
            {
                "distance": distance,
                "daily_demand": daily_demand,
                "recommendation": recommendation,
                "source": "heuristic",
            }
        )

    features = pd.DataFrame([{"distance": distance, "daily_demand": daily_demand}])
    pred = model.predict(features)[0]

    confidence = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(features)
        confidence = float(np.max(proba[0]))

    payload = {
        "distance": distance,
        "daily_demand": daily_demand,
        "recommendation": str(pred),
        "confidence": confidence,
        "source": "ml_model",
    }
    return jsonable_encoder(payload)


@router.get("/competitors/{market}")
async def competitors(
    request: Request,
    market: str,
    year: int | None = None,
    quarter: int | None = Query(default=None, ge=1, le=4),
):
    data = get_data_service(request)
    origin, destination = _parse_market(market)

    if not {"origin", "destination"}.issubset(data.competitive_scores.columns):
        return {
            "market": f"{origin}-{destination}",
            "period": None,
            "competitors": [],
            "route_context": None,
        }

    df = data.competitive_scores[
        (data.competitive_scores["origin"] == origin)
        & (data.competitive_scores["destination"] == destination)
    ].copy()

    if df.empty:
        return {
            "market": f"{origin}-{destination}",
            "period": None,
            "competitors": [],
            "route_context": None,
        }

    if year is not None:
        df = df[df["year"] == year]
    if quarter is not None:
        df = df[df["quarter"] == quarter]

    if df.empty:
        return {
            "market": f"{origin}-{destination}",
            "period": None,
            "competitors": [],
            "route_context": None,
        }

    # Use latest period unless explicitly constrained.
    if {"year", "quarter"}.issubset(df.columns):
        latest = df.sort_values(["year", "quarter"]).iloc[-1]
        y = int(latest["year"])
        q = int(latest["quarter"])
        period_df = df[(df["year"] == y) & (df["quarter"] == q)].copy()
    else:
        y = None
        q = None
        period_df = df.copy()

    cols = [c for c in ["carrier", "entry_probability", "entry_flag", "passengers", "fare"] if c in period_df.columns]
    competitors_rows = period_df[cols].sort_values(
        "entry_probability", ascending=False
    ) if "entry_probability" in period_df.columns else period_df[cols]

    route_ctx = pd.DataFrame()
    if {"origin", "destination"}.issubset(data.route_features.columns):
        route_ctx = data.route_features[
            (data.route_features["origin"] == origin)
            & (data.route_features["destination"] == destination)
        ].copy()
    route_context = None
    if not route_ctx.empty:
        route_latest = route_ctx.sort_values(["year", "quarter"]).iloc[-1]
        route_context = {
            "period": _period_label(route_latest.get("year"), route_latest.get("quarter")),
            "passengers": float(route_latest.get("passengers")) if pd.notna(route_latest.get("passengers")) else None,
            "fare": float(route_latest.get("fare")) if pd.notna(route_latest.get("fare")) else None,
            "hhi": float(route_latest.get("hhi")) if pd.notna(route_latest.get("hhi")) else None,
            "carrier_count": int(route_latest.get("carrier_count")) if pd.notna(route_latest.get("carrier_count")) else None,
        }

    payload = {
        "market": f"{origin}-{destination}",
        "period": _period_label(y, q) if y is not None else None,
        "competitors": _to_records(competitors_rows),
        "route_context": route_context,
    }
    return jsonable_encoder(payload)


@router.get("/airports")
async def airports(
    request: Request,
    q: str | None = None,
    limit: int = Query(default=500, ge=1, le=5000),
    offset: int = Query(default=0, ge=0),
):
    data = get_data_service(request)

    lookup = data.airports_lookup.copy()

    stats = pd.DataFrame(columns=["code", "departures", "passengers"])
    if not data.route_features.empty and {"origin", "destination", "departures_t100", "passengers_t100"}.issubset(
        data.route_features.columns
    ):
        rf = data.route_features
        orig = rf[["origin", "departures_t100", "passengers_t100"]].rename(
            columns={"origin": "code", "departures_t100": "departures", "passengers_t100": "passengers"}
        )
        dest = rf[["destination", "departures_t100", "passengers_t100"]].rename(
            columns={"destination": "code", "departures_t100": "departures", "passengers_t100": "passengers"}
        )
        stats = pd.concat([orig, dest], ignore_index=True)
    elif not data.t100_latest_routes.empty:
        t100 = data.t100_latest_routes
        orig = t100[["origin", "departures", "passengers"]].rename(columns={"origin": "code"})
        dest = t100[["destination", "departures", "passengers"]].rename(columns={"destination": "code"})
        stats = pd.concat([orig, dest], ignore_index=True)

    if not stats.empty:
        for c in ["departures", "passengers"]:
            stats[c] = pd.to_numeric(stats[c], errors="coerce").fillna(0.0)
        stats = stats.groupby("code", as_index=False).agg(
            departures=("departures", "sum"),
            passengers=("passengers", "sum"),
        )

    if lookup.empty:
        merged = stats.copy()
        if "code" not in merged.columns:
            merged["code"] = []
        merged["city"] = None
        merged["state"] = None
        merged["airport_name"] = None
        merged["latitude"] = None
        merged["longitude"] = None
    else:
        merged = lookup.merge(stats, on="code", how="left")

    merged["departures"] = pd.to_numeric(merged.get("departures"), errors="coerce").fillna(0.0)
    merged["passengers"] = pd.to_numeric(merged.get("passengers"), errors="coerce").fillna(0.0)

    if q:
        needle = q.strip().lower()
        merged = merged[
            merged["code"].astype(str).str.lower().str.contains(needle)
            | merged["city"].astype(str).str.lower().str.contains(needle)
            | merged["state"].astype(str).str.lower().str.contains(needle)
            | merged["airport_name"].astype(str).str.lower().str.contains(needle)
        ]

    merged = merged.sort_values(["passengers", "departures"], ascending=[False, False])

    total = int(len(merged))
    page = merged.iloc[offset : offset + limit].copy()
    payload = {"airports": _to_records(page), "total": total}
    return jsonable_encoder(payload)


@router.get("/airports/{airport_code}/carriers")
async def airport_carriers(request: Request, airport_code: str):
    """Return carriers operating nonstop from an airport, ranked by departures.

    Uses latest quarter of T100 domestic + international data.
    Merges regional affiliates into their mainline parent for display.
    """
    ds = get_data_service(request)
    apt = airport_code.strip().upper()

    results: list[dict] = []

    for tcr in [ds.t100_carrier_routes, ds.t100_intl_carrier_routes]:
        if tcr.empty or "departures_t100" not in tcr.columns:
            continue
        max_y = int(tcr["year"].max())
        max_q = int(tcr[tcr["year"] == max_y]["quarter"].max())
        latest = tcr[(tcr["year"] == max_y) & (tcr["quarter"] == max_q) & (tcr["origin"] == apt)]
        if latest.empty:
            continue
        agg = latest.groupby("carrier", as_index=False).agg(
            departures=("departures_t100", "sum"),
            passengers=("passengers_t100", "sum"),
        )
        for _, r in agg.iterrows():
            results.append({
                "carrier": str(r["carrier"]),
                "departures": int(r["departures"]),
                "passengers": int(r["passengers"]),
            })

    # Combine domestic + intl for same carrier
    if results:
        combined: dict[str, dict] = {}
        for r in results:
            c = r["carrier"]
            if c not in combined:
                combined[c] = {"carrier": c, "departures": 0, "passengers": 0}
            combined[c]["departures"] += r["departures"]
            combined[c]["passengers"] += r["passengers"]
        results = sorted(combined.values(), key=lambda x: x["departures"], reverse=True)

    # Filter to carriers with meaningful presence (>= 36 deps/quarter ~ daily)
    results = [r for r in results if r["departures"] >= 36]

    return jsonable_encoder({"airport": apt, "carriers": results})


@router.get("/financials/{carrier}")
async def financials(request: Request, carrier: str):
    data = get_data_service(request)
    code = carrier.strip().upper()

    p7 = _filter_carriers(data.p7, [code])
    p12a = _filter_carriers(data.p12a, [code])
    p52 = _filter_carriers(data.p52, [code])
    b43 = _filter_carriers(data.b43, [code])

    p7_latest = None
    p7_yearly: list[dict[str, Any]] = []
    if not p7.empty and {"year", "quarter", "total_op_expense"}.issubset(p7.columns):
        p7q = (
            p7.groupby(["year", "quarter"], as_index=False)
            .agg(
                total_op_expense=("total_op_expense", "sum"),
                air_op_expense=("air_op_expense", "sum") if "air_op_expense" in p7.columns else ("total_op_expense", "sum"),
            )
            .sort_values(["year", "quarter"])
        )
        last = p7q.iloc[-1]
        p7_latest = {
            "period": _period_label(last["year"], last["quarter"]),
            "total_op_expense": float(last["total_op_expense"]),
            "air_op_expense": float(last["air_op_expense"]),
        }

        p7y = p7q.groupby("year", as_index=False).agg(total_op_expense=("total_op_expense", "sum"))
        p7_yearly = _to_records(p7y.sort_values("year"))

    fuel_latest = None
    if not p12a.empty and {"year", "quarter", "total_cost", "total_gallons"}.issubset(p12a.columns):
        fuel_q = (
            p12a.groupby(["year", "quarter"], as_index=False)
            .agg(total_cost=("total_cost", "sum"), total_gallons=("total_gallons", "sum"))
            .sort_values(["year", "quarter"])
        )
        last = fuel_q.iloc[-1]
        gallons = float(last["total_gallons"])
        fuel_latest = {
            "period": _period_label(last["year"], last["quarter"]),
            "total_cost": float(last["total_cost"]),
            "total_gallons": gallons,
            "cost_per_gallon": float(last["total_cost"] / gallons) if gallons > 0 else None,
        }

    p52_latest = None
    if not p52.empty and {"year", "quarter"}.issubset(p52.columns):
        cols = [c for c in ["tot_air_op_expenses", "total_air_hours", "tot_fly_ops"] if c in p52.columns]
        p52q = p52.groupby(["year", "quarter"], as_index=False).agg(
            **{c: (c, "sum") for c in cols}
        ).sort_values(["year", "quarter"])
        if not p52q.empty:
            last = p52q.iloc[-1]
            p52_latest = {
                "period": _period_label(last["year"], last["quarter"]),
                **{c: float(last[c]) for c in cols if pd.notna(last[c])},
            }

    fleet_snapshot = None
    if not b43.empty:
        active = b43.copy()
        if "operating_status" in active.columns:
            active = active[active["operating_status"].astype(str).str.upper() == "Y"]

        avg_seats = None
        if "number_of_seats" in active.columns and not active.empty:
            avg_seats = float(pd.to_numeric(active["number_of_seats"], errors="coerce").mean())

        top_models = []
        if "model" in active.columns:
            top = active["model"].astype(str).value_counts().head(10).reset_index()
            top.columns = ["model", "count"]
            top_models = _to_records(top)

        fleet_snapshot = {
            "active_aircraft_count": int(len(active)),
            "avg_seats": avg_seats,
            "top_models": top_models,
        }

    payload = {
        "carrier": code,
        "latest": {
            "p7": p7_latest,
            "fuel": fuel_latest,
            "p52": p52_latest,
            "fleet": fleet_snapshot,
        },
        "time_series": {
            "p7_yearly_total_op_expense": p7_yearly,
        },
    }
    return jsonable_encoder(payload)


def _rolling_4q_window(df: pd.DataFrame) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Return (current_4q, prior_4q) rolling windows from the data's max period."""
    max_year = int(df["year"].max())
    max_quarter = int(df[df["year"] == max_year]["quarter"].max())

    current: list[tuple[int, int]] = []
    y, q = max_year, max_quarter
    for _ in range(4):
        current.append((y, q))
        q -= 1
        if q == 0:
            q = 4
            y -= 1
    current.sort()

    # Prior window: 4 quarters ending right before current window starts
    prior: list[tuple[int, int]] = []
    y, q = current[0][0], current[0][1]
    q -= 1
    if q == 0:
        q = 4
        y -= 1
    for _ in range(4):
        prior.append((y, q))
        q -= 1
        if q == 0:
            q = 4
            y -= 1
    prior.sort()

    return current, prior


@router.get("/growth/carrier-routes")
async def get_carrier_growth_routes(
    request: Request,
    carrier: str = Query(...),
    airport: str | None = Query(default=None),
    min_passengers: float = Query(default=100, ge=0),
    limit: int = Query(default=200, ge=1, le=500),
):
    """Yield-share momentum: per-route growth metrics for a single carrier."""
    data = get_data_service(request)
    c = carrier.strip().upper()

    mcq = data.market_carrier_quarter
    needed = {"origin", "destination", "carrier", "year", "quarter", "passengers", "fare"}
    if mcq.empty or not needed.issubset(mcq.columns):
        return jsonable_encoder({"carrier": c, "period": None, "routes": []})

    current_window, prior_window = _rolling_4q_window(mcq)
    period_label = f"{current_window[-1][0]}Q{current_window[-1][1]}"

    current_df = pd.DataFrame(current_window, columns=["year", "quarter"])
    prior_df = pd.DataFrame(prior_window, columns=["year", "quarter"])

    # ---- Current window data ----
    window_all = mcq.merge(current_df, on=["year", "quarter"], how="inner")
    window_carrier = window_all[window_all["carrier"] == c]

    if window_carrier.empty:
        return jsonable_encoder({"carrier": c, "period": period_label, "routes": []})

    # Carrier stats per route: passengers + passenger-weighted fare
    cr = (
        window_carrier
        .assign(_pf=lambda d: d["fare"] * d["passengers"])
        .groupby(["origin", "destination"], as_index=False)
        .agg(passengers=("passengers", "sum"), _pf=("_pf", "sum"))
    )
    cr["fare"] = np.where(cr["passengers"] > 0, cr["_pf"] / cr["passengers"], np.nan)
    cr.drop(columns=["_pf"], inplace=True)

    # Filter by min passengers (DB1B sample count)
    cr = cr[cr["passengers"] >= min_passengers].copy()
    if cr.empty:
        return jsonable_encoder({"carrier": c, "period": period_label, "routes": []})

    # Filter by airport (origin or destination)
    if airport:
        apt = airport.strip().upper()
        cr = cr[(cr["origin"] == apt) | (cr["destination"] == apt)].copy()
        if cr.empty:
            return jsonable_encoder({"carrier": c, "period": period_label, "routes": []})

    # Market totals per route + passenger-weighted market avg fare
    mkt = (
        window_all
        .assign(_pf=lambda d: d["fare"] * d["passengers"])
        .groupby(["origin", "destination"], as_index=False)
        .agg(mkt_passengers=("passengers", "sum"), _pf=("_pf", "sum"))
    )
    mkt["mkt_avg_fare"] = np.where(mkt["mkt_passengers"] > 0, mkt["_pf"] / mkt["mkt_passengers"], np.nan)
    mkt.drop(columns=["_pf"], inplace=True)

    cr = cr.merge(mkt, on=["origin", "destination"], how="left")

    # Derived: pax_share, yield_premium, revenue
    cr["pax_share"] = np.where(cr["mkt_passengers"] > 0, cr["passengers"] / cr["mkt_passengers"], np.nan)
    cr["yield_premium"] = np.where(cr["mkt_avg_fare"] > 0, cr["fare"] / cr["mkt_avg_fare"], np.nan)
    cr["revenue"] = cr["passengers"] * 10 * cr["fare"]  # DB1B ×10

    # ---- T100 data: seat_share, load_factor ----
    tcr = data.t100_carrier_routes
    t100_cols = {"year", "quarter", "origin", "destination", "carrier", "seats_t100", "passengers_t100"}
    if not tcr.empty and t100_cols.issubset(tcr.columns):
        t100_window = tcr.merge(current_df, on=["year", "quarter"], how="inner")

        # Carrier seats/pax
        t100_c = (
            t100_window[t100_window["carrier"] == c]
            .groupby(["origin", "destination"], as_index=False)
            .agg(seats_t100=("seats_t100", "sum"), passengers_t100=("passengers_t100", "sum"))
        )
        t100_c["load_factor"] = np.where(t100_c["seats_t100"] > 0, t100_c["passengers_t100"] / t100_c["seats_t100"], np.nan)

        # Route total seats for seat_share
        t100_route = t100_window.groupby(["origin", "destination"], as_index=False).agg(
            route_seats=("seats_t100", "sum")
        )
        t100_c = t100_c.merge(t100_route, on=["origin", "destination"], how="left")
        t100_c["seat_share"] = np.where(t100_c["route_seats"] > 0, t100_c["seats_t100"] / t100_c["route_seats"], np.nan)

        cr = cr.merge(
            t100_c[["origin", "destination", "seat_share", "load_factor"]],
            on=["origin", "destination"], how="left",
        )

        # Max competitor LF per route (for Fragile Growth check)
        comp = t100_window[t100_window["carrier"] != c]
        if not comp.empty:
            comp_agg = comp.groupby(["origin", "destination", "carrier"], as_index=False).agg(
                cs=("seats_t100", "sum"), cp=("passengers_t100", "sum")
            )
            comp_agg["comp_lf"] = np.where(comp_agg["cs"] > 0, comp_agg["cp"] / comp_agg["cs"], 0)
            max_comp_lf = comp_agg.groupby(["origin", "destination"], as_index=False).agg(
                max_comp_lf=("comp_lf", "max")
            )
            cr = cr.merge(max_comp_lf, on=["origin", "destination"], how="left")

    # ---- Distance from route_features ----
    rf = data.route_features
    if not rf.empty and {"origin", "destination", "distance"}.issubset(rf.columns):
        dist = rf.groupby(["origin", "destination"], as_index=False).agg(distance=("distance", "median"))
        cr = cr.merge(dist, on=["origin", "destination"], how="left")

    # ---- Prior window: pax_share, seat_share, yield_premium for YoY deltas ----
    prior_all = mcq.merge(prior_df, on=["year", "quarter"], how="inner")
    if not prior_all.empty:
        # Prior carrier pax + fare
        pc = (
            prior_all[prior_all["carrier"] == c]
            .assign(_pf=lambda d: d["fare"] * d["passengers"])
            .groupby(["origin", "destination"], as_index=False)
            .agg(prior_pax=("passengers", "sum"), _pf=("_pf", "sum"))
        )
        pc["prior_fare"] = np.where(pc["prior_pax"] > 0, pc["_pf"] / pc["prior_pax"], np.nan)
        pc.drop(columns=["_pf"], inplace=True)

        # Prior market totals
        pm = (
            prior_all
            .assign(_pf=lambda d: d["fare"] * d["passengers"])
            .groupby(["origin", "destination"], as_index=False)
            .agg(prior_mkt_pax=("passengers", "sum"), _pf=("_pf", "sum"))
        )
        pm["prior_mkt_fare"] = np.where(pm["prior_mkt_pax"] > 0, pm["_pf"] / pm["prior_mkt_pax"], np.nan)
        pm.drop(columns=["_pf"], inplace=True)

        pc = pc.merge(pm, on=["origin", "destination"], how="left")
        pc["prior_pax_share"] = np.where(pc["prior_mkt_pax"] > 0, pc["prior_pax"] / pc["prior_mkt_pax"], np.nan)
        pc["prior_yield_premium"] = np.where(pc["prior_mkt_fare"] > 0, pc["prior_fare"] / pc["prior_mkt_fare"], np.nan)

        cr = cr.merge(
            pc[["origin", "destination", "prior_pax_share", "prior_yield_premium"]],
            on=["origin", "destination"], how="left",
        )
        cr["pax_share_yoy"] = cr["pax_share"] - cr.get("prior_pax_share", np.nan)
        cr["yield_premium_yoy"] = cr["yield_premium"] - cr.get("prior_yield_premium", np.nan)

    # Prior T100 seat_share for GCR
    if not tcr.empty and t100_cols.issubset(tcr.columns):
        t100_prior = tcr.merge(prior_df, on=["year", "quarter"], how="inner")
        if not t100_prior.empty:
            tp_c = (
                t100_prior[t100_prior["carrier"] == c]
                .groupby(["origin", "destination"], as_index=False)
                .agg(prior_seats=("seats_t100", "sum"))
            )
            tp_route = t100_prior.groupby(["origin", "destination"], as_index=False).agg(
                prior_route_seats=("seats_t100", "sum")
            )
            tp_c = tp_c.merge(tp_route, on=["origin", "destination"], how="left")
            tp_c["prior_seat_share"] = np.where(
                tp_c["prior_route_seats"] > 0, tp_c["prior_seats"] / tp_c["prior_route_seats"], np.nan
            )
            cr = cr.merge(
                tp_c[["origin", "destination", "prior_seat_share"]],
                on=["origin", "destination"], how="left",
            )

    # GCR = pax_share_yoy / seat_share_yoy
    if "seat_share" in cr.columns and "prior_seat_share" in cr.columns and "pax_share_yoy" in cr.columns:
        cr["seat_share_yoy"] = cr["seat_share"] - cr["prior_seat_share"]
        cr["gcr"] = np.where(cr["seat_share_yoy"].abs() > 0.001, cr["pax_share_yoy"] / cr["seat_share_yoy"], np.nan)

    # ---- Growth health classification (vectorized) ----
    def _classify_growth(row: pd.Series) -> str | None:
        psy = row.get("pax_share_yoy")
        ypy = row.get("yield_premium_yoy")
        if psy is None or ypy is None:
            return None
        if isinstance(psy, float) and np.isnan(psy):
            return None
        if isinstance(ypy, float) and np.isnan(ypy):
            return None
        if psy <= 0:
            return "Declining"
        if ypy > 0:
            mcl = row.get("max_comp_lf")
            if mcl is not None and not (isinstance(mcl, float) and np.isnan(mcl)) and mcl > 0.90:
                return "Fragile Growth"
            return "True Growth"
        return "Bought Growth"

    cr["growth_health"] = cr.apply(_classify_growth, axis=1)

    # Sort by revenue desc, cap at limit
    cr = cr.sort_values("revenue", ascending=False).head(limit)

    # Build response
    routes_out: list[dict[str, Any]] = []
    for _, row in cr.iterrows():
        routes_out.append({
            "origin": str(row["origin"]),
            "dest": str(row["destination"]),
            "pax_share": _safe_float(row.get("pax_share")),
            "seat_share": _safe_float(row.get("seat_share")),
            "yield_premium": _safe_float(row.get("yield_premium")),
            "gcr": _safe_float(row.get("gcr")),
            "revenue": _safe_float(row.get("revenue")),
            "growth_health": row.get("growth_health"),
            "passengers": _safe_float(row.get("passengers")),
            "fare": _safe_float(row.get("fare")),
            "distance": _safe_float(row.get("distance")),
            "load_factor": _safe_float(row.get("load_factor")),
        })

    return jsonable_encoder({"carrier": c, "period": period_label, "routes": routes_out})


# ---------------------------------------------------------------------------
# DB1C Enriched Endpoints
# ---------------------------------------------------------------------------

@router.get("/db1c/purchase-window")
async def get_purchase_window_analysis(
    request: Request,
    origin: str = Query(...),
    dest: str = Query(...),
    carrier: str | None = Query(default=None),
):
    """Purchase-window distribution for a route (or carrier on a route).

    Returns passenger counts by advance-purchase bucket (21AP, 2290, 91UP)
    and connecting vs nonstop breakdown.  Only available for Q3 2025+ (DB1C data).
    """
    data = get_data_service(request)
    enr = data.db1c_enriched
    if enr.empty:
        return jsonable_encoder({"origin": origin, "dest": dest, "data": []})

    o, d = origin.strip().upper(), dest.strip().upper()
    mask = (enr["origin"] == o) & (enr["destination"] == d)
    if carrier:
        mask = mask & (enr["carrier"] == carrier.strip().upper())
    subset = enr[mask]
    if subset.empty:
        return jsonable_encoder({"origin": o, "dest": d, "carrier": carrier, "data": []})

    agg = (
        subset
        .groupby(["purchase_window", "is_connecting"], as_index=False)
        .agg(passengers=("passengers", "sum"), avg_fare=("avg_fare", "mean"))
    )
    rows = []
    for _, row in agg.iterrows():
        rows.append({
            "purchase_window": str(row["purchase_window"]),
            "is_connecting": bool(row["is_connecting"]),
            "passengers": int(row["passengers"]),
            "avg_fare": _safe_float(row.get("avg_fare")),
        })
    return jsonable_encoder({
        "origin": o, "dest": d,
        "carrier": carrier,
        "data": rows,
    })


@router.get("/db1c/op-carriers")
async def get_operating_carriers(
    request: Request,
    origin: str = Query(...),
    dest: str = Query(...),
    carrier: str | None = Query(default=None),
):
    """Operating carriers for a route — which regionals actually fly the planes.

    Only available for Q3 2025+ (DB1C data).
    """
    data = get_data_service(request)
    op = data.db1c_op_carrier_map
    if op.empty:
        return jsonable_encoder({"origin": origin, "dest": dest, "data": []})

    o, d = origin.strip().upper(), dest.strip().upper()
    mask = (op["origin"] == o) & (op["destination"] == d)
    if carrier:
        mask = mask & (op["carrier"] == carrier.strip().upper())
    subset = op[mask]

    rows = []
    for _, row in subset.iterrows():
        rows.append({
            "carrier": str(row["carrier"]),
            "op_carrier": str(row["op_carrier"]),
            "passengers": int(row["passengers"]),
        })
    rows.sort(key=lambda r: r["passengers"], reverse=True)
    return jsonable_encoder({
        "origin": o, "dest": d,
        "data": rows,
    })


# ──────────────────────────────────────────────────────────────
#  Revenue Benchmarking endpoints
# ──────────────────────────────────────────────────────────────


@router.get("/revenue/airports")
async def get_revenue_airports(
    request: Request,
    q: str | None = Query(default=None),
    limit: int = Query(default=30, ge=1, le=200),
):
    """Top airports by total passengers, with optional text search."""
    data = get_data_service(request)
    mcq = data.market_carrier_quarter

    if mcq.empty:
        return jsonable_encoder({"airports": []})

    # Use latest available period
    latest = mcq.sort_values(["year", "quarter"]).iloc[-1]
    ly, lq = int(latest["year"]), int(latest["quarter"])

    period = mcq[(mcq["year"] == ly) & (mcq["quarter"] == lq)]

    # Aggregate per airport (as origin or dest)
    orig = period.groupby("origin", as_index=False)["passengers"].sum().rename(columns={"origin": "code"})
    dest_agg = period.groupby("destination", as_index=False)["passengers"].sum().rename(columns={"destination": "code"})
    combined = pd.concat([orig, dest_agg]).groupby("code", as_index=False)["passengers"].sum()
    combined = combined.sort_values("passengers", ascending=False)

    # Join airport names
    airports = data.airports_lookup
    if not airports.empty and "code" in airports.columns:
        combined = combined.merge(
            airports[["code", "city", "state", "airport_name"]],
            on="code", how="left",
        )

    # Text search filter
    if q:
        q_upper = q.strip().upper()
        mask = combined["code"].str.contains(q_upper, na=False)
        for col in ["city", "state", "airport_name"]:
            if col in combined.columns:
                mask = mask | combined[col].astype(str).str.upper().str.contains(q_upper, na=False)
        combined = combined[mask]

    result = combined.head(limit)
    rows = []
    for _, r in result.iterrows():
        rows.append({
            "code": str(r["code"]),
            "city": str(r.get("city", "")) if pd.notna(r.get("city")) else None,
            "state": str(r.get("state", "")) if pd.notna(r.get("state")) else None,
            "airport_name": str(r.get("airport_name", "")) if pd.notna(r.get("airport_name")) else None,
            "passengers": int(r["passengers"]),
        })

    return jsonable_encoder({"airports": rows, "period": {"year": ly, "quarter": lq}})


@router.get("/revenue/benchmark")
async def get_revenue_benchmark(
    request: Request,
    airport: str = Query(...),
    carrier: str | None = Query(default=None),
    year: int | None = Query(default=None),
    quarter: int | None = Query(default=None),
):
    """Revenue benchmarking: carrier leaderboard + DNA tags + booking profile at an airport."""
    data = get_data_service(request)
    models = get_model_service(request)
    mcq = data.market_carrier_quarter
    bp = data.db1c_booking_profile
    t100 = data.t100_carrier_routes

    if mcq.empty:
        raise HTTPException(status_code=404, detail="No MCQ data loaded")

    apt = airport.strip().upper()

    # Determine period
    if year and quarter:
        p_year, p_quarter = year, quarter
    else:
        latest = mcq.sort_values(["year", "quarter"]).iloc[-1]
        p_year, p_quarter = int(latest["year"]), int(latest["quarter"])

    # Filter MCQ to routes touching this airport
    period_mcq = mcq[(mcq["year"] == p_year) & (mcq["quarter"] == p_quarter)]
    apt_mcq = period_mcq[(period_mcq["origin"] == apt) | (period_mcq["destination"] == apt)].copy()

    if apt_mcq.empty:
        return jsonable_encoder({
            "airport": apt,
            "period": {"year": p_year, "quarter": p_quarter},
            "leaderboard": [],
            "booking_profile": None,
            "share_yield_scatter": [],
            "centroids": models.dna_centroids,
        })

    # Derive pax_share and yield_premium from market totals
    mkt = (
        period_mcq
        .assign(_pf=lambda d: d["fare"] * d["passengers"])
        .groupby(["origin", "destination"], as_index=False)
        .agg(mkt_passengers=("passengers", "sum"), _pf=("_pf", "sum"))
    )
    mkt["mkt_avg_fare"] = np.where(mkt["mkt_passengers"] > 0, mkt["_pf"] / mkt["mkt_passengers"], np.nan)
    mkt.drop(columns=["_pf"], inplace=True)
    apt_mcq = apt_mcq.merge(mkt, on=["origin", "destination"], how="left")
    apt_mcq["pax_share"] = np.where(apt_mcq["mkt_passengers"] > 0, apt_mcq["passengers"] / apt_mcq["mkt_passengers"], np.nan)
    apt_mcq["yield_premium"] = np.where(apt_mcq["mkt_avg_fare"] > 0, apt_mcq["fare"] / apt_mcq["mkt_avg_fare"], np.nan)

    # Check if booking data available for this period
    has_booking = False
    bp_period = pd.DataFrame()
    if not bp.empty:
        bp_period = bp[(bp["year"] == p_year) & (bp["quarter"] == p_quarter)]
        bp_apt = bp_period[(bp_period["origin"] == apt) | (bp_period["destination"] == apt)]
        has_booking = not bp_apt.empty

    # Join booking profile to route-level data
    if has_booking:
        apt_mcq = apt_mcq.merge(
            bp_period[["origin", "destination", "carrier", "pct_21ap", "pct_2_20", "pct_0_1"]],
            on=["origin", "destination", "carrier"],
            how="left",
        )

    # DNA prediction per route
    if has_booking and all(c in apt_mcq.columns for c in ["yield_premium", "pax_share", "pct_0_1", "pct_21ap"]):
        apt_mcq["dna_tag"] = models.predict_dna(apt_mcq)
        apt_mcq["dna_confidence"] = "full"
        # Rows without booking data fall back to 2-feature
        no_booking_mask = apt_mcq["pct_0_1"].isna()
        if no_booking_mask.any():
            apt_mcq.loc[no_booking_mask, "dna_tag"] = models.predict_dna_2feature(apt_mcq[no_booking_mask])
            apt_mcq.loc[no_booking_mask, "dna_confidence"] = "estimated"
    elif "yield_premium" in apt_mcq.columns and "pax_share" in apt_mcq.columns:
        apt_mcq["dna_tag"] = models.predict_dna_2feature(apt_mcq)
        apt_mcq["dna_confidence"] = "estimated"
    else:
        apt_mcq["dna_tag"] = None
        apt_mcq["dna_confidence"] = None

    # ── Build leaderboard (aggregate per carrier across all routes at airport) ──
    carrier_agg = (
        apt_mcq.groupby("carrier", as_index=False)
        .agg(
            passengers=("passengers", "sum"),
            avg_fare=("fare", lambda x: np.average(x, weights=apt_mcq.loc[x.index, "passengers"]) if apt_mcq.loc[x.index, "passengers"].sum() > 0 else np.nan),
            routes_served=("origin", "count"),
            yield_premium=("yield_premium", "mean"),
            pax_share_avg=("pax_share", "mean"),
        )
    )
    carrier_agg["revenue"] = carrier_agg["passengers"] * 10 * carrier_agg["avg_fare"]
    carrier_agg["revenue_per_pax"] = carrier_agg["avg_fare"]

    # Join airport-level T100 load factor
    if not t100.empty:
        t100_period = t100[(t100["year"] == p_year) & (t100["quarter"] == p_quarter)]
        t100_apt = t100_period[(t100_period["origin"] == apt) | (t100_period["destination"] == apt)]
        if not t100_apt.empty:
            t100_lf = (
                t100_apt.groupby("carrier", as_index=False)
                .agg(passengers_t100=("passengers_t100", "sum"), seats_t100=("seats_t100", "sum"))
            )
            t100_lf["load_factor"] = np.where(
                t100_lf["seats_t100"] > 0,
                t100_lf["passengers_t100"] / t100_lf["seats_t100"],
                np.nan,
            )
            carrier_agg = carrier_agg.merge(
                t100_lf[["carrier", "load_factor"]], on="carrier", how="left"
            )

    if "load_factor" not in carrier_agg.columns:
        carrier_agg["load_factor"] = np.nan

    # ── Join route_contribution P&L data ──
    rc = data.route_contribution
    has_margin = False
    if not rc.empty:
        rc_apt = rc[rc["origin"] == apt].copy()
        if not rc_apt.empty:
            has_margin = True
            rc_agg = rc_apt.groupby("carrier", as_index=False).agg(
                _total_contribution=("est_contribution", "sum"),
                _total_contribution_flat=("est_contribution_flat", "sum"),
                _total_revenue=("prorated_base_revenue", "sum"),
                _total_cost=("est_cost", "sum"),
                _total_cost_flat=("est_cost_flat", "sum"),
                _total_asm=("route_asm", "sum"),
                margin_routes=("origin", "count"),
            )
            # ASM-weighted unit economics
            rc_agg["avg_rasm"] = np.where(rc_agg["_total_asm"] > 0, rc_agg["_total_revenue"] / rc_agg["_total_asm"], np.nan)
            rc_agg["avg_casm"] = np.where(rc_agg["_total_asm"] > 0, rc_agg["_total_cost"] / rc_agg["_total_asm"], np.nan)
            rc_agg["avg_casm_flat"] = np.where(rc_agg["_total_asm"] > 0, rc_agg["_total_cost_flat"] / rc_agg["_total_asm"], np.nan)
            rc_agg["avg_spread"] = np.where(rc_agg["_total_asm"] > 0, (rc_agg["_total_revenue"] - rc_agg["_total_cost"]) / rc_agg["_total_asm"], np.nan)
            rc_agg["avg_spread_flat"] = np.where(rc_agg["_total_asm"] > 0, (rc_agg["_total_revenue"] - rc_agg["_total_cost_flat"]) / rc_agg["_total_asm"], np.nan)
            rc_agg["avg_margin"] = np.where(rc_agg["_total_revenue"] > 0, rc_agg["_total_contribution"] / rc_agg["_total_revenue"], np.nan)
            rc_agg["avg_margin_flat"] = np.where(rc_agg["_total_revenue"] > 0, rc_agg["_total_contribution_flat"] / rc_agg["_total_revenue"], np.nan)
            rc_agg.rename(columns={"_total_contribution": "total_contribution", "_total_contribution_flat": "total_contribution_flat"}, inplace=True)

            carrier_agg = carrier_agg.merge(
                rc_agg[["carrier", "avg_margin", "avg_margin_flat",
                         "total_contribution", "total_contribution_flat",
                         "avg_rasm", "avg_casm", "avg_casm_flat",
                         "avg_spread", "avg_spread_flat", "margin_routes"]],
                on="carrier", how="left",
            )

    for col in ["avg_margin", "avg_margin_flat", "total_contribution", "total_contribution_flat",
                "avg_rasm", "avg_casm", "avg_casm_flat", "avg_spread", "avg_spread_flat", "margin_routes"]:
        if col not in carrier_agg.columns:
            carrier_agg[col] = np.nan

    # Aggregate booking profile per carrier
    if has_booking and "pct_0_1" in apt_mcq.columns:
        bp_carrier = (
            apt_mcq.dropna(subset=["pct_0_1"])
            .groupby("carrier", as_index=False)
            .agg(pct_0_1=("pct_0_1", "mean"), pct_2_20=("pct_2_20", "mean"), pct_21ap=("pct_21ap", "mean"))
        )
        carrier_agg = carrier_agg.merge(bp_carrier, on="carrier", how="left")

    for col in ["pct_0_1", "pct_2_20", "pct_21ap"]:
        if col not in carrier_agg.columns:
            carrier_agg[col] = np.nan

    # Dominant DNA tag per carrier (mode across routes)
    dna_mode = (
        apt_mcq.dropna(subset=["dna_tag"])
        .groupby("carrier")["dna_tag"]
        .agg(lambda x: x.mode().iloc[0] if not x.mode().empty else None)
        .reset_index()
    )
    dna_conf = (
        apt_mcq.dropna(subset=["dna_confidence"])
        .groupby("carrier")["dna_confidence"]
        .agg(lambda x: "full" if (x == "full").any() else "estimated")
        .reset_index()
    )
    carrier_agg = carrier_agg.merge(dna_mode, on="carrier", how="left")
    carrier_agg = carrier_agg.merge(dna_conf, on="carrier", how="left")

    # Carrier name lookup
    cl = data.carrier_lookup
    if not cl.empty:
        carrier_agg = carrier_agg.merge(
            cl.rename(columns={"carrier_code": "carrier", "carrier_name": "name"}),
            on="carrier", how="left",
        )
        carrier_agg["name"] = carrier_agg["name"].apply(_clean_carrier_name)

    carrier_agg = carrier_agg.sort_values("passengers", ascending=False)

    leaderboard = []
    for _, row in carrier_agg.iterrows():
        leaderboard.append({
            "carrier": str(row["carrier"]),
            "name": str(row.get("name", "")) if pd.notna(row.get("name")) else None,
            "passengers": int(row["passengers"]),
            "avg_fare": _safe_float(row["avg_fare"]),
            "revenue": _safe_float(row.get("revenue")),
            "revenue_per_pax": _safe_float(row.get("revenue_per_pax")),
            "yield_premium": _safe_float(row.get("yield_premium")),
            "pax_share": _safe_float(row.get("pax_share_avg")),
            "load_factor": _safe_float(row.get("load_factor")),
            "routes_served": int(row.get("routes_served", 0)),
            "dna_tag": str(row["dna_tag"]) if pd.notna(row.get("dna_tag")) else None,
            "dna_confidence": str(row["dna_confidence"]) if pd.notna(row.get("dna_confidence")) else None,
            "pct_0_1": _safe_float(row.get("pct_0_1")),
            "pct_2_20": _safe_float(row.get("pct_2_20")),
            "pct_21ap": _safe_float(row.get("pct_21ap")),
            "avg_margin": _safe_float(row.get("avg_margin")),
            "avg_margin_flat": _safe_float(row.get("avg_margin_flat")),
            "total_contribution": _safe_float(row.get("total_contribution")),
            "total_contribution_flat": _safe_float(row.get("total_contribution_flat")),
            "avg_rasm": _safe_float(row.get("avg_rasm")),
            "avg_casm": _safe_float(row.get("avg_casm")),
            "avg_casm_flat": _safe_float(row.get("avg_casm_flat")),
            "avg_spread": _safe_float(row.get("avg_spread")),
            "avg_spread_flat": _safe_float(row.get("avg_spread_flat")),
            "margin_routes": int(row["margin_routes"]) if pd.notna(row.get("margin_routes")) else None,
        })

    # ── Booking profile comparison (selected carrier vs market avg) ──
    booking_profile = None
    if carrier and has_booking:
        c_upper = carrier.strip().upper()
        c_routes = apt_mcq[apt_mcq["carrier"] == c_upper]
        if not c_routes.empty and "pct_0_1" in c_routes.columns:
            carrier_bp = c_routes[["pct_0_1", "pct_2_20", "pct_21ap"]].mean()
            market_bp = apt_mcq[["pct_0_1", "pct_2_20", "pct_21ap"]].mean()
            booking_profile = {
                "carrier": c_upper,
                "windows": [
                    {"window": "0-1 days", "carrier_pct": _safe_float(carrier_bp.get("pct_0_1")), "market_pct": _safe_float(market_bp.get("pct_0_1"))},
                    {"window": "2-20 days", "carrier_pct": _safe_float(carrier_bp.get("pct_2_20")), "market_pct": _safe_float(market_bp.get("pct_2_20"))},
                    {"window": "21+ days", "carrier_pct": _safe_float(carrier_bp.get("pct_21ap")), "market_pct": _safe_float(market_bp.get("pct_21ap"))},
                ],
            }

    # ── Share-yield scatter (per carrier-route at airport) ──
    scatter_data = []
    for _, row in apt_mcq.iterrows():
        scatter_data.append({
            "origin": str(row["origin"]),
            "destination": str(row["destination"]),
            "carrier": str(row["carrier"]),
            "pax_share": _safe_float(row.get("pax_share")),
            "yield_premium": _safe_float(row.get("yield_premium")),
            "revenue": _safe_float(row.get("passengers", 0) * 10 * row.get("fare", 0)),
            "dna_tag": str(row["dna_tag"]) if pd.notna(row.get("dna_tag")) else None,
        })

    return jsonable_encoder({
        "airport": apt,
        "period": {"year": p_year, "quarter": p_quarter},
        "leaderboard": leaderboard,
        "has_margin": has_margin,
        "booking_profile": booking_profile,
        "share_yield_scatter": scatter_data,
        "centroids": models.dna_centroids,
    })


# ─── Metro Observatory endpoints ─────────────────────────────────────────────

def _resolve_carrier_name(ds: DataService, code: str) -> str:
    """Look up a carrier's display name from carrier_lookup, falling back to the code."""
    if ds.carrier_lookup.empty:
        return code
    match = ds.carrier_lookup.loc[ds.carrier_lookup["carrier_code"] == code, "carrier_name"]
    if match.empty:
        return code
    name = _clean_carrier_name(str(match.iloc[0]))
    return name or code


@router.get("/metro/search")
def metro_search(
    request: Request,
    q: str = Query("", description="Search text (metro name)"),
    year: int | None = Query(None),
    quarter: int | None = Query(None),
    min_passengers: int | None = Query(None),
    sort_by: str = Query("total_passengers", description="Sort column"),
    sort_dir: str = Query("desc"),
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
) -> Any:
    """List / search metros with aggregate stats."""
    ds = get_data_service(request)
    summary = ds.metro_market_summary

    if summary.empty:
        return jsonable_encoder({"metros": [], "total": 0})

    # Use the latest available period if not specified
    if year is None or quarter is None:
        latest = summary.sort_values(["year", "quarter"]).iloc[-1]
        year = int(latest["year"])
        quarter = int(latest["quarter"])

    # Filter to the requested period – aggregate by origin CBSA
    period = summary[(summary["year"] == year) & (summary["quarter"] == quarter)].copy()
    if period.empty:
        return jsonable_encoder({"metros": [], "total": 0, "period": {"year": year, "quarter": quarter}})

    # Aggregate: each origin CBSA's outbound totals
    metro_agg = period.groupby(["origin_cbsa", "origin_cbsa_name"], as_index=False).agg(
        total_passengers=("total_passengers", "sum"),
        avg_fare=("avg_fare", "mean"),
        destinations=("dest_cbsa", "nunique"),
    )

    # Carrier count: distinct carriers from metro_demand (accurate per-metro count)
    demand = ds.metro_demand
    if not demand.empty:
        demand_period = demand[(demand["year"] == year) & (demand["quarter"] == quarter)]
        carrier_counts = demand_period.groupby("origin_cbsa", as_index=False).agg(
            carrier_count=("carrier", "nunique"),
        )
        metro_agg = metro_agg.merge(carrier_counts, on="origin_cbsa", how="left")
        metro_agg["carrier_count"] = metro_agg["carrier_count"].fillna(0).astype(int)
    else:
        metro_agg["carrier_count"] = 0

    # Add load factor from supply
    if not ds.metro_supply.empty:
        supply_period = ds.metro_supply[
            (ds.metro_supply["year"] == year) & (ds.metro_supply["quarter"] == quarter)
        ]
        if not supply_period.empty:
            supply_agg = supply_period.groupby("origin_cbsa", as_index=False).agg(
                total_pax_t100=("passengers_t100", "sum"),
                total_seats=("seats_t100", "sum"),
            )
            supply_agg["load_factor"] = np.where(
                supply_agg["total_seats"] > 0,
                supply_agg["total_pax_t100"] / supply_agg["total_seats"],
                np.nan,
            )
            metro_agg = metro_agg.merge(
                supply_agg[["origin_cbsa", "load_factor"]], on="origin_cbsa", how="left"
            )

    if "load_factor" not in metro_agg.columns:
        metro_agg["load_factor"] = np.nan

    # Search filter
    if q:
        metro_agg = metro_agg[
            metro_agg["origin_cbsa_name"].str.contains(q, case=False, na=False)
            | metro_agg["origin_cbsa"].str.contains(q, case=False, na=False)
        ]

    if min_passengers:
        metro_agg = metro_agg[metro_agg["total_passengers"] >= min_passengers]

    total = len(metro_agg)

    # Sort
    if sort_by in metro_agg.columns:
        metro_agg = metro_agg.sort_values(sort_by, ascending=(sort_dir == "asc"), na_position="last")

    page = metro_agg.iloc[offset : offset + limit]

    rows = []
    for _, r in page.iterrows():
        rows.append({
            "cbsa_code": str(r["origin_cbsa"]),
            "cbsa_name": str(r["origin_cbsa_name"]),
            "total_passengers": _safe_float(r["total_passengers"]),
            "avg_fare": _safe_float(r["avg_fare"]),
            "destinations": int(r["destinations"]),
            "carrier_count": int(r["carrier_count"]),
            "load_factor": _safe_float(r.get("load_factor")),
        })

    return jsonable_encoder({
        "metros": rows,
        "total": total,
        "period": {"year": year, "quarter": quarter},
    })


@router.get("/metro/heatmap")
def metro_heatmap(
    request: Request,
    year: int | None = Query(None),
    quarter: int | None = Query(None),
    metric: str = Query("passengers", description="passengers | avg_fare | yoy_growth | connect_share | threshold_cross | near_threshold_growth | fare_premium | pct_profitable | entry_threat"),
    top_n: int = Query(30, ge=5, le=60),
) -> Any:
    """Metro-to-metro pairs with centroids for geographic map visualization."""
    ds = get_data_service(request)
    summary = ds.metro_market_summary

    if summary.empty:
        return jsonable_encoder({"metros": [], "pairs": [], "period": None, "metric": metric})

    # Resolve period
    if year is None or quarter is None:
        latest = summary.sort_values(["year", "quarter"]).iloc[-1]
        year = int(latest["year"])
        quarter = int(latest["quarter"])

    cur = summary[(summary["year"] == year) & (summary["quarter"] == quarter)].copy()
    if cur.empty:
        return jsonable_encoder({"metros": [], "pairs": [], "period": {"year": year, "quarter": quarter}, "metric": metric})

    # Rank metros by total outbound passengers, take top N
    metro_rank = (
        cur.groupby(["origin_cbsa", "origin_cbsa_name"], as_index=False)["total_passengers"]
        .sum()
        .nlargest(top_n, "total_passengers")
    )
    top_codes = set(metro_rank["origin_cbsa"])

    # Filter pairs where both origin and dest are in top N
    pairs = cur[cur["origin_cbsa"].isin(top_codes) & cur["dest_cbsa"].isin(top_codes)].copy()

    # Resolve prediction period (fallback to latest available if predictions don't cover requested period)
    prediction_period = None
    if metric in ("pct_profitable", "entry_threat"):
        pred_src = ds._metro_pct_profitable if metric == "pct_profitable" else ds._metro_entry_threat
        if not pred_src.empty:
            has_exact = ((pred_src["year"] == year) & (pred_src["quarter"] == quarter)).any()
            if has_exact:
                pred_year, pred_quarter = year, quarter
            else:
                latest_pred = pred_src.sort_values(["year", "quarter"]).iloc[-1]
                pred_year = int(latest_pred["year"])
                pred_quarter = int(latest_pred["quarter"])
                prediction_period = {"year": pred_year, "quarter": pred_quarter}
        else:
            pred_year, pred_quarter = year, quarter

    # Build pair values depending on metric
    if metric == "avg_fare":
        pairs["_fare_x_pax"] = pairs["avg_fare"] * pairs["total_passengers"]
        pair_agg = pairs.groupby(["origin_cbsa", "dest_cbsa"], as_index=False).agg(
            _fare_x_pax=("_fare_x_pax", "sum"),
            _total_pax=("total_passengers", "sum"),
        )
        pair_agg["_val"] = np.where(
            pair_agg["_total_pax"] > 0,
            pair_agg["_fare_x_pax"] / pair_agg["_total_pax"],
            np.nan,
        )
    elif metric == "yoy_growth":
        # Current period pax
        pair_cur = pairs.groupby(["origin_cbsa", "dest_cbsa"], as_index=False)["total_passengers"].sum()
        # Prior year same quarter
        prev_year = year - 1
        prev = summary[
            (summary["year"] == prev_year) & (summary["quarter"] == quarter)
            & summary["origin_cbsa"].isin(top_codes) & summary["dest_cbsa"].isin(top_codes)
        ]
        pair_prev = prev.groupby(["origin_cbsa", "dest_cbsa"], as_index=False)["total_passengers"].sum()
        pair_prev = pair_prev.rename(columns={"total_passengers": "prev_pax"})
        pair_agg = pair_cur.merge(pair_prev, on=["origin_cbsa", "dest_cbsa"], how="left")
        pair_agg["_val"] = np.where(
            pair_agg["prev_pax"] > 0,
            (pair_agg["total_passengers"] - pair_agg["prev_pax"]) / pair_agg["prev_pax"],
            np.nan,
        )
    elif metric == "connect_share":
        pair_agg = pairs.groupby(["origin_cbsa", "dest_cbsa"], as_index=False).agg(
            _od_pax=("total_passengers", "sum"),
            _ns_pax=("total_pax_t100", "sum"),
        )
        pair_agg["_val"] = np.where(
            pair_agg["_od_pax"] > 0,
            1 - (pair_agg["_ns_pax"].fillna(0) / pair_agg["_od_pax"]),
            np.nan,
        )
        pair_agg["_val"] = pair_agg["_val"].clip(0, 1)

    elif metric == "threshold_cross":
        THRESHOLD = 30_000
        pair_cur = pairs.groupby(["origin_cbsa", "dest_cbsa"], as_index=False)["total_passengers"].sum()
        prev = summary[
            (summary["year"] == year - 1) & (summary["quarter"] == quarter)
            & summary["origin_cbsa"].isin(top_codes) & summary["dest_cbsa"].isin(top_codes)
        ]
        pair_prev = prev.groupby(["origin_cbsa", "dest_cbsa"], as_index=False)["total_passengers"].sum()
        pair_prev = pair_prev.rename(columns={"total_passengers": "prev_pax"})
        pair_agg = pair_cur.merge(pair_prev, on=["origin_cbsa", "dest_cbsa"], how="left")
        crossed = (pair_agg["total_passengers"] >= THRESHOLD) & (pair_agg["prev_pax"].fillna(0) < THRESHOLD)
        pair_agg = pair_agg[crossed].copy()
        pair_agg["_val"] = pair_agg["total_passengers"]

    elif metric == "near_threshold_growth":
        LO, HI = 20_000, 50_000
        pair_cur = pairs.groupby(["origin_cbsa", "dest_cbsa"], as_index=False)["total_passengers"].sum()
        in_band = (pair_cur["total_passengers"] >= LO) & (pair_cur["total_passengers"] <= HI)
        pair_cur = pair_cur[in_band]
        prev = summary[
            (summary["year"] == year - 1) & (summary["quarter"] == quarter)
            & summary["origin_cbsa"].isin(top_codes) & summary["dest_cbsa"].isin(top_codes)
        ]
        pair_prev = prev.groupby(["origin_cbsa", "dest_cbsa"], as_index=False)["total_passengers"].sum()
        pair_prev = pair_prev.rename(columns={"total_passengers": "prev_pax"})
        pair_agg = pair_cur.merge(pair_prev, on=["origin_cbsa", "dest_cbsa"], how="left")
        pair_agg["_val"] = np.where(
            pair_agg["prev_pax"] > 0,
            (pair_agg["total_passengers"] - pair_agg["prev_pax"]) / pair_agg["prev_pax"],
            np.nan,
        )

    elif metric == "fare_premium":
        from math import radians, sin, cos, sqrt, atan2

        def _haversine(lat1, lon1, lat2, lon2):
            R = 3959  # statute miles
            rlat1, rlat2 = radians(lat1), radians(lat2)
            dlat = radians(lat2 - lat1)
            dlon = radians(lon2 - lon1)
            a = sin(dlat / 2) ** 2 + cos(rlat1) * cos(rlat2) * sin(dlon / 2) ** 2
            return R * 2 * atan2(sqrt(a), sqrt(1 - a))

        pairs["_fare_x_pax"] = pairs["avg_fare"] * pairs["total_passengers"]
        pair_agg = pairs.groupby(["origin_cbsa", "dest_cbsa"], as_index=False).agg(
            _fare_x_pax=("_fare_x_pax", "sum"),
            _total_pax=("total_passengers", "sum"),
        )
        pair_agg["avg_fare"] = np.where(
            pair_agg["_total_pax"] > 0,
            pair_agg["_fare_x_pax"] / pair_agg["_total_pax"],
            np.nan,
        )
        # Compute distance between metro centroids (populated below after centroid_lookup)
        # We need centroid_lookup first, so defer distance + premium calc
        pair_agg["_needs_distance"] = True

    elif metric == "pct_profitable":
        pred = ds._metro_pct_profitable
        if not pred.empty:
            filt = pred[(pred["year"] == pred_year) & (pred["quarter"] == pred_quarter)
                        & pred["origin_cbsa"].isin(top_codes) & pred["dest_cbsa"].isin(top_codes)]
            pair_agg = filt[["origin_cbsa", "dest_cbsa", "pct_profitable"]].copy()
            pair_agg["_val"] = pair_agg["pct_profitable"]
        else:
            pair_agg = pd.DataFrame(columns=["origin_cbsa", "dest_cbsa", "_val"])

    elif metric == "entry_threat":
        pred = ds._metro_entry_threat
        if not pred.empty:
            filt = pred[(pred["year"] == pred_year) & (pred["quarter"] == pred_quarter)
                        & pred["origin_cbsa"].isin(top_codes) & pred["dest_cbsa"].isin(top_codes)]
            pair_agg = filt[["origin_cbsa", "dest_cbsa", "entry_threat"]].copy()
            pair_agg["_val"] = pair_agg["entry_threat"]
        else:
            pair_agg = pd.DataFrame(columns=["origin_cbsa", "dest_cbsa", "_val"])

    else:  # passengers (default)
        pair_agg = pairs.groupby(["origin_cbsa", "dest_cbsa"], as_index=False)["total_passengers"].sum()
        pair_agg["_val"] = pair_agg["total_passengers"]

    # Compute metro centroids from crosswalk (average lat/lng of airports in each CBSA)
    cw = ds.airport_cbsa_crosswalk
    centroid_lookup = {}
    if not cw.empty and {"cbsa_code", "latitude", "longitude"}.issubset(cw.columns):
        cbsa_coords = (
            cw[cw["cbsa_code"].notna()]
            .groupby("cbsa_code", as_index=False)
            .agg(lat=("latitude", "mean"), lng=("longitude", "mean"))
        )
        for _, cr in cbsa_coords.iterrows():
            centroid_lookup[str(cr["cbsa_code"])] = (
                round(float(cr["lat"]), 4),
                round(float(cr["lng"]), 4),
            )

    # Finish fare_premium calculation now that centroid_lookup is available
    if metric == "fare_premium" and "_needs_distance" in pair_agg.columns:
        pair_agg["distance"] = pair_agg.apply(
            lambda r: _haversine(
                *(centroid_lookup.get(str(r["origin_cbsa"]), (0, 0))),
                *(centroid_lookup.get(str(r["dest_cbsa"]), (0, 0))),
            ),
            axis=1,
        )
        valid = pair_agg[(pair_agg["distance"] > 50) & (pair_agg["avg_fare"] > 0)]
        if not valid.empty:
            avg_cpm = (
                (valid["avg_fare"] * valid["_total_pax"]).sum()
                / (valid["distance"] * valid["_total_pax"]).sum()
            )
        else:
            avg_cpm = 0
        pair_agg["expected"] = avg_cpm * pair_agg["distance"]
        pair_agg["_val"] = np.where(
            pair_agg["expected"] > 0,
            (pair_agg["avg_fare"] / pair_agg["expected"]) - 1,
            np.nan,
        )
        pair_agg.drop(columns=["_needs_distance"], inplace=True)

    # Ordered list of metros (by rank)
    ordered = metro_rank.sort_values("total_passengers", ascending=False)

    # Short name helper
    def short_name(full_name: str) -> str:
        return full_name.split("-")[0].split(",")[0].strip()

    # Per-metro weighted avg fare
    metro_fare = cur.copy()
    metro_fare["_fare_x_pax"] = metro_fare["avg_fare"] * metro_fare["total_passengers"]
    metro_fare_agg = metro_fare.groupby("origin_cbsa", as_index=False).agg(
        _fare_x_pax=("_fare_x_pax", "sum"), _total_pax=("total_passengers", "sum")
    )
    metro_fare_agg["avg_fare"] = np.where(
        metro_fare_agg["_total_pax"] > 0,
        metro_fare_agg["_fare_x_pax"] / metro_fare_agg["_total_pax"],
        np.nan,
    )
    metro_fare_lookup = dict(zip(metro_fare_agg["origin_cbsa"].astype(str), metro_fare_agg["avg_fare"]))

    # Per-metro YoY growth
    metro_cur_pax = cur.groupby("origin_cbsa", as_index=False)["total_passengers"].sum()
    prev_year = year - 1
    prev_all = summary[(summary["year"] == prev_year) & (summary["quarter"] == quarter)]
    metro_prev_pax = prev_all.groupby("origin_cbsa", as_index=False)["total_passengers"].sum()
    metro_prev_pax = metro_prev_pax.rename(columns={"total_passengers": "prev_pax"})
    metro_growth = metro_cur_pax.merge(metro_prev_pax, on="origin_cbsa", how="left")
    metro_growth["yoy_growth"] = np.where(
        metro_growth["prev_pax"] > 0,
        (metro_growth["total_passengers"] - metro_growth["prev_pax"]) / metro_growth["prev_pax"],
        np.nan,
    )
    metro_growth_lookup = dict(zip(metro_growth["origin_cbsa"].astype(str), metro_growth["yoy_growth"]))

    # Per-metro connect share (aggregate across all outbound pairs)
    metro_connect_lookup = {}
    if "total_pax_t100" in cur.columns:
        metro_connect = cur.groupby("origin_cbsa", as_index=False).agg(
            _od=("total_passengers", "sum"), _ns=("total_pax_t100", "sum")
        )
        metro_connect["connect_share"] = np.where(
            metro_connect["_od"] > 0,
            1 - (metro_connect["_ns"].fillna(0) / metro_connect["_od"]),
            np.nan,
        )
        metro_connect["connect_share"] = metro_connect["connect_share"].clip(0, 1)
        metro_connect_lookup = dict(
            zip(metro_connect["origin_cbsa"].astype(str), metro_connect["connect_share"])
        )

    # Per-metro ML prediction stats (mean pct_profitable, max entry_threat across outbound pairs)
    metro_pct_profitable_lookup = {}
    metro_entry_threat_lookup = {}
    # Determine the prediction period to use for per-metro stats
    if metric in ("pct_profitable", "entry_threat"):
        _ml_year, _ml_quarter = pred_year, pred_quarter
    else:
        # Use latest available prediction period for polygon coloring on non-ML metrics
        _ml_year, _ml_quarter = None, None
    if not ds._metro_pct_profitable.empty:
        _py, _pq = _ml_year, _ml_quarter
        if _py is None:
            _latest = ds._metro_pct_profitable.sort_values(["year", "quarter"]).iloc[-1]
            _py, _pq = int(_latest["year"]), int(_latest["quarter"])
        prof_filt = ds._metro_pct_profitable[
            (ds._metro_pct_profitable["year"] == _py) & (ds._metro_pct_profitable["quarter"] == _pq)
        ]
        if not prof_filt.empty:
            metro_prof = prof_filt.groupby("origin_cbsa", as_index=False)["pct_profitable"].mean()
            metro_pct_profitable_lookup = dict(
                zip(metro_prof["origin_cbsa"].astype(str), metro_prof["pct_profitable"])
            )
    if not ds._metro_entry_threat.empty:
        _py2, _pq2 = _ml_year, _ml_quarter
        if _py2 is None:
            _latest2 = ds._metro_entry_threat.sort_values(["year", "quarter"]).iloc[-1]
            _py2, _pq2 = int(_latest2["year"]), int(_latest2["quarter"])
        entry_filt = ds._metro_entry_threat[
            (ds._metro_entry_threat["year"] == _py2) & (ds._metro_entry_threat["quarter"] == _pq2)
        ]
        if not entry_filt.empty:
            metro_ent = entry_filt.groupby("origin_cbsa", as_index=False)["entry_threat"].max()
            metro_entry_threat_lookup = dict(
                zip(metro_ent["origin_cbsa"].astype(str), metro_ent["entry_threat"])
            )

    metros_out = []
    for _, r in ordered.iterrows():
        code = str(r["origin_cbsa"])
        lat, lng = centroid_lookup.get(code, (None, None))
        metros_out.append({
            "cbsa_code": code,
            "cbsa_name": str(r["origin_cbsa_name"]),
            "short_name": short_name(str(r["origin_cbsa_name"])),
            "lat": lat,
            "lng": lng,
            "total_passengers": _safe_float(r["total_passengers"]),
            "avg_fare": _safe_float(metro_fare_lookup.get(code)),
            "yoy_growth": _safe_float(metro_growth_lookup.get(code)),
            "connect_share": _safe_float(metro_connect_lookup.get(code)),
            "pct_profitable": _safe_float(metro_pct_profitable_lookup.get(code)),
            "entry_threat": _safe_float(metro_entry_threat_lookup.get(code)),
        })

    # Build flat pairs list (skip nulls and self-pairs)
    pairs_out = []
    for _, r in pair_agg.iterrows():
        o = str(r["origin_cbsa"])
        d = str(r["dest_cbsa"])
        if o == d:
            continue
        val = _safe_float(r["_val"])
        if val is None:
            continue
        pairs_out.append({"origin": o, "dest": d, "value": val})

    resp = {
        "period": {"year": year, "quarter": quarter},
        "metric": metric,
        "metros": metros_out,
        "pairs": pairs_out,
    }
    if prediction_period is not None:
        resp["prediction_period"] = prediction_period

    return jsonable_encoder(resp)


_cbsa_boundaries_cache: dict | None = None


@router.get("/metro/cbsa-boundaries")
def metro_cbsa_boundaries(request: Request) -> Any:
    """Return simplified CBSA boundary polygons for metros with airline data."""
    global _cbsa_boundaries_cache
    if _cbsa_boundaries_cache is not None:
        return JSONResponse(content=_cbsa_boundaries_cache)

    import geopandas as gpd
    from shapely.geometry import mapping

    ds = get_data_service(request)
    settings = ds.settings

    geojson_path = settings.crosswalks_dir / "cbsa" / "cbsa.geojson"
    if not geojson_path.exists():
        raise HTTPException(status_code=404, detail="CBSA GeoJSON not found")

    # Determine which CBSAs have airline data
    summary = ds.metro_market_summary
    if summary.empty:
        _cbsa_boundaries_cache = {"type": "FeatureCollection", "features": []}
        return JSONResponse(content=_cbsa_boundaries_cache)

    active_cbsas = set(summary["origin_cbsa"].astype(str).unique()) | set(
        summary["dest_cbsa"].astype(str).unique()
    )

    gdf = gpd.read_file(geojson_path)
    gdf = gdf[gdf["GEOID"].astype(str).isin(active_cbsas)].copy()

    # Simplify geometries (~500m tolerance)
    gdf["geometry"] = gdf["geometry"].simplify(tolerance=0.005, preserve_topology=True)

    features = []
    for _, row in gdf.iterrows():
        features.append({
            "type": "Feature",
            "properties": {
                "geoid": str(row["GEOID"]),
                "name": row["NAME"],
            },
            "geometry": mapping(row["geometry"]),
        })

    result = {"type": "FeatureCollection", "features": features}
    _cbsa_boundaries_cache = result
    return JSONResponse(content=result)


@router.get("/metro/{cbsa_code}")
def metro_detail(
    request: Request,
    cbsa_code: str,
    year: int | None = Query(None),
    quarter: int | None = Query(None),
) -> Any:
    """Metro detail: airports, top destination metros, carrier mix, summary stats."""
    ds = get_data_service(request)
    summary = ds.metro_market_summary
    demand = ds.metro_demand
    crosswalk = ds.airport_cbsa_crosswalk

    if summary.empty:
        raise HTTPException(status_code=404, detail="Metro data not loaded")

    # Resolve period
    if year is None or quarter is None:
        latest = summary.sort_values(["year", "quarter"]).iloc[-1]
        year = int(latest["year"])
        quarter = int(latest["quarter"])

    # --- Metro info ---
    cbsa_rows = summary[summary["origin_cbsa"] == cbsa_code]
    if cbsa_rows.empty:
        raise HTTPException(status_code=404, detail=f"Metro {cbsa_code} not found")
    cbsa_name = str(cbsa_rows["origin_cbsa_name"].iloc[0])

    # --- Airports in this metro ---
    airports = []
    if not crosswalk.empty and "cbsa_code" in crosswalk.columns:
        apt_rows = crosswalk[crosswalk["cbsa_code"] == cbsa_code]
        for _, a in apt_rows.iterrows():
            airports.append({
                "airport_code": str(a["airport_code"]),
                "latitude": _safe_float(a.get("latitude")),
                "longitude": _safe_float(a.get("longitude")),
            })

    # --- Summary stats for the period ---
    period = summary[
        (summary["origin_cbsa"] == cbsa_code)
        & (summary["year"] == year)
        & (summary["quarter"] == quarter)
    ]
    total_pax = period["total_passengers"].sum() if not period.empty else 0
    avg_fare = None
    if not period.empty and period["total_passengers"].sum() > 0:
        avg_fare = (period["avg_fare"] * period["total_passengers"]).sum() / period["total_passengers"].sum()

    # --- Top destination metros ---
    top_dests = []
    if not period.empty:
        dest_agg = period.groupby(["dest_cbsa", "dest_cbsa_name"], as_index=False).agg(
            passengers=("total_passengers", "sum"),
            avg_fare=("avg_fare", "mean"),
        ).sort_values("passengers", ascending=False).head(20)
        for _, d in dest_agg.iterrows():
            top_dests.append({
                "cbsa_code": str(d["dest_cbsa"]),
                "cbsa_name": str(d["dest_cbsa_name"]),
                "passengers": _safe_float(d["passengers"]),
                "avg_fare": _safe_float(d["avg_fare"]),
            })

    # --- Carrier mix ---
    carriers = []
    total_distinct_carriers = 0
    if not demand.empty:
        carrier_period = demand[
            (demand["origin_cbsa"] == cbsa_code)
            & (demand["year"] == year)
            & (demand["quarter"] == quarter)
        ]
        if not carrier_period.empty:
            carrier_agg = carrier_period.groupby("carrier", as_index=False).agg(
                passengers=("passengers", "sum"),
                avg_fare=("avg_fare", "mean"),
            ).sort_values("passengers", ascending=False)
            total_distinct_carriers = len(carrier_agg)
            total_carrier_pax = carrier_agg["passengers"].sum()
            for _, c in carrier_agg.iterrows():
                carriers.append({
                    "carrier": str(c["carrier"]),
                    "carrier_name": _resolve_carrier_name(ds, str(c["carrier"])),
                    "passengers": _safe_float(c["passengers"]),
                    "pax_share": _safe_float(c["passengers"] / total_carrier_pax) if total_carrier_pax > 0 else None,
                    "avg_fare": _safe_float(c["avg_fare"]),
                })

    return jsonable_encoder({
        "cbsa_code": cbsa_code,
        "cbsa_name": cbsa_name,
        "period": {"year": year, "quarter": quarter},
        "airports": airports,
        "stats": {
            "total_passengers": _safe_float(total_pax),
            "avg_fare": _safe_float(avg_fare),
            "destination_count": len(top_dests),
            "carrier_count": total_distinct_carriers,
        },
        "top_destinations": top_dests,
        "carriers": carriers,
    })


@router.get("/metro/{cbsa_code}/markets")
def metro_markets(
    request: Request,
    cbsa_code: str,
    direction: str = Query("outbound", description="outbound | inbound | both"),
    q: str = Query("", description="Search destination metro name"),
    sort_by: str = Query("total_passengers"),
    sort_dir: str = Query("desc"),
    year: int | None = Query(None),
    quarter: int | None = Query(None),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
) -> Any:
    """Paginated O-D market pairs for a metro."""
    ds = get_data_service(request)
    summary = ds.metro_market_summary
    if summary.empty:
        return jsonable_encoder({"markets": [], "total": 0})

    if year is None or quarter is None:
        latest = summary.sort_values(["year", "quarter"]).iloc[-1]
        year = int(latest["year"])
        quarter = int(latest["quarter"])

    period = summary[(summary["year"] == year) & (summary["quarter"] == quarter)]

    if direction == "outbound":
        markets = period[period["origin_cbsa"] == cbsa_code].copy()
    elif direction == "inbound":
        markets = period[period["dest_cbsa"] == cbsa_code].copy()
    else:
        markets = period[
            (period["origin_cbsa"] == cbsa_code) | (period["dest_cbsa"] == cbsa_code)
        ].copy()

    if q:
        markets = markets[
            markets["origin_cbsa_name"].str.contains(q, case=False, na=False)
            | markets["dest_cbsa_name"].str.contains(q, case=False, na=False)
        ]

    total = len(markets)
    if sort_by in markets.columns:
        markets = markets.sort_values(sort_by, ascending=(sort_dir == "asc"), na_position="last")

    page = markets.iloc[offset : offset + limit]

    rows = []
    for _, r in page.iterrows():
        rows.append({
            "origin_cbsa": str(r["origin_cbsa"]),
            "origin_cbsa_name": str(r["origin_cbsa_name"]),
            "dest_cbsa": str(r["dest_cbsa"]),
            "dest_cbsa_name": str(r["dest_cbsa_name"]),
            "total_passengers": _safe_float(r.get("total_passengers")),
            "avg_fare": _safe_float(r.get("avg_fare")),
            "carrier_count": int(r["carrier_count"]) if pd.notna(r.get("carrier_count")) else None,
            "hhi": _safe_float(r.get("hhi")),
            "load_factor": _safe_float(r.get("load_factor")),
            "total_seats": _safe_float(r.get("total_seats")),
            "total_departures": _safe_float(r.get("total_departures")),
        })

    return jsonable_encoder({
        "markets": rows,
        "total": total,
        "period": {"year": year, "quarter": quarter},
    })


@router.get("/metro/{cbsa_code}/airports")
def metro_airports(
    request: Request,
    cbsa_code: str,
    year: int | None = Query(None),
    quarter: int | None = Query(None),
) -> Any:
    """Airport breakdown within metro: per-airport traffic share, carriers, top destinations."""
    ds = get_data_service(request)
    shares = ds.metro_airport_shares
    crosswalk = ds.airport_cbsa_crosswalk

    if shares.empty:
        return jsonable_encoder({"airports": [], "cbsa_code": cbsa_code})

    if year is None or quarter is None:
        latest = shares.sort_values(["year", "quarter"]).iloc[-1]
        year = int(latest["year"])
        quarter = int(latest["quarter"])

    # CBSA name
    cbsa_name = None
    if not crosswalk.empty:
        name_rows = crosswalk.loc[crosswalk["cbsa_code"] == cbsa_code, "cbsa_name"]
        if not name_rows.empty:
            cbsa_name = str(name_rows.iloc[0])

    period = shares[
        (shares["cbsa_code"] == cbsa_code)
        & (shares["year"] == year)
        & (shares["quarter"] == quarter)
    ]

    airports = []
    for _, r in period.sort_values("passengers", ascending=False).iterrows():
        airports.append({
            "airport_code": str(r["airport_code"]),
            "passengers": _safe_float(r["passengers"]),
            "pax_share": _safe_float(r["pax_share"]),
            "metro_total_passengers": _safe_float(r["metro_total_passengers"]),
        })

    return jsonable_encoder({
        "cbsa_code": cbsa_code,
        "cbsa_name": cbsa_name,
        "period": {"year": year, "quarter": quarter},
        "airports": airports,
    })


@router.get("/metro/{cbsa_code}/airport-connections")
def metro_airport_connections(
    request: Request,
    cbsa_code: str,
    year: int | None = Query(None),
    quarter: int | None = Query(None),
    limit: int = Query(50, ge=1, le=200),
) -> Any:
    """Airport-level connections within a CBSA for drill-down mode.

    Returns airports in the metro with coordinates + pax share, plus
    their top connections with ML scores.
    """
    ds = get_data_service(request)
    cw = ds.airport_cbsa_crosswalk
    shares = ds.metro_airport_shares

    if cw.empty:
        return jsonable_encoder({
            "cbsa_code": cbsa_code,
            "airports": [],
            "connections": [],
        })

    # Get airports in this CBSA
    metro_airports_df = cw[cw["cbsa_code"] == cbsa_code].copy()
    if metro_airports_df.empty:
        return jsonable_encoder({
            "cbsa_code": cbsa_code,
            "airports": [],
            "connections": [],
        })

    airport_codes = metro_airports_df["airport_code"].unique().tolist()

    # CBSA name
    cbsa_name = None
    if "cbsa_name" in metro_airports_df.columns:
        names = metro_airports_df["cbsa_name"].dropna()
        if not names.empty:
            cbsa_name = str(names.iloc[0])

    # Determine period
    if year is None or quarter is None:
        prof = ds.route_profitability_preds
        if not prof.empty and "year" in prof.columns:
            latest = prof.sort_values(["year", "quarter"]).iloc[-1]
            year = int(latest["year"])
            quarter = int(latest["quarter"])
        elif not shares.empty:
            latest = shares.sort_values(["year", "quarter"]).iloc[-1]
            year = int(latest["year"])
            quarter = int(latest["quarter"])
        else:
            year, quarter = 2025, 2

    # Build airports list with coordinates and pax share
    airports_out = []
    for _, row in metro_airports_df.iterrows():
        code = str(row["airport_code"])
        lat = _safe_float(row.get("latitude"))
        lng = _safe_float(row.get("longitude"))

        pax_share = None
        if not shares.empty:
            share_row = shares[
                (shares["airport_code"] == code)
                & (shares["cbsa_code"] == cbsa_code)
                & (shares["year"] == year)
                & (shares["quarter"] == quarter)
            ]
            if not share_row.empty:
                pax_share = _safe_float(share_row.iloc[0].get("pax_share"))

        airports_out.append({
            "airport_code": code,
            "latitude": lat,
            "longitude": lng,
            "pax_share": pax_share,
        })

    # Build connections: top routes from these airports with ML scores
    connections = []

    prof = ds.route_profitability_preds
    if not prof.empty:
        prof_sub = prof[
            prof["origin"].isin(airport_codes)
            & (prof["year"] == year)
            & (prof["quarter"] == quarter)
        ].copy()

        if "proba_random_forest" in prof_sub.columns:
            prof_sub["score"] = pd.to_numeric(prof_sub["proba_random_forest"], errors="coerce")
        else:
            prof_sub["score"] = 0.5

        # Get entry threat scores per destination
        entry = ds.competitive_entry_preds
        entry_lookup = {}
        if not entry.empty:
            entry_sub = entry[
                entry["origin"].isin(airport_codes)
                & (entry["year"] == year)
                & (entry["quarter"] == quarter)
            ]
            proba_col = "proba_random_forest" if "proba_random_forest" in entry_sub.columns else "proba_gradient_boosting"
            if proba_col in entry_sub.columns:
                entry_agg = (
                    entry_sub.groupby(["origin", "destination"], as_index=False)
                    [proba_col].max()
                    .rename(columns={proba_col: "entry_threat"})
                )
                for _, erow in entry_agg.iterrows():
                    entry_lookup[(str(erow["origin"]), str(erow["destination"]))] = _safe_float(erow["entry_threat"])

        # Get destination coords from airports lookup
        al = ds.airports_lookup
        dest_coords = {}
        if not al.empty and "code" in al.columns:
            for _, arow in al.iterrows():
                code = str(arow["code"])
                lat = _safe_float(arow.get("latitude"))
                lng = _safe_float(arow.get("longitude"))
                if lat is not None and lng is not None:
                    dest_coords[code] = (lat, lng)

        # Sort by score and take top N
        prof_sub = prof_sub.sort_values("score", ascending=False).head(limit)

        for _, row in prof_sub.iterrows():
            origin = str(row["origin"])
            dest = str(row["destination"])
            pax = _safe_float(row.get("passengers"))
            score = _safe_float(row.get("score"))
            et = entry_lookup.get((origin, dest))

            dest_lat, dest_lng = dest_coords.get(dest, (None, None))

            connections.append({
                "origin": origin,
                "destination": dest,
                "passengers": pax,
                "profitability_score": score,
                "entry_threat": et,
                "dest_latitude": dest_lat,
                "dest_longitude": dest_lng,
            })

    return jsonable_encoder({
        "cbsa_code": cbsa_code,
        "cbsa_name": cbsa_name,
        "period": {"year": year, "quarter": quarter},
        "airports": airports_out,
        "connections": connections,
    })


@router.get("/metro/{origin_cbsa}/{dest_cbsa}")
def metro_pair_detail(
    request: Request,
    origin_cbsa: str,
    dest_cbsa: str,
    year: int | None = Query(None),
    quarter: int | None = Query(None),
) -> Any:
    """Metro-pair detail: carrier breakdown, quarterly time series, airport-pair decomposition."""
    ds = get_data_service(request)
    demand = ds.metro_demand
    supply = ds.metro_supply
    summary = ds.metro_market_summary

    if demand.empty:
        raise HTTPException(status_code=404, detail="Metro demand data not loaded")

    # Resolve period
    if year is None or quarter is None:
        latest = summary.sort_values(["year", "quarter"]).iloc[-1] if not summary.empty else None
        if latest is None:
            raise HTTPException(status_code=404, detail="No metro data")
        year = int(latest["year"])
        quarter = int(latest["quarter"])

    pair_demand = demand[
        (demand["origin_cbsa"] == origin_cbsa) & (demand["dest_cbsa"] == dest_cbsa)
    ]
    if pair_demand.empty:
        raise HTTPException(status_code=404, detail=f"No data for metro pair {origin_cbsa}→{dest_cbsa}")

    origin_name = str(pair_demand["origin_cbsa_name"].iloc[0])
    dest_name = str(pair_demand["dest_cbsa_name"].iloc[0])

    # --- Quarterly time series ---
    ts = pair_demand.groupby(["year", "quarter"], as_index=False).agg(
        passengers=("passengers", "sum"),
        avg_fare=("avg_fare", "mean"),
    ).sort_values(["year", "quarter"])

    time_series = []
    for _, row in ts.iterrows():
        time_series.append({
            "year": int(row["year"]),
            "quarter": int(row["quarter"]),
            "label": f"{int(row['year'])}Q{int(row['quarter'])}",
            "passengers": _safe_float(row["passengers"]),
            "avg_fare": _safe_float(row["avg_fare"]),
        })

    # --- Carrier breakdown for the period ---
    period_demand = pair_demand[
        (pair_demand["year"] == year) & (pair_demand["quarter"] == quarter)
    ]
    total_pax = period_demand["passengers"].sum()
    carrier_rows = period_demand.sort_values("passengers", ascending=False)

    carriers = []
    for _, c in carrier_rows.iterrows():
        carriers.append({
            "carrier": str(c["carrier"]),
            "carrier_name": _resolve_carrier_name(ds, str(c["carrier"])),
            "passengers": _safe_float(c["passengers"]),
            "pax_share": _safe_float(c["passengers"] / total_pax) if total_pax > 0 else None,
            "avg_fare": _safe_float(c["avg_fare"]),
        })

    # --- Airport-pair decomposition ---
    # Go back to raw MCQ to see which airports carry traffic
    mcq = ds.market_carrier_quarter
    crosswalk = ds.airport_cbsa_crosswalk
    airport_pairs = []

    if not mcq.empty and not crosswalk.empty:
        cw = crosswalk[["airport_code", "cbsa_code"]].dropna(subset=["cbsa_code"])
        origin_airports = set(cw.loc[cw["cbsa_code"] == origin_cbsa, "airport_code"])
        dest_airports = set(cw.loc[cw["cbsa_code"] == dest_cbsa, "airport_code"])

        if origin_airports and dest_airports:
            ap_data = mcq[
                (mcq["origin"].isin(origin_airports))
                & (mcq["destination"].isin(dest_airports))
                & (mcq["year"] == year)
                & (mcq["quarter"] == quarter)
            ]
            if not ap_data.empty:
                ap_agg = ap_data.groupby(["origin", "destination"], as_index=False).agg(
                    passengers=("passengers", "sum"),
                    avg_fare=("fare", "mean"),
                ).sort_values("passengers", ascending=False)

                for _, a in ap_agg.iterrows():
                    airport_pairs.append({
                        "origin": str(a["origin"]),
                        "destination": str(a["destination"]),
                        "passengers": _safe_float(a["passengers"]),
                        "avg_fare": _safe_float(a["avg_fare"]),
                        "pax_share": _safe_float(a["passengers"] / total_pax) if total_pax > 0 else None,
                    })

    return jsonable_encoder({
        "origin_cbsa": origin_cbsa,
        "origin_name": origin_name,
        "dest_cbsa": dest_cbsa,
        "dest_name": dest_name,
        "period": {"year": year, "quarter": quarter},
        "time_series": time_series,
        "carriers": carriers,
        "airport_pairs": airport_pairs,
    })


# ---------------------------------------------------------------------------
# ML drill-down endpoints
# ---------------------------------------------------------------------------


@router.get("/ml/feature-importances")
def ml_feature_importances(request: Request) -> Any:
    """Return pre-computed feature importances for both ML models."""
    ds = get_data_service(request)
    return jsonable_encoder(ds.feature_importances)


@router.get("/airport/{airport_code}/ml-scores")
def airport_ml_scores(
    request: Request,
    airport_code: str,
    model: str = Query("route_classification", description="route_classification or competitive_entry"),
    limit: int = Query(20, ge=1, le=100),
    year: int | None = Query(None),
    quarter: int | None = Query(None),
) -> Any:
    """Top routes from a specific origin airport ranked by ML score, with feature values."""
    ds = get_data_service(request)
    airport_code = airport_code.strip().upper()

    fi = ds.feature_importances.get(model, {})

    if model == "route_classification":
        preds = ds.route_profitability_preds
        features_df = ds.route_features
        proba_col = "proba_random_forest"
        join_keys = ["origin", "destination", "year", "quarter"]
    elif model == "competitive_entry":
        preds = ds.competitive_entry_preds
        features_df = ds.competitive_scores
        proba_col = "proba_random_forest"
        if proba_col not in (preds.columns if not preds.empty else []):
            proba_col = "proba_gradient_boosting"
        join_keys = ["origin", "destination", "year", "quarter", "carrier"]
    else:
        raise HTTPException(status_code=400, detail=f"Unknown model: {model}")

    if preds.empty:
        return jsonable_encoder({
            "airport": airport_code,
            "model": model,
            "routes": [],
            "feature_importances": [],
        })

    # Filter to origin airport
    subset = preds[preds["origin"] == airport_code].copy()

    # Filter to period if specified
    if year is not None and quarter is not None:
        subset = subset[(subset["year"] == year) & (subset["quarter"] == quarter)]
    else:
        # Use latest available period
        if not subset.empty:
            latest = subset.sort_values(["year", "quarter"]).iloc[-1]
            subset = subset[
                (subset["year"] == latest["year"]) & (subset["quarter"] == latest["quarter"])
            ]

    if subset.empty:
        return jsonable_encoder({
            "airport": airport_code,
            "model": model,
            "routes": [],
            "feature_importances": [],
        })

    # Sort by score
    if proba_col in subset.columns:
        subset[proba_col] = pd.to_numeric(subset[proba_col], errors="coerce")
        subset = subset.sort_values(proba_col, ascending=False)
    subset = subset.head(limit)

    # Join feature values
    feature_names = fi.get("features", [])
    if not features_df.empty and feature_names:
        available_keys = [k for k in join_keys if k in features_df.columns and k in subset.columns]
        if available_keys:
            feat_cols = [c for c in feature_names if c in features_df.columns]
            if feat_cols:
                feat_subset = features_df[available_keys + feat_cols].drop_duplicates(subset=available_keys)
                subset = subset.merge(feat_subset, on=available_keys, how="left")

    # Build response
    routes = []
    for _, row in subset.iterrows():
        score = _safe_float(row.get(proba_col))
        dest = str(row.get("destination", ""))
        pax = _safe_float(row.get("passengers"))
        carrier = str(row.get("carrier", "")) if "carrier" in row.index else None

        features = {}
        for fname in feature_names:
            if fname in row.index:
                features[fname] = _safe_float(row[fname])

        entry = {"destination": dest, "score": score, "passengers": pax, "features": features}
        if carrier:
            entry["carrier"] = carrier
        routes.append(entry)

    # Feature importances for response
    fi_list = []
    for fname, imp, label in zip(
        fi.get("features", []),
        fi.get("importances", []),
        fi.get("labels", []),
    ):
        fi_list.append({"name": fname, "importance": imp, "label": label})

    return jsonable_encoder({
        "airport": airport_code,
        "model": model,
        "routes": routes,
        "feature_importances": fi_list,
    })


@router.get("/ml/route-suggestions")
def ml_route_suggestions(
    request: Request,
    airport: str = Query(..., description="Origin airport code (e.g. ATL)"),
    limit: int = Query(20, ge=1, le=100),
    min_score: float = Query(0.0, ge=0.0),
) -> Any:
    """New route suggestions: connecting-only O-D pairs ranked by opportunity score."""
    ds = get_data_service(request)
    airport = airport.strip().upper()

    candidates = ds.route_suggestion_candidates
    if candidates.empty:
        return jsonable_encoder({
            "airport": airport,
            "suggestions": [],
            "feature_importances": [],
        })

    subset = candidates[candidates["origin"] == airport].copy()

    if "opportunity_score" in subset.columns:
        subset["opportunity_score"] = pd.to_numeric(subset["opportunity_score"], errors="coerce")
        if min_score > 0:
            subset = subset[subset["opportunity_score"] >= min_score]
        subset = subset.sort_values("opportunity_score", ascending=False)

    subset = subset.head(limit)

    # ── Airport economics from route_contribution (display-only, Q3 2025) ──
    rc = ds.route_contribution
    airport_economics = None
    casm_curve_params = None
    predict_casm = lambda d: None  # noqa: E731 — replaced below if data exists
    if not rc.empty:
        rc_origin = rc[rc["origin"] == airport]
        if not rc_origin.empty:
            total_rev = rc_origin["prorated_base_revenue"].sum()
            total_cost = rc_origin["est_cost"].sum()
            total_asm = rc_origin["route_asm"].sum()
            if total_asm > 0 and total_rev > 0:
                avg_rasm = total_rev / total_asm
                avg_casm_val = total_cost / total_asm
                avg_spread = avg_rasm - avg_casm_val
                avg_margin = (total_rev - total_cost) / total_rev
                airport_economics = {
                    "avg_spread": _safe_float(avg_spread),
                    "avg_margin": _safe_float(avg_margin),
                    "avg_rasm": _safe_float(avg_rasm),
                    "avg_casm": _safe_float(avg_casm_val),
                    "route_count": len(rc_origin),
                }
        # Fit CASM(d) = V + F/d curve (local→scaled-global→global fallback)
        casm_curve_params, predict_casm = _build_casm_predictor(rc, airport)
        if casm_curve_params and airport_economics:
            airport_economics["casm_curve"] = casm_curve_params

    # ── Existing routes scatter data (for profitability frontier chart) ──
    existing_routes: list[dict] = []
    if not rc.empty:
        rc_origin = rc[rc["origin"] == airport]
        for _, r in rc_origin.iterrows():
            asm = r.get("route_asm")
            rev = r.get("prorated_base_revenue")
            rd = r.get("route_distance")
            if asm and asm > 0 and rev and rd and rd > 0:
                existing_routes.append({
                    "destination": str(r.get("destination", "")),
                    "carrier": str(r.get("carrier", "")),
                    "distance": _safe_float(rd),
                    "rasm": _safe_float(rev / asm),
                    "casm": _safe_float(r.get("casm")),
                })

    # ── Airport-level average load factor from T100 (latest quarter) ──
    t100 = ds.t100_carrier_routes
    origin_avg_lf = None
    carrier_lf_map = {}
    if not t100.empty:
        t100_apt = t100[t100["origin"] == airport]
        if not t100_apt.empty:
            latest_t100 = t100_apt.sort_values(["year", "quarter"])
            ly, lq = int(latest_t100.iloc[-1]["year"]), int(latest_t100.iloc[-1]["quarter"])
            t100_latest = t100_apt[(t100_apt["year"] == ly) & (t100_apt["quarter"] == lq)]
            total_pax = t100_latest["passengers_t100"].sum()
            total_seats = t100_latest["seats_t100"].sum()
            if total_seats > 0:
                origin_avg_lf = total_pax / total_seats
            # Per-carrier LF
            for c, grp in t100_latest.groupby("carrier"):
                c_seats = grp["seats_t100"].sum()
                if c_seats > 0:
                    carrier_lf_map[str(c)] = round(grp["passengers_t100"].sum() / c_seats, 4)

    suggestions = []
    for _, row in subset.iterrows():
        s = {
            "destination": str(row.get("destination", "")),
            "opportunity_score": _safe_float(row.get("opportunity_score")),
            "viability_probability": _safe_float(row.get("viability_probability")),
            "predicted_nonstop_pax": _safe_float(row.get("predicted_nonstop_pax")),
            "predicted_launch_pax": _safe_float(row.get("predicted_launch_pax")),
            "connecting_pax_estimate": _safe_float(row.get("connecting_pax_estimate")),
            "avg_fare": _safe_float(row.get("db1b_avg_fare")),
            "distance": _safe_float(row.get("distance")),
        }
        # Per-suggestion margin estimate using distance-adjusted CASM curve
        fare = row.get("db1b_avg_fare")
        dist = row.get("distance")
        est_casm = predict_casm(dist) if dist else None
        if est_casm is not None and origin_avg_lf and fare and dist and dist > 0 and origin_avg_lf > 0:
            est_rasm = (fare * origin_avg_lf) / dist
            est_spread = est_rasm - est_casm
            est_margin_pct = est_spread / est_rasm if est_rasm > 0 else None
            s["est_rasm"] = _safe_float(est_rasm)
            s["est_spread"] = _safe_float(est_spread)
            s["est_margin_pct"] = _safe_float(est_margin_pct)
            s["est_casm"] = _safe_float(est_casm)
        else:
            s["est_rasm"] = None
            s["est_spread"] = None
            s["est_margin_pct"] = None
            s["est_casm"] = None
        suggestions.append(s)

    # Feature importances for the route suggestion model
    fi = ds.feature_importances.get("route_suggestion", {})
    fi_list = []
    for fname, imp, label in zip(
        fi.get("features", []),
        fi.get("importances", []),
        fi.get("labels", []),
    ):
        fi_list.append({"name": fname, "importance": imp, "label": label})

    return jsonable_encoder({
        "airport": airport,
        "suggestions": suggestions,
        "feature_importances": fi_list,
        "airport_economics": airport_economics,
        "existing_routes": existing_routes,
        "origin_avg_lf": _safe_float(origin_avg_lf),
        "carrier_lf_map": carrier_lf_map,
    })


# ── Hub Strength ───────────────────────────────────────────────


def _get_archetype_map(ds, year: int, quarter: int) -> dict[tuple[str, str], dict]:
    """Lookup pre-computed hub archetype assignments + detail for a given period.

    Returns {(carrier, hub): {"archetype": ..., "roles": [...], "archetype_detail": {...}}}
    """
    import json as _json

    df = ds.hub_archetype_assignments
    if df.empty:
        return {}
    period = df[(df["year"] == year) & (df["quarter"] == quarter)]
    detail_cols = [
        "pct_intl_departures", "nonstop_destinations_intl",
        "dominant_intl_region", "dominant_region_share",
        "pct_europe", "pct_latam", "pct_asiapac", "pct_canada",
        "connecting_share", "seat_share", "stage_length_ratio",
        "gauge_ratio", "departure_rank",
    ]
    result = {}
    for _, r in period.iterrows():
        detail = {}
        for col in detail_cols:
            if col in r.index:
                val = r[col]
                if hasattr(val, "item"):
                    val = val.item()
                if isinstance(val, float) and (val != val):  # NaN check
                    val = None
                detail[col] = val
        # Parse roles from JSON string
        roles_raw = r.get("roles_json", "")
        try:
            roles = _json.loads(roles_raw) if roles_raw else [str(r["archetype"])]
        except (TypeError, _json.JSONDecodeError):
            roles = [str(r["archetype"])]
        result[(str(r["carrier"]), str(r["hub"]))] = {
            "archetype": str(r["archetype"]),
            "roles": roles,
            "archetype_detail": detail,
        }
    return result


@router.get("/hubs/leaderboard")
async def hub_leaderboard(request: Request):
    """Return airline-level hub strength rankings for the latest quarter.

    Enriched with system-level P&L (all 4 toggle variants), per-hub P&L,
    and carrier network baselines for the unified Economic Leaderboard view.
    """
    ds = get_data_service(request)
    airline_df = ds.hub_strength_airline
    hub_df = ds.hub_strength_scores

    if airline_df.empty:
        return jsonable_encoder({"period": None, "airlines": []})

    # Latest quarter
    latest_mask = airline_df["period_idx"] == airline_df["period_idx"].max()
    latest = airline_df[latest_mask].copy()
    latest_year = int(latest["year"].iloc[0]) if not latest.empty else None
    latest_quarter = int(latest["quarter"].iloc[0]) if not latest.empty else None

    # Rank by composite_score
    latest = latest.sort_values("composite_score", ascending=False).reset_index(drop=True)
    latest["rank"] = range(1, len(latest) + 1)

    # Carrier name lookup
    cl = ds.carrier_lookup
    carrier_name_map = {}
    if not cl.empty and {"carrier_code", "carrier_name"}.issubset(cl.columns):
        carrier_name_map = dict(zip(cl["carrier_code"], cl["carrier_name"].apply(_clean_carrier_name)))

    # ── Pre-compute P&L aggregation from hub_contribution ──
    hc = ds.hub_contribution
    # Per-carrier system aggregation: {carrier: {field: value}}
    carrier_pl_agg: dict[str, dict] = {}
    if not hc.empty and {"carrier", "hub"}.issubset(hc.columns):
        contrib_fields = [
            "hub_contribution", "hub_contribution_flat",
            "hub_contribution_adj", "hub_contribution_adj_flat",
        ]
        for c, grp in hc.groupby("carrier"):
            total_asm = grp["hub_asm"].sum() if "hub_asm" in grp.columns else 0
            agg: dict[str, Any] = {"system_asm": _safe_float(total_asm)}
            for f in contrib_fields:
                if f in grp.columns:
                    agg[f"system_{f.replace('hub_', '')}"] = _safe_float(grp[f].sum())
                else:
                    agg[f"system_{f.replace('hub_', '')}"] = None
            # ASM-weighted system spread for each variant
            for f in contrib_fields:
                spread_key = f"system_spread{''.join(f.replace('hub_contribution', '').split())}"
                if f in grp.columns and total_asm and total_asm > 0:
                    agg[spread_key] = _safe_float(grp[f].sum() / total_asm)
                else:
                    agg[spread_key] = None
            # is_ulcc flag
            if "is_ulcc" in grp.columns:
                agg["is_ulcc"] = bool(grp.iloc[0]["is_ulcc"])
            else:
                agg["is_ulcc"] = False
            carrier_pl_agg[str(c)] = agg

    # Per-carrier hub P&L maps: {carrier: {hub_code: {pl_fields}}}
    carrier_hub_pl: dict[str, dict[str, dict]] = {}
    if not hc.empty and {"carrier", "hub"}.issubset(hc.columns):
        for _, hc_row in hc.iterrows():
            c = str(hc_row["carrier"])
            hub_code = str(hc_row["hub"])
            if c not in carrier_hub_pl:
                carrier_hub_pl[c] = {}
            carrier_hub_pl[c][hub_code] = {
                "hub_revenue": _safe_float(hc_row.get("hub_revenue")),
                "hub_cost": _safe_float(hc_row.get("hub_cost")),
                "hub_cost_flat": _safe_float(hc_row.get("hub_cost_flat")),
                "hub_contribution": _safe_float(hc_row.get("hub_contribution")),
                "hub_contribution_flat": _safe_float(hc_row.get("hub_contribution_flat")),
                "hub_asm": _safe_float(hc_row.get("hub_asm")),
                "hub_pax": _safe_float(hc_row.get("hub_pax")),
                "route_count": int(hc_row.get("route_count", 0)) if pd.notna(hc_row.get("route_count")) else None,
                "rasm": _safe_float(hc_row.get("rasm")),
                "casm": _safe_float(hc_row.get("casm")),
                "casm_flat": _safe_float(hc_row.get("casm_flat")),
                "net_spread": _safe_float(hc_row.get("net_spread")),
                "net_spread_flat": _safe_float(hc_row.get("net_spread_flat")),
                "contribution_margin": _safe_float(hc_row.get("contribution_margin")),
                "contribution_margin_flat": _safe_float(hc_row.get("contribution_margin_flat")),
                "rasm_adj": _safe_float(hc_row.get("rasm_adj")),
                "net_spread_adj": _safe_float(hc_row.get("net_spread_adj")),
                "net_spread_adj_flat": _safe_float(hc_row.get("net_spread_adj_flat")),
                "hub_contribution_adj": _safe_float(hc_row.get("hub_contribution_adj")),
                "hub_contribution_adj_flat": _safe_float(hc_row.get("hub_contribution_adj_flat")),
                "contribution_margin_adj": _safe_float(hc_row.get("contribution_margin_adj")),
                "contribution_margin_adj_flat": _safe_float(hc_row.get("contribution_margin_adj_flat")),
            }

    # ── Latest-period carrier network baselines ──
    baselines = ds.carrier_network_baselines
    carrier_bl_map: dict[str, dict] = {}
    if not baselines.empty and latest_year is not None:
        bl_latest = baselines[
            (baselines["year"] == latest_year)
            & (baselines["quarter"] == latest_quarter)
        ]
        for _, b in bl_latest.iterrows():
            c = str(b.get("carrier", ""))
            carrier_bl_map[c] = {
                "avg_stage_length": _safe_float(b.get("net_avg_stage_length")),
                "avg_gauge": _safe_float(b.get("net_avg_gauge")),
                "net_total_seats": _safe_float(b.get("net_total_seats")),
            }

    # ── System-level fleet age from hub_dna_clusters ──
    dna_df = ds.hub_dna_clusters
    carrier_fleet_age: dict[str, float] = {}
    if not dna_df.empty and "fleet_age_proxy" in dna_df.columns and latest_year is not None:
        dna_latest = dna_df[
            (dna_df["year"] == latest_year) & (dna_df["quarter"] == latest_quarter)
        ] if {"year", "quarter"}.issubset(dna_df.columns) else dna_df
        if not dna_latest.empty:
            dep_col = "total_departures" if "total_departures" in dna_latest.columns else None
            for c, grp in dna_latest.groupby("carrier"):
                valid = grp.dropna(subset=["fleet_age_proxy"])
                if valid.empty:
                    continue
                if dep_col and dep_col in valid.columns:
                    deps = valid[dep_col].fillna(0)
                    total_deps = deps.sum()
                    if total_deps > 0:
                        carrier_fleet_age[str(c)] = float(
                            (valid["fleet_age_proxy"] * deps).sum() / total_deps
                        )
                    else:
                        carrier_fleet_age[str(c)] = float(valid["fleet_age_proxy"].mean())
                else:
                    carrier_fleet_age[str(c)] = float(valid["fleet_age_proxy"].mean())

    # Per-hub fleet age lookup (carrier, hub) -> age
    hub_fleet_age_lookup: dict[tuple[str, str], float] = {}
    if not dna_df.empty and "fleet_age_proxy" in dna_df.columns:
        _dna_for_hubs = dna_df
        if latest_year is not None and {"year", "quarter"}.issubset(dna_df.columns):
            _filtered = dna_df[
                (dna_df["year"] == latest_year) & (dna_df["quarter"] == latest_quarter)
            ]
            if not _filtered.empty:
                _dna_for_hubs = _filtered
        for _, _r in _dna_for_hubs.iterrows():
            if pd.notna(_r.get("fleet_age_proxy")):
                hub_fleet_age_lookup[(str(_r["carrier"]), str(_r["hub"]))] = round(
                    float(_r["fleet_age_proxy"]), 1
                )

    # ── System-level intensity summary ──
    sys_intensity = ds.hub_intensity_system
    carrier_sys_map: dict[str, dict] = {}
    if not sys_intensity.empty and latest_year is not None:
        sys_latest = sys_intensity[
            (sys_intensity["year"] == latest_year)
            & (sys_intensity["quarter"] == latest_quarter)
        ]
        for _, s in sys_latest.iterrows():
            c = str(s.get("carrier", ""))
            carrier_sys_map[c] = {
                "system_circuity": _safe_float(s.get("system_circuity")),
                "system_connecting_rate": _safe_float(s.get("system_connecting_rate")),
                "system_feeder_capture": _safe_float(s.get("system_feeder_capture")),
                "hub_concentration_hhi": _safe_float(s.get("hub_concentration_hhi")),
                "intl_depth": _safe_float(s.get("intl_depth")),
                "avg_market_multiplier": _safe_float(s.get("avg_market_multiplier")),
                "demand_alignment_mix": {
                    "funnel": int(s.get("n_funnel_hubs", 0)) if pd.notna(s.get("n_funnel_hubs")) else 0,
                    "anchor": int(s.get("n_anchor_hubs", 0)) if pd.notna(s.get("n_anchor_hubs")) else 0,
                    "balanced": int(s.get("n_balanced_hubs", 0)) if pd.notna(s.get("n_balanced_hubs")) else 0,
                },
            }

    # Build per-airline hub lists from hub_df (latest quarter)
    hub_latest = hub_df[
        (hub_df["year"] == latest_year) & (hub_df["quarter"] == latest_quarter)
    ].copy() if latest_year else pd.DataFrame()

    # Pre-computed archetype assignments (pure lookup, no inference)
    archetype_map = _get_archetype_map(ds, latest_year, latest_quarter) if latest_year else {}

    # ── Pre-compute intensity lookup maps for hub enrichment ──
    # hub_intensity_meta → feeder_capture_rate, demand_alignment, market_multiplier
    meta_lookup: dict[tuple[str, str], dict] = {}
    hi_meta = ds.hub_intensity_meta
    if not hi_meta.empty and latest_year is not None:
        hi_meta_latest = hi_meta[
            (hi_meta["year"] == latest_year) & (hi_meta["quarter"] == latest_quarter)
        ]
        for _, mr in hi_meta_latest.iterrows():
            key = (str(mr.get("carrier", "")), str(mr.get("hub", "")))
            meta_lookup[key] = {
                "feeder_capture_rate": _safe_float(mr.get("feeder_capture_rate")),
                "demand_alignment": str(mr["demand_alignment"]) if pd.notna(mr.get("demand_alignment")) else None,
                "market_multiplier": _safe_float(mr.get("market_multiplier")),
            }

    # hub_intensity_domestic → avg_circuity (pax-weighted across conn_types)
    circuity_lookup: dict[tuple[str, str], float] = {}
    hi_dom = ds.hub_intensity_domestic
    if not hi_dom.empty and latest_year is not None:
        hi_dom_latest = hi_dom[
            (hi_dom["year"] == latest_year) & (hi_dom["quarter"] == latest_quarter)
        ]
        for (c, h), grp in hi_dom_latest.groupby(["carrier", "hub"]):
            pax_col = "conn_pax" if "conn_pax" in grp.columns else "quarterly_pax"
            valid = grp.dropna(subset=["avg_circuity", pax_col])
            if not valid.empty:
                total_pax = valid[pax_col].sum()
                if total_pax > 0:
                    circuity_lookup[(str(c), str(h))] = float(
                        (valid["avg_circuity"] * valid[pax_col]).sum() / total_pax
                    )

    # hub_intensity_intl → intl_weekly_seats (sum across regions)
    intl_seats_lookup: dict[tuple[str, str], float] = {}
    hi_intl = ds.hub_intensity_intl
    if not hi_intl.empty and latest_year is not None:
        hi_intl_latest = hi_intl[
            (hi_intl["year"] == latest_year) & (hi_intl["quarter"] == latest_quarter)
        ]
        for (c, h), grp in hi_intl_latest.groupby(["carrier", "hub"]):
            if "weekly_seats" in grp.columns:
                intl_seats_lookup[(str(c), str(h))] = float(grp["weekly_seats"].sum())

    # Coordinate + CBSA lookup for hub geo enrichment
    cw = ds.airport_cbsa_crosswalk
    coord_map: dict[str, dict] = {}
    if not cw.empty and {"airport_code", "latitude", "longitude"}.issubset(cw.columns):
        for _, r in cw.iterrows():
            coord_map[str(r["airport_code"])] = {
                "lat": float(r["latitude"]) if pd.notna(r["latitude"]) else None,
                "lng": float(r["longitude"]) if pd.notna(r["longitude"]) else None,
                "cbsa_code": str(r["cbsa_code"]) if pd.notna(r.get("cbsa_code")) else None,
                "cbsa_name": str(r["cbsa_name"]) if pd.notna(r.get("cbsa_name")) else None,
            }

    airlines = []
    for _, row in latest.iterrows():
        carrier = str(row.get("carrier", ""))
        carrier_hubs = hub_latest[hub_latest["carrier"] == carrier].sort_values(
            "composite_score", ascending=False
        ) if not hub_latest.empty else pd.DataFrame()

        hub_pl_map = carrier_hub_pl.get(carrier, {})
        hubs_list = []
        for _, h in carrier_hubs.iterrows():
            hub_code = str(h.get("hub", ""))
            coords = coord_map.get(hub_code, {})
            intensity_meta = meta_lookup.get((carrier, hub_code), {})
            hub_dict = {
                "airport": hub_code,
                "lat": coords.get("lat"),
                "lng": coords.get("lng"),
                "cbsa_code": coords.get("cbsa_code"),
                "score": _safe_float(h.get("composite_score")),
                "connecting_pax": _safe_float(h.get("connecting_pax")),
                "nonstop_pax": _safe_float(h.get("nonstop_pax")),
                "nonstop_destinations": _safe_float(h.get("nonstop_destinations")),
                "total_departures": _safe_float(h.get("total_departures")),
                "total_seats": _safe_float(h.get("total_seats")),
                "load_factor": _safe_float(h.get("load_factor")),
                "seat_share": _safe_float(h.get("seat_share")),
                "predicted_score": _safe_float(h.get("predicted_score")),
                "archetype": (archetype_map.get((carrier, hub_code)) or {}).get("archetype"),
                "roles": (archetype_map.get((carrier, hub_code)) or {}).get("roles"),
                "archetype_detail": (archetype_map.get((carrier, hub_code)) or {}).get("archetype_detail"),
                # Intensity enrichment
                "avg_circuity": circuity_lookup.get((carrier, hub_code)),
                "intl_weekly_seats": intl_seats_lookup.get((carrier, hub_code)),
                "feeder_capture_rate": intensity_meta.get("feeder_capture_rate"),
                "demand_alignment": intensity_meta.get("demand_alignment"),
                "market_multiplier": intensity_meta.get("market_multiplier"),
                "fleet_age": hub_fleet_age_lookup.get((carrier, hub_code)),
            }
            # Inject per-hub P&L fields
            pl = hub_pl_map.get(hub_code)
            if pl:
                hub_dict.update(pl)
            hubs_list.append(hub_dict)

        # System P&L + baselines for this carrier
        sys_pl = carrier_pl_agg.get(carrier, {})
        bl_data = carrier_bl_map.get(carrier, {})

        # Archetype portfolio: unique archetypes across this carrier's hubs
        archetype_portfolio = sorted(set(
            h["archetype"] for h in hubs_list if h.get("archetype")
        ))

        airlines.append({
            "carrier": carrier,
            "carrier_name": carrier_name_map.get(carrier, carrier),
            "composite_score": _safe_float(row.get("composite_score")),
            "rank": int(row.get("rank", 0)),
            "score_change_qoq": _safe_float(row.get("score_change_qoq")),
            "predicted_score": _safe_float(row.get("predicted_score")),
            "hub_count": int(row.get("hub_count", 0)) if row.get("hub_count") is not None else 0,
            "total_connecting_pax": _safe_float(row.get("total_connecting_pax")),
            "top_hub": str(row.get("top_hub", "")),
            # System P&L fields (all 4 variants)
            "system_contribution": sys_pl.get("system_contribution"),
            "system_contribution_flat": sys_pl.get("system_contribution_flat"),
            "system_contribution_adj": sys_pl.get("system_contribution_adj"),
            "system_contribution_adj_flat": sys_pl.get("system_contribution_adj_flat"),
            "system_spread": sys_pl.get("system_spread"),
            "system_spread_flat": sys_pl.get("system_spread_flat"),
            "system_spread_adj": sys_pl.get("system_spread_adj"),
            "system_spread_adj_flat": sys_pl.get("system_spread_adj_flat"),
            "system_asm": sys_pl.get("system_asm"),
            "is_ulcc": sys_pl.get("is_ulcc", False),
            # Baselines
            "avg_stage_length": bl_data.get("avg_stage_length"),
            "avg_gauge": bl_data.get("avg_gauge"),
            "archetype_portfolio": archetype_portfolio,
            "hubs": hubs_list,
            # System intensity summary
            **carrier_sys_map.get(carrier, {}),
            # Fleet age
            "system_fleet_age": carrier_fleet_age.get(carrier),
        })

    models = get_model_service(request)
    return jsonable_encoder({
        "period": {"year": latest_year, "quarter": latest_quarter},
        "airlines": airlines,
        "archetype_profiles": models.hub_archetype_profiles or None,
    })


@router.get("/hubs/intensity")
async def hub_intensity(
    request: Request,
    carrier: str = Query(...),
):
    """Hub intensity matrix for a single carrier — all hubs with domestic + intl data."""
    ds = get_data_service(request)
    c = carrier.strip().upper()

    meta = ds.hub_intensity_meta
    dom = ds.hub_intensity_domestic
    intl = ds.hub_intensity_intl

    # ── Per-hub fleet age from hub_dna_clusters ──
    dna_df = ds.hub_dna_clusters
    hub_fleet_age_map: dict[str, float] = {}
    if not dna_df.empty and "fleet_age_proxy" in dna_df.columns:
        dna_c = dna_df[dna_df["carrier"] == c]
        if not dna_c.empty and {"year", "quarter"}.issubset(dna_c.columns):
            ly = int(dna_c["year"].max())
            lq = int(dna_c[dna_c["year"] == ly]["quarter"].max())
            dna_c = dna_c[(dna_c["year"] == ly) & (dna_c["quarter"] == lq)]
        for _, dr in dna_c.iterrows():
            if pd.notna(dr.get("fleet_age_proxy")):
                hub_fleet_age_map[str(dr["hub"])] = round(float(dr["fleet_age_proxy"]), 1)

    # ── Per-hub per-region fleet age from T100 international ──
    # WAC → intl_region mapping (same as build_hub_intensity.py)
    _WAC_REGIONS = {
        "transatlantic": range(401, 498),
        "mexico": [148],
        "caribbean_central_am": (
            list(range(106, 148)) + list(range(149, 175)) + list(range(202, 284))
        ),
        "south_america": list(range(303, 389)),
        "transpacific": list(range(701, 792)) + list(range(800, 893)),
        "canada": range(906, 978),
    }
    _wac_to_region: dict[int, str] = {}
    for _reg, _codes in _WAC_REGIONS.items():
        for _w in _codes:
            _wac_to_region[_w] = _reg

    # Build per-hub-region fleet age from cached T100 intl aircraft data
    hub_region_fleet_age: dict[str, dict[str, float]] = {}  # hub -> {region: age}
    hub_domestic_fleet_age: dict[str, float] = {}  # hub -> domestic fleet age
    _intl_ac = ds.t100_intl_aircraft
    if not _intl_ac.empty and {"carrier", "origin", "dest_wac", "aircraft_type", "departures"}.issubset(_intl_ac.columns):
        _iy = int(_intl_ac["year"].max())
        _iq = int(_intl_ac[_intl_ac["year"] == _iy]["quarter"].max())
        _intl_latest = _intl_ac[
            (_intl_ac["carrier"] == c)
            & (_intl_ac["year"] == _iy) & (_intl_ac["quarter"] == _iq)
            & (_intl_ac["departures"] > 0)
        ].copy()

        if not _intl_latest.empty:
            _intl_latest["vintage"] = _intl_latest["aircraft_type"].map(AIRCRAFT_TYPE_VINTAGE)
            _intl_latest["intl_region"] = _intl_latest["dest_wac"].map(_wac_to_region).fillna("other")
            _valid = _intl_latest.dropna(subset=["vintage"])
            if not _valid.empty:
                for (hub_code, region), grp in _valid.groupby(["origin", "intl_region"]):
                    deps = grp["departures"].fillna(0)
                    total = deps.sum()
                    if total > 0:
                        age = round(float(2025 - (grp["vintage"] * deps).sum() / total), 1)
                        if str(region) != "other":
                            hub_region_fleet_age.setdefault(str(hub_code), {})[str(region)] = age

    # ── Per-hub domestic fleet age from T100 domestic aircraft data ──
    t100_ac = ds.t100_aircraft_routes
    if not t100_ac.empty and {"carrier", "aircraft_type", "departures", "origin"}.issubset(t100_ac.columns):
        _ac_latest_y = int(t100_ac["year"].max())
        _ac_latest_q = int(t100_ac[t100_ac["year"] == _ac_latest_y]["quarter"].max())
        _ac_c = t100_ac[
            (t100_ac["carrier"] == c)
            & (t100_ac["year"] == _ac_latest_y) & (t100_ac["quarter"] == _ac_latest_q)
            & (t100_ac["departures"] > 0)
        ].copy()
        if not _ac_c.empty:
            _ac_c["vintage"] = _ac_c["aircraft_type"].astype(str).map(AIRCRAFT_TYPE_VINTAGE)
            _ac_valid = _ac_c.dropna(subset=["vintage"])
            if not _ac_valid.empty:
                for hub_code, grp in _ac_valid.groupby("origin"):
                    deps = grp["departures"].fillna(0)
                    total = deps.sum()
                    if total > 0:
                        hub_domestic_fleet_age[str(hub_code)] = round(
                            float(2025 - (grp["vintage"] * deps).sum() / total), 1
                        )

    if meta.empty:
        return jsonable_encoder({"carrier": c, "carrier_name": None, "period": None, "hubs": []})

    # Carrier name
    cl = ds.carrier_lookup
    carrier_name = None
    if not cl.empty and {"carrier_code", "carrier_name"}.issubset(cl.columns):
        match = cl[cl["carrier_code"] == c]
        if not match.empty:
            carrier_name = _clean_carrier_name(str(match.iloc[0]["carrier_name"]))

    # Latest quarter
    meta_c = meta[meta["carrier"] == c].copy()
    if meta_c.empty:
        return jsonable_encoder({"carrier": c, "carrier_name": carrier_name, "period": None, "hubs": []})

    latest_year = int(meta_c["year"].max())
    latest_quarter = int(meta_c[meta_c["year"] == latest_year]["quarter"].max())
    meta_latest = meta_c[(meta_c["year"] == latest_year) & (meta_c["quarter"] == latest_quarter)]

    # Connection type display names
    _CONN_TYPE_DISPLAY = {
        "short_haul_feed_upline": "Up-line Feed",
        "short_haul_feed_downline": "Down-line Flow",
        "mid_haul": "Mid-Haul Connect",
        "transcon": "Transcon Connect",
        "hub_to_hub": "Hub-to-Hub",
    }

    # Intl region display names
    _INTL_REGION_DISPLAY = {
        "transatlantic": "Transatlantic",
        "mexico": "Mexico",
        "caribbean_central_am": "Caribbean & Central Am",
        "south_america": "South America",
        "transpacific": "Transpacific",
        "canada": "Canada",
        "other": "Other",
    }

    hubs_out = []
    for _, row in meta_latest.sort_values("hub_rank").iterrows():
        hub = str(row["hub"])

        # Fleet mix
        fleet_mix = {
            "regional": _safe_float(row.get("pct_regional")),
            "narrowbody": _safe_float(row.get("pct_narrowbody")),
            "widebody": _safe_float(row.get("pct_widebody")),
        }

        # Feeder regions
        feeder_regions = {}
        for region in ["northeast", "southeast", "midwest", "west", "southwest"]:
            col = f"feed_pct_{region}"
            feeder_regions[region] = _safe_float(row.get(col)) or 0

        # Domestic connectivity
        dom_rows = []
        if not dom.empty:
            dom_hub = dom[
                (dom["carrier"] == c) & (dom["hub"] == hub)
                & (dom["year"] == latest_year) & (dom["quarter"] == latest_quarter)
            ]
            for _, d in dom_hub.iterrows():
                dom_rows.append({
                    "conn_type": _CONN_TYPE_DISPLAY.get(str(d["conn_type"]), str(d["conn_type"])),
                    "quarterly_pax": int(d["conn_pax"]) if pd.notna(d.get("conn_pax")) else 0,
                    "top_feeder_region": str(d["top_feeder_region"]).title() if pd.notna(d.get("top_feeder_region")) else None,
                    "avg_circuity": _safe_float(d.get("avg_circuity")),
                    "pct_regional": _safe_float(d.get("pct_regional")),
                    "pct_narrowbody": _safe_float(d.get("pct_narrowbody")),
                    "pct_widebody": _safe_float(d.get("pct_widebody")),
                    "avg_gauge": _safe_float(d.get("avg_gauge")),
                })

        # International allocation
        intl_rows = []
        if not intl.empty:
            intl_hub = intl[
                (intl["carrier"] == c) & (intl["hub"] == hub)
                & (intl["year"] == latest_year) & (intl["quarter"] == latest_quarter)
            ]
            for _, i in intl_hub.iterrows():
                top_aircraft = []
                try:
                    top_aircraft = _json.loads(str(i.get("top_aircraft_json", "[]")))
                except Exception:
                    pass
                _intl_region_key = str(i["intl_region"])
                _region_age = hub_region_fleet_age.get(hub, {}).get(_intl_region_key)
                intl_rows.append({
                    "region": _INTL_REGION_DISPLAY.get(_intl_region_key, _intl_region_key),
                    "weekly_seats": int(i["weekly_seats"]) if pd.notna(i.get("weekly_seats")) else 0,
                    "seat_share": _safe_float(i.get("seat_share")),
                    "avg_gauge": _safe_float(i.get("avg_gauge")),
                    "load_factor": _safe_float(i.get("load_factor")),
                    "weekly_departures": _safe_float(i.get("weekly_departures")),
                    "pct_widebody_intl": _safe_float(i.get("pct_widebody_intl")),
                    "seats_yoy_pct": _safe_float(i.get("seats_yoy_pct")),
                    "top_aircraft": top_aircraft,
                    "wb_z_score": _safe_float(i.get("wb_z_score")),
                    "local_demand_ratio": _safe_float(i.get("local_demand_ratio")),
                    "connectivity_dependency_index": _safe_float(i.get("connectivity_dependency_index")),
                    "significance_label": str(i["significance_label"]) if pd.notna(i.get("significance_label")) else None,
                    "fleet_age": _region_age,
                })

        # Top 10 connecting routes through this hub by passenger count
        top_conn_routes = []
        rs = ds.routing_summary
        if not rs.empty:
            rs_hub = rs[
                (rs["carrier"] == c) & (rs["hub"] == hub)
                & (rs["year"] == latest_year) & (rs["quarter"] == latest_quarter)
            ]
            if not rs_hub.empty:
                # Build CBSA map for same-metro filter
                _cw = ds.airport_cbsa_crosswalk
                _cbsa = {}
                if not _cw.empty and "cbsa_code" in _cw.columns:
                    for _, _r in _cw.iterrows():
                        if pd.notna(_r.get("cbsa_code")):
                            _cbsa[str(_r["airport_code"])] = str(_r["cbsa_code"])
                top_agg = (
                    rs_hub.groupby(["origin", "destination"], as_index=False)["passengers"]
                    .sum()
                )
                # Filter same-metro: drop if O&D share a CBSA, or if hub shares CBSA with O or D
                hub_cbsa = _cbsa.get(hub)
                top_agg["_o_cbsa"] = top_agg["origin"].map(_cbsa)
                top_agg["_d_cbsa"] = top_agg["destination"].map(_cbsa)
                same_od = top_agg["_o_cbsa"].notna() & top_agg["_d_cbsa"].notna() & (top_agg["_o_cbsa"] == top_agg["_d_cbsa"])
                hub_same_as_o = (top_agg["_o_cbsa"] == hub_cbsa) if hub_cbsa else False
                hub_same_as_d = (top_agg["_d_cbsa"] == hub_cbsa) if hub_cbsa else False
                top_agg = top_agg[~(same_od | hub_same_as_o | hub_same_as_d)]
                top_agg = top_agg.nlargest(10, "passengers")
                for _, tr in top_agg.iterrows():
                    pax = round(float(tr["passengers"]) * 10)
                    top_conn_routes.append({
                        "origin": str(tr["origin"]),
                        "destination": str(tr["destination"]),
                        "passengers": pax,
                        "itinerary": f"{tr['origin']}-{hub}-{tr['destination']}",
                    })

        # Generate executive summary
        summary = _generate_hub_intensity_summary(row, dom_rows, intl_rows, feeder_regions)

        hubs_out.append({
            "hub": hub,
            "hub_rank": int(row["hub_rank"]) if pd.notna(row.get("hub_rank")) else None,
            "composite_score": _safe_float(row.get("composite_score")),
            "archetype": str(row["archetype"]) if pd.notna(row.get("archetype")) else None,
            "connecting_share": _safe_float(row.get("connecting_share")),
            "connecting_share_z": _safe_float(row.get("connecting_share_z")),
            "connecting_pax_z": _safe_float(row.get("connecting_pax_z")),
            "total_seats_z": _safe_float(row.get("total_seats_z")),
            "total_connecting_pax": int(row["total_connecting_pax"]) if pd.notna(row.get("total_connecting_pax")) else 0,
            "avg_gauge": _safe_float(row.get("avg_gauge")),
            "is_slot_constrained": bool(row.get("is_slot_constrained", False)),
            "constraint_note": str(row["constraint_note"]) if pd.notna(row.get("constraint_note")) else None,
            "market_multiplier": _safe_float(row.get("market_multiplier")),
            "demand_alignment": str(row["demand_alignment"]) if pd.notna(row.get("demand_alignment")) else None,
            "feeder_capture_rate": _safe_float(row.get("feeder_capture_rate")),
            "captive_feeder_count": int(row["captive_feeder_count"]) if pd.notna(row.get("captive_feeder_count")) else None,
            "total_feeder_count": int(row["total_feeder_count"]) if pd.notna(row.get("total_feeder_count")) else None,
            "fleet_mix": fleet_mix,
            "feeder_regions": feeder_regions,
            "domestic_connectivity": dom_rows,
            "international_allocation": intl_rows,
            "top_connecting_routes": top_conn_routes,
            "summary": summary,
            # Fleet age
            "fleet_age": hub_fleet_age_map.get(hub),
            "domestic_fleet_age": hub_domestic_fleet_age.get(hub),
            "intl_region_fleet_age": hub_region_fleet_age.get(hub, {}),
        })

    return jsonable_encoder({
        "carrier": c,
        "carrier_name": carrier_name,
        "period": {"year": latest_year, "quarter": latest_quarter},
        "hubs": hubs_out,
    })


@router.get("/hubs/intensity/compare")
async def hub_intensity_compare(
    request: Request,
    hub: str = Query(...),
    carriers: str = Query(...),
):
    """Cross-airline comparison at the same airport."""
    ds = get_data_service(request)
    apt = hub.strip().upper()
    carrier_list = [c.strip().upper() for c in carriers.split(",") if c.strip()]

    meta = ds.hub_intensity_meta
    dom = ds.hub_intensity_domestic
    intl = ds.hub_intensity_intl

    if meta.empty:
        return jsonable_encoder({"hub": apt, "period": None, "is_slot_constrained": False, "carriers": []})

    # Carrier name lookup
    cl = ds.carrier_lookup
    carrier_name_map: dict[str, str | None] = {}
    if not cl.empty and {"carrier_code", "carrier_name"}.issubset(cl.columns):
        carrier_name_map = dict(zip(cl["carrier_code"], cl["carrier_name"].apply(_clean_carrier_name)))

    # Latest quarter across all requested carriers at this hub
    meta_hub = meta[
        (meta["hub"] == apt) & (meta["carrier"].isin(carrier_list))
    ].copy()
    if meta_hub.empty:
        return jsonable_encoder({"hub": apt, "period": None, "is_slot_constrained": False, "carriers": []})

    latest_year = int(meta_hub["year"].max())
    latest_quarter = int(meta_hub[meta_hub["year"] == latest_year]["quarter"].max())
    meta_latest = meta_hub[
        (meta_hub["year"] == latest_year) & (meta_hub["quarter"] == latest_quarter)
    ]

    _SLOT_AIRPORTS = {"JFK", "LGA", "DCA", "EWR"}
    is_slot = apt in _SLOT_AIRPORTS

    _CONN_TYPE_DISPLAY = {
        "short_haul_feed_upline": "Up-line Feed",
        "short_haul_feed_downline": "Down-line Flow",
        "mid_haul": "Mid-Haul Connect",
        "transcon": "Transcon Connect",
        "hub_to_hub": "Hub-to-Hub",
    }
    _INTL_REGION_DISPLAY = {
        "transatlantic": "Transatlantic",
        "mexico": "Mexico",
        "caribbean_central_am": "Caribbean & Central Am",
        "south_america": "South America",
        "transpacific": "Transpacific",
        "canada": "Canada",
        "other": "Other",
    }

    carriers_out = []
    feeder_vectors: dict[str, dict[str, float]] = {}

    for _, row in meta_latest.iterrows():
        c = str(row["carrier"])

        # Feeder regions for overlap calc
        feeder = {}
        for region in ["northeast", "southeast", "midwest", "west", "southwest"]:
            feeder[region] = float(row.get(f"feed_pct_{region}", 0) or 0)
        feeder_vectors[c] = feeder

        # Domestic
        dom_rows = []
        if not dom.empty:
            dom_hub = dom[
                (dom["carrier"] == c) & (dom["hub"] == apt)
                & (dom["year"] == latest_year) & (dom["quarter"] == latest_quarter)
            ]
            for _, d in dom_hub.iterrows():
                dom_rows.append({
                    "conn_type": _CONN_TYPE_DISPLAY.get(str(d["conn_type"]), str(d["conn_type"])),
                    "quarterly_pax": int(d["conn_pax"]) if pd.notna(d.get("conn_pax")) else 0,
                    "top_feeder_region": str(d["top_feeder_region"]).title() if pd.notna(d.get("top_feeder_region")) else None,
                    "avg_circuity": _safe_float(d.get("avg_circuity")),
                    "pct_regional": _safe_float(d.get("pct_regional")),
                    "pct_narrowbody": _safe_float(d.get("pct_narrowbody")),
                    "pct_widebody": _safe_float(d.get("pct_widebody")),
                    "avg_gauge": _safe_float(d.get("avg_gauge")),
                })

        # International
        intl_rows = []
        total_intl_seats = 0
        primary_intl_focus = None
        wb_daily_deps = 0
        if not intl.empty:
            intl_hub = intl[
                (intl["carrier"] == c) & (intl["hub"] == apt)
                & (intl["year"] == latest_year) & (intl["quarter"] == latest_quarter)
            ]
            max_seats = 0
            for _, i in intl_hub.iterrows():
                ws = int(i["weekly_seats"]) if pd.notna(i.get("weekly_seats")) else 0
                total_intl_seats += ws
                if ws > max_seats:
                    max_seats = ws
                    primary_intl_focus = _INTL_REGION_DISPLAY.get(str(i["intl_region"]), str(i["intl_region"]))
                wb_pct = float(i.get("pct_widebody_intl", 0) or 0)
                wd = float(i.get("weekly_departures", 0) or 0)
                wb_daily_deps += wb_pct * wd / 7

                top_aircraft = []
                try:
                    top_aircraft = _json.loads(str(i.get("top_aircraft_json", "[]")))
                except Exception:
                    pass
                intl_rows.append({
                    "region": _INTL_REGION_DISPLAY.get(str(i["intl_region"]), str(i["intl_region"])),
                    "weekly_seats": ws,
                    "seat_share": _safe_float(i.get("seat_share")),
                    "avg_gauge": _safe_float(i.get("avg_gauge")),
                    "load_factor": _safe_float(i.get("load_factor")),
                    "weekly_departures": _safe_float(i.get("weekly_departures")),
                    "pct_widebody_intl": _safe_float(i.get("pct_widebody_intl")),
                    "seats_yoy_pct": _safe_float(i.get("seats_yoy_pct")),
                    "top_aircraft": top_aircraft,
                    "wb_z_score": _safe_float(i.get("wb_z_score")),
                    "local_demand_ratio": _safe_float(i.get("local_demand_ratio")),
                    "connectivity_dependency_index": _safe_float(i.get("connectivity_dependency_index")),
                    "significance_label": str(i["significance_label"]) if pd.notna(i.get("significance_label")) else None,
                })

        # Compute intl seat share at hub (across all carriers at this hub)
        all_intl_at_hub = 0
        if not intl.empty:
            all_hub = intl[
                (intl["hub"] == apt)
                & (intl["year"] == latest_year) & (intl["quarter"] == latest_quarter)
            ]
            all_intl_at_hub = int(all_hub["weekly_seats"].sum()) if not all_hub.empty else 0

        carriers_out.append({
            "carrier": c,
            "carrier_name": carrier_name_map.get(c),
            "hub_rank": int(row["hub_rank"]) if pd.notna(row.get("hub_rank")) else None,
            "connecting_share": _safe_float(row.get("connecting_share")),
            "connecting_share_z": _safe_float(row.get("connecting_share_z")),
            "connecting_pax_z": _safe_float(row.get("connecting_pax_z")),
            "total_seats_z": _safe_float(row.get("total_seats_z")),
            "intl_seat_share_at_hub": round(total_intl_seats / all_intl_at_hub, 2) if all_intl_at_hub > 0 else 0,
            "primary_intl_focus": primary_intl_focus,
            "widebody_daily_deps": round(wb_daily_deps, 1),
            "avg_gauge": _safe_float(row.get("avg_gauge")),
            "market_multiplier": _safe_float(row.get("market_multiplier")),
            "demand_alignment": str(row["demand_alignment"]) if pd.notna(row.get("demand_alignment")) else None,
            "feeder_capture_rate": _safe_float(row.get("feeder_capture_rate")),
            "captive_feeder_count": int(row["captive_feeder_count"]) if pd.notna(row.get("captive_feeder_count")) else None,
            "total_feeder_count": int(row["total_feeder_count"]) if pd.notna(row.get("total_feeder_count")) else None,
            "domestic_connectivity": dom_rows,
            "international_allocation": intl_rows,
        })

    # Feeder overlap (pairwise — for 2 carriers, single value)
    feeder_overlap = None
    feeder_overlap_badge = None
    if len(feeder_vectors) == 2:
        keys = list(feeder_vectors.keys())
        a, b = feeder_vectors[keys[0]], feeder_vectors[keys[1]]
        overlap = sum(min(a.get(r, 0), b.get(r, 0)) for r in ["northeast", "southeast", "midwest", "west", "southwest"])
        feeder_overlap = round(overlap, 2)
        if overlap > 0.60:
            feeder_overlap_badge = "Competitive Intensity"
        elif overlap < 0.30:
            feeder_overlap_badge = "Niche Capture"
        else:
            feeder_overlap_badge = None

    return jsonable_encoder({
        "hub": apt,
        "period": {"year": latest_year, "quarter": latest_quarter},
        "is_slot_constrained": is_slot,
        "feeder_overlap": feeder_overlap,
        "feeder_overlap_badge": feeder_overlap_badge,
        "carriers": carriers_out,
    })


def _generate_hub_intensity_summary(
    meta_row: pd.Series,
    dom_rows: list[dict],
    intl_rows: list[dict],
    feeder_regions: dict[str, float],
) -> dict:
    """Generate structured executive summary from hub intensity data.

    Returns dict with:
      - headline: one-line role description
      - insights: list of {category, text, sentiment} dicts
    """
    conn_share = float(meta_row.get("connecting_share", 0) or 0)
    archetype = str(meta_row.get("archetype", "")) if pd.notna(meta_row.get("archetype")) else ""

    # Role determination
    has_significant_intl = any(r.get("weekly_seats", 0) > 5000 for r in intl_rows)
    if conn_share > 0.50:
        role = "Domestic Powerhouse"
    elif has_significant_intl and conn_share > 0.30:
        role = "International Gateway"
    elif conn_share > 0.20:
        role = "Regional Connector"
    else:
        role = archetype or "Network Node"

    headline = f"{role} with {conn_share:.0%} connecting flow" if conn_share > 0.10 else role

    insights: list[dict] = []

    # Top feeder region
    top_feeder = max(feeder_regions, key=feeder_regions.get) if feeder_regions else None
    top_feeder_pct = feeder_regions.get(top_feeder, 0) if top_feeder else 0
    if top_feeder and top_feeder_pct > 0.30:
        insights.append({
            "category": "domestic",
            "text": f"{top_feeder_pct:.0%} of domestic connecting traffic originates from the {top_feeder.title()}",
            "sentiment": "neutral",
        })

    # Slot constraint
    if bool(meta_row.get("is_slot_constrained", False)):
        note = str(meta_row.get("constraint_note", "")) if pd.notna(meta_row.get("constraint_note")) else ""
        insights.append({
            "category": "constraint",
            "text": note or "Slot/perimeter constraints limit capacity allocation",
            "sentiment": "warning",
        })

    # International per-region insights
    for r in intl_rows:
        region = r.get("region", "")
        wb_pct = r.get("pct_widebody_intl") or 0
        lf = r.get("load_factor") or 0
        gauge = r.get("avg_gauge") or 0
        yoy = r.get("seats_yoy_pct")
        cdi = r.get("connectivity_dependency_index")

        # Gauge / fleet signal
        if wb_pct > 0.6 and lf > 0.8:
            insights.append({
                "category": region,
                "text": f"{int(gauge)}-seat WB gauge, {lf:.0%} LF — heavy connecting reliance to fill widebody hulls",
                "sentiment": "neutral",
            })
        elif gauge > 0:
            fleet_type = "WB" if wb_pct > 0.5 else "NB"
            insights.append({
                "category": region,
                "text": f"{int(gauge)}-seat {fleet_type} gauge, {lf:.0%} LF",
                "sentiment": "neutral",
            })

        # YoY growth signal
        if yoy is not None:
            if yoy > 0.05 and lf > 0.75:
                insights.append({
                    "category": region,
                    "text": f"Seats +{yoy:.0%} YoY, LF stable — growing into gauge successfully",
                    "sentiment": "positive",
                })
            elif yoy > 0.05:
                insights.append({
                    "category": region,
                    "text": f"Seats +{yoy:.0%} YoY",
                    "sentiment": "positive",
                })
            elif yoy < -0.05:
                insights.append({
                    "category": region,
                    "text": f"Seats {yoy:.0%} YoY — capacity pullback",
                    "sentiment": "warning",
                })

    return {"headline": headline, "insights": insights}


def _haversine_nm(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in nautical miles."""
    R = 3440.065  # Earth radius in nm
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


_CONN_TYPE_DISPLAY_MAP = {
    "short_haul": "Short-Haul Feed",
    "short_haul_feed_upline": "Up-line Feed",
    "short_haul_feed_downline": "Down-line Flow",
    "mid_haul": "Mid-Haul Connect",
    "transcon": "Transcon Connect",
    "hub_to_hub": "Hub-to-Hub",
}
_CONN_TYPE_REVERSE = {v.lower(): k for k, v in _CONN_TYPE_DISPLAY_MAP.items()}


@router.get("/hubs/intensity/feeder-detail")
async def hub_feeder_detail(
    request: Request,
    carrier: str = Query(...),
    hub: str = Query(...),
):
    """Per-origin feeder detail for a carrier-hub, enabling runtime captive threshold."""
    ds = get_data_service(request)
    fd = ds.hub_feeder_detail
    if fd.empty:
        return jsonable_encoder({"carrier": carrier.upper(), "hub": hub.upper(), "origins": []})

    c = carrier.strip().upper()
    h = hub.strip().upper()

    sub = fd[(fd["carrier"] == c) & (fd["hub"] == h)].copy()
    if sub.empty:
        return jsonable_encoder({"carrier": c, "hub": h, "origins": []})

    # Use latest quarter
    latest_q = sub.sort_values(["year", "quarter"]).iloc[-1]
    ly, lq = int(latest_q["year"]), int(latest_q["quarter"])
    sub = sub[(sub["year"] == ly) & (sub["quarter"] == lq)]

    origins = []
    for _, r in sub.sort_values("feeder_pax", ascending=False).iterrows():
        origins.append({
            "origin": str(r["origin"]),
            "carrier_share": round(float(r["carrier_share"]), 4),
            "feeder_pax": int(r["feeder_pax"]),
        })

    return jsonable_encoder({
        "carrier": c,
        "hub": h,
        "period": {"year": ly, "quarter": lq},
        "origins": origins,
    })


@router.get("/hubs/intensity/conn-routes")
async def hub_conn_routes(
    request: Request,
    carrier: str = Query(...),
    hub: str = Query(...),
    conn_type: str = Query(...),
    limit: int = Query(25, ge=1, le=100),
):
    """Top connecting routes through a hub, classified by connection type."""
    ds = get_data_service(request)
    c = carrier.strip().upper()
    h = hub.strip().upper()

    # Normalize conn_type: accept both display names and internal names
    ct_raw = conn_type.strip()
    ct_internal = _CONN_TYPE_REVERSE.get(ct_raw.lower(), ct_raw.lower().replace(" ", "_"))
    ct_display = _CONN_TYPE_DISPLAY_MAP.get(ct_internal, ct_raw)

    rs = ds.routing_summary
    if rs.empty:
        return jsonable_encoder({"carrier": c, "hub": h, "conn_type": ct_display, "routes": [], "total_routes": 0, "total_pax": 0})

    # Latest quarter
    latest_year = int(rs["year"].max())
    latest_quarter = int(rs[rs["year"] == latest_year]["quarter"].max())

    # Filter to connecting flows through this hub
    mask = (
        (rs["carrier"] == c)
        & (rs["hub"] == h)
        & (rs["year"] == latest_year)
        & (rs["quarter"] == latest_quarter)
    )
    connecting = rs[mask].copy()
    # Exclude nonstop and multi
    connecting = connecting[~connecting["hub"].isin(["NONSTOP", "MULTI"])]

    if connecting.empty:
        hub_coords = {}
        cw = ds.airport_cbsa_crosswalk
        if not cw.empty:
            hub_row = cw[cw["airport_code"] == h]
            if not hub_row.empty:
                hub_coords = {
                    "hub_lat": float(hub_row.iloc[0]["latitude"]) if pd.notna(hub_row.iloc[0]["latitude"]) else None,
                    "hub_lng": float(hub_row.iloc[0]["longitude"]) if pd.notna(hub_row.iloc[0]["longitude"]) else None,
                }
        return jsonable_encoder({
            "carrier": c, "hub": h, "conn_type": ct_display,
            **hub_coords,
            "routes": [], "total_routes": 0, "total_pax": 0,
        })

    # Join coordinates
    cw = ds.airport_cbsa_crosswalk
    coord_dict: dict[str, tuple[float, float]] = {}
    if not cw.empty and {"airport_code", "latitude", "longitude"}.issubset(cw.columns):
        for _, r in cw.iterrows():
            if pd.notna(r["latitude"]) and pd.notna(r["longitude"]):
                coord_dict[str(r["airport_code"])] = (float(r["latitude"]), float(r["longitude"]))

    hub_lat, hub_lng = coord_dict.get(h, (None, None))

    # Build airport → CBSA map to filter same-metro itineraries
    cbsa_map: dict[str, str] = {}
    if not cw.empty and "cbsa_code" in cw.columns:
        for _, r in cw.iterrows():
            if pd.notna(r.get("cbsa_code")):
                cbsa_map[str(r["airport_code"])] = str(r["cbsa_code"])

    # Compute GC distance & classify conn_type for each route
    routes_data = []
    for _, row in connecting.iterrows():
        origin = str(row["origin"])
        dest = str(row["destination"])

        # Skip same-metro connections (e.g. JFK-ATL-LGA, ATL-JFK-LGA)
        o_cbsa = cbsa_map.get(origin)
        d_cbsa = cbsa_map.get(dest)
        h_cbsa = cbsa_map.get(h)
        if o_cbsa and d_cbsa and o_cbsa == d_cbsa:
            continue
        if h_cbsa and (o_cbsa == h_cbsa or d_cbsa == h_cbsa):
            continue
        # routing_summary passengers are DB1C ÷10; restore actual count
        pax = round(float(row["passengers"]) * 10) if pd.notna(row["passengers"]) else 0

        o_coords = coord_dict.get(origin)
        d_coords = coord_dict.get(dest)
        if not o_coords or not d_coords or hub_lat is None:
            continue

        # GC distance origin→dest
        gc_dist = _haversine_nm(o_coords[0], o_coords[1], d_coords[0], d_coords[1])
        # Actual route: origin→hub + hub→dest
        leg1 = _haversine_nm(o_coords[0], o_coords[1], hub_lat, hub_lng)
        leg2 = _haversine_nm(hub_lat, hub_lng, d_coords[0], d_coords[1])
        actual_dist = leg1 + leg2
        circuity = actual_dist / gc_dist if gc_dist > 0 else 1.0

        # Classify by GC distance (in statute miles ~ nm * 1.15078)
        gc_mi = gc_dist * 1.15078
        if gc_mi < 750:
            route_ct = "short_haul"
        elif gc_mi < 1500:
            route_ct = "mid_haul"
        else:
            route_ct = "transcon"

        # Filter to requested conn_type
        if ct_internal not in ("short_haul_feed_upline", "short_haul_feed_downline", "hub_to_hub"):
            # For mid_haul, transcon, short_haul: match by GC distance classification
            if route_ct != ct_internal:
                continue
        # For upline/downline/hub_to_hub, we can't distinguish without more data — include all short_haul
        elif ct_internal in ("short_haul_feed_upline", "short_haul_feed_downline") and route_ct != "short_haul":
            continue

        routes_data.append({
            "origin": origin,
            "destination": dest,
            "origin_lat": o_coords[0],
            "origin_lng": o_coords[1],
            "dest_lat": d_coords[0],
            "dest_lng": d_coords[1],
            "passengers": pax,
            "circuity": round(circuity, 2),
        })

    # Sort by passengers desc
    routes_data.sort(key=lambda x: x["passengers"], reverse=True)
    total_routes = len(routes_data)
    total_pax = sum(r["passengers"] for r in routes_data)

    return jsonable_encoder({
        "carrier": c,
        "hub": h,
        "conn_type": ct_display,
        "hub_lat": hub_lat,
        "hub_lng": hub_lng,
        "routes": routes_data[:limit],
        "total_routes": total_routes,
        "total_pax": total_pax,
    })


@router.get("/hubs/archetypes")
async def hub_archetypes(request: Request):
    """Return all carrier-hub archetype assignments and centroids for latest quarter."""
    ds = get_data_service(request)
    models = get_model_service(request)
    df = ds.hub_archetype_assignments

    if df.empty:
        return jsonable_encoder({"profiles": {}, "assignments": [], "period": None})

    # Latest quarter in assignments
    latest_year = int(df["year"].max())
    latest_quarter = int(df[df["year"] == latest_year]["quarter"].max())
    period_df = df[(df["year"] == latest_year) & (df["quarter"] == latest_quarter)]

    assignments = [
        {"carrier": str(r["carrier"]), "hub": str(r["hub"]), "archetype": str(r["archetype"])}
        for _, r in period_df.iterrows()
    ]

    return jsonable_encoder({
        "profiles": models.hub_archetype_profiles or {},
        "assignments": assignments,
        "period": {"year": latest_year, "quarter": latest_quarter},
    })


@router.get("/hubs/compare")
async def hub_compare(
    request: Request,
    hub1: str = Query(...),
    carrier1: str = Query(...),
    hub2: str = Query(...),
    carrier2: str = Query(...),
):
    """Return side-by-side strategy profiles for two carrier-hub pairs."""
    ds = get_data_service(request)
    profiles = ds.hub_strategy_profiles
    baselines = ds.carrier_network_baselines

    if profiles.empty:
        raise HTTPException(status_code=404, detail="Hub strategy data not loaded")

    hub1 = hub1.strip().upper()
    carrier1 = carrier1.strip().upper()
    hub2 = hub2.strip().upper()
    carrier2 = carrier2.strip().upper()

    rows1 = profiles[(profiles["airport"] == hub1) & (profiles["carrier"] == carrier1)]
    rows2 = profiles[(profiles["airport"] == hub2) & (profiles["carrier"] == carrier2)]

    if rows1.empty:
        raise HTTPException(status_code=404, detail=f"No data for {carrier1} @ {hub1}")
    if rows2.empty:
        raise HTTPException(status_code=404, detail=f"No data for {carrier2} @ {hub2}")

    left = _build_strategy_response(rows1, baselines, carrier1)
    left["airport"] = hub1
    left["carrier"] = carrier1

    right = _build_strategy_response(rows2, baselines, carrier2)
    right["airport"] = hub2
    right["carrier"] = carrier2

    # ── Inject hub P&L from hub_contribution ──
    hc = ds.hub_contribution
    _PL_FIELDS = [
        "hub_revenue", "hub_cost", "hub_cost_flat", "hub_asm", "hub_pax",
        "rasm", "casm", "casm_flat",
        "net_spread", "net_spread_flat",
        "hub_contribution", "hub_contribution_flat",
        "contribution_margin", "contribution_margin_flat",
        "rasm_adj", "net_spread_adj", "net_spread_adj_flat",
        "hub_contribution_adj", "hub_contribution_adj_flat",
        "contribution_margin_adj", "contribution_margin_adj_flat",
    ]
    for side, sc, sh in [(left, carrier1, hub1), (right, carrier2, hub2)]:
        side["pl"] = {}
        side["is_ulcc"] = False
        if not hc.empty and {"carrier", "hub"}.issubset(hc.columns):
            match = hc[(hc["carrier"] == sc) & (hc["hub"] == sh)]
            if not match.empty:
                r = match.iloc[0]
                side["pl"] = {f: _safe_float(r.get(f)) for f in _PL_FIELDS if f in hc.columns}
                if "is_ulcc" in hc.columns:
                    side["is_ulcc"] = bool(r["is_ulcc"])

    # Delta between the two (left - right) for key metrics
    delta = {}
    metric_keys = [
        "avg_stage_length", "avg_gauge", "avg_load_factor",
        "avg_yield", "avg_fare", "pct_intl_departures",
        "total_departures", "nonstop_destinations_total",
    ]
    for k in metric_keys:
        lv = left.get("current", {}).get(k)
        rv = right.get("current", {}).get(k)
        if lv is not None and rv is not None:
            delta[k] = lv - rv
        else:
            delta[k] = None

    # P&L deltas
    pl_delta_keys = [
        "net_spread", "net_spread_flat",
        "hub_contribution", "hub_contribution_flat",
        "contribution_margin", "contribution_margin_flat",
        "net_spread_adj", "net_spread_adj_flat",
        "hub_contribution_adj", "hub_contribution_adj_flat",
        "contribution_margin_adj", "contribution_margin_adj_flat",
        "rasm", "casm", "casm_flat", "rasm_adj",
    ]
    pl_delta = {}
    for k in pl_delta_keys:
        lv = left.get("pl", {}).get(k)
        rv = right.get("pl", {}).get(k)
        if lv is not None and rv is not None:
            pl_delta[k] = lv - rv
        else:
            pl_delta[k] = None

    return jsonable_encoder({
        "left": left,
        "right": right,
        "delta": delta,
        "pl_delta": pl_delta,
        "period": left.get("period"),
    })


@router.get("/hubs/network-strategy")
async def network_strategy(request: Request, carrier: str = Query(...)):
    """Return network-wide strategy summary and per-hub breakdown for a carrier."""
    ds = get_data_service(request)
    profiles = ds.hub_strategy_profiles
    baselines = ds.carrier_network_baselines
    hub_scores = ds.hub_strength_scores

    if profiles.empty:
        raise HTTPException(status_code=404, detail="Hub strategy data not loaded")

    carrier = carrier.strip().upper()

    carrier_profiles = profiles[profiles["carrier"] == carrier]
    if carrier_profiles.empty:
        raise HTTPException(status_code=404, detail=f"No strategy data for carrier {carrier}")

    # Latest period for this carrier
    latest_period = carrier_profiles["period_idx"].max()
    latest = carrier_profiles[carrier_profiles["period_idx"] == latest_period]
    period_year = int(latest["year"].iloc[0])
    period_quarter = int(latest["quarter"].iloc[0])

    # Network baseline for latest period
    bl = baselines[
        (baselines["carrier"] == carrier)
        & (baselines["year"] == period_year)
        & (baselines["quarter"] == period_quarter)
    ]
    network_summary = {}
    if not bl.empty:
        b = bl.iloc[0]
        network_summary = {
            "avg_stage_length": _safe_float(b.get("net_avg_stage_length")),
            "avg_gauge": _safe_float(b.get("net_avg_gauge")),
            "avg_load_factor": _safe_float(b.get("net_avg_load_factor")),
            "avg_yield": _safe_float(b.get("net_avg_yield")),
            "avg_fare": _safe_float(b.get("net_avg_fare")),
            "total_departures": _safe_float(b.get("net_total_departures")),
            "total_seats": _safe_float(b.get("net_total_seats")),
            "pct_intl_departures": _safe_float(b.get("net_pct_intl_departures")),
            "nonstop_destinations": _safe_float(b.get("net_nonstop_destinations")),
            "t100_passengers": _safe_float(b.get("net_t100_passengers")),
            "mcq_passengers": _safe_float(b.get("net_mcq_passengers")),
        }

    # Hub-strength composite score for this carrier's hubs (if available)
    # Use exact period match first; fall back to latest available period for this carrier
    hub_score_map = {}
    if not hub_scores.empty:
        hs_carrier = hub_scores[hub_scores["carrier"] == carrier]
        if not hs_carrier.empty:
            hs = hs_carrier[
                (hs_carrier["year"] == period_year)
                & (hs_carrier["quarter"] == period_quarter)
            ]
            if hs.empty:
                # Fall back to latest available period
                latest_idx = hs_carrier["year"] * 10 + hs_carrier["quarter"]
                hs = hs_carrier[latest_idx == latest_idx.max()]
            if not hs.empty:
                hub_score_map = dict(zip(hs["hub"], hs["composite_score"]))

    # Hub-level P&L lookup (Q3 2025, from route_contribution aggregation)
    hc = ds.hub_contribution
    hub_pl_map: dict[str, dict[str, Any]] = {}
    is_ulcc = False
    if not hc.empty and {"carrier", "hub"}.issubset(hc.columns):
        hc_carrier = hc[hc["carrier"] == carrier]
        for _, hc_row in hc_carrier.iterrows():
            hub_code = str(hc_row["hub"])
            hub_pl_map[hub_code] = {
                "hub_revenue": _safe_float(hc_row.get("hub_revenue")),
                "hub_cost": _safe_float(hc_row.get("hub_cost")),
                "hub_cost_flat": _safe_float(hc_row.get("hub_cost_flat")),
                "hub_contribution": _safe_float(hc_row.get("hub_contribution")),
                "hub_contribution_flat": _safe_float(hc_row.get("hub_contribution_flat")),
                "hub_asm": _safe_float(hc_row.get("hub_asm")),
                "hub_pax": _safe_float(hc_row.get("hub_pax")),
                "route_count": int(hc_row.get("route_count", 0)) if pd.notna(hc_row.get("route_count")) else None,
                "rasm": _safe_float(hc_row.get("rasm")),
                "casm": _safe_float(hc_row.get("casm")),
                "casm_flat": _safe_float(hc_row.get("casm_flat")),
                "net_spread": _safe_float(hc_row.get("net_spread")),
                "net_spread_flat": _safe_float(hc_row.get("net_spread_flat")),
                "contribution_margin": _safe_float(hc_row.get("contribution_margin")),
                "contribution_margin_flat": _safe_float(hc_row.get("contribution_margin_flat")),
                "rasm_adj": _safe_float(hc_row.get("rasm_adj")),
                "net_spread_adj": _safe_float(hc_row.get("net_spread_adj")),
                "net_spread_adj_flat": _safe_float(hc_row.get("net_spread_adj_flat")),
                "hub_contribution_adj": _safe_float(hc_row.get("hub_contribution_adj")),
                "hub_contribution_adj_flat": _safe_float(hc_row.get("hub_contribution_adj_flat")),
                "contribution_margin_adj": _safe_float(hc_row.get("contribution_margin_adj")),
                "contribution_margin_adj_flat": _safe_float(hc_row.get("contribution_margin_adj_flat")),
            }
        if not hc_carrier.empty and "is_ulcc" in hc_carrier.columns:
            is_ulcc = bool(hc_carrier.iloc[0]["is_ulcc"])

    # Per-hub breakdown — only airports identified as hubs in hub_strength_scores
    hub_airports = set(hub_score_map.keys()) if hub_score_map else set()
    hub_rows_filtered = latest[latest["airport"].isin(hub_airports)] if hub_airports else latest
    hubs = []
    for _, row in hub_rows_filtered.sort_values("total_departures", ascending=False).iterrows():
        airport = str(row.get("airport", ""))
        baseline_dict = {c: _safe_float(bl.iloc[0][c]) for c in bl.columns if c not in ("carrier",)} if not bl.empty else {}

        hub_current = {
            "avg_stage_length": _safe_float(row.get("avg_stage_length")),
            "avg_gauge": _safe_float(row.get("avg_gauge")),
            "avg_load_factor": _safe_float(row.get("avg_load_factor")),
            "avg_yield": _safe_float(row.get("avg_yield")),
            "avg_fare": _safe_float(row.get("avg_fare")),
            "pct_intl_departures": _safe_float(row.get("pct_intl_departures")),
            "total_departures": _safe_float(row.get("total_departures")),
            "total_seats": _safe_float(row.get("total_seats")),
            "t100_passengers": _safe_float(row.get("t100_passengers")),
            "mcq_passengers": _safe_float(row.get("mcq_passengers")),
            "nonstop_destinations_dom": _safe_float(row.get("nonstop_destinations_dom")),
            "nonstop_destinations_intl": _safe_float(row.get("nonstop_destinations_intl")),
            "nonstop_destinations_total": _safe_float(row.get("nonstop_destinations_total")),
        }
        ratios = _strategy_ratios(hub_current, baseline_dict)

        hub_entry: dict[str, Any] = {
            "airport": airport,
            "composite_score": _safe_float(hub_score_map.get(airport)),
            **hub_current,
            **ratios,
        }

        # Inject hub P&L fields if available
        pl = hub_pl_map.get(airport)
        if pl:
            hub_entry.update(pl)

        hubs.append(hub_entry)

    # Network time series (from baselines)
    carrier_bl = baselines[baselines["carrier"] == carrier].sort_values(["year", "quarter"])
    net_ts = []
    for _, r in carrier_bl.iterrows():
        net_ts.append({
            "year": int(r["year"]),
            "quarter": int(r["quarter"]),
            "avg_stage_length": _safe_float(r.get("net_avg_stage_length")),
            "avg_gauge": _safe_float(r.get("net_avg_gauge")),
            "avg_load_factor": _safe_float(r.get("net_avg_load_factor")),
            "avg_yield": _safe_float(r.get("net_avg_yield")),
            "total_departures": _safe_float(r.get("net_total_departures")),
        })

    # Carrier name
    cl = ds.carrier_lookup
    carrier_name = carrier
    if not cl.empty and {"carrier_code", "carrier_name"}.issubset(cl.columns):
        match = cl[cl["carrier_code"] == carrier]
        if not match.empty:
            carrier_name = _clean_carrier_name(str(match.iloc[0]["carrier_name"])) or carrier

    return jsonable_encoder({
        "carrier": carrier,
        "carrier_name": carrier_name,
        "period": {"year": period_year, "quarter": period_quarter},
        "is_ulcc": is_ulcc,
        "network_summary": network_summary,
        "hubs": hubs,
        "network_time_series": net_ts,
    })


# Fleet vintage lookup: AIRCRAFT_TYPE code → delivery midpoint year
AIRCRAFT_TYPE_VINTAGE: dict[str, int] = {
    "614": 2005, "838": 2020, "721": 2019, "608": 2001, "888": 2010,
    "699": 2005, "694": 2003, "698": 2003, "722": 2019, "612": 2002,
    "839": 2021, "622": 1995, "638": 2006, "631": 2003, "724": 2020,
    "723": 2019, "626": 1995, "623": 2002, "627": 2002, "696": 2006,
    "678": 2006, "889": 2017, "887": 2014, "624": 2001, "637": 2006,
    "687": 2005, "837": 2019, "359": 2018, "339": 2020, "634": 2004,
}

_ULCC_CARRIERS = {"NK", "F9", "G4"}


def _compute_hub_rivals(
    ds: DataService,
    airport: str,
    carrier: str,
    year: int,
    quarter: int,
) -> dict:
    """Compute rival benchmark data at the CBSA level for a hub airport.

    Returns a dict with:
      - carriers: list of per-carrier dicts (enriched with P&L, indices, fleet age)
      - cbsa_airport_count: number of active airports in the CBSA
      - is_multi_airport: True if CBSA has >1 active airport
    """
    cw = ds.airport_cbsa_crosswalk
    hsp = ds.hub_strategy_profiles
    hub_scores = ds.hub_strength_scores

    empty_result = {"carriers": [], "cbsa_airport_count": 1, "is_multi_airport": False}

    if cw.empty or hsp.empty:
        return empty_result

    # Map hub airport → CBSA
    if "airport_code" not in cw.columns or "cbsa_code" not in cw.columns:
        return empty_result
    cbsa_match = cw[cw["airport_code"] == airport]
    if cbsa_match.empty:
        return empty_result
    cbsa_code = str(cbsa_match.iloc[0]["cbsa_code"])

    # All airports in this CBSA
    cbsa_airports = set(cw[cw["cbsa_code"] == cbsa_code]["airport_code"].unique())

    # Current quarter seats from hub_strategy_profiles
    cur = hsp[(hsp["year"] == year) & (hsp["quarter"] == quarter)].copy()
    cur = cur[cur["airport"].isin(cbsa_airports)]
    if cur.empty or "total_seats" not in cur.columns:
        return empty_result

    # Sum seats per carrier across all CBSA airports
    carrier_seats = cur.groupby("carrier", as_index=False)["total_seats"].sum()
    cbsa_total = carrier_seats["total_seats"].sum()
    if cbsa_total <= 0:
        return empty_result
    carrier_seats["seat_share"] = carrier_seats["total_seats"] / cbsa_total

    # YoY: same quarter last year
    yoy = hsp[(hsp["year"] == year - 1) & (hsp["quarter"] == quarter)].copy()
    yoy = yoy[yoy["airport"].isin(cbsa_airports)]
    yoy_seats = yoy.groupby("carrier", as_index=False)["total_seats"].sum().rename(
        columns={"total_seats": "total_seats_yoy"}
    )
    yoy_total = yoy_seats["total_seats_yoy"].sum() if not yoy_seats.empty else 0
    if yoy_total > 0:
        yoy_seats["seat_share_yoy"] = yoy_seats["total_seats_yoy"] / yoy_total
    else:
        yoy_seats["seat_share_yoy"] = np.nan

    carrier_seats = carrier_seats.merge(yoy_seats, on="carrier", how="left")
    carrier_seats["share_delta_yoy"] = carrier_seats["seat_share"] - carrier_seats["seat_share_yoy"]

    # Join connecting_pax + nonstop_pax from hub_strength_scores (current + YoY)
    conn_cols = {"year", "quarter", "carrier", "hub", "connecting_pax", "nonstop_pax"}
    if not hub_scores.empty and conn_cols.issubset(hub_scores.columns):
        hs_cur = hub_scores[
            (hub_scores["year"] == year) & (hub_scores["quarter"] == quarter)
            & (hub_scores["hub"].isin(cbsa_airports))
        ]
        conn_cur = hs_cur.groupby("carrier", as_index=False).agg(
            connecting_pax=("connecting_pax", "sum"),
            nonstop_pax=("nonstop_pax", "sum"),
        )

        conn_yoy = hub_scores[
            (hub_scores["year"] == year - 1) & (hub_scores["quarter"] == quarter)
            & (hub_scores["hub"].isin(cbsa_airports))
        ].groupby("carrier", as_index=False)["connecting_pax"].sum().rename(
            columns={"connecting_pax": "connecting_pax_yoy"}
        )

        carrier_seats = carrier_seats.merge(conn_cur, on="carrier", how="left")
        carrier_seats = carrier_seats.merge(conn_yoy, on="carrier", how="left")
        carrier_seats["conn_delta_yoy"] = (
            carrier_seats["connecting_pax"].fillna(0) - carrier_seats["connecting_pax_yoy"].fillna(0)
        )
    else:
        carrier_seats["connecting_pax"] = np.nan
        carrier_seats["nonstop_pax"] = np.nan
        carrier_seats["connecting_pax_yoy"] = np.nan
        carrier_seats["conn_delta_yoy"] = np.nan

    # ── Block A: Operational metrics from hub_strategy_profiles ──
    op_cols = {"total_departures", "avg_stage_length", "avg_gauge", "avg_load_factor",
               "avg_yield", "avg_fare", "nonstop_destinations_total", "mcq_passengers"}
    available_op = op_cols.intersection(cur.columns)
    if available_op:
        # Departure-weighted for operational, passenger-weighted for pricing
        agg_dict: dict[str, Any] = {}
        for c in available_op:
            if c in ("total_departures", "nonstop_destinations_total", "mcq_passengers"):
                agg_dict[c] = (c, "sum")
            else:
                agg_dict[c] = (c, "mean")  # already weighted in build step
        op_agg = cur.groupby("carrier", as_index=False).agg(**agg_dict)
        carrier_seats = carrier_seats.merge(op_agg, on="carrier", how="left")

    # ── Block B: P&L from hub_contribution ──
    hc = ds.hub_contribution
    pl_available = False
    if not hc.empty and {"carrier", "hub"}.issubset(hc.columns):
        hc_cbsa = hc[hc["hub"].isin(cbsa_airports)].copy()
        if not hc_cbsa.empty:
            pl_available = True
            # ASM-weighted aggregation for rates
            pl_cols_rate = ["rasm", "casm_flat", "net_spread_flat", "contribution_margin",
                            "rasm_adj", "contribution_margin_adj"]
            pl_cols_sum = ["hub_revenue", "hub_asm", "hub_pax", "route_count"]

            for c in pl_cols_rate + pl_cols_sum:
                if c not in hc_cbsa.columns:
                    hc_cbsa[c] = np.nan

            hc_cbsa["is_ulcc"] = hc_cbsa.get("is_ulcc", False)

            pl_rows = []
            for c_code, grp in hc_cbsa.groupby("carrier"):
                total_asm = grp["hub_asm"].sum()
                entry: dict[str, Any] = {"carrier": c_code}
                if total_asm > 0:
                    for rc in pl_cols_rate:
                        vals = grp[rc].dropna()
                        if not vals.empty:
                            weights = grp.loc[vals.index, "hub_asm"]
                            entry[f"pl_{rc}"] = float(np.average(vals, weights=weights))
                        else:
                            entry[f"pl_{rc}"] = None
                else:
                    for rc in pl_cols_rate:
                        entry[f"pl_{rc}"] = None
                for sc in pl_cols_sum:
                    entry[f"pl_{sc}"] = float(grp[sc].sum())
                entry["pl_is_ulcc"] = bool(grp["is_ulcc"].any())
                pl_rows.append(entry)

            pl_df = pd.DataFrame(pl_rows)
            carrier_seats = carrier_seats.merge(pl_df, on="carrier", how="left")

            # ── Block C: Relative performance indices ──

            # System avg spread: carrier's all-hub average (ASM-weighted)
            sys_spreads = {}
            for c_code, grp in hc.groupby("carrier"):
                total_asm = grp["hub_asm"].sum() if "hub_asm" in grp.columns else 0
                if total_asm > 0 and "net_spread_flat" in grp.columns:
                    vals = grp["net_spread_flat"].dropna()
                    if not vals.empty:
                        weights = grp.loc[vals.index, "hub_asm"]
                        sys_spreads[c_code] = float(np.average(vals, weights=weights))
            carrier_seats["system_avg_spread"] = carrier_seats["carrier"].map(sys_spreads)
            carrier_seats["spread_vs_system"] = (
                carrier_seats.get("pl_net_spread_flat", pd.Series(dtype=float)).fillna(0)
                - carrier_seats["system_avg_spread"].fillna(0)
            )

            # Revenue Power Index (RPI) — ULCC-adjusted yield indexed to CBSA
            if "avg_yield" in carrier_seats.columns:
                cs = carrier_seats.copy()
                cs["adj_yield"] = cs["avg_yield"]
                cs.loc[cs.get("pl_is_ulcc", False) == True, "adj_yield"] = cs["avg_yield"] * 1.8  # noqa: E712
                cbsa_avg_adj_yield = cs["adj_yield"].mean()
                if cbsa_avg_adj_yield and cbsa_avg_adj_yield > 0:
                    carrier_seats["rpi"] = cs["adj_yield"] / cbsa_avg_adj_yield
                else:
                    carrier_seats["rpi"] = np.nan
            else:
                carrier_seats["rpi"] = np.nan

            # Fair Share Index (FSI) — revenue share / seat share
            if "pl_hub_revenue" in carrier_seats.columns:
                total_rev = carrier_seats["pl_hub_revenue"].sum()
                if total_rev > 0:
                    carrier_seats["revenue_share"] = carrier_seats["pl_hub_revenue"] / total_rev
                    carrier_seats["fsi"] = carrier_seats["revenue_share"] / carrier_seats["seat_share"].replace(0, np.nan)
                else:
                    carrier_seats["revenue_share"] = np.nan
                    carrier_seats["fsi"] = np.nan
            else:
                carrier_seats["revenue_share"] = np.nan
                carrier_seats["fsi"] = np.nan

            # Connectivity Multiplier (Mc) — total_pax / nonstop_pax
            nonstop = carrier_seats.get("nonstop_pax", pd.Series(dtype=float))
            conn = carrier_seats.get("connecting_pax", pd.Series(dtype=float))
            total_hub_pax = nonstop.fillna(0) + conn.fillna(0)
            carrier_seats["connectivity_multiplier"] = np.where(
                nonstop.fillna(0) > 0,
                total_hub_pax / nonstop,
                np.nan,
            )

            # Yield Premium — raw yield vs CBSA average
            if "avg_yield" in carrier_seats.columns:
                cbsa_avg_yield = carrier_seats["avg_yield"].mean()
                if cbsa_avg_yield and cbsa_avg_yield > 0:
                    carrier_seats["yield_premium"] = carrier_seats["avg_yield"] / cbsa_avg_yield
                else:
                    carrier_seats["yield_premium"] = np.nan
            else:
                carrier_seats["yield_premium"] = np.nan

    # ── Block D: Fleet age proxy from T100 aircraft types ──
    t100_ac = ds.t100_aircraft_routes
    if not t100_ac.empty and {"carrier", "aircraft_type", "departures"}.issubset(t100_ac.columns):
        # Use latest available year matching the request
        ac_filter = t100_ac[t100_ac["year"] == year].copy() if "year" in t100_ac.columns else t100_ac.copy()
        if "origin" in ac_filter.columns:
            ac_filter = ac_filter[ac_filter["origin"].isin(cbsa_airports)]
        ac_filter["vintage"] = ac_filter["aircraft_type"].astype(str).map(AIRCRAFT_TYPE_VINTAGE)
        ac_valid = ac_filter.dropna(subset=["vintage"])
        if not ac_valid.empty:
            fleet_ages = {}
            for c_code, grp in ac_valid.groupby("carrier"):
                total_deps = grp["departures"].sum()
                if total_deps > 0:
                    avg_vintage = np.average(grp["vintage"], weights=grp["departures"])
                    fleet_ages[c_code] = round(2025 - avg_vintage, 1)
            carrier_seats["avg_fleet_age"] = carrier_seats["carrier"].map(fleet_ages)
        else:
            carrier_seats["avg_fleet_age"] = np.nan
    else:
        carrier_seats["avg_fleet_age"] = np.nan

    # ── Block E: System fuel efficiency from P-52 ──
    p52 = ds.p52
    if not p52.empty and {"carrier", "air_fuels_issued"}.issubset(p52.columns):
        # Latest year available
        p52_latest = p52[p52["year"] == p52["year"].max()] if "year" in p52.columns else p52
        fuel_by_carrier = p52_latest.groupby("carrier", as_index=False)["air_fuels_issued"].sum()
        fuel_by_carrier = fuel_by_carrier.rename(columns={"air_fuels_issued": "system_fuel_gallons"})

        # System ASMs from T100 (same year)
        t100_sys = ds.t100_aircraft_routes
        if not t100_sys.empty and {"carrier", "departures"}.issubset(t100_sys.columns):
            # We need seats*distance for ASM; T100 aircraft routes only has departures
            # Use hub_contribution system-level ASM instead (sum across all hubs per carrier)
            if not hc.empty and "hub_asm" in hc.columns:
                sys_asm = hc.groupby("carrier", as_index=False)["hub_asm"].sum().rename(
                    columns={"hub_asm": "system_asm"}
                )
                fuel_asm = fuel_by_carrier.merge(sys_asm, on="carrier", how="inner")
                fuel_asm["system_fuel_per_asm"] = np.where(
                    fuel_asm["system_asm"] > 0,
                    fuel_asm["system_fuel_gallons"] / fuel_asm["system_asm"],
                    np.nan,
                )
                carrier_seats = carrier_seats.merge(
                    fuel_asm[["carrier", "system_fuel_per_asm"]], on="carrier", how="left"
                )
            else:
                carrier_seats["system_fuel_per_asm"] = np.nan
        else:
            carrier_seats["system_fuel_per_asm"] = np.nan
    else:
        carrier_seats["system_fuel_per_asm"] = np.nan

    # ── Block F: Multi-airport CBSA detection ──
    active_airports = set(cur["airport"].unique()) if "airport" in cur.columns else cbsa_airports
    cbsa_airport_count = len(active_airports & cbsa_airports)
    is_multi_airport = cbsa_airport_count > 1

    # Carrier name lookup
    cl = ds.carrier_lookup
    name_map: dict[str, str] = {}
    if not cl.empty and {"carrier_code", "carrier_name"}.issubset(cl.columns):
        name_map = dict(zip(cl["carrier_code"], cl["carrier_name"].apply(_clean_carrier_name)))

    # Flagship hub + hub rank from archetype assignments
    arch = ds.hub_archetype_assignments
    flagship_map: dict[str, str] = {}        # carrier → flagship hub code
    hub_rank_map: dict[tuple[str, str], int] = {}   # (carrier, hub) → rank
    hub_role_map: dict[tuple[str, str], str] = {}   # (carrier, hub) → archetype
    if not arch.empty and {"carrier", "hub", "departure_rank"}.issubset(arch.columns):
        for _, ar in arch.iterrows():
            ac = str(ar["carrier"])
            ah = str(ar["hub"])
            rank = int(ar["departure_rank"]) if pd.notna(ar.get("departure_rank")) else None
            if rank == 1:
                flagship_map[ac] = ah
            if rank is not None:
                hub_rank_map[(ac, ah)] = rank
            role = str(ar.get("archetype", "")) if pd.notna(ar.get("archetype")) else None
            if role:
                hub_role_map[(ac, ah)] = role

    # Sort by seat share descending
    carrier_seats = carrier_seats.sort_values("seat_share", ascending=False)

    # Build output list
    rivals = []
    for _, row in carrier_seats.iterrows():
        c = str(row["carrier"])
        parent_brand = REGIONAL_PARENT_BRAND.get(c)
        # Find this carrier's rank at any CBSA airport
        local_rank = None
        local_role = None
        for ap in cbsa_airports:
            if (c, ap) in hub_rank_map:
                r = hub_rank_map[(c, ap)]
                if local_rank is None or r < local_rank:
                    local_rank = r
                    local_role = hub_role_map.get((c, ap))
        entry = {
            "carrier": c,
            "carrier_name": name_map.get(c, c),
            "is_selected": c == carrier,
            "is_regional": parent_brand is not None,
            "parent_brand": parent_brand,
            "flagship_hub": flagship_map.get(c),
            "hub_rank": local_rank,
            "hub_role": local_role,
            # Volume
            "seat_share": _safe_float(row.get("seat_share")),
            "share_delta_yoy": _safe_float(row.get("share_delta_yoy")),
            "total_seats": _safe_float(row.get("total_seats")),
            "connecting_pax": _safe_float(row.get("connecting_pax")),
            "nonstop_pax": _safe_float(row.get("nonstop_pax")),
            "conn_delta_yoy": _safe_float(row.get("conn_delta_yoy")),
            # Operational (Block A)
            "avg_stage_length": _safe_float(row.get("avg_stage_length")),
            "avg_gauge": _safe_float(row.get("avg_gauge")),
            "avg_load_factor": _safe_float(row.get("avg_load_factor")),
            "avg_yield": _safe_float(row.get("avg_yield")),
            "avg_fare": _safe_float(row.get("avg_fare")),
            "nonstop_destinations_total": _safe_float(row.get("nonstop_destinations_total")),
            "total_departures": _safe_float(row.get("total_departures")),
            # P&L (Block B)
            "pl_rasm": _safe_float(row.get("pl_rasm")),
            "pl_casm_flat": _safe_float(row.get("pl_casm_flat")),
            "pl_net_spread_flat": _safe_float(row.get("pl_net_spread_flat")),
            "pl_contribution_margin": _safe_float(row.get("pl_contribution_margin")),
            "pl_hub_revenue": _safe_float(row.get("pl_hub_revenue")),
            "pl_hub_asm": _safe_float(row.get("pl_hub_asm")),
            "pl_hub_pax": _safe_float(row.get("pl_hub_pax")),
            "pl_route_count": _safe_float(row.get("pl_route_count")),
            "pl_rasm_adj": _safe_float(row.get("pl_rasm_adj")),
            "pl_contribution_margin_adj": _safe_float(row.get("pl_contribution_margin_adj")),
            "pl_is_ulcc": bool(row.get("pl_is_ulcc", False)),
            # Indices (Block C)
            "system_avg_spread": _safe_float(row.get("system_avg_spread")),
            "spread_vs_system": _safe_float(row.get("spread_vs_system")),
            "rpi": _safe_float(row.get("rpi")),
            "fsi": _safe_float(row.get("fsi")),
            "revenue_share": _safe_float(row.get("revenue_share")),
            "connectivity_multiplier": _safe_float(row.get("connectivity_multiplier")),
            "yield_premium": _safe_float(row.get("yield_premium")),
            # Fleet (Block D)
            "avg_fleet_age": _safe_float(row.get("avg_fleet_age")),
            # Fuel (Block E)
            "system_fuel_per_asm": _safe_float(row.get("system_fuel_per_asm")),
        }
        rivals.append(entry)

    return {
        "carriers": rivals,
        "cbsa_airport_count": cbsa_airport_count,
        "is_multi_airport": is_multi_airport,
    }


def _compute_connecting_diversion(
    ds: DataService,
    airport: str,
    carrier: str,
    year: int,
    quarter: int,
) -> list[dict]:
    """Find rival carrier-hub pairs handling the same O-D pairs this hub connects."""
    routing = ds.routing_summary
    if routing.empty:
        return []

    needed = {"year", "quarter", "origin", "destination", "carrier", "hub", "passengers"}
    if not needed.issubset(routing.columns):
        return []

    # Fall back to latest available quarter if requested one is missing
    avail = routing[["year", "quarter"]].drop_duplicates()
    exact = avail[(avail["year"] == year) & (avail["quarter"] == quarter)]
    if exact.empty:
        avail = avail.sort_values(["year", "quarter"])
        if avail.empty:
            return []
        year = int(avail.iloc[-1]["year"])
        quarter = int(avail.iloc[-1]["quarter"])

    rq = routing[(routing["year"] == year) & (routing["quarter"] == quarter)].copy()

    # O-D pairs this carrier connects through this hub
    our_connecting = rq[
        (rq["carrier"] == carrier)
        & (rq["hub"] == airport)
    ].copy()
    if our_connecting.empty:
        return []

    our_od_set = set(zip(our_connecting["origin"], our_connecting["destination"]))
    our_total_pax = float(our_connecting["passengers"].sum())
    if our_total_pax <= 0:
        return []

    # Find rivals: other carrier-hub combos (connecting + nonstop) handling same O-D pairs
    rival_rows = rq[
        ~((rq["carrier"] == carrier) & (rq["hub"] == airport))
    ].copy()
    rival_rows["od_pair"] = list(zip(rival_rows["origin"], rival_rows["destination"]))
    rival_rows = rival_rows[rival_rows["od_pair"].isin(our_od_set)]

    if rival_rows.empty:
        return []

    # Group by rival carrier + hub
    rival_agg = (
        rival_rows.groupby(["carrier", "hub"], as_index=False)
        .agg(
            passengers=("passengers", "sum"),
            overlapping_routes=("od_pair", "nunique"),
        )
    )
    rival_agg["pax_ratio"] = rival_agg["passengers"] / our_total_pax

    # Carrier name lookup
    cl = ds.carrier_lookup
    name_map: dict[str, str] = {}
    if not cl.empty and {"carrier_code", "carrier_name"}.issubset(cl.columns):
        name_map = dict(zip(cl["carrier_code"], cl["carrier_name"].apply(_clean_carrier_name)))

    # Top 8 by passengers
    rival_agg = rival_agg.sort_values("passengers", ascending=False).head(8)

    result = []
    for _, row in rival_agg.iterrows():
        c = str(row["carrier"])
        result.append({
            "carrier": c,
            "carrier_name": name_map.get(c, c),
            "hub": str(row["hub"]),
            "passengers": _safe_float(row.get("passengers")),
            "overlapping_routes": int(row.get("overlapping_routes", 0)),
            "pax_ratio": _safe_float(row.get("pax_ratio")),
        })

    return result


# ---------------------------------------------------------------------------
# Hub DNA Clustering endpoints (must be before /hubs/{airport_code} wildcard)
# ---------------------------------------------------------------------------

_HUB_DNA_FEATURES = [
    "pct_intl_departures", "nonstop_destinations_intl", "dominant_region_share",
    "pct_europe", "pct_mexico", "pct_caribbean_centam", "pct_south_america",
    "pct_latam", "pct_asiapac", "pct_canada", "dominant_dom_region_share",
    "connecting_share", "seat_share", "stage_length_ratio", "gauge_ratio",
    "departure_rank", "non_hub_destinations",
    "fleet_age_proxy", "yield_index", "airport_hhi",
]


def _hub_dna_row_to_dict(row: pd.Series) -> dict:
    """Convert a hub_dna_clusters row to an API response dict."""
    features = {}
    z_scores = {}
    for feat in _HUB_DNA_FEATURES:
        features[feat] = _safe_float(row.get(feat))
        z_scores[feat] = _safe_float(row.get(f"z_{feat}"))
    return {
        "carrier": str(row["carrier"]),
        "hub": str(row["hub"]),
        "archetype": str(row.get("archetype", "")),
        "cluster_id": int(row["cluster_id"]) if pd.notna(row.get("cluster_id")) else None,
        "cluster_label": str(row.get("cluster_label", "")),
        "features": features,
        "z_scores": z_scores,
        "pca_x": _safe_float(row.get("pca_x")),
        "pca_y": _safe_float(row.get("pca_y")),
    }


@router.get("/hubs/dna")
async def hub_dna_all(request: Request):
    """All hubs with cluster assignments + feature values for latest quarter."""
    ds = get_data_service(request)
    dna = ds.hub_dna_clusters
    centroids_raw = ds.hub_dna_centroids

    if dna.empty:
        return jsonable_encoder({"hubs": [], "clusters": []})

    latest_year = int(dna["year"].max())
    latest_quarter = int(dna[dna["year"] == latest_year]["quarter"].max())
    period = dna[(dna["year"] == latest_year) & (dna["quarter"] == latest_quarter)]

    hubs = [_hub_dna_row_to_dict(row) for _, row in period.iterrows()]

    clusters = []
    for cid_str, cdata in centroids_raw.items():
        clusters.append({
            "id": cdata.get("cluster_id", int(cid_str)),
            "label": cdata.get("label", ""),
            "centroid": cdata.get("feature_means", {}),
            "count": cdata.get("count", 0),
            "member_hubs": cdata.get("member_hubs", []),
        })

    return jsonable_encoder({"hubs": hubs, "clusters": clusters})


@router.get("/hubs/dna/{airport_code}")
async def hub_dna_detail(
    request: Request,
    airport_code: str,
    carrier: str = Query(...),
):
    """Single hub DNA profile with cluster peers."""
    ds = get_data_service(request)
    dna = ds.hub_dna_clusters
    centroids_raw = ds.hub_dna_centroids

    apt = airport_code.strip().upper()
    c = carrier.strip().upper()

    if dna.empty:
        return jsonable_encoder({"error": "Hub DNA data not available"})

    latest_year = int(dna["year"].max())
    latest_quarter = int(dna[dna["year"] == latest_year]["quarter"].max())
    period = dna[(dna["year"] == latest_year) & (dna["quarter"] == latest_quarter)]

    match = period[(period["carrier"] == c) & (period["hub"] == apt)]
    if match.empty:
        return jsonable_encoder({"error": f"No DNA data for {c} {apt}"})

    row = match.iloc[0]
    result = _hub_dna_row_to_dict(row)

    # Cluster centroid
    cid = str(int(row["cluster_id"])) if pd.notna(row.get("cluster_id")) else None
    if cid and cid in centroids_raw:
        result["cluster_centroid"] = centroids_raw[cid].get("feature_means", {})
    else:
        result["cluster_centroid"] = {}

    # Top 5 nearest peers in same cluster (by Euclidean distance on features)
    cluster_id = row["cluster_id"]
    peers_df = period[
        (period["cluster_id"] == cluster_id)
        & ~((period["carrier"] == c) & (period["hub"] == apt))
    ]

    if not peers_df.empty:
        hub_feats = row[_HUB_DNA_FEATURES].values.astype(float)
        distances = []
        for _, peer_row in peers_df.iterrows():
            peer_feats = peer_row[_HUB_DNA_FEATURES].values.astype(float)
            dist = float(np.sqrt(np.nansum((hub_feats - peer_feats) ** 2)))
            distances.append((peer_row["carrier"], peer_row["hub"], dist))
        distances.sort(key=lambda x: x[2])
        result["peers"] = [
            {"carrier": p[0], "hub": p[1], "distance": round(p[2], 4)}
            for p in distances[:5]
        ]
    else:
        result["peers"] = []

    return jsonable_encoder(result)


@router.get("/hubs/{airport_code}")
async def hub_detail(request: Request, airport_code: str, carrier: str | None = None):
    """Return detailed hub metrics + time series for a specific hub airport."""
    ds = get_data_service(request)
    hub_df = ds.hub_strength_scores
    airport = airport_code.strip().upper()

    if hub_df.empty:
        raise HTTPException(status_code=404, detail="Hub strength data not loaded")

    hub_rows = hub_df[hub_df["hub"] == airport].copy()
    if hub_rows.empty:
        raise HTTPException(status_code=404, detail=f"No hub data for {airport}")

    # Use requested carrier if provided and valid; otherwise fall back to primary
    if carrier:
        carrier = carrier.strip().upper()
        if carrier in hub_rows["carrier"].values:
            primary_carrier = carrier
        else:
            carrier_totals = hub_rows.groupby("carrier")["connecting_pax"].sum()
            primary_carrier = carrier_totals.idxmax()
    else:
        carrier_totals = hub_rows.groupby("carrier")["connecting_pax"].sum()
        primary_carrier = carrier_totals.idxmax()

    carrier_rows = hub_rows[hub_rows["carrier"] == primary_carrier].sort_values(
        ["year", "quarter"]
    )

    # Current = latest quarter
    current_row = carrier_rows.iloc[-1]
    cur_year = int(current_row["year"])
    cur_quarter = int(current_row["quarter"])

    # CBSA info
    cbsa_code = str(current_row.get("cbsa_code", "")) if pd.notna(current_row.get("cbsa_code")) else None
    cbsa_name = None
    if cbsa_code:
        cw = ds.airport_cbsa_crosswalk
        if not cw.empty and "cbsa_code" in cw.columns and "cbsa_name" in cw.columns:
            match = cw[cw["cbsa_code"] == cbsa_code]
            if not match.empty:
                cbsa_name = str(match.iloc[0]["cbsa_name"])

    # Sub-scores from current row
    sub_score_cols = [
        "sub_connecting_volume", "sub_nonstop_reach", "sub_seat_capacity",
        "sub_load_factor", "sub_market_dominance", "sub_metro_economics",
        "sub_growth_momentum",
    ]
    sub_scores = {}
    for col in sub_score_cols:
        key = col.replace("sub_", "")
        sub_scores[key] = _safe_float(current_row.get(col))

    # Category scores
    category_scores = {
        "operational_strength": _safe_float(current_row.get("cat_operational_strength")),
        "economic_foundation": _safe_float(current_row.get("cat_economic_foundation")),
        "competitive_position": _safe_float(current_row.get("cat_competitive_position")),
    }

    # Time series — include category scores
    ts_cols = [
        "year", "quarter", "composite_score", "connecting_pax", "nonstop_pax",
        "nonstop_destinations", "total_seats", "load_factor", "seat_share",
        "predicted_score",
        "cat_operational_strength", "cat_economic_foundation", "cat_competitive_position",
    ]
    ts_cols = [c for c in ts_cols if c in carrier_rows.columns]
    time_series = []
    for _, r in carrier_rows[ts_cols].iterrows():
        entry = {}
        for c in ts_cols:
            if c in ("year", "quarter"):
                entry[c] = int(r[c]) if pd.notna(r[c]) else None
            else:
                entry[c] = _safe_float(r[c])
        time_series.append(entry)

    # Rival seat shares at CBSA level
    rivals = _compute_hub_rivals(ds, airport, primary_carrier, cur_year, cur_quarter)

    # Connecting traffic diversion
    connecting_diversion = _compute_connecting_diversion(
        ds, airport, primary_carrier, cur_year, cur_quarter
    )

    # Archetype assignment (pre-computed lookup)
    arch_map = _get_archetype_map(ds, cur_year, cur_quarter)
    arch_info = arch_map.get((primary_carrier, airport)) or {}
    archetype = arch_info.get("archetype")
    roles = arch_info.get("roles")
    archetype_detail = arch_info.get("archetype_detail")

    # Hub P&L lookup for contribution margin + system context
    hub_margin = None
    system_avg_margin = None
    system_avg_spread = None
    system_casm = None
    hc = ds.hub_contribution
    if not hc.empty and {"carrier", "hub"}.issubset(hc.columns):
        # hub_contribution is a single snapshot (no year/quarter filter needed)
        hc_match = hc[(hc["carrier"] == primary_carrier) & (hc["hub"] == airport)]
        if not hc_match.empty:
            hub_margin = _safe_float(hc_match.iloc[0].get("contribution_margin"))

        # System context: carrier's all-hub ASM-weighted averages
        hc_carrier = hc[hc["carrier"] == primary_carrier]
        if not hc_carrier.empty and "hub_asm" in hc_carrier.columns:
            total_asm = hc_carrier["hub_asm"].sum()
            if total_asm > 0:
                for col, target in [
                    ("contribution_margin", "system_avg_margin"),
                    ("net_spread_flat", "system_avg_spread"),
                    ("casm_flat", "system_casm"),
                ]:
                    if col in hc_carrier.columns:
                        vals = hc_carrier[col].dropna()
                        if not vals.empty:
                            w = hc_carrier.loc[vals.index, "hub_asm"]
                            val = float(np.average(vals, weights=w))
                            if target == "system_avg_margin":
                                system_avg_margin = val
                            elif target == "system_avg_spread":
                                system_avg_spread = val
                            else:
                                system_casm = val

    result = {
        "airport": airport,
        "carrier": primary_carrier,
        "archetype": archetype,
        "roles": roles,
        "archetype_detail": archetype_detail,
        "cbsa_code": cbsa_code,
        "cbsa_name": cbsa_name,
        "current": {
            "composite_score": _safe_float(current_row.get("composite_score")),
            "connecting_pax": _safe_float(current_row.get("connecting_pax")),
            "nonstop_pax": _safe_float(current_row.get("nonstop_pax")),
            "nonstop_destinations": _safe_float(current_row.get("nonstop_destinations")),
            "total_seats": _safe_float(current_row.get("total_seats")),
            "total_departures": _safe_float(current_row.get("total_departures")),
            "load_factor": _safe_float(current_row.get("load_factor")),
            "seat_share": _safe_float(current_row.get("seat_share")),
            "population": _safe_float(current_row.get("population")),
            "personal_income": _safe_float(current_row.get("personal_income")),
            "predicted_score": _safe_float(current_row.get("predicted_score")),
            "contribution_margin": hub_margin,
            "system_avg_margin": system_avg_margin,
            "system_avg_spread": system_avg_spread,
            "system_casm": system_casm,
        },
        "time_series": time_series,
        "sub_scores": sub_scores,
        "category_scores": category_scores,
        "rivals": rivals,
        "connecting_diversion": connecting_diversion,
    }

    return jsonable_encoder(result)


# ── Hub Strategy ──────────────────────────────────────────────


def _strategy_ratios(row: dict, baseline: dict) -> dict:
    """Compute vs-baseline ratios for strategy metrics."""
    ratios = {}
    for key, net_key in [
        ("avg_stage_length", "net_avg_stage_length"),
        ("avg_gauge", "net_avg_gauge"),
        ("avg_load_factor", "net_avg_load_factor"),
        ("avg_yield", "net_avg_yield"),
        ("avg_fare", "net_avg_fare"),
        ("pct_intl_departures", "net_pct_intl_departures"),
    ]:
        hub_val = row.get(key)
        net_val = baseline.get(net_key)
        if hub_val is not None and net_val is not None and net_val != 0:
            ratios[f"{key}_vs_net"] = (hub_val - net_val) / abs(net_val)
        else:
            ratios[f"{key}_vs_net"] = None
    return ratios


def _build_strategy_response(profile_rows: pd.DataFrame,
                              baselines: pd.DataFrame,
                              carrier: str) -> dict:
    """Build strategy response dict from profile rows + baselines for a carrier."""
    if profile_rows.empty:
        return {}

    latest = profile_rows.sort_values("period_idx").iloc[-1]

    # Baseline for same period
    bl_row = baselines[
        (baselines["carrier"] == carrier)
        & (baselines["year"] == latest["year"])
        & (baselines["quarter"] == latest["quarter"])
    ]
    baseline = {}
    if not bl_row.empty:
        baseline = {c: _safe_float(bl_row.iloc[0][c]) for c in bl_row.columns if c not in ("carrier",)}

    current = {
        "avg_stage_length": _safe_float(latest.get("avg_stage_length")),
        "avg_gauge": _safe_float(latest.get("avg_gauge")),
        "avg_load_factor": _safe_float(latest.get("avg_load_factor")),
        "avg_yield": _safe_float(latest.get("avg_yield")),
        "avg_fare": _safe_float(latest.get("avg_fare")),
        "pct_intl_departures": _safe_float(latest.get("pct_intl_departures")),
        "total_departures": _safe_float(latest.get("total_departures")),
        "total_seats": _safe_float(latest.get("total_seats")),
        "dom_departures": _safe_float(latest.get("dom_departures")),
        "intl_departures": _safe_float(latest.get("intl_departures")),
        "t100_passengers": _safe_float(latest.get("t100_passengers")),
        "mcq_passengers": _safe_float(latest.get("mcq_passengers")),
        "nonstop_destinations_dom": _safe_float(latest.get("nonstop_destinations_dom")),
        "nonstop_destinations_intl": _safe_float(latest.get("nonstop_destinations_intl")),
        "nonstop_destinations_total": _safe_float(latest.get("nonstop_destinations_total")),
    }

    ratios = _strategy_ratios(current, baseline)

    # Time series
    ts_cols = [
        "year", "quarter", "avg_stage_length", "avg_gauge",
        "avg_load_factor", "avg_yield", "avg_fare",
        "pct_intl_departures", "total_departures", "total_seats",
        "t100_passengers", "mcq_passengers",
    ]
    ts_cols = [c for c in ts_cols if c in profile_rows.columns]
    time_series = []
    for _, r in profile_rows.sort_values(["year", "quarter"])[ts_cols].iterrows():
        entry = {}
        for c in ts_cols:
            if c in ("year", "quarter"):
                entry[c] = int(r[c]) if pd.notna(r[c]) else None
            else:
                entry[c] = _safe_float(r[c])
        time_series.append(entry)

    return {
        "current": current,
        "vs_baseline": ratios,
        "network_baseline": baseline,
        "time_series": time_series,
        "period": {
            "year": int(latest["year"]),
            "quarter": int(latest["quarter"]),
        },
    }


@router.get("/hubs/strategy/{airport_code}")
async def hub_strategy(request: Request, airport_code: str, carrier: str | None = None):
    """Return strategy metrics for a carrier at a specific hub airport."""
    ds = get_data_service(request)
    profiles = ds.hub_strategy_profiles
    baselines = ds.carrier_network_baselines

    if profiles.empty:
        raise HTTPException(status_code=404, detail="Hub strategy data not loaded")

    airport = airport_code.strip().upper()
    hub_rows = profiles[profiles["airport"] == airport]
    if hub_rows.empty:
        raise HTTPException(status_code=404, detail=f"No strategy data for {airport}")

    # Select carrier
    if carrier:
        carrier = carrier.strip().upper()
        if carrier not in hub_rows["carrier"].values:
            # Fall back to carrier with most departures
            carrier = hub_rows.groupby("carrier")["total_departures"].sum().idxmax()
    else:
        carrier = hub_rows.groupby("carrier")["total_departures"].sum().idxmax()

    carrier_rows = hub_rows[hub_rows["carrier"] == carrier]
    result = _build_strategy_response(carrier_rows, baselines, carrier)
    result["airport"] = airport
    result["carrier"] = carrier

    # Available carriers at this airport
    available = (
        hub_rows.groupby("carrier")["total_departures"]
        .sum()
        .sort_values(ascending=False)
        .index.tolist()
    )
    result["available_carriers"] = available

    return jsonable_encoder(result)


@router.get("/hubs/{airport_code}/route-pl")
async def hub_route_pl(
    request: Request,
    airport_code: str,
    carrier: str = Query(...),
):
    """Route-level P&L for a carrier at a hub airport.

    Returns each route's RASM, CASM (stage-length adjusted + flat),
    spread, contribution, and margin — sorted by contribution descending.
    Also returns hub-level aggregates for context.
    """
    ds = get_data_service(request)
    rc = ds.route_contribution
    hc = ds.hub_contribution
    apt = airport_code.strip().upper()
    c = carrier.strip().upper()

    if rc.empty:
        raise HTTPException(status_code=404, detail="No route contribution data loaded")

    # Routes where this carrier touches this airport (origin or destination)
    rc_hub = rc[
        (rc["carrier"] == c)
        & ((rc["origin"] == apt) | (rc["destination"] == apt))
    ].copy()

    if rc_hub.empty:
        raise HTTPException(status_code=404, detail=f"No P&L data for {c} at {apt}")

    # Ensure destination is always "the other end" from the hub's perspective
    rc_hub["peer"] = np.where(rc_hub["origin"] == apt, rc_hub["destination"], rc_hub["origin"])

    # RASM = revenue / ASM
    rc_hub["rasm"] = np.where(
        rc_hub["route_asm"] > 0,
        rc_hub["prorated_base_revenue"] / rc_hub["route_asm"],
        np.nan,
    )

    # Sort by contribution descending
    sort_col = "est_contribution" if "est_contribution" in rc_hub.columns else "contribution_margin"
    rc_hub = rc_hub.sort_values(sort_col, ascending=False, na_position="last")

    # Build route records
    route_fields = [
        "peer", "prorated_base_revenue", "segment_pax", "route_distance",
        "route_asm", "rasm", "casm", "adj_casm",
        "est_cost", "est_contribution", "contribution_margin",
        "est_cost_flat", "est_contribution_flat", "contribution_margin_flat",
    ]
    routes = []
    for _, row in rc_hub.iterrows():
        entry = {}
        for f in route_fields:
            if f in ("peer",):
                entry[f] = str(row.get(f, ""))
            else:
                entry[f] = _safe_float(row.get(f))
        routes.append(entry)

    # Hub-level aggregates from hub_contribution
    hub_agg = None
    if not hc.empty and {"carrier", "hub"}.issubset(hc.columns):
        hc_match = hc[(hc["carrier"] == c) & (hc["hub"] == apt)]
        if not hc_match.empty:
            h = hc_match.iloc[0]
            hub_agg = {
                "hub_revenue": _safe_float(h.get("hub_revenue")),
                "hub_cost": _safe_float(h.get("hub_cost")),
                "hub_cost_flat": _safe_float(h.get("hub_cost_flat")),
                "hub_contribution": _safe_float(h.get("hub_contribution")),
                "hub_contribution_flat": _safe_float(h.get("hub_contribution_flat")),
                "hub_asm": _safe_float(h.get("hub_asm")),
                "hub_pax": _safe_float(h.get("hub_pax")),
                "route_count": int(h.get("route_count", 0)) if pd.notna(h.get("route_count")) else None,
                "rasm": _safe_float(h.get("rasm")),
                "casm": _safe_float(h.get("casm")),
                "casm_flat": _safe_float(h.get("casm_flat")),
                "net_spread": _safe_float(h.get("net_spread")),
                "net_spread_flat": _safe_float(h.get("net_spread_flat")),
                "contribution_margin": _safe_float(h.get("contribution_margin")),
                "contribution_margin_flat": _safe_float(h.get("contribution_margin_flat")),
            }

    # System-level context: carrier's all-hub weighted averages
    system_context = None
    if not hc.empty and {"carrier", "hub_asm"}.issubset(hc.columns):
        hc_carrier = hc[hc["carrier"] == c]
        if not hc_carrier.empty:
            total_asm = hc_carrier["hub_asm"].sum()
            if total_asm > 0:
                system_context = {}
                for col in ["rasm", "casm", "casm_flat", "net_spread", "net_spread_flat",
                            "contribution_margin", "contribution_margin_flat"]:
                    if col in hc_carrier.columns:
                        vals = hc_carrier[col].dropna()
                        if not vals.empty:
                            w = hc_carrier.loc[vals.index, "hub_asm"]
                            system_context[col] = float(np.average(vals, weights=w))

    return jsonable_encoder({
        "airport": apt,
        "carrier": c,
        "routes": routes,
        "hub_aggregate": hub_agg,
        "system_context": system_context,
        "route_count": len(routes),
    })


@router.get("/hubs/{airport}/routes")
async def hub_route_network(
    request: Request,
    airport: str,
    carrier: str = Query(...),
    scope: str = Query("domestic"),  # "domestic", "international", "all"
):
    """Return all routes a carrier operates from a hub, with destination coordinates.

    Used by the Network Map to draw arc layers for hub comparison.
    scope: "domestic" (default), "international", or "all"
    """
    ds = get_data_service(request)
    apt = airport.strip().upper()
    c = carrier.strip().upper()

    # ── Hub coordinates from global airport_coords ──
    coord_map = ds.airport_coords
    hub_coords = coord_map.get(apt, {})
    hub_lat = hub_coords.get("lat")
    hub_lng = hub_coords.get("lng")

    include_domestic = scope in ("domestic", "all")
    include_intl = scope in ("international", "all")

    routes_out: list[dict] = []

    # ── Rolling window from MCQ ──
    mcq = ds.market_carrier_quarter
    needed = {"origin", "destination", "carrier", "year", "quarter", "passengers", "fare"}
    has_mcq = not mcq.empty and needed.issubset(mcq.columns)

    current_window = prior_window = []
    current_df = pd.DataFrame(columns=["year", "quarter"])
    if has_mcq:
        current_window, prior_window = _rolling_4q_window(mcq)
        current_df = pd.DataFrame(current_window, columns=["year", "quarter"])

    # ── DOMESTIC routes (MCQ + domestic T100) ──
    if include_domestic and has_mcq:
        window_all = mcq.merge(current_df, on=["year", "quarter"], how="inner")
        window_carrier = window_all[(window_all["carrier"] == c) & (window_all["origin"] == apt)]

        if not window_carrier.empty:
            cr = (
                window_carrier
                .assign(_pf=lambda d: d["fare"] * d["passengers"])
                .groupby("destination", as_index=False)
                .agg(passengers=("passengers", "sum"), _pf=("_pf", "sum"))
            )
            cr["fare"] = np.where(cr["passengers"] > 0, cr["_pf"] / cr["passengers"], np.nan)
            cr.drop(columns=["_pf"], inplace=True)

            mkt = (
                window_all[window_all["origin"] == apt]
                .assign(_pf=lambda d: d["fare"] * d["passengers"])
                .groupby("destination", as_index=False)
                .agg(mkt_passengers=("passengers", "sum"), _pf=("_pf", "sum"))
            )
            mkt["mkt_avg_fare"] = np.where(mkt["mkt_passengers"] > 0, mkt["_pf"] / mkt["mkt_passengers"], np.nan)
            mkt.drop(columns=["_pf"], inplace=True)
            cr = cr.merge(mkt, on="destination", how="left")
            cr["pax_share"] = np.where(cr["mkt_passengers"] > 0, cr["passengers"] / cr["mkt_passengers"], np.nan)
            cr["yield_premium"] = np.where(cr["mkt_avg_fare"] > 0, cr["fare"] / cr["mkt_avg_fare"], np.nan)

            tcr = ds.t100_carrier_routes
            t100_cols = {"year", "quarter", "origin", "destination", "carrier", "seats_t100", "passengers_t100"}
            _MIN_DEPS_PER_QUARTER = 36

            if not tcr.empty and t100_cols.issubset(tcr.columns):
                t100_window = tcr.merge(current_df, on=["year", "quarter"], how="inner")
                t100_hub = t100_window[t100_window["origin"] == apt]

                latest_yq = current_df.iloc[-1]
                # Include mainline + its regional affiliates for nonstop filter
                carrier_family = {c} | _MAINLINE_REGIONALS.get(c, set())
                t100_latest_q = tcr[
                    (tcr["year"] == latest_yq["year"])
                    & (tcr["quarter"] == latest_yq["quarter"])
                    & (tcr["origin"] == apt)
                    & (tcr["carrier"].isin(carrier_family))
                ]
                has_deps = "departures_t100" in t100_latest_q.columns
                if has_deps:
                    dest_deps = t100_latest_q.groupby("destination", as_index=False).agg(deps=("departures_t100", "sum"))
                    relevant_dests = set(dest_deps.loc[dest_deps["deps"] >= _MIN_DEPS_PER_QUARTER, "destination"])
                else:
                    relevant_dests = set(t100_latest_q["destination"].unique())

                cr = cr[cr["destination"].isin(relevant_dests)].copy()

                t100_c = (
                    t100_hub[t100_hub["carrier"].isin(carrier_family)]
                    .groupby("destination", as_index=False)
                    .agg(seats_t100=("seats_t100", "sum"), passengers_t100=("passengers_t100", "sum"))
                )
                t100_c["load_factor"] = np.where(t100_c["seats_t100"] > 0, t100_c["passengers_t100"] / t100_c["seats_t100"], np.nan)

                t100_route = t100_hub.groupby("destination", as_index=False).agg(route_seats=("seats_t100", "sum"))
                t100_c = t100_c.merge(t100_route, on="destination", how="left")
                t100_c["seat_share"] = np.where(t100_c["route_seats"] > 0, t100_c["seats_t100"] / t100_c["route_seats"], np.nan)

                cr = cr.merge(t100_c[["destination", "seat_share", "load_factor"]], on="destination", how="left")
            else:
                cr = cr.head(0)

            # Growth health
            if has_mcq and prior_window:
                prior_df = pd.DataFrame(prior_window, columns=["year", "quarter"])
                prior_all = mcq.merge(prior_df, on=["year", "quarter"], how="inner")
                if not prior_all.empty:
                    pc = prior_all[(prior_all["carrier"] == c) & (prior_all["origin"] == apt)].groupby("destination", as_index=False).agg(prior_pax=("passengers", "sum"))
                    pm = prior_all[prior_all["origin"] == apt].groupby("destination", as_index=False).agg(prior_mkt_pax=("passengers", "sum"))
                    pc = pc.merge(pm, on="destination", how="left")
                    pc["prior_pax_share"] = np.where(pc["prior_mkt_pax"] > 0, pc["prior_pax"] / pc["prior_mkt_pax"], np.nan)
                    cr = cr.merge(pc[["destination", "prior_pax_share"]], on="destination", how="left")
                    if "pax_share" in cr.columns and "prior_pax_share" in cr.columns:
                        delta = cr["pax_share"] - cr["prior_pax_share"]
                        cr["growth_health"] = np.where(delta > 0.005, "Growing", np.where(delta < -0.005, "Declining", "Stable"))

            for _, row in cr.iterrows():
                dest = str(row["destination"])
                dest_coords = coord_map.get(dest, {})
                routes_out.append({
                    "destination": dest,
                    "dest_lat": dest_coords.get("lat"),
                    "dest_lng": dest_coords.get("lng"),
                    "dest_cbsa_code": dest_coords.get("cbsa_code"),
                    "dest_cbsa_name": dest_coords.get("cbsa_name"),
                    "passengers": _safe_float(row.get("passengers")),
                    "fare": _safe_float(row.get("fare")),
                    "pax_share": _safe_float(row.get("pax_share")),
                    "seat_share": _safe_float(row.get("seat_share")),
                    "load_factor": _safe_float(row.get("load_factor")),
                    "yield_premium": _safe_float(row.get("yield_premium")),
                    "growth_health": row.get("growth_health") if pd.notna(row.get("growth_health")) else None,
                    "is_international": False,
                })

    # ── INTERNATIONAL routes (T100 international only, no MCQ) ──
    if include_intl:
        tcr_intl = ds.t100_intl_carrier_routes
        intl_cols = {"year", "quarter", "origin", "destination", "carrier", "seats_t100", "passengers_t100"}

        if not tcr_intl.empty and intl_cols.issubset(tcr_intl.columns):
            # Use same rolling window or latest available year/quarter
            if not current_df.empty:
                intl_window = tcr_intl.merge(current_df, on=["year", "quarter"], how="inner")
            else:
                max_y = int(tcr_intl["year"].max())
                max_q = int(tcr_intl[tcr_intl["year"] == max_y]["quarter"].max())
                intl_window = tcr_intl[(tcr_intl["year"] == max_y) & (tcr_intl["quarter"] == max_q)]

            intl_hub = intl_window[intl_window["origin"] == apt]

            # Carrier's own international routes
            intl_c = (
                intl_hub[intl_hub["carrier"] == c]
                .groupby("destination", as_index=False)
                .agg(
                    passengers_t100=("passengers_t100", "sum"),
                    seats_t100=("seats_t100", "sum"),
                )
            )
            intl_c["load_factor"] = np.where(intl_c["seats_t100"] > 0, intl_c["passengers_t100"] / intl_c["seats_t100"], np.nan)

            # Seat share vs all carriers on that international route
            intl_route = intl_hub.groupby("destination", as_index=False).agg(route_seats=("seats_t100", "sum"))
            intl_c = intl_c.merge(intl_route, on="destination", how="left")
            intl_c["seat_share"] = np.where(intl_c["route_seats"] > 0, intl_c["seats_t100"] / intl_c["route_seats"], np.nan)

            # Filter to routes with actual passengers
            intl_c = intl_c[intl_c["passengers_t100"] > 0].copy()

            # Avoid duplicating destinations already in domestic results
            domestic_dests = {r["destination"] for r in routes_out}

            for _, row in intl_c.iterrows():
                dest = str(row["destination"])
                if dest in domestic_dests:
                    continue
                dest_coords = coord_map.get(dest, {})
                routes_out.append({
                    "destination": dest,
                    "dest_lat": dest_coords.get("lat"),
                    "dest_lng": dest_coords.get("lng"),
                    "dest_cbsa_code": dest_coords.get("cbsa_code"),
                    "dest_cbsa_name": dest_coords.get("cbsa_name"),
                    "passengers": _safe_float(row.get("passengers_t100")),
                    "fare": None,
                    "pax_share": None,
                    "seat_share": _safe_float(row.get("seat_share")),
                    "load_factor": _safe_float(row.get("load_factor")),
                    "yield_premium": None,
                    "growth_health": None,
                    "is_international": True,
                })

    # Sort by passengers desc
    routes_out.sort(key=lambda r: r.get("passengers") or 0, reverse=True)

    # Attach cluster info from hub_dna_clusters if available
    dna = ds.hub_dna_clusters
    cluster_id = None
    cluster_label = None
    if not dna.empty:
        dna_row = dna[(dna["carrier"] == c) & (dna["hub"] == apt)]
        if not dna_row.empty:
            r0 = dna_row.iloc[0]
            cluster_id = int(r0["cluster_id"]) if pd.notna(r0.get("cluster_id")) else None
            cluster_label = str(r0["cluster_label"]) if pd.notna(r0.get("cluster_label")) else None

    return jsonable_encoder({
        "hub": apt,
        "carrier": c,
        "hub_lat": hub_lat,
        "hub_lng": hub_lng,
        "cluster_id": cluster_id,
        "cluster_label": cluster_label,
        "scope": scope,
        "routes": routes_out,
    })


@router.get("/growth/top-destinations")
async def top_growing_destinations(
    request: Request,
    min_pax: int = Query(50000, ge=0),
    limit: int = Query(50, ge=1, le=200),
):
    """Top growing US destination airports by TTM YoY passenger growth z-score.

    Uses T100 domestic data. TTM = trailing 4 quarters summed.
    Growth = (TTM_current / TTM_prior) - 1, z-scored across all qualifying destinations.
    Per-carrier breakdown shows each carrier's contribution to destination growth.
    """
    ds = get_data_service(request)
    t100 = ds.t100_carrier_routes

    if t100.empty:
        return jsonable_encoder({"destinations": [], "period": None, "stats": {}})

    # Determine rolling windows
    current_window, prior_window = _rolling_4q_window(t100)
    if not current_window or not prior_window:
        return jsonable_encoder({"destinations": [], "period": None, "stats": {}})

    cw_df = pd.DataFrame(current_window, columns=["year", "quarter"])
    pw_df = pd.DataFrame(prior_window, columns=["year", "quarter"])

    # Aggregate T100 pax by destination for each window (all carriers combined)
    curr = t100.merge(cw_df, on=["year", "quarter"], how="inner")
    prior = t100.merge(pw_df, on=["year", "quarter"], how="inner")

    # System-wide: sum pax to each destination across all origins & carriers
    curr_dest = curr.groupby("destination", as_index=False).agg(
        pax_current=("passengers_t100", "sum")
    )
    prior_dest = prior.groupby("destination", as_index=False).agg(
        pax_prior=("passengers_t100", "sum")
    )

    merged = curr_dest.merge(prior_dest, on="destination", how="inner")
    # Floor filter: both periods must meet minimum
    merged = merged[(merged["pax_current"] >= min_pax) & (merged["pax_prior"] >= min_pax)].copy()

    if merged.empty:
        return jsonable_encoder({"destinations": [], "period": None, "stats": {}})

    # TTM YoY growth rate
    merged["growth_rate"] = (merged["pax_current"] / merged["pax_prior"]) - 1

    # Z-score
    mean_g = merged["growth_rate"].mean()
    std_g = merged["growth_rate"].std()
    if std_g > 0:
        merged["z_score"] = (merged["growth_rate"] - mean_g) / std_g
    else:
        merged["z_score"] = 0.0

    # Absolute pax change
    merged["pax_change"] = merged["pax_current"] - merged["pax_prior"]

    # Sort by z_score desc, take top N
    merged = merged.sort_values("z_score", ascending=False).head(limit)

    # Per-carrier breakdown for top destinations
    top_dests = set(merged["destination"])
    curr_carrier = (
        curr[curr["destination"].isin(top_dests)]
        .groupby(["destination", "carrier"], as_index=False)
        .agg(carrier_pax_current=("passengers_t100", "sum"))
    )
    prior_carrier = (
        prior[prior["destination"].isin(top_dests)]
        .groupby(["destination", "carrier"], as_index=False)
        .agg(carrier_pax_prior=("passengers_t100", "sum"))
    )
    carrier_df = curr_carrier.merge(prior_carrier, on=["destination", "carrier"], how="outer").fillna(0)
    carrier_df["carrier_growth"] = np.where(
        carrier_df["carrier_pax_prior"] > 0,
        (carrier_df["carrier_pax_current"] / carrier_df["carrier_pax_prior"]) - 1,
        np.where(carrier_df["carrier_pax_current"] > 0, np.inf, 0),
    )
    carrier_df["carrier_pax_change"] = carrier_df["carrier_pax_current"] - carrier_df["carrier_pax_prior"]

    # Build carrier lookup: dest → list of carrier dicts
    carrier_lookup: dict[str, list[dict]] = {}
    for dest_code in top_dests:
        sub = carrier_df[carrier_df["destination"] == dest_code].copy()
        sub = sub.sort_values("carrier_pax_change", ascending=False)
        carriers_list = []
        for _, cr in sub.head(8).iterrows():
            g = _safe_float(cr["carrier_growth"])
            if g is not None and np.isinf(g):
                g = None  # new entrant
            carriers_list.append({
                "carrier": str(cr["carrier"]),
                "pax_current": int(cr["carrier_pax_current"]),
                "pax_change": int(cr["carrier_pax_change"]),
                "growth_rate": g,
                "is_new_entrant": cr["carrier_pax_prior"] == 0 and cr["carrier_pax_current"] > 0,
            })
        carrier_lookup[dest_code] = carriers_list

    # Attach coordinates and build response
    coord_map = ds.airport_coords
    destinations = []
    for _, row in merged.iterrows():
        dest = str(row["destination"])
        coords = coord_map.get(dest, {})
        destinations.append({
            "airport": dest,
            "lat": coords.get("lat"),
            "lng": coords.get("lng"),
            "cbsa_name": coords.get("cbsa_name"),
            "pax_current": int(row["pax_current"]),
            "pax_prior": int(row["pax_prior"]),
            "pax_change": int(row["pax_change"]),
            "growth_rate": round(float(row["growth_rate"]), 4),
            "z_score": round(float(row["z_score"]), 2),
            "carriers": carrier_lookup.get(dest, []),
        })

    period = {
        "current": [{"year": y, "quarter": q} for y, q in current_window],
        "prior": [{"year": y, "quarter": q} for y, q in prior_window],
    }
    stats = {
        "mean_growth": round(float(mean_g), 4),
        "std_growth": round(float(std_g), 4),
        "total_qualifying": int(len(curr_dest.merge(prior_dest, on="destination", how="inner").query(
            f"pax_current >= {min_pax} and pax_prior >= {min_pax}"
        ))),
    }

    return jsonable_encoder({
        "destinations": destinations,
        "period": period,
        "stats": stats,
    })


# ---------------------------------------------------------------------------
# Demand Forecast v2 endpoints (numpy-only inference, no pandas in hot path)
# ---------------------------------------------------------------------------


@router.get("/demand/forecast")
async def demand_forecast(
    request: Request,
    origin: str = Query(..., min_length=3, max_length=3),
    dest: str = Query(..., min_length=3, max_length=3),
    carrier: str = Query(..., min_length=2, max_length=2),
    quarters: int = Query(4, ge=1, le=8),
):
    """Forecast carrier-specific passenger demand for an existing route.

    Returns 404 if carrier has no history on the route in the last 8 quarters,
    signaling the frontend to fall back to new-route estimation.
    """
    data: DataService = get_data_service(request)
    models: ModelService = get_model_service(request)

    origin = origin.upper()
    dest = dest.upper()
    carrier = carrier.upper()

    mcq = data.market_carrier_quarter
    if mcq.empty:
        raise HTTPException(404, "No market data loaded")

    # Filter to this carrier on this route (either direction)
    mask = (
        ((mcq["origin"] == origin) & (mcq["destination"] == dest)) |
        ((mcq["origin"] == dest) & (mcq["destination"] == origin))
    ) & (mcq["carrier"] == carrier)
    route_df = mcq[mask].sort_values(["year", "quarter"])

    # Check last 8 quarters
    if not route_df.empty:
        route_df = route_df.copy()
        route_df["_tk"] = route_df["year"].astype(int) * 10 + route_df["quarter"].astype(int)
        max_tk = route_df["_tk"].max()
        # Last 8 quarters means within ~2 years
        recent = route_df[route_df["_tk"] >= max_tk - 18]  # 8 quarters ≈ 2 years
        if recent.empty:
            raise HTTPException(404, "Carrier has no recent history on this route")
    else:
        raise HTTPException(404, "Carrier has no history on this route")

    # Build feature vector (numpy only)
    meta = models.demand_v2_meta.get("models", {}).get("carrier_forecast", {})
    feature_names = meta.get("features", [])
    medians = meta.get("medians", {})

    latest = route_df.iloc[-1]

    # Market context for latest quarter
    mkt_mask = (
        ((mcq["origin"] == origin) & (mcq["destination"] == dest)) |
        ((mcq["origin"] == dest) & (mcq["destination"] == origin))
    ) & (mcq["year"] == latest["year"]) & (mcq["quarter"] == latest["quarter"])
    mkt = mcq[mkt_mask]
    total_market_pax = float(mkt["passengers"].sum()) if not mkt.empty else 0
    carrier_count = int(mkt["carrier"].nunique()) if not mkt.empty else 1
    carrier_share = float(latest.get("passengers", 0)) / max(total_market_pax, 1)

    # HHI
    if not mkt.empty and total_market_pax > 0:
        shares = mkt["passengers"] / total_market_pax
        hhi = float((shares ** 2).sum())
    else:
        hhi = 1.0

    # Lags
    pax_vals = route_df["passengers"].to_numpy()
    fare_vals = route_df["fare"].to_numpy() if "fare" in route_df.columns else np.array([])
    pax_lag1 = float(pax_vals[-2]) if len(pax_vals) >= 2 else float(pax_vals[-1])
    pax_lag4 = float(pax_vals[-5]) if len(pax_vals) >= 5 else float(pax_vals[-1])
    fare_lag1 = float(fare_vals[-2]) if len(fare_vals) >= 2 else float(latest.get("fare", 0))

    # YoY growth
    pax_now = float(latest.get("passengers", 0))
    pax_yoy_growth = (pax_now - pax_lag4) / max(pax_lag4, 1) if pax_lag4 > 0 else 0
    fare_now = float(latest.get("fare", 0))
    fare_4q = float(fare_vals[-5]) if len(fare_vals) >= 5 else fare_now
    fare_yoy_growth = (fare_now - fare_4q) / max(fare_4q, 1) if fare_4q > 0 else 0

    # Demographics
    airport_cbsa = {}
    if hasattr(data, "metro_airport_shares") and not data.metro_airport_shares.empty:
        mas = data.metro_airport_shares
        if "airport" in mas.columns and "cbsa_code" in mas.columns:
            airport_cbsa = dict(zip(mas["airport"].str.upper(), mas["cbsa_code"].astype(str)))

    log_pop_origin = log_pop_dest = log_income_origin = log_income_dest = np.nan
    if airport_cbsa and hasattr(data, "cbsa_demographics") and not data.cbsa_demographics.empty:
        demo = data.cbsa_demographics
        latest_demo = demo.sort_values("year").groupby("cbsa_code").last()
        cbsa_o = airport_cbsa.get(origin)
        cbsa_d = airport_cbsa.get(dest)
        if cbsa_o and cbsa_o in latest_demo.index:
            row = latest_demo.loc[cbsa_o]
            log_pop_origin = float(np.log1p(row.get("population", 0)))
            log_income_origin = float(np.log1p(row.get("personal_income", 0)))
        if cbsa_d and cbsa_d in latest_demo.index:
            row = latest_demo.loc[cbsa_d]
            log_pop_dest = float(np.log1p(row.get("population", 0)))
            log_income_dest = float(np.log1p(row.get("personal_income", 0)))

    distance = float(latest.get("distance", 0))
    route_maturity = len(route_df)
    q = int(latest["quarter"])

    # Build feature array in correct order
    feature_map = {
        "log_pax": float(np.log1p(pax_now)),
        "pax_lag1": pax_lag1,
        "pax_lag4": pax_lag4,
        "fare": fare_now,
        "fare_lag1": fare_lag1,
        "pax_yoy_growth": pax_yoy_growth,
        "fare_yoy_growth": fare_yoy_growth,
        "total_market_pax": total_market_pax,
        "carrier_market_share": carrier_share,
        "carrier_count": float(carrier_count),
        "hhi": hhi,
        "log_distance": float(np.log1p(distance)),
        "log_pop_origin": log_pop_origin,
        "log_pop_dest": log_pop_dest,
        "log_income_origin": log_income_origin,
        "log_income_dest": log_income_dest,
        "route_maturity": float(route_maturity),
        "is_q1": 1.0 if q == 1 else 0.0,
        "is_q2": 1.0 if q == 2 else 0.0,
        "is_q3": 1.0 if q == 3 else 0.0,
    }
    features = np.array([feature_map.get(f, medians.get(f, 0.0)) for f in feature_names], dtype=np.float64)

    result = models.predict_carrier_forecast(features, quarters=quarters)

    # Build historical data for chart
    history = []
    for _, row in route_df.iterrows():
        history.append({
            "year": int(row["year"]),
            "quarter": int(row["quarter"]),
            "passengers": int(row.get("passengers", 0)),
            "fare": round(float(row.get("fare", 0)), 2) if pd.notna(row.get("fare")) else None,
        })

    # Next quarter labels
    next_year = int(latest["year"])
    next_quarter = int(latest["quarter"])
    for pred in result.get("predictions", []):
        next_quarter += 1
        if next_quarter > 4:
            next_quarter = 1
            next_year += 1
        pred["year"] = next_year
        pred["quarter"] = next_quarter
        pred["label"] = f"{next_year}Q{next_quarter}"

    return jsonable_encoder({
        "origin": origin,
        "dest": dest,
        "carrier": carrier,
        "history": history,
        "forecast": result.get("predictions", []),
        "current_pax": int(pax_now),
        "market_share": round(carrier_share, 4),
        "distance": round(distance, 0),
    })


@router.get("/demand/new-route")
async def demand_new_route(
    request: Request,
    origin: str = Query(..., min_length=3, max_length=3),
    dest: str = Query(..., min_length=3, max_length=3),
    carrier: str = Query(..., min_length=2, max_length=2),
):
    """Estimate demand for a hypothetical new nonstop route."""
    data: DataService = get_data_service(request)
    models: ModelService = get_model_service(request)

    origin = origin.upper()
    dest = dest.upper()
    carrier = carrier.upper()

    meta = models.demand_v2_meta.get("models", {}).get("new_route", {})
    feature_names = meta.get("features", [])
    medians = meta.get("medians", {})

    # Airport sizes from T100
    t100 = data.t100_carrier_routes
    log_pax_origin = log_pax_dest = 0.0
    nonstop_origin = nonstop_dest = 0.0
    carrier_presence_origin = carrier_presence_dest = 0.0

    if not t100.empty:
        latest_year = int(t100["year"].max())
        t100_ly = t100[t100["year"] == latest_year]

        # Airport total pax
        apt_pax = t100_ly.groupby("origin")["passengers_t100"].sum()
        log_pax_origin = float(np.log1p(apt_pax.get(origin, 0)))
        log_pax_dest = float(np.log1p(apt_pax.get(dest, 0)))

        # Nonstop destination count
        apt_dests = t100_ly.groupby("origin")["destination"].nunique()
        nonstop_origin = float(apt_dests.get(origin, 0))
        nonstop_dest = float(apt_dests.get(dest, 0))

        # Carrier presence
        carrier_dep = t100_ly[t100_ly["carrier"] == carrier].groupby("origin")["departures_t100"].sum()
        apt_dep = t100_ly.groupby("origin")["departures_t100"].sum()
        carrier_presence_origin = float(carrier_dep.get(origin, 0)) / max(float(apt_dep.get(origin, 1)), 1)
        carrier_presence_dest = float(carrier_dep.get(dest, 0)) / max(float(apt_dep.get(dest, 1)), 1)

    # Connecting pax from OD lookup
    od_key = f"{origin}|{dest}"
    od_rev = f"{dest}|{origin}"
    od_data = data.od_connecting_demand.get(od_key, data.od_connecting_demand.get(od_rev, {}))
    carrier_connecting_pax = 0.0
    if od_data:
        carrier_connecting_pax = sum(
            c["pax"] for c in od_data.get("carriers", []) if c.get("carrier") == carrier
        )
        if carrier_connecting_pax == 0:
            carrier_connecting_pax = float(od_data.get("total_pax", 0)) * 0.1  # Estimate

    # Distance
    distance = 0.0
    coords = data.airport_coords
    if origin in coords and dest in coords:
        distance = _haversine_nm(
            coords[origin]["lat"], coords[origin]["lng"],
            coords[dest]["lat"], coords[dest]["lng"],
        )

    # Demographics
    log_pop_origin = log_pop_dest = log_income_origin = log_income_dest = 0.0
    airport_cbsa = {}
    if hasattr(data, "metro_airport_shares") and not data.metro_airport_shares.empty:
        mas = data.metro_airport_shares
        if "airport" in mas.columns and "cbsa_code" in mas.columns:
            airport_cbsa = dict(zip(mas["airport"].str.upper(), mas["cbsa_code"].astype(str)))

    if airport_cbsa and not data.cbsa_demographics.empty:
        demo = data.cbsa_demographics
        latest_demo = demo.sort_values("year").groupby("cbsa_code").last()
        cbsa_o = airport_cbsa.get(origin)
        cbsa_d = airport_cbsa.get(dest)
        if cbsa_o and cbsa_o in latest_demo.index:
            r = latest_demo.loc[cbsa_o]
            log_pop_origin = float(np.log1p(r.get("population", 0)))
            log_income_origin = float(np.log1p(r.get("personal_income", 0)))
        if cbsa_d and cbsa_d in latest_demo.index:
            r = latest_demo.loc[cbsa_d]
            log_pop_dest = float(np.log1p(r.get("population", 0)))
            log_income_dest = float(np.log1p(r.get("personal_income", 0)))

    # Gravity term
    pop_o = np.expm1(log_pop_origin)
    pop_d = np.expm1(log_pop_dest)
    gravity = float(np.log1p(pop_o * pop_d / max(distance ** 2, 1)))

    feature_map = {
        "log_distance": float(np.log1p(distance)),
        "log_pax_origin": log_pax_origin,
        "log_pax_dest": log_pax_dest,
        "nonstop_dest_count_origin": nonstop_origin,
        "nonstop_dest_count_dest": nonstop_dest,
        "log_pop_origin": log_pop_origin,
        "log_pop_dest": log_pop_dest,
        "log_income_origin": log_income_origin,
        "log_income_dest": log_income_dest,
        "carrier_presence_origin": carrier_presence_origin,
        "carrier_presence_dest": carrier_presence_dest,
        "carrier_connecting_pax": carrier_connecting_pax,
        "gravity_term": gravity,
        "is_q1": 0.0, "is_q2": 0.0, "is_q3": 0.0,
    }
    features = np.array([feature_map.get(f, medians.get(f, 0.0)) for f in feature_names], dtype=np.float64)

    result = models.predict_new_route_demand(features)

    # Connecting demand breakdown
    connecting_breakdown = []
    if od_data:
        for c in od_data.get("carriers", []):
            connecting_breakdown.append({
                "carrier": c["carrier"],
                "hub": c["hub"],
                "pax": c["pax"],
                "circuity": c.get("circuity", 1.3),
            })

    # Comparable routes: same carrier, similar distance (±30%), with nonstop service
    comparable = []
    if not t100.empty:
        t100_carrier = t100[t100["carrier"] == carrier]
        if not t100_carrier.empty:
            latest_year = int(t100["year"].max())
            t100_recent = t100_carrier[t100_carrier["year"] == latest_year]
            # Get routes with pax data
            carrier_routes = t100_recent.groupby(["origin", "destination"]).agg(
                pax=("passengers_t100", "sum"),
            ).reset_index()
            # Add distance
            for _, row in carrier_routes.head(200).iterrows():
                o, d = row["origin"], row["destination"]
                if o in coords and d in coords:
                    rd = _haversine_nm(coords[o]["lat"], coords[o]["lng"], coords[d]["lat"], coords[d]["lng"])
                    if distance > 0 and 0.7 * distance <= rd <= 1.3 * distance and row["pax"] > 100:
                        comparable.append({
                            "origin": o,
                            "dest": d,
                            "distance": round(rd, 0),
                            "quarterly_pax": int(row["pax"]),
                        })
            comparable = sorted(comparable, key=lambda x: -x["quarterly_pax"])[:10]

    return jsonable_encoder({
        "origin": origin,
        "dest": dest,
        "carrier": carrier,
        "distance": round(distance, 0),
        "quarterly_pax": result.get("quarterly_pax", 0),
        "annual_pax": result.get("annual_pax", 0),
        "ci_lower": result.get("ci_lower", 0),
        "ci_upper": result.get("ci_upper", 0),
        "connecting_total": od_data.get("total_pax", 0) if od_data else 0,
        "connecting_breakdown": connecting_breakdown,
        "comparable_routes": comparable,
        "carrier_presence_origin": round(carrier_presence_origin, 4),
        "carrier_presence_dest": round(carrier_presence_dest, 4),
    })


@router.get("/demand/network-impact")
async def demand_network_impact(
    request: Request,
    origin: str = Query(..., min_length=3, max_length=3),
    dest: str = Query(..., min_length=3, max_length=3),
    carrier: str = Query(..., min_length=2, max_length=2),
):
    """Predict network impact of a new nonstop route: diversion + stimulation per hub."""
    data: DataService = get_data_service(request)
    models: ModelService = get_model_service(request)

    origin = origin.upper()
    dest = dest.upper()
    carrier = carrier.upper()

    # Get connecting demand data
    od_key = f"{origin}|{dest}"
    od_rev = f"{dest}|{origin}"
    od_data = data.od_connecting_demand.get(od_key, data.od_connecting_demand.get(od_rev, {}))

    if not od_data:
        return jsonable_encoder({
            "origin": origin,
            "dest": dest,
            "carrier": carrier,
            "hub_impacts": [],
            "carrier_impacts": [],
            "total_diverted": 0,
            "total_stimulated": 0,
            "total_connecting": 0,
        })

    meta = models.demand_v2_meta.get("models", {}).get("diversion", {})
    feature_names = meta.get("features", [])
    medians = meta.get("medians", {})

    # Airport sizes from T100
    t100 = data.t100_carrier_routes
    coords = data.airport_coords

    log_pax_origin = log_pax_dest = 0.0
    if not t100.empty:
        latest_year = int(t100["year"].max())
        apt_pax = t100[t100["year"] == latest_year].groupby("origin")["passengers_t100"].sum()
        log_pax_origin = float(np.log1p(apt_pax.get(origin, 0)))
        log_pax_dest = float(np.log1p(apt_pax.get(dest, 0)))

    # Distance
    distance = 0.0
    if origin in coords and dest in coords:
        distance = _haversine_nm(
            coords[origin]["lat"], coords[origin]["lng"],
            coords[dest]["lat"], coords[dest]["lng"],
        )

    # Demographics
    log_pop_origin = log_pop_dest = 0.0
    airport_cbsa = {}
    if hasattr(data, "metro_airport_shares") and not data.metro_airport_shares.empty:
        mas = data.metro_airport_shares
        if "airport" in mas.columns and "cbsa_code" in mas.columns:
            airport_cbsa = dict(zip(mas["airport"].str.upper(), mas["cbsa_code"].astype(str)))
    if airport_cbsa and not data.cbsa_demographics.empty:
        demo = data.cbsa_demographics
        latest_demo = demo.sort_values("year").groupby("cbsa_code").last()
        cbsa_o = airport_cbsa.get(origin)
        cbsa_d = airport_cbsa.get(dest)
        if cbsa_o and cbsa_o in latest_demo.index:
            log_pop_origin = float(np.log1p(latest_demo.loc[cbsa_o].get("population", 0)))
        if cbsa_d and cbsa_d in latest_demo.index:
            log_pop_dest = float(np.log1p(latest_demo.loc[cbsa_d].get("population", 0)))

    # Carrier hub presence
    carrier_hub_presence = 0.0
    if not t100.empty:
        latest_year = int(t100["year"].max())
        c_dep = t100[(t100["year"] == latest_year) & (t100["carrier"] == carrier)].groupby("origin")["departures_t100"].sum()
        a_dep = t100[t100["year"] == latest_year].groupby("origin")["departures_t100"].sum()
        dep_o = float(c_dep.get(origin, 0)) + float(c_dep.get(dest, 0))
        dep_t = float(a_dep.get(origin, 1)) + float(a_dep.get(dest, 1))
        carrier_hub_presence = dep_o / max(dep_t, 1)

    total_connecting = od_data.get("total_pax", 0)
    carriers_data = od_data.get("carriers", [])
    n_connecting = len(set(c["carrier"] for c in carriers_data))

    # Per-hub impact using Model 3
    hub_impacts = []
    carrier_impact_map = {}  # carrier → net effect

    for entry in carriers_data:
        circuity = entry.get("circuity", 1.3)
        hub = entry["hub"]
        hub_carrier = entry["carrier"]
        hub_pax = entry["pax"]

        feature_map = {
            "circuity": circuity,
            "log_distance": float(np.log1p(distance)),
            "log_pax_origin": log_pax_origin,
            "log_pax_dest": log_pax_dest,
            "n_connecting_carriers": float(n_connecting),
            "total_connecting_pax": float(total_connecting),
            "carrier_hub_presence": carrier_hub_presence,
            "log_pop_origin": log_pop_origin,
            "log_pop_dest": log_pop_dest,
        }
        features = np.array([feature_map.get(f, medians.get(f, 0.0)) for f in feature_names], dtype=np.float64)

        div_result = models.predict_diversion_and_stimulation(features)
        capture_rate = div_result["capture_rate"]
        stim_factor = div_result["stimulation_factor"]

        diverted = int(hub_pax * capture_rate)
        stimulated = int(diverted * (stim_factor - 1.0))

        hub_impacts.append({
            "hub": hub,
            "carrier": hub_carrier,
            "connecting_pax": hub_pax,
            "circuity": round(circuity, 3),
            "capture_rate": round(capture_rate, 3),
            "diverted_pax": diverted,
            "stimulated_pax": stimulated,
        })

        # Accumulate per-carrier
        if hub_carrier not in carrier_impact_map:
            carrier_impact_map[hub_carrier] = {"lost_pax": 0, "hub_count": 0}
        carrier_impact_map[hub_carrier]["lost_pax"] += diverted
        carrier_impact_map[hub_carrier]["hub_count"] += 1

    total_diverted = sum(h["diverted_pax"] for h in hub_impacts)
    total_stimulated = sum(h["stimulated_pax"] for h in hub_impacts)

    carrier_impacts = [
        {
            "carrier": c,
            "lost_connecting_pax": v["lost_pax"],
            "hubs_affected": v["hub_count"],
        }
        for c, v in sorted(carrier_impact_map.items(), key=lambda x: -x[1]["lost_pax"])
    ]

    return jsonable_encoder({
        "origin": origin,
        "dest": dest,
        "carrier": carrier,
        "total_connecting": total_connecting,
        "total_diverted": total_diverted,
        "total_stimulated": total_stimulated,
        "net_new_demand": total_diverted + total_stimulated,
        "hub_impacts": sorted(hub_impacts, key=lambda x: -x["diverted_pax"]),
        "carrier_impacts": carrier_impacts,
    })


# ---------------------------------------------------------------------------
# Airport Explorer — single-airport health dashboard
# ---------------------------------------------------------------------------

@router.get("/airport-explorer/{airport_code}")
async def airport_explorer(airport_code: str, request: Request):
    """Return airport health: traffic time series, CBSA demographics, carrier breakdown."""
    ds = get_data_service(request)
    code = airport_code.strip().upper()

    # --- Airport info ---
    al = ds.airports_lookup
    info = {}
    if not al.empty and "code" in al.columns:
        row = al[al["code"] == code]
        if not row.empty:
            r = row.iloc[0]
            info = {
                "city": r.get("city"),
                "state": r.get("state"),
                "airport_name": r.get("airport_name"),
            }

    # Coordinates from airport_coords dict
    coords = ds.airport_coords.get(code, {})
    latitude = coords.get("lat")
    longitude = coords.get("lng")

    # --- CBSA lookup ---
    cw = ds.airport_cbsa_crosswalk
    cbsa_code = None
    cbsa_name = None
    if not cw.empty and "airport_code" in cw.columns:
        cw_row = cw[cw["airport_code"].astype(str).str.upper() == code]
        if not cw_row.empty:
            cbsa_code = str(cw_row.iloc[0].get("cbsa_code", "")) or None
            cbsa_name = cw_row.iloc[0].get("cbsa_name") or None
            if cw_row.iloc[0].get("latitude") is not None:
                latitude = _safe_float(cw_row.iloc[0]["latitude"])
            if cw_row.iloc[0].get("longitude") is not None:
                longitude = _safe_float(cw_row.iloc[0]["longitude"])

    # --- Combine T100 domestic + international ---
    frames = []
    for t100 in [ds.t100_carrier_routes, ds.t100_intl_carrier_routes]:
        if not t100.empty and "origin" in t100.columns:
            frames.append(t100[t100["origin"] == code])
    if not frames:
        raise HTTPException(status_code=404, detail=f"No T100 data for {code}")
    apt_t100 = pd.concat(frames, ignore_index=True)

    # --- Airport time series (all quarters) ---
    ts_agg = (
        apt_t100.groupby(["year", "quarter"], as_index=False)
        .agg(
            passengers=("passengers_t100", "sum"),
            seats=("seats_t100", "sum"),
            departures=("departures_t100", "sum"),
        )
    )
    ts_agg["load_factor"] = np.where(ts_agg["seats"] > 0, ts_agg["passengers"] / ts_agg["seats"], np.nan)
    ts_agg = ts_agg.sort_values(["year", "quarter"]).reset_index(drop=True)

    # YoY pax
    ts_prev = ts_agg[["year", "quarter", "passengers"]].copy()
    ts_prev["year"] = ts_prev["year"] + 1
    ts_prev = ts_prev.rename(columns={"passengers": "pax_prev"})
    ts_agg = ts_agg.merge(ts_prev, on=["year", "quarter"], how="left")
    ts_agg["pax_yoy"] = np.where(
        ts_agg["pax_prev"] > 0,
        (ts_agg["passengers"] - ts_agg["pax_prev"]) / ts_agg["pax_prev"],
        np.nan,
    )

    latest_yq = ts_agg[["year", "quarter"]].iloc[-1]
    latest_year, latest_quarter = int(latest_yq["year"]), int(latest_yq["quarter"])

    time_series = []
    for _, r in ts_agg.iterrows():
        time_series.append({
            "year": int(r["year"]),
            "quarter": int(r["quarter"]),
            "passengers": int(r["passengers"]),
            "seats": int(r["seats"]),
            "departures": int(r["departures"]),
            "load_factor": _safe_float(r["load_factor"]),
            "pax_yoy": _safe_float(r["pax_yoy"]),
        })

    # --- Demographics ---
    demographics = None
    if cbsa_code and not ds.cbsa_demographics.empty:
        demo = ds.cbsa_demographics
        cbsa_demo = demo[demo["cbsa_code"].astype(str) == str(cbsa_code)].sort_values("year")
        if not cbsa_demo.empty:
            latest_demo = cbsa_demo.iloc[-1]
            pop_latest = _safe_float(latest_demo.get("population"))
            income_latest = _safe_float(latest_demo.get("personal_income"))
            pop_yoy = _safe_float(latest_demo.get("pop_growth_yoy"))

            # 5yr growth
            latest_yr = int(latest_demo["year"])
            five_ago = cbsa_demo[cbsa_demo["year"] == latest_yr - 5]
            pop_5yr = None
            income_5yr = None
            if not five_ago.empty:
                p5 = _safe_float(five_ago.iloc[0].get("population"))
                if p5 and pop_latest and p5 > 0:
                    pop_5yr = (pop_latest - p5) / p5
                i5 = _safe_float(five_ago.iloc[0].get("personal_income"))
                if i5 and income_latest and i5 > 0:
                    income_5yr = (income_latest - i5) / i5

            # Income YoY
            income_yoy = None
            one_ago = cbsa_demo[cbsa_demo["year"] == latest_yr - 1]
            if not one_ago.empty:
                i1 = _safe_float(one_ago.iloc[0].get("personal_income"))
                if i1 and income_latest and i1 > 0:
                    income_yoy = (income_latest - i1) / i1

            series = []
            for _, dr in cbsa_demo.iterrows():
                series.append({
                    "year": int(dr["year"]),
                    "population": _safe_float(dr.get("population")),
                    "personal_income": _safe_float(dr.get("personal_income")),
                })

            demographics = {
                "population_latest": pop_latest,
                "pop_yoy": pop_yoy,
                "pop_5yr_growth": pop_5yr,
                "income_latest": income_latest,
                "income_yoy": income_yoy,
                "income_5yr_growth": income_5yr,
                "series": series,
            }

    # --- Carrier breakdown (trailing 4 quarters) ---
    q_list = ts_agg[["year", "quarter"]].tail(4)
    ttm = apt_t100.merge(q_list, on=["year", "quarter"])
    carrier_agg = (
        ttm.groupby("carrier", as_index=False)
        .agg(
            passengers=("passengers_t100", "sum"),
            seats=("seats_t100", "sum"),
            departures=("departures_t100", "sum"),
        )
    )
    total_seats = carrier_agg["seats"].sum()
    carrier_agg["load_factor"] = np.where(carrier_agg["seats"] > 0, carrier_agg["passengers"] / carrier_agg["seats"], np.nan)
    carrier_agg["seat_share"] = np.where(total_seats > 0, carrier_agg["seats"] / total_seats, 0)

    # Prior 4Q for YoY
    prior_q_list = ts_agg[["year", "quarter"]].tail(8).head(4)
    prior_ttm = apt_t100.merge(prior_q_list, on=["year", "quarter"])
    prior_carrier = prior_ttm.groupby("carrier", as_index=False).agg(pax_prev=("passengers_t100", "sum"))
    carrier_agg = carrier_agg.merge(prior_carrier, on="carrier", how="left")
    carrier_agg["pax_yoy"] = np.where(
        carrier_agg["pax_prev"] > 0,
        (carrier_agg["passengers"] - carrier_agg["pax_prev"]) / carrier_agg["pax_prev"],
        np.nan,
    )

    # 3-year growth (12Q ago)
    if len(ts_agg) >= 16:
        prior_3yr_q_list = ts_agg[["year", "quarter"]].iloc[-16:-12]
        prior_3yr_ttm = apt_t100.merge(prior_3yr_q_list, on=["year", "quarter"])
        prior_3yr_carrier = prior_3yr_ttm.groupby("carrier", as_index=False).agg(pax_3yr_prev=("passengers_t100", "sum"))
        carrier_agg = carrier_agg.merge(prior_3yr_carrier, on="carrier", how="left")
        carrier_agg["pax_3yr"] = np.where(
            carrier_agg["pax_3yr_prev"] > 0,
            (carrier_agg["passengers"] - carrier_agg["pax_3yr_prev"]) / carrier_agg["pax_3yr_prev"],
            np.nan,
        )
    else:
        carrier_agg["pax_3yr"] = np.nan

    carrier_agg = carrier_agg.sort_values("passengers", ascending=False).head(15)

    # Carrier name lookup
    cl = ds.carrier_lookup
    carrier_name_map = {}
    if not cl.empty and "carrier_code" in cl.columns:
        carrier_name_map = dict(zip(cl["carrier_code"], cl["carrier_name"].apply(_clean_carrier_name)))

    # --- Top routes per carrier ---
    carriers_out = []
    for _, cr in carrier_agg.iterrows():
        c_code = cr["carrier"]
        # Top routes for this carrier (TTM)
        c_routes = ttm[ttm["carrier"] == c_code]
        route_agg = (
            c_routes.groupby("destination", as_index=False)
            .agg(
                passengers=("passengers_t100", "sum"),
                seats=("seats_t100", "sum"),
                departures=("departures_t100", "sum"),
            )
        )
        route_agg["load_factor"] = np.where(route_agg["seats"] > 0, route_agg["passengers"] / route_agg["seats"], np.nan)
        route_agg = route_agg.sort_values("passengers", ascending=False).head(10)

        top_routes = []
        coord_map = ds.airport_coords
        for _, rr in route_agg.iterrows():
            dest_code = rr["destination"]
            dest_coords = coord_map.get(dest_code, {})
            top_routes.append({
                "destination": dest_code,
                "passengers": int(rr["passengers"]),
                "seats": int(rr["seats"]),
                "departures": int(rr["departures"]),
                "load_factor": _safe_float(rr["load_factor"]),
                "dest_lat": dest_coords.get("lat"),
                "dest_lng": dest_coords.get("lng"),
            })

        carriers_out.append({
            "carrier": c_code,
            "carrier_name": carrier_name_map.get(c_code) or c_code,
            "passengers": int(cr["passengers"]),
            "seats": int(cr["seats"]),
            "departures": int(cr["departures"]),
            "load_factor": _safe_float(cr["load_factor"]),
            "seat_share": _safe_float(cr["seat_share"]),
            "pax_yoy": _safe_float(cr["pax_yoy"]),
            "pax_3yr": _safe_float(cr.get("pax_3yr")),
            "top_routes": top_routes,
        })

    return jsonable_encoder({
        "airport": code,
        "city": info.get("city"),
        "state": info.get("state"),
        "airport_name": info.get("airport_name"),
        "latitude": latitude,
        "longitude": longitude,
        "cbsa_code": cbsa_code,
        "cbsa_name": cbsa_name,
        "period": {"year": latest_year, "quarter": latest_quarter},
        "time_series": time_series,
        "demographics": demographics,
        "carriers": carriers_out,
    })
