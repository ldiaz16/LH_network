#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import duckdb


DEFAULT_WEIGHTS = {
    "competition": 0.25,
    "demand": 0.25,
    "network": 0.25,
    "stability": 0.25,
}


def _load_config(path: Path) -> tuple[dict, str, str]:
    """Load config JSON, return (config_dict, config_hash, version)."""
    raw = path.read_text(encoding="utf-8")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Config JSON is invalid: {path}") from exc
    if not isinstance(data, dict):
        raise SystemExit("Config JSON must be an object.")
    config_hash = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
    version = str(data.get("version", "unknown"))
    return data, config_hash, version


def _load_alliances(path: Path) -> dict[str, str]:
    """Load alliances JSON, return carrier->alliance mapping."""
    if not path.exists():
        return {}
    raw = path.read_text(encoding="utf-8")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Alliances JSON is invalid: {path}") from exc

    carrier_to_alliance: dict[str, str] = {}
    alliances = data.get("alliances", {})
    for alliance_name, alliance_data in alliances.items():
        for carrier in alliance_data.get("members", []):
            carrier_to_alliance[carrier.upper()] = alliance_name
        for carrier in alliance_data.get("affiliates", []):
            carrier_to_alliance[carrier.upper()] = alliance_name

    # Mark unaligned carriers explicitly
    for carrier in data.get("unaligned", {}).get("carriers", []):
        carrier_to_alliance[carrier.upper()] = "NONE"

    return carrier_to_alliance


def _build_alliance_case_sql(carrier_to_alliance: dict[str, str]) -> str:
    """Build SQL CASE statement for carrier->alliance mapping."""
    if not carrier_to_alliance:
        return "'NONE'"

    cases = []
    for carrier, alliance in sorted(carrier_to_alliance.items()):
        cases.append(f"WHEN carrier = '{carrier}' THEN '{alliance}'")

    return "CASE " + " ".join(cases) + " ELSE 'NONE' END"


def _parse_lags(value: str) -> list[int]:
    parts = [part.strip() for part in value.split(",") if part.strip()]
    if not parts:
        raise SystemExit("At least one lag is required.")
    lags: list[int] = []
    for part in parts:
        try:
            lag = int(part)
        except ValueError as exc:
            raise SystemExit(f"Invalid lag: {part}") from exc
        if lag <= 0:
            raise SystemExit(f"Invalid lag: {lag}")
        lags.append(lag)
    return lags


def _normalize_weights(raw: str) -> tuple[dict[str, float], str]:
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise SystemExit("weights-json must be valid JSON.") from exc
    required = set(DEFAULT_WEIGHTS.keys())
    missing = required - set(data.keys())
    if missing:
        raise SystemExit(f"weights-json missing keys: {', '.join(sorted(missing))}")
    weights = {key: float(data[key]) for key in required}
    if any(weight < 0 for weight in weights.values()):
        raise SystemExit("weights-json must be non-negative.")
    total = sum(weights.values())
    if total <= 0:
        raise SystemExit("weights-json must sum to a positive value.")
    weights = {key: value / total for key, value in weights.items()}
    weights_json = json.dumps(weights, sort_keys=True)
    return weights, weights_json


def _build_snapshots_table(
    con: duckdb.DuckDBPyConnection,
    *,
    facts_path: Path,
    launches_path: Path,
    lags: list[int],
    trail_q: int,
    weights_v1: dict[str, float],
    weights_v1_json: str,
    weights_v2: dict[str, float] | None,
    weights_v2_json: str | None,
    feature_spec_version: str,
    config_version: str,
    config_hash: str,
    carrier_to_alliance: dict[str, str] | None = None,
) -> None:
    facts_literal = str(facts_path).replace("'", "''")
    launches_literal = str(launches_path).replace("'", "''")
    weights_v1_literal = weights_v1_json.replace("'", "''")
    weights_v2_literal = (weights_v2_json or "").replace("'", "''")
    version_literal = feature_spec_version.replace("'", "''")
    config_version_literal = config_version.replace("'", "''")
    config_hash_literal = config_hash.replace("'", "''")

    # Build alliance SQL
    alliance_case_sql = _build_alliance_case_sql(carrier_to_alliance or {})

    lags_sql = ", ".join(f"({lag})" for lag in lags)

    query = f"""
    WITH launches AS (
      SELECT
        UPPER(TRIM(carrier)) AS carrier,
        UPPER(TRIM(orig)) AS orig,
        UPPER(TRIM(dest)) AS dest,
        CAST(launch_period AS VARCHAR) AS launch_period,
        CASE
          WHEN regexp_matches(launch_period, '^[0-9]{{4}}Q[1-4]$') THEN
            CAST(SUBSTR(launch_period, 1, 4) AS INTEGER) * 4
            + CAST(SUBSTR(launch_period, 6, 1) AS INTEGER) - 1
          ELSE NULL
        END AS launch_period_id,
        {alliance_case_sql} AS carrier_alliance
      FROM parquet_scan('{launches_literal}')
    ),
    lags AS (
      SELECT * FROM (VALUES {lags_sql}) AS t(decision_lag_q)
    ),
    decisions AS (
      SELECT
        l.carrier,
        l.orig,
        l.dest,
        l.launch_period,
        l.launch_period_id,
        l.carrier_alliance,
        l.orig || '-' || l.dest AS market,
        LEAST(l.orig, l.dest) || '-' || GREATEST(l.orig, l.dest) AS market_sorted,
        g.decision_lag_q,
        l.launch_period_id - g.decision_lag_q AS decision_period_id,
        CONCAT(
          CAST((l.launch_period_id - g.decision_lag_q) // 4 AS VARCHAR),
          'Q',
          CAST(((l.launch_period_id - g.decision_lag_q) % 4) + 1 AS VARCHAR)
        ) AS decision_period,
        {trail_q} AS trail_q,
        (l.launch_period_id - g.decision_lag_q) - ({trail_q} - 1) AS trail_start_period_id,
        l.launch_period_id - g.decision_lag_q AS trail_end_period_id
      FROM launches l
      CROSS JOIN lags g
      WHERE l.launch_period_id IS NOT NULL
    ),
    facts AS (
      SELECT
        UPPER(TRIM(carrier)) AS carrier,
        UPPER(TRIM(orig)) AS orig,
        UPPER(TRIM(dest)) AS dest,
        CAST(period_id AS INTEGER) AS period_id,
        CAST(pax AS DOUBLE) AS pax,
        CAST(departures AS DOUBLE) AS departures,
        LEAST(UPPER(TRIM(orig)), UPPER(TRIM(dest)))
          || '-' ||
        GREATEST(UPPER(TRIM(orig)), UPPER(TRIM(dest))) AS market_sorted,
        {alliance_case_sql} AS fact_alliance
      FROM parquet_scan('{facts_literal}')
      WHERE carrier_in_scope
        AND in_scope_transatlantic
    ),
    base_features AS (
      SELECT
        d.carrier,
        d.orig,
        d.dest,
        d.market,
        d.market_sorted,
        d.launch_period,
        d.launch_period_id,
        d.carrier_alliance,
        d.decision_lag_q,
        d.decision_period_id,
        d.decision_period,
        d.trail_q,
        d.trail_start_period_id,
        d.trail_end_period_id,
        SUM(CASE WHEN f.carrier = d.carrier AND f.orig = d.orig THEN f.departures ELSE 0 END)
          AS orig_carrier_dep_t4q,
        SUM(CASE WHEN f.carrier = d.carrier AND f.orig = d.dest THEN f.departures ELSE 0 END)
          AS dest_carrier_dep_t4q,
        SUM(CASE WHEN f.carrier = d.carrier AND f.orig = d.orig THEN f.pax ELSE 0 END)
          AS orig_carrier_pax_t4q,
        SUM(CASE WHEN f.carrier = d.carrier AND f.orig = d.dest THEN f.pax ELSE 0 END)
          AS dest_carrier_pax_t4q,
        SUM(CASE WHEN f.market_sorted = d.market_sorted THEN f.pax ELSE 0 END)
          AS market_pax_t4q,
        SUM(CASE WHEN f.market_sorted = d.market_sorted THEN f.departures ELSE 0 END)
          AS market_dep_t4q,
        SUM(CASE WHEN f.orig = d.orig THEN f.departures ELSE 0 END) AS orig_intl_dep_t4q,
        SUM(CASE WHEN f.orig = d.dest THEN f.departures ELSE 0 END) AS dest_intl_dep_t4q,
        -- V2.2: Alliance partner presence at endpoints (departures from same-alliance carriers)
        SUM(CASE WHEN f.fact_alliance = d.carrier_alliance
                  AND d.carrier_alliance != 'NONE'
                  AND f.carrier != d.carrier
                  AND f.orig = d.orig THEN f.departures ELSE 0 END) AS orig_alliance_dep_t4q,
        SUM(CASE WHEN f.fact_alliance = d.carrier_alliance
                  AND d.carrier_alliance != 'NONE'
                  AND f.carrier != d.carrier
                  AND f.orig = d.dest THEN f.departures ELSE 0 END) AS dest_alliance_dep_t4q
      FROM decisions d
      LEFT JOIN facts f
        ON f.period_id BETWEEN d.trail_start_period_id AND d.trail_end_period_id
      GROUP BY 1,2,3,4,5,6,7,8,9,10,11,12,13,14
    ),
    market_carrier_pax AS (
      SELECT
        d.carrier,
        d.orig,
        d.dest,
        d.launch_period,
        d.launch_period_id,
        d.decision_lag_q,
        d.decision_period_id,
        d.market_sorted,
        f.carrier AS market_carrier,
        SUM(f.pax) AS carrier_pax
      FROM decisions d
      JOIN facts f
        ON f.period_id BETWEEN d.trail_start_period_id AND d.trail_end_period_id
       AND f.market_sorted = d.market_sorted
      GROUP BY 1,2,3,4,5,6,7,8,9
    ),
    market_comp AS (
      SELECT
        carrier,
        orig,
        dest,
        launch_period,
        launch_period_id,
        decision_lag_q,
        decision_period_id,
        SUM(carrier_pax) AS market_pax_t4q_comp,
        MAX(carrier_pax) AS market_top_carrier_pax,
        COUNT(DISTINCT market_carrier) AS market_num_carriers_t4q
      FROM market_carrier_pax
      GROUP BY 1,2,3,4,5,6,7
    ),
    market_period_pax AS (
      SELECT
        d.carrier,
        d.orig,
        d.dest,
        d.launch_period,
        d.launch_period_id,
        d.decision_lag_q,
        d.decision_period_id,
        f.period_id,
        SUM(f.pax) AS market_pax
      FROM decisions d
      JOIN facts f
        ON f.period_id BETWEEN d.trail_start_period_id AND d.trail_end_period_id
       AND f.market_sorted = d.market_sorted
      GROUP BY 1,2,3,4,5,6,7,8
    ),
    market_pax_std AS (
      SELECT
        carrier,
        orig,
        dest,
        launch_period,
        launch_period_id,
        decision_lag_q,
        decision_period_id,
        STDDEV_POP(market_pax) AS market_pax_std_t4q
      FROM market_period_pax
      GROUP BY 1,2,3,4,5,6,7
    ),
    orig_period_dep AS (
      SELECT
        d.carrier,
        d.orig,
        d.dest,
        d.launch_period,
        d.launch_period_id,
        d.decision_lag_q,
        d.decision_period_id,
        f.period_id,
        SUM(f.departures) AS orig_dep
      FROM decisions d
      JOIN facts f
        ON f.period_id BETWEEN d.trail_start_period_id AND d.trail_end_period_id
       AND f.orig = d.orig
      GROUP BY 1,2,3,4,5,6,7,8
    ),
    orig_dep_std AS (
      SELECT
        carrier,
        orig,
        dest,
        launch_period,
        launch_period_id,
        decision_lag_q,
        decision_period_id,
        STDDEV_POP(orig_dep) AS orig_total_dep_std_t4q
      FROM orig_period_dep
      GROUP BY 1,2,3,4,5,6,7
    ),
    features AS (
      SELECT
        b.*,
        COALESCE(m.market_num_carriers_t4q, 0) AS market_num_carriers_t4q,
        CASE
          WHEN COALESCE(m.market_pax_t4q_comp, 0) > 0
            THEN m.market_top_carrier_pax / m.market_pax_t4q_comp
          ELSE NULL
        END AS market_top_carrier_share_t4q,
        COALESCE(mp.market_pax_std_t4q, 0) AS market_pax_std_t4q,
        COALESCE(od.orig_total_dep_std_t4q, 0) AS orig_total_dep_std_t4q
      FROM base_features b
      LEFT JOIN market_comp m
        ON m.carrier = b.carrier
       AND m.orig = b.orig
       AND m.dest = b.dest
       AND m.launch_period = b.launch_period
       AND m.decision_lag_q = b.decision_lag_q
       AND m.decision_period_id = b.decision_period_id
      LEFT JOIN market_pax_std mp
        ON mp.carrier = b.carrier
       AND mp.orig = b.orig
       AND mp.dest = b.dest
       AND mp.launch_period = b.launch_period
       AND mp.decision_lag_q = b.decision_lag_q
       AND mp.decision_period_id = b.decision_period_id
      LEFT JOIN orig_dep_std od
        ON od.carrier = b.carrier
       AND od.orig = b.orig
       AND od.dest = b.dest
       AND od.launch_period = b.launch_period
       AND od.decision_lag_q = b.decision_lag_q
       AND od.decision_period_id = b.decision_period_id
    ),
    feature_base AS (
      SELECT
        *,
        -- V1 base features
        LN(1 + COALESCE(market_pax_t4q, 0)) AS demand_base,
        LN(1 + COALESCE(orig_carrier_dep_t4q, 0) + COALESCE(dest_carrier_dep_t4q, 0))
          AS network_base,
        LN(1 + COALESCE(market_num_carriers_t4q, 0)) AS competition_base,
        LN(1 + COALESCE(market_pax_std_t4q, 0) + COALESCE(orig_total_dep_std_t4q, 0))
          AS stability_base,
        -- V2.1 base features
        -- demand_headroom: big market only good if not proportionally crowded
        LN(1 + COALESCE(market_pax_t4q, 0)) - LN(1 + COALESCE(market_num_carriers_t4q, 0))
          AS demand_headroom_base,
        -- presence_share: carrier's share of endpoint capacity (naturally 0-1)
        0.5 * (COALESCE(orig_carrier_dep_t4q, 0) / (1.0 + COALESCE(orig_intl_dep_t4q, 0)))
          + 0.5 * (COALESCE(dest_carrier_dep_t4q, 0) / (1.0 + COALESCE(dest_intl_dep_t4q, 0)))
          AS presence_share_base,
        -- V2.2 alliance features
        -- raw alliance support: share of endpoint capacity from alliance partners (excluding self)
        (COALESCE(orig_alliance_dep_t4q, 0) + COALESCE(dest_alliance_dep_t4q, 0))
          / (1.0 + COALESCE(orig_intl_dep_t4q, 0) + COALESCE(dest_intl_dep_t4q, 0))
          AS alliance_support_raw,
        -- disruptor flag: unaligned carrier with minimal presence (LCC-style)
        CASE
          WHEN carrier_alliance = 'NONE'
           AND (0.5 * (COALESCE(orig_carrier_dep_t4q, 0) / (1.0 + COALESCE(orig_intl_dep_t4q, 0)))
               + 0.5 * (COALESCE(dest_carrier_dep_t4q, 0) / (1.0 + COALESCE(dest_intl_dep_t4q, 0)))) < 0.05
          THEN TRUE
          ELSE FALSE
        END AS disruptor_flag
      FROM features
    ),
    norms AS (
      SELECT
        -- V1 norms
        MIN(demand_base) AS demand_min,
        MAX(demand_base) AS demand_max,
        MIN(network_base) AS network_min,
        MAX(network_base) AS network_max,
        MIN(competition_base) AS competition_min,
        MAX(competition_base) AS competition_max,
        MIN(stability_base) AS stability_min,
        MAX(stability_base) AS stability_max,
        -- V2.1 norms
        MIN(demand_headroom_base) AS demand_headroom_min,
        MAX(demand_headroom_base) AS demand_headroom_max,
        MIN(presence_share_base) AS presence_share_min,
        MAX(presence_share_base) AS presence_share_max,
        -- V2.2 norms
        MIN(alliance_support_raw) AS alliance_support_min,
        MAX(alliance_support_raw) AS alliance_support_max
      FROM feature_base
    ),
    scored AS (
      SELECT
        f.*,
        -- V1 scores
        CASE
          WHEN norms.demand_max > norms.demand_min
            THEN (f.demand_base - norms.demand_min) / (norms.demand_max - norms.demand_min)
          ELSE 0.0
        END AS demand_score,
        CASE
          WHEN norms.network_max > norms.network_min
            THEN (f.network_base - norms.network_min) / (norms.network_max - norms.network_min)
          ELSE 0.0
        END AS network_score,
        CASE
          WHEN norms.competition_max > norms.competition_min
            THEN 1 - (f.competition_base - norms.competition_min)
              / (norms.competition_max - norms.competition_min)
          ELSE 0.0
        END AS competition_score,
        CASE
          WHEN norms.stability_max > norms.stability_min
            THEN 1 - (f.stability_base - norms.stability_min)
              / (norms.stability_max - norms.stability_min)
          ELSE 0.0
        END AS stability_score,
        -- V2.1 scores
        CASE
          WHEN norms.demand_headroom_max > norms.demand_headroom_min
            THEN (f.demand_headroom_base - norms.demand_headroom_min)
              / (norms.demand_headroom_max - norms.demand_headroom_min)
          ELSE 0.0
        END AS demand_score_v2,
        CASE
          WHEN norms.presence_share_max > norms.presence_share_min
            THEN (f.presence_share_base - norms.presence_share_min)
              / (norms.presence_share_max - norms.presence_share_min)
          ELSE 0.0
        END AS presence_share_score,
        -- V2.2 scores
        CASE
          WHEN norms.alliance_support_max > norms.alliance_support_min
            THEN (f.alliance_support_raw - norms.alliance_support_min)
              / (norms.alliance_support_max - norms.alliance_support_min)
          ELSE 0.0
        END AS alliance_support_score,
        -- presence_effective: presence_share amplified by alliance support, clipped to 0-1
        LEAST(1.0,
          (CASE
            WHEN norms.presence_share_max > norms.presence_share_min
              THEN (f.presence_share_base - norms.presence_share_min)
                / (norms.presence_share_max - norms.presence_share_min)
            ELSE 0.0
          END)
          * (1.0 + CASE
            WHEN norms.alliance_support_max > norms.alliance_support_min
              THEN (f.alliance_support_raw - norms.alliance_support_min)
                / (norms.alliance_support_max - norms.alliance_support_min)
            ELSE 0.0
          END)
        ) AS presence_effective,
        -- disruption_bonus: 10% bump for disruptors entering competitive markets
        CASE
          WHEN f.disruptor_flag AND f.competition_base > 0 THEN 0.10
          ELSE 0.0
        END AS disruption_bonus
      FROM feature_base f
      CROSS JOIN norms
    )
    SELECT
      carrier,
      orig,
      dest,
      market,
      market_sorted,
      launch_period,
      launch_period_id,
      decision_lag_q,
      decision_period_id,
      decision_period,
      trail_q,
      trail_start_period_id,
      trail_end_period_id,
      orig_carrier_dep_t4q,
      dest_carrier_dep_t4q,
      orig_carrier_pax_t4q,
      dest_carrier_pax_t4q,
      market_pax_t4q,
      market_dep_t4q,
      market_num_carriers_t4q,
      market_top_carrier_share_t4q,
      market_pax_std_t4q,
      orig_total_dep_std_t4q,
      orig_intl_dep_t4q,
      dest_intl_dep_t4q,
      -- V1 scores
      demand_score,
      network_score,
      competition_score,
      stability_score,
      ({weights_v1['demand']} * demand_score
        + {weights_v1['network']} * network_score
        + {weights_v1['competition']} * competition_score
        + {weights_v1['stability']} * stability_score) AS route_score_v1,
      {f"({weights_v2['demand']} * demand_score + {weights_v2['network']} * network_score + {weights_v2['competition']} * competition_score + {weights_v2['stability']} * stability_score)" if weights_v2 else "NULL"} AS route_score_v2,
      -- V2.1 features and scores
      demand_headroom_base,
      presence_share_base,
      demand_score_v2,
      presence_share_score,
      -- V2.1 composite: demand_headroom(0.30) + presence_share(0.30) + competition(0.20) + stability(0.20)
      (0.30 * demand_score_v2
        + 0.30 * presence_share_score
        + 0.20 * competition_score
        + 0.20 * stability_score) AS route_score_v2_1,
      -- V2.2 alliance features and scores
      carrier_alliance,
      orig_alliance_dep_t4q,
      dest_alliance_dep_t4q,
      alliance_support_raw,
      alliance_support_score,
      presence_effective,
      disruptor_flag,
      disruption_bonus,
      -- V2.2 composite: demand_headroom(0.30) + presence_effective(0.30) + competition(0.20) + stability(0.20) + disruption_bonus
      LEAST(1.0, (0.30 * demand_score_v2
        + 0.30 * presence_effective
        + 0.20 * competition_score
        + 0.20 * stability_score
        + disruption_bonus)) AS route_score_v2_2,
      '{weights_v1_literal}' AS weights_v1_json,
      '{weights_v2_literal}' AS weights_v2_json,
      '{weights_v1_literal}' AS weights_json,
      '{version_literal}' AS feature_spec_version,
      '{config_version_literal}' AS config_version,
      '{config_hash_literal}' AS config_hash
    FROM scored
    ORDER BY launch_period_id, decision_lag_q, carrier, orig, dest
    """.strip()

    con.execute("CREATE OR REPLACE TEMP TABLE decision_snapshots AS " + query)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build decision snapshots table.")
    parser.add_argument(
        "--facts",
        default="OUT/data/processed/route_quarter_facts.parquet",
        help="Route-quarter facts parquet.",
    )
    parser.add_argument(
        "--launches",
        default="OUT/data/processed/route_launch_events.parquet",
        help="Route launch events parquet.",
    )
    parser.add_argument(
        "--out-parquet",
        default="OUT/data/processed/decision_snapshots.parquet",
        help="Output Parquet path.",
    )
    parser.add_argument(
        "--out-csv",
        default="OUT/outputs/tables/decision_snapshots.csv",
        help="Output CSV path.",
    )
    parser.add_argument(
        "--lags",
        default="2,3,4",
        help="Comma-separated decision lags in quarters.",
    )
    parser.add_argument(
        "--trail-q",
        type=int,
        default=4,
        help="Trailing window length in quarters.",
    )
    parser.add_argument(
        "--weights-json",
        default=json.dumps(DEFAULT_WEIGHTS, sort_keys=True),
        help="JSON weights for v1 component scores.",
    )
    parser.add_argument(
        "--config",
        help="Optional JSON config file with v2 weights (weights.demand, weights.network, etc.).",
    )
    parser.add_argument(
        "--alliances",
        default="IN/Information/alliances.json",
        help="Alliances JSON mapping carriers to alliances (STAR, ONEWORLD, SKYTEAM, NONE).",
    )
    parser.add_argument(
        "--feature-spec-version",
        default="v1",
        help="Feature specification version string.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs.")
    args = parser.parse_args()

    facts_path = Path(args.facts)
    launches_path = Path(args.launches)
    out_parquet = Path(args.out_parquet)
    out_csv = Path(args.out_csv)

    if not facts_path.exists():
        raise SystemExit(f"Missing input: {facts_path}")
    if not launches_path.exists():
        raise SystemExit(f"Missing input: {launches_path}")
    if args.trail_q <= 0:
        raise SystemExit("--trail-q must be positive.")

    if not args.overwrite:
        if out_parquet.exists():
            raise SystemExit("Output parquet already exists. Re-run with --overwrite to replace it.")
        if out_csv.exists():
            raise SystemExit("Output CSV already exists. Re-run with --overwrite to replace it.")

    if args.overwrite:
        if out_parquet.exists():
            out_parquet.unlink()
        if out_csv.exists():
            out_csv.unlink()

    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    lags = _parse_lags(args.lags)
    weights_v1, weights_v1_json = _normalize_weights(args.weights_json)

    # Load v2 config if provided
    weights_v2: dict[str, float] | None = None
    weights_v2_json: str | None = None
    config_version = "v1"
    config_hash = "none"
    if args.config:
        config_path = Path(args.config)
        if not config_path.exists():
            raise SystemExit(f"Missing config: {config_path}")
        config_data, config_hash, config_version = _load_config(config_path)
        if "weights" in config_data and isinstance(config_data["weights"], dict):
            weights_v2, weights_v2_json = _normalize_weights(
                json.dumps(config_data["weights"])
            )
            print(f"Loaded v2 weights from {config_path}: {weights_v2}")

    # Load alliances for V2.2
    alliances_path = Path(args.alliances)
    carrier_to_alliance = _load_alliances(alliances_path)
    if carrier_to_alliance:
        print(f"Loaded {len(carrier_to_alliance)} carrier->alliance mappings from {alliances_path}")

    con = duckdb.connect(database=":memory:")
    _build_snapshots_table(
        con,
        facts_path=facts_path,
        launches_path=launches_path,
        lags=lags,
        trail_q=args.trail_q,
        weights_v1=weights_v1,
        weights_v1_json=weights_v1_json,
        weights_v2=weights_v2,
        weights_v2_json=weights_v2_json,
        feature_spec_version=args.feature_spec_version,
        config_version=config_version,
        config_hash=config_hash,
        carrier_to_alliance=carrier_to_alliance,
    )

    count = int(con.execute("SELECT COUNT(*) FROM decision_snapshots").fetchone()[0])
    con.execute("COPY decision_snapshots TO ? (FORMAT PARQUET)", [str(out_parquet)])
    con.execute("COPY decision_snapshots TO ? (FORMAT CSV, HEADER TRUE)", [str(out_csv)])

    print(f"Wrote {out_parquet} ({count:,} rows)")
    print(f"Wrote {out_csv}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
