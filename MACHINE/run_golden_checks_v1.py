#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import duckdb


def _load_routes(path: Path) -> list[dict[str, str]]:
    routes: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            carrier = (row.get("carrier") or "").strip().upper()
            orig = (row.get("orig") or "").strip().upper()
            dest = (row.get("dest") or "").strip().upper()
            launch_period = (row.get("launch_period") or "").strip()
            if not carrier or not orig or not dest or not launch_period:
                continue
            routes.append(
                {
                    "carrier": carrier,
                    "orig": orig,
                    "dest": dest,
                    "launch_period": launch_period,
                }
            )
    return routes


def _load_expected(path: Path) -> dict[str, dict[str, object]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "routes" not in data:
        raise SystemExit("golden_expected.json must contain a top-level 'routes' list.")
    expected: dict[str, dict[str, object]] = {}
    for row in data["routes"]:
        if not isinstance(row, dict):
            continue
        key = _route_key(
            str(row.get("carrier", "")).upper(),
            str(row.get("orig", "")).upper(),
            str(row.get("dest", "")).upper(),
            str(row.get("launch_period", "")),
        )
        if not key or key in expected:
            continue
        expected[key] = row
    return expected


def _route_key(carrier: str, orig: str, dest: str, launch_period: str) -> str:
    return f"{carrier}|{orig}|{dest}|{launch_period}"


def _format_num(value: object, decimals: int = 3) -> str:
    if value is None:
        return "NA"
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.{decimals}f}"
    return str(value)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run golden route checks for v1 pipeline.")
    parser.add_argument(
        "--routes",
        default="IN/Information/golden_routes.csv",
        help="Golden routes CSV path.",
    )
    parser.add_argument(
        "--expected",
        default="IN/Information/golden_expected.json",
        help="Golden expected JSON path.",
    )
    parser.add_argument(
        "--facts",
        default="OUT/data/processed/route_quarter_facts.parquet",
        help="Route-quarter facts parquet path.",
    )
    parser.add_argument(
        "--outcomes",
        default="OUT/data/processed/route_outcomes.parquet",
        help="Route outcomes parquet path.",
    )
    parser.add_argument(
        "--snapshots",
        default="OUT/data/processed/decision_snapshots.parquet",
        help="Decision snapshots parquet path.",
    )
    parser.add_argument(
        "--config",
        default="IN/Information/v1_config.json",
        help="Optional config JSON to source min_dep/min_pax defaults.",
    )
    parser.add_argument("--min-dep", type=int, help="Override min departures threshold.")
    parser.add_argument("--min-pax", type=int, help="Override min pax threshold.")
    parser.add_argument("--lags", default="2,3,4", help="Comma-separated lags to expect.")
    args = parser.parse_args()

    routes_path = Path(args.routes)
    expected_path = Path(args.expected)
    facts_path = Path(args.facts)
    outcomes_path = Path(args.outcomes)
    snapshots_path = Path(args.snapshots)

    if not routes_path.exists():
        raise SystemExit(f"Missing golden routes file: {routes_path}")
    if not expected_path.exists():
        raise SystemExit(f"Missing golden expected file: {expected_path}")
    if not facts_path.exists():
        raise SystemExit(f"Missing facts file: {facts_path}")
    if not outcomes_path.exists():
        raise SystemExit(f"Missing outcomes file: {outcomes_path}")
    if not snapshots_path.exists():
        raise SystemExit(f"Missing snapshots file: {snapshots_path}")

    min_dep = 12
    min_pax = 1000
    config_path = Path(args.config)
    if config_path.exists():
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if isinstance(config, dict):
            min_dep = int(config.get("min_dep", min_dep))
            min_pax = int(config.get("min_pax", min_pax))
    if args.min_dep is not None:
        min_dep = args.min_dep
    if args.min_pax is not None:
        min_pax = args.min_pax

    routes = _load_routes(routes_path)
    expected = _load_expected(expected_path)
    if not routes:
        raise SystemExit("No golden routes found.")

    lag_list: list[int] = []
    for part in args.lags.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            lag_list.append(int(part))
        except ValueError as exc:
            raise SystemExit(f"Invalid lag: {part}") from exc

    con = duckdb.connect(database=":memory:")

    failure_count = 0
    for route in routes:
        carrier = route["carrier"]
        orig = route["orig"]
        dest = route["dest"]
        launch_period = route["launch_period"]
        key = _route_key(carrier, orig, dest, launch_period)
        expected_row = expected.get(key)
        if expected_row is None:
            print(f"FAIL: Missing expected entry for {key}")
            failure_count += 1
            continue

        outcome = con.execute(
            """
            SELECT launch_period_id, survive_h2, label_tier
            FROM parquet_scan(?)
            WHERE carrier = ? AND orig = ? AND dest = ? AND launch_period = ?
            """,
            [str(outcomes_path), carrier, orig, dest, launch_period],
        ).fetchone()
        if not outcome:
            print(f"FAIL: Missing outcomes row for {key}")
            failure_count += 1
            continue

        launch_period_id, survive_h2, label_tier = outcome

        snapshots = con.execute(
            """
            SELECT
              decision_lag_q,
              decision_period_id,
              route_score_v1,
              demand_score,
              network_score,
              competition_score,
              stability_score
            FROM parquet_scan(?)
            WHERE carrier = ? AND orig = ? AND dest = ? AND launch_period = ?
            ORDER BY decision_lag_q
            """,
            [str(snapshots_path), carrier, orig, dest, launch_period],
        ).fetchall()

        print("")
        print(f"Route: {carrier} {orig}-{dest} {launch_period}")
        print(
            "Outcome: launch_period_id={0} survive_h2={1} label_tier={2}".format(
                launch_period_id, survive_h2, label_tier
            )
        )

        print("Decision snapshots:")
        print("lag,decision_period_id,route_score,demand,network,competition,stability")
        for lag, decision_period_id, score, demand, network, competition, stability in snapshots:
            print(
                f"{lag},{decision_period_id},{_format_num(score)},"
                f"{_format_num(demand)},{_format_num(network)},"
                f"{_format_num(competition)},{_format_num(stability)}"
            )

        series = con.execute(
            f"""
            WITH series AS (
              SELECT * FROM generate_series({int(launch_period_id) - 2}, {int(launch_period_id) + 8})
                AS t(period_id)
            ),
            facts AS (
              SELECT
                CAST(period_id AS INTEGER) AS period_id,
                CAST(pax AS DOUBLE) AS pax,
                CAST(seats AS DOUBLE) AS seats,
                CAST(departures AS DOUBLE) AS departures,
                CAST(lf AS DOUBLE) AS lf
              FROM parquet_scan('{facts_path.as_posix()}')
              WHERE UPPER(TRIM(carrier)) = '{carrier}'
                AND UPPER(TRIM(orig)) = '{orig}'
                AND UPPER(TRIM(dest)) = '{dest}'
            )
            SELECT
              s.period_id,
              CAST(s.period_id // 4 AS INTEGER) AS year,
              CAST((s.period_id % 4) + 1 AS INTEGER) AS quarter,
              COALESCE(f.pax, 0) AS pax,
              COALESCE(f.seats, 0) AS seats,
              COALESCE(f.departures, 0) AS departures,
              f.lf AS lf,
              CASE
                WHEN COALESCE(f.departures, 0) >= {min_dep}
                 AND COALESCE(f.pax, 0) >= {min_pax}
                  THEN 1
                ELSE 0
              END AS exists
            FROM series s
            LEFT JOIN facts f
              ON f.period_id = s.period_id
            ORDER BY s.period_id
            """.strip()
        ).fetchall()

        print("Launch existence series (L-2..L+8):")
        print("period_id,year,quarter,pax,seats,departures,lf,exists")
        for row in series:
            period_id, year, quarter, pax, seats, departures, lf, exists = row
            lf_label = "" if lf is None else f"{lf:.3f}"
            print(
                f"{period_id},{year},{quarter},{pax:g},{seats:g},{departures:g},{lf_label},{exists}"
            )

        expected_launch_id = expected_row.get("launch_period_id")
        expected_survive = expected_row.get("survive_h2")
        expected_tier = expected_row.get("label_tier")
        expected_decision = expected_row.get("decision_period_id", {})

        if int(launch_period_id) != int(expected_launch_id):
            print(
                f"FAIL: {key} launch_period_id expected={expected_launch_id} got={launch_period_id}"
            )
            failure_count += 1
        if bool(survive_h2) != bool(expected_survive):
            print(f"FAIL: {key} survive_h2 expected={expected_survive} got={survive_h2}")
            failure_count += 1
        if str(label_tier) != str(expected_tier):
            print(f"FAIL: {key} label_tier expected={expected_tier} got={label_tier}")
            failure_count += 1

        snapshot_map = {int(row[0]): int(row[1]) for row in snapshots}
        for lag in lag_list:
            expected_period = expected_decision.get(str(lag))
            actual_period = snapshot_map.get(lag)
            if expected_period is None:
                print(f"FAIL: {key} missing expected decision_period_id for lag={lag}")
                failure_count += 1
            elif actual_period is None:
                print(f"FAIL: {key} missing snapshot for lag={lag}")
                failure_count += 1
            elif int(actual_period) != int(expected_period):
                print(
                    f"FAIL: {key} lag={lag} decision_period_id expected={expected_period} got={actual_period}"
                )
                failure_count += 1

    if failure_count > 0:
        print(f"\nGolden checks FAIL ({failure_count} issues)")
        return 1
    print("\nGolden checks PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
