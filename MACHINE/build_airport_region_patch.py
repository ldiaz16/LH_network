#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import duckdb


def _facts_scan_sql(path: Path) -> str:
    sql_path = str(path).replace("'", "''")
    if path.suffix.lower() == ".parquet":
        return f"parquet_scan('{sql_path}')"
    return f"read_csv_auto('{sql_path}', header=true)"


def _load_airports_json(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    airports: dict[str, str] = {}
    for row in data:
        iata = row.get("iata")
        continent = row.get("continent")
        if not iata or not continent:
            continue
        iata = str(iata).strip().upper()
        continent = str(continent).strip().upper()
        if len(iata) != 3:
            continue
        airports[iata] = continent
    return airports


def _format_top_counts(counts: Counter, limit: int) -> str:
    parts = []
    for key, value in counts.most_common(limit):
        parts.append(f"{key}={value}")
    return "; ".join(parts)


def _format_top_markets(counts: Counter, limit: int) -> str:
    parts = []
    for key, value in counts.most_common(limit):
        parts.append(f"{key}({value})")
    return "; ".join(parts)


def _region_from_continent(continent: str) -> str:
    if continent == "NA":
        return "NA"
    if continent == "EU":
        return "EU"
    return "OTHER"


def _build_candidates(
    con: duckdb.DuckDBPyConnection,
    *,
    facts_path: Path,
    top_carriers: int,
    example_markets: int,
) -> tuple[
    list[dict[str, object]],
    dict[str, int],
    int,
    int,
    list[tuple],
    int,
]:
    scan_sql = _facts_scan_sql(facts_path)
    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW facts AS
        SELECT
          UPPER(TRIM(carrier)) AS carrier,
          UPPER(TRIM(orig)) AS orig,
          UPPER(TRIM(dest)) AS dest,
          CAST(period_id AS INTEGER) AS period_id,
          CAST(market AS VARCHAR) AS market,
          CAST(seats AS DOUBLE) AS seats,
          CAST(departures AS DOUBLE) AS departures,
          UPPER(TRIM(orig_region)) AS orig_region,
          UPPER(TRIM(dest_region)) AS dest_region,
          CAST(allowlist_ok AS BOOLEAN) AS allowlist_ok,
          CAST(carrier_in_scope AS BOOLEAN) AS carrier_in_scope
        FROM {scan_sql}
        """.strip()
    )

    missing_rows_total = int(
        con.execute(
            "SELECT COUNT(*) FROM facts WHERE carrier_in_scope AND allowlist_ok "
            "AND (orig_region = 'MISSING' OR dest_region = 'MISSING')"
        ).fetchone()[0]
    )
    carrier_allowlist_rows = int(
        con.execute(
            "SELECT COUNT(*) FROM facts WHERE carrier_in_scope AND allowlist_ok"
        ).fetchone()[0]
    )

    rows = con.execute(
        """
        WITH missing AS (
          SELECT carrier, orig, dest, period_id, market, 'orig' AS side, orig AS airport
          FROM facts
          WHERE carrier_in_scope AND allowlist_ok AND orig_region = 'MISSING'
          UNION ALL
          SELECT carrier, orig, dest, period_id, market, 'dest' AS side, dest AS airport
          FROM facts
          WHERE carrier_in_scope AND allowlist_ok AND dest_region = 'MISSING'
        )
        SELECT carrier, orig, dest, period_id, market, side, airport
        FROM missing
        """.strip()
    ).fetchall()

    missing_occurrences = len(rows)

    airport_counts: Counter[str] = Counter()
    airport_side_counts: dict[str, Counter[str]] = {
        "orig": Counter(),
        "dest": Counter(),
    }
    carrier_counts: dict[str, Counter[str]] = defaultdict(Counter)
    market_counts: dict[str, Counter[str]] = defaultdict(Counter)

    for carrier, orig, dest, period_id, market, side, airport in rows:
        if not airport:
            continue
        airport = str(airport).strip().upper()
        airport_counts[airport] += 1
        airport_side_counts[side][airport] += 1
        carrier_counts[airport][carrier] += 1
        if market:
            market_counts[airport][market] += 1

    candidates: list[dict[str, object]] = []
    for airport, count in airport_counts.most_common():
        orig_count = airport_side_counts["orig"].get(airport, 0)
        dest_count = airport_side_counts["dest"].get(airport, 0)
        if orig_count and dest_count:
            side = "both"
        elif orig_count:
            side = "orig"
        else:
            side = "dest"
        share = (count / missing_occurrences * 100) if missing_occurrences else 0.0
        candidates.append(
            {
                "airport": airport,
                "side": side,
                "missing_rows": count,
                "missing_rows_share": f"{share:.2f}",
                "top_in_scope_carriers": _format_top_counts(
                    carrier_counts[airport], top_carriers
                ),
                "example_markets": _format_top_markets(
                    market_counts[airport], example_markets
                ),
            }
        )

    missing_rows = con.execute(
        """
        SELECT
          carrier,
          orig,
          dest,
          period_id,
          (orig_region = 'MISSING') AS orig_missing,
          (dest_region = 'MISSING') AS dest_missing
        FROM facts
        WHERE carrier_in_scope AND allowlist_ok
          AND (orig_region = 'MISSING' OR dest_region = 'MISSING')
        """.strip()
    ).fetchall()

    return (
        candidates,
        airport_counts,
        missing_rows_total,
        carrier_allowlist_rows,
        missing_rows,
        missing_occurrences,
    )


def _build_diagnostics(
    con: duckdb.DuckDBPyConnection,
    *,
    airports: list[str],
    missing_occurrences: int,
    top_carriers: int,
) -> list[dict[str, object]]:
    if not airports:
        return []
    airport_list = ", ".join(f"'{airport}'" for airport in airports)
    rows = con.execute(
        f"""
        WITH missing AS (
          SELECT carrier, seats, departures, 'orig' AS side, orig AS airport
          FROM facts
          WHERE carrier_in_scope AND allowlist_ok AND orig_region = 'MISSING'
          UNION ALL
          SELECT carrier, seats, departures, 'dest' AS side, dest AS airport
          FROM facts
          WHERE carrier_in_scope AND allowlist_ok AND dest_region = 'MISSING'
        )
        SELECT airport, side, carrier, seats, departures
        FROM missing
        WHERE airport IN ({airport_list})
        """.strip()
    ).fetchall()

    airport_rows: dict[str, list[tuple]] = defaultdict(list)
    for airport, side, carrier, seats, departures in rows:
        airport_rows[str(airport)].append((side, carrier, seats, departures))

    diagnostics: list[dict[str, object]] = []
    for airport, items in airport_rows.items():
        side_counts = Counter(item[0] for item in items)
        if side_counts.get("orig") and side_counts.get("dest"):
            side = "both"
        elif side_counts.get("orig"):
            side = "orig"
        else:
            side = "dest"
        carrier_counts = Counter(item[1] for item in items if item[1] is not None)
        top_carrier_str = _format_top_counts(carrier_counts, top_carriers)
        seats_values = [item[2] for item in items if item[2] is not None]
        dep_values = [item[3] for item in items if item[3] is not None]
        seats_values.sort()
        dep_values.sort()
        median_seats = (
            seats_values[len(seats_values) // 2] if seats_values else None
        )
        median_departures = (
            dep_values[len(dep_values) // 2] if dep_values else None
        )
        share = (len(items) / missing_occurrences * 100) if missing_occurrences else 0.0
        diagnostics.append(
            {
                "airport": airport,
                "side": side,
                "missing_rows": len(items),
                "missing_rows_share": f"{share:.2f}",
                "top_carriers": top_carrier_str,
                "median_seats": f"{median_seats:g}" if median_seats is not None else "",
                "median_departures": f"{median_departures:g}"
                if median_departures is not None
                else "",
            }
        )
    diagnostics.sort(key=lambda row: int(row["missing_rows"]), reverse=True)
    return diagnostics


def _write_diagnostics(path: Path, diagnostics: list[dict[str, object]]) -> None:
    if not diagnostics:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "airport",
                "side",
                "missing_rows",
                "missing_rows_share",
                "top_carriers",
                "median_seats",
                "median_departures",
            ],
        )
        writer.writeheader()
        writer.writerows(diagnostics)


def _write_candidates(path: Path, candidates: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "airport",
                "side",
                "missing_rows",
                "missing_rows_share",
                "top_in_scope_carriers",
                "example_markets",
            ],
        )
        writer.writeheader()
        writer.writerows(candidates)


def _write_patch(
    path: Path,
    *,
    airports: list[str],
    airport_counts: Counter[str],
    continent_lookup: dict[str, str],
) -> tuple[dict[str, str], int]:
    path.parent.mkdir(parents=True, exist_ok=True)
    resolved: dict[str, str] = {}
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["airport", "region", "source", "confidence", "note"],
        )
        writer.writeheader()
        for airport in airports:
            continent = continent_lookup.get(airport)
            if continent:
                region = _region_from_continent(continent)
                source = "airports.json"
                confidence = "high" if region in {"NA", "EU"} else "medium"
                note = f"continent={continent}"
                resolved[airport] = region
            else:
                region = ""
                source = "manual"
                confidence = "low"
                note = "needs review"
            writer.writerow(
                {
                    "airport": airport,
                    "region": region,
                    "source": source,
                    "confidence": confidence,
                    "note": note,
                }
            )
    covered = sum(airport_counts.get(airport, 0) for airport in airports)
    return resolved, covered


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate airport region patch candidates for missing in-scope airports."
    )
    parser.add_argument(
        "--facts",
        default="OUT/data/processed/route_quarter_facts.parquet",
        help="Route-quarter facts input (parquet or CSV).",
    )
    parser.add_argument(
        "--airports-json",
        default="IN/Information/airports.json",
        help="Airports JSON for continent lookup.",
    )
    parser.add_argument(
        "--out-candidates",
        default="OUT/outputs/logs/missing_airport_candidates.csv",
        help="Candidate airports report output.",
    )
    parser.add_argument(
        "--out-patch",
        default="OUT/outputs/logs/airport_region_patch.csv",
        help="Airport region patch output.",
    )
    parser.add_argument(
        "--out-diagnostics",
        default="OUT/outputs/logs/missing_airport_diagnostics.csv",
        help="Missing airport diagnostics output.",
    )
    parser.add_argument(
        "--coverage",
        type=float,
        default=0.95,
        help="Target coverage of missing occurrences (0-1).",
    )
    parser.add_argument(
        "--max-airports",
        type=int,
        default=50,
        help="Maximum airports to include in the patch.",
    )
    parser.add_argument(
        "--top-carriers",
        type=int,
        default=3,
        help="Top carriers to list per airport.",
    )
    parser.add_argument(
        "--example-markets",
        type=int,
        default=3,
        help="Example markets to list per airport.",
    )
    args = parser.parse_args()

    facts_path = Path(args.facts)
    if not facts_path.exists():
        raise SystemExit(f"Missing input: {facts_path}")

    con = duckdb.connect(database=":memory:")
    (
        candidates,
        airport_counts,
        missing_rows_total,
        carrier_allowlist_rows,
        missing_rows,
        missing_occurrences,
    ) = _build_candidates(
        con,
        facts_path=facts_path,
        top_carriers=args.top_carriers,
        example_markets=args.example_markets,
    )

    _write_candidates(Path(args.out_candidates), candidates)

    sorted_airports = [row["airport"] for row in candidates]
    selected: list[str] = []
    covered = 0
    for airport in sorted_airports:
        if len(selected) >= args.max_airports:
            break
        selected.append(airport)
        covered += airport_counts.get(airport, 0)
        if airport_counts and covered / sum(airport_counts.values()) >= args.coverage:
            break

    continent_lookup = _load_airports_json(Path(args.airports_json))
    resolved, covered_occurrences = _write_patch(
        Path(args.out_patch),
        airports=selected,
        airport_counts=airport_counts,
        continent_lookup=continent_lookup,
    )
    diagnostics = _build_diagnostics(
        con,
        airports=selected,
        missing_occurrences=missing_occurrences,
        top_carriers=args.top_carriers,
    )
    _write_diagnostics(Path(args.out_diagnostics), diagnostics)

    resolved_rows = 0
    resolved_airports = set(resolved.keys())
    for carrier, orig, dest, period_id, orig_missing, dest_missing in missing_rows:
        if orig_missing and orig not in resolved_airports:
            continue
        if dest_missing and dest not in resolved_airports:
            continue
        resolved_rows += 1

    expected_missing = max(missing_rows_total - resolved_rows, 0)
    expected_pct = (
        (expected_missing / carrier_allowlist_rows) * 100
        if carrier_allowlist_rows
        else 0.0
    )

    print(f"Wrote {args.out_candidates}")
    print(f"Wrote {args.out_patch}")
    if diagnostics:
        print(f"Wrote {args.out_diagnostics}")
    if missing_rows_total:
        coverage_pct = covered_occurrences / sum(airport_counts.values()) * 100
    else:
        coverage_pct = 0.0
    print(
        "Patch coverage: "
        f"{coverage_pct:.2f}% of missing occurrences "
        f"with {len(selected)} airports."
    )
    print(
        "Expected carrier+allowlist missing: "
        f"{expected_missing}/{carrier_allowlist_rows} ({expected_pct:.2f}%)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
