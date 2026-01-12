#!/usr/bin/env python3
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import duckdb
import pandas as pd


@dataclass
class CheckResult:
    name: str
    status: str
    detail: str


def _add(results: list[CheckResult], name: str, status: str, detail: str) -> None:
    results.append(CheckResult(name=name, status=status, detail=detail))


def _format_results(results: Iterable[CheckResult]) -> list[str]:
    lines = []
    for result in results:
        lines.append(f"[{result.status}] {result.name}: {result.detail}")
    return lines


def _run_gate3_5(con: duckdb.DuckDBPyConnection, screened_path: Path, dom_path: Path) -> list[CheckResult]:
    results: list[CheckResult] = []
    path = screened_path.as_posix()

    total, distinct = con.execute(
        "SELECT COUNT(*) AS total_rows, COUNT(DISTINCT airport) AS distinct_airports "
        "FROM read_csv_auto(?, header=true)",
        [path],
    ).fetchone()
    _add(
        results,
        "Gate3.5 A1 one row per airport",
        "PASS" if total == distinct else "FAIL",
        f"rows={total}, distinct_airports={distinct}",
    )

    violations = con.execute(
        "SELECT COUNT(*) FROM read_csv_auto(?, header=true) "
        "WHERE gateway_candidate = TRUE "
        "AND NOT (passes_scale AND passes_growth AND passes_breadth)",
        [path],
    ).fetchone()[0]
    _add(
        results,
        "Gate3.5 A2 candidate implies scale/growth/breadth",
        "PASS" if violations == 0 else "FAIL",
        f"violations={violations}",
    )

    stability_only = con.execute(
        "SELECT COUNT(*) FROM read_csv_auto(?, header=true) "
        "WHERE passes_scale = TRUE AND passes_growth = TRUE AND passes_breadth = TRUE "
        "AND passes_stability = FALSE",
        [path],
    ).fetchone()[0]
    _add(
        results,
        "Gate3.5 A3 stability optionality",
        "PASS" if stability_only > 0 else "WARN",
        f"count={stability_only}",
    )

    neg_pax, neg_dest, neg_vol, bad_cagr = con.execute(
        "SELECT "
        "SUM(CASE WHEN dom_pax_latest < 0 THEN 1 ELSE 0 END) AS neg_pax, "
        "SUM(CASE WHEN dom_destinations_latest < 0 THEN 1 ELSE 0 END) AS neg_dest, "
        "SUM(CASE WHEN volatility_3yr < 0 THEN 1 ELSE 0 END) AS neg_vol, "
        "SUM(CASE WHEN dom_pax_cagr_5yr <= -1 THEN 1 ELSE 0 END) AS bad_cagr "
        "FROM read_csv_auto(?, header=true)",
        [path],
    ).fetchone()
    status = "PASS" if (neg_pax, neg_dest, neg_vol, bad_cagr) == (0, 0, 0, 0) else "FAIL"
    _add(
        results,
        "Gate3.5 B1 impossible values",
        status,
        f"neg_pax={neg_pax}, neg_dest={neg_dest}, neg_vol={neg_vol}, bad_cagr={bad_cagr}",
    )

    bad_5yr, bad_2yr = con.execute(
        "SELECT "
        "SUM(CASE WHEN has_5yr_history = FALSE AND dom_pax_cagr_5yr IS NOT NULL THEN 1 ELSE 0 END), "
        "SUM(CASE WHEN has_2yr_history = FALSE AND momentum IS NOT NULL THEN 1 ELSE 0 END) "
        "FROM read_csv_auto(?, header=true)",
        [path],
    ).fetchone()
    status = "PASS" if (bad_5yr, bad_2yr) == (0, 0) else "FAIL"
    _add(
        results,
        "Gate3.5 B2 history flags align with NULLs",
        status,
        f"bad_5yr={bad_5yr}, bad_2yr={bad_2yr}",
    )

    latest_full_year = con.execute(
        "WITH years AS (SELECT MAX(year) AS max_year FROM parquet_scan(?)) "
        "SELECT CASE "
        "WHEN (SELECT MAX(month) FROM parquet_scan(?) WHERE year = (SELECT max_year FROM years)) = 12 "
        "THEN (SELECT max_year FROM years) "
        "ELSE (SELECT max_year FROM years) - 1 "
        "END AS year",
        [dom_path.as_posix(), dom_path.as_posix()],
    ).fetchone()[0]
    _add(
        results,
        "Gate3.5 B3 latest full year",
        "INFO",
        f"latest_full_year={latest_full_year}",
    )

    candidate_count = con.execute(
        "SELECT COUNT(*) FROM read_csv_auto(?, header=true) WHERE gateway_candidate = TRUE",
        [path],
    ).fetchone()[0]
    _add(
        results,
        "Gate3.5 C3 candidate list size",
        "PASS" if candidate_count <= 20 else "WARN",
        f"gateway_candidate_count={candidate_count}",
    )

    top_cagr = con.execute(
        "SELECT airport, dom_pax_cagr_5yr, dom_pax_latest "
        "FROM read_csv_auto(?, header=true) "
        "ORDER BY dom_pax_cagr_5yr DESC NULLS LAST LIMIT 10",
        [path],
    ).fetchall()
    top_cagr_detail = "; ".join(
        f"{row[0]}({row[1]:.3f},{row[2]:,.0f})" for row in top_cagr
    )
    _add(results, "Gate3.5 C1 top CAGR raw", "INFO", top_cagr_detail)

    top_dest = con.execute(
        "SELECT airport, dom_dest_delta_5yr, dom_destinations_latest, dom_pax_latest "
        "FROM read_csv_auto(?, header=true) "
        "ORDER BY dom_dest_delta_5yr DESC NULLS LAST LIMIT 10",
        [path],
    ).fetchall()
    top_dest_detail = "; ".join(
        f"{row[0]}({int(row[1])},{int(row[2])},{row[3]:,.0f})" for row in top_dest
    )
    _add(results, "Gate3.5 C2 top dest delta raw", "INFO", top_dest_detail)

    major_rows = con.execute(
        "SELECT airport, gateway_candidate FROM read_csv_auto(?, header=true) "
        "WHERE airport IN ('ATL','DFW','ORD','LAX') ORDER BY airport",
        [path],
    ).fetchall()
    major_candidates = [row[0] for row in major_rows if row[1]]
    _add(
        results,
        "Gate3.5 D1 major hubs not candidates",
        "PASS" if not major_candidates else "WARN",
        f"candidates={major_candidates}",
    )

    leisure_rows = con.execute(
        "SELECT airport, gateway_candidate FROM read_csv_auto(?, header=true) "
        "WHERE airport IN ('LAS','MCO') ORDER BY airport",
        [path],
    ).fetchall()
    leisure_candidates = [row[0] for row in leisure_rows if row[1]]
    _add(
        results,
        "Gate3.5 D2 leisure hubs excluded",
        "PASS" if not leisure_candidates else "WARN",
        f"candidates={leisure_candidates}",
    )

    artifact_rows = con.execute(
        "SELECT airport, gateway_candidate FROM read_csv_auto(?, header=true) "
        "WHERE airport IN ('AFW','PAE') ORDER BY airport",
        [path],
    ).fetchall()
    artifact_candidates = [row[0] for row in artifact_rows if row[1]]
    _add(
        results,
        "Gate3.5 D3 artifacts excluded",
        "PASS" if not artifact_candidates else "FAIL",
        f"candidates={artifact_candidates}",
    )

    borderline = con.execute(
        "SELECT airport, dom_pax_latest, passes_scale, passes_growth, passes_breadth, gateway_candidate "
        "FROM read_csv_auto(?, header=true) "
        "WHERE airport IN ('ACY','HVN') ORDER BY airport",
        [path],
    ).fetchall()
    borderline_detail = "; ".join(
        f"{row[0]}(pax={row[1]:,.0f},scale={row[2]},growth={row[3]},breadth={row[4]},candidate={row[5]})"
        for row in borderline
    )
    _add(results, "Gate3.5 E1 borderline scale", "INFO", borderline_detail)

    bad_no_history = con.execute(
        "SELECT COUNT(*) FROM read_csv_auto(?, header=true) "
        "WHERE has_5yr_history = FALSE AND gateway_candidate = TRUE",
        [path],
    ).fetchone()[0]
    _add(
        results,
        "Gate3.5 E2 no candidates without 5yr history",
        "PASS" if bad_no_history == 0 else "FAIL",
        f"count={bad_no_history}",
    )

    ak_rows = con.execute(
        "SELECT airport, gateway_candidate FROM read_csv_auto(?, header=true) "
        "WHERE airport IN ('BET','SIT','ADQ','OME','OTZ','ANC','FAI','JNU') ORDER BY airport",
        [path],
    ).fetchall()
    ak_candidates = [row[0] for row in ak_rows if row[1]]
    _add(
        results,
        "Gate3.5 E3 AK airports excluded",
        "PASS" if not ak_candidates else "WARN",
        f"candidates={ak_candidates}",
    )

    stress_no_stability = con.execute(
        "SELECT COUNT(*) FROM read_csv_auto(?, header=true) "
        "WHERE passes_scale AND passes_growth AND passes_breadth",
        [path],
    ).fetchone()[0]
    stress_scale_750 = con.execute(
        "SELECT COUNT(*) FROM read_csv_auto(?, header=true) "
        "WHERE dom_pax_latest >= 750000 "
        "AND dom_pax_cagr_5yr >= 0.03 "
        "AND dom_dest_delta_5yr >= 10 "
        "AND volatility_3yr <= 0.6",
        [path],
    ).fetchone()[0]
    stress_dest_5 = con.execute(
        "SELECT COUNT(*) FROM read_csv_auto(?, header=true) "
        "WHERE dom_pax_latest >= 500000 "
        "AND dom_pax_cagr_5yr >= 0.03 "
        "AND dom_dest_delta_5yr >= 5 "
        "AND volatility_3yr <= 0.6",
        [path],
    ).fetchone()[0]
    _add(
        results,
        "Gate3.5 G stress tests",
        "INFO",
        f"no_stability={stress_no_stability}, scale_750k={stress_scale_750}, dest_delta_5={stress_dest_5}",
    )

    return results


def _run_gate4_5(cbsa_econ: Path, cbsa_gateway: Path) -> list[CheckResult]:
    results: list[CheckResult] = []

    econ = pd.read_csv(cbsa_econ, dtype={"cbsa_geoid": str})
    gateway = pd.read_csv(cbsa_gateway, dtype={"cbsa_code": str})

    total_rows = len(econ)
    distinct_geoids = econ["cbsa_geoid"].nunique()
    _add(
        results,
        "Gate4.5 A1 one row per CBSA",
        "PASS" if total_rows == distinct_geoids else "FAIL",
        f"rows={total_rows}, distinct_geoids={distinct_geoids}",
    )

    bad_names = econ[econ["cbsa_name"].isna() | (econ["cbsa_name"].astype(str).str.strip() == "")]
    _add(
        results,
        "Gate4.5 A2 CBSA name present",
        "PASS" if bad_names.empty else "FAIL",
        f"missing_names={len(bad_names)}",
    )

    core_cols = [
        "population",
        "population_growth_5yr",
        "median_household_income",
        "per_capita_income",
        "personal_income_total",
    ]
    missing_core = econ[core_cols].isna().any(axis=1).sum()
    _add(
        results,
        "Gate4.5 A3 core economics present",
        "PASS" if missing_core == 0 else "FAIL",
        f"missing_rows={missing_core}",
    )

    econ_geoids = set(econ["cbsa_geoid"])
    gateway_geoids = set(gateway["cbsa_code"])
    extra_geoids = econ_geoids - gateway_geoids
    missing_geoids = gateway_geoids - econ_geoids
    _add(
        results,
        "Gate4.5 A4 referential integrity to Gate4",
        "PASS" if not extra_geoids and not missing_geoids else "FAIL",
        f"extra={sorted(extra_geoids)}, missing={sorted(missing_geoids)}",
    )

    ratio = econ["personal_income_total"] / econ["population"]
    bad_ratio = econ[(ratio < 0.8 * econ["per_capita_income"]) | (ratio > 1.2 * econ["per_capita_income"])]
    _add(
        results,
        "Gate4.5 B1 income scale check",
        "PASS" if bad_ratio.empty else "FAIL",
        f"bad_rows={len(bad_ratio)}",
    )

    bad_income = econ[econ["median_household_income"] >= 2 * econ["per_capita_income"]]
    _add(
        results,
        "Gate4.5 B2 income hierarchy",
        "PASS" if bad_income.empty else "FAIL",
        f"bad_rows={len(bad_income)}",
    )

    bad_growth = econ[(econ["population_growth_5yr"] < -0.02) | (econ["population_growth_5yr"] > 0.04)]
    _add(
        results,
        "Gate4.5 B3 population growth bounds",
        "PASS" if bad_growth.empty else "FAIL",
        f"bad_rows={len(bad_growth)}",
    )

    bad_business = econ[(econ["business_services_share"] < 20) | (econ["business_services_share"] > 65)]
    bad_finance = econ[(econ["finance_share"] < 2) | (econ["finance_share"] > 15)]
    _add(
        results,
        "Gate4.5 B4 industry share bounds",
        "PASS" if bad_business.empty and bad_finance.empty else "FAIL",
        f"bad_business={len(bad_business)}, bad_finance={len(bad_finance)}",
    )

    bad_unemp = econ[
        econ["unemployment_rate_2024"].notna()
        & ((econ["unemployment_rate_2024"] < 2) | (econ["unemployment_rate_2024"] > 10))
    ]
    _add(
        results,
        "Gate4.5 B5 unemployment bounds",
        "PASS" if bad_unemp.empty else "FAIL",
        f"bad_rows={len(bad_unemp)}",
    )

    merged = gateway.merge(econ, left_on="cbsa_code", right_on="cbsa_geoid", how="inner")
    c1 = merged[(merged["cbsa_dest_delta_5yr"] >= 20) & (merged["population_growth_5yr"] < 0)]
    _add(
        results,
        "Gate4.5 C1 high dest delta with negative pop growth",
        "PASS" if c1.empty else "WARN",
        f"rows={len(c1)}",
    )

    c2 = merged[(merged["intl_share"] >= 0.5) & (merged["median_household_income"] < 60000)]
    _add(
        results,
        "Gate4.5 C2 high intl share with low income",
        "PASS" if c2.empty else "WARN",
        f"rows={len(c2)}",
    )

    c3 = merged[
        (merged["median_household_income"] < 65000)
        & (merged["business_services_share"] < 35)
        & (merged["cbsa_dest_delta_5yr"] >= 20)
        & (merged["intl_share"] < 0.05)
    ]
    _add(
        results,
        "Gate4.5 C3 leisure risk confirmation",
        "PASS" if c3.empty else "WARN",
        f"rows={len(c3)}",
    )

    name_col = "cbsa_name"
    if "cbsa_name_x" in merged.columns:
        name_col = "cbsa_name_x"
    elif "cbsa_name_y" in merged.columns:
        name_col = "cbsa_name_y"

    spill = merged[merged[name_col].str.contains("Riverside|Fresno", case=False, na=False)]
    spill_detail = "; ".join(
        f"{getattr(row, name_col)}(income={row.median_household_income},"
        f"unemp={row.unemployment_rate_2024},intl={row.intl_share:.3f})"
        for row in spill.itertuples()
    )
    _add(results, "Gate4.5 C4 spillover check", "INFO", spill_detail or "none")

    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Run validation suite for Gate 3.5 and Gate 4.5.")
    parser.add_argument(
        "--screened",
        default="OUT/outputs/tables/us_gateway_airports_screened.csv",
        help="Gate 3.5 screened airports CSV.",
    )
    parser.add_argument(
        "--dom",
        default="OUT/data/processed/t100_dom_min.parquet",
        help="Domestic T100 minimal parquet.",
    )
    parser.add_argument(
        "--cbsa-econ",
        default="OUT/outputs/tables/cbsa_economic_context.csv",
        help="CBSA economic context CSV.",
    )
    parser.add_argument(
        "--cbsa-gateway",
        default="OUT/outputs/tables/cbsa_gateway_with_intl_context.csv",
        help="CBSA gateway context CSV.",
    )
    parser.add_argument(
        "--out",
        default="OUT/outputs/logs/validation_suite.txt",
        help="Output report path.",
    )
    parser.add_argument("--skip-gate3-5", action="store_true")
    parser.add_argument("--skip-gate4-5", action="store_true")
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(database=":memory:")

    results: list[CheckResult] = []
    if not args.skip_gate3_5:
        results.extend(
            _run_gate3_5(
                con,
                Path(args.screened),
                Path(args.dom),
            )
        )

    if not args.skip_gate4_5:
        results.extend(
            _run_gate4_5(
                Path(args.cbsa_econ),
                Path(args.cbsa_gateway),
            )
        )

    lines = _format_results(results)
    summary = {
        "PASS": sum(r.status == "PASS" for r in results),
        "WARN": sum(r.status == "WARN" for r in results),
        "FAIL": sum(r.status == "FAIL" for r in results),
        "INFO": sum(r.status == "INFO" for r in results),
    }

    lines.append("")
    lines.append(
        "Summary: "
        + ", ".join(f"{key}={value}" for key, value in summary.items())
    )

    with out_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print("\n".join(lines))
    return 1 if summary["FAIL"] > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
