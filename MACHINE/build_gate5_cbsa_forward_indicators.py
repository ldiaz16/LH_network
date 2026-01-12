#!/usr/bin/env python3
"""
Gate 5.1: CBSA Forward Indicators

Builds forward-looking economic and demographic indicators for future gateway
readiness assessment. Uses directional signals only, not forecasts.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def _to_numeric(series: pd.Series) -> pd.Series:
    """Convert series to numeric, handling BEA formatting."""
    cleaned = (
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("%", "", regex=False)
        .str.strip()
        .str.strip('"')
        .replace({"*****": None, "(X)": None, "nan": None, "(NA)": None, "": None})
    )
    return pd.to_numeric(cleaned, errors="coerce")


def read_cainc1_income_history(paths: list[Path], years: list[str]) -> pd.DataFrame:
    """
    Read CAINC1 data and extract per-capita income for specified years.
    Returns DataFrame with cbsa_geoid and income columns for each year.
    """
    frames = []
    for path in paths:
        if not path.exists():
            continue
        # Read only needed columns
        usecols = ["GeoFIPS", "GeoName", "LineCode"] + years
        df = pd.read_csv(path, encoding="latin-1", dtype=str, usecols=usecols)
        df["GeoFIPS"] = df["GeoFIPS"].astype(str).str.strip().str.strip('"').str.zfill(5)
        # LineCode 3 = per capita income
        df = df[df["LineCode"] == "3"].copy()
        frames.append(df)

    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.drop_duplicates(subset=["GeoFIPS"], keep="first")

    result = pd.DataFrame({"cbsa_geoid": combined["GeoFIPS"]})
    for year in years:
        result[f"income_{year}"] = _to_numeric(combined[year]).values

    return result


def read_fhfa_hpi(hpi_path: Path, candidate_geoids: set) -> pd.DataFrame:
    """
    Read FHFA HPI data and compute housing momentum metrics.
    Returns 5yr CAGR, 2yr CAGR, and acceleration for each CBSA.
    """
    if not hpi_path.exists():
        return pd.DataFrame(columns=[
            "cbsa_geoid", "hpi_cagr_5yr", "hpi_cagr_2yr", "hpi_acceleration"
        ])

    df = pd.read_excel(hpi_path, header=2)

    # Clean column names
    df.columns = df.columns.str.strip()

    if "CBSACode" not in df.columns or "Year" not in df.columns:
        return pd.DataFrame(columns=[
            "cbsa_geoid", "hpi_cagr_5yr", "hpi_cagr_2yr", "hpi_acceleration"
        ])

    # Clean and filter
    df["cbsa_geoid"] = df["CBSACode"].astype(str).str.zfill(5)
    df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
    df["Index (NSA)"] = pd.to_numeric(df["Index (NSA)"], errors="coerce")

    # Filter to candidate CBSAs and Q4 (annual proxy)
    df = df[df["cbsa_geoid"].isin(candidate_geoids)].copy()
    df = df[df["Quarter"] == 4].copy()  # Use Q4 as annual value
    df = df[df["Index (NSA)"].notna()].copy()

    # Get values for 2018, 2021, 2023
    results = []
    for geoid in candidate_geoids:
        cbsa_data = df[df["cbsa_geoid"] == geoid]
        if cbsa_data.empty:
            continue

        hpi_2018 = cbsa_data[cbsa_data["Year"] == 2018]["Index (NSA)"].values
        hpi_2021 = cbsa_data[cbsa_data["Year"] == 2021]["Index (NSA)"].values
        hpi_2023 = cbsa_data[cbsa_data["Year"] == 2023]["Index (NSA)"].values

        hpi_2018 = hpi_2018[0] if len(hpi_2018) > 0 else None
        hpi_2021 = hpi_2021[0] if len(hpi_2021) > 0 else None
        hpi_2023 = hpi_2023[0] if len(hpi_2023) > 0 else None

        # Compute CAGRs
        hpi_cagr_5yr = None
        hpi_cagr_2yr = None

        if hpi_2018 and hpi_2023 and hpi_2018 > 0:
            hpi_cagr_5yr = (hpi_2023 / hpi_2018) ** (1 / 5) - 1
        if hpi_2021 and hpi_2023 and hpi_2021 > 0:
            hpi_cagr_2yr = (hpi_2023 / hpi_2021) ** (1 / 2) - 1

        hpi_acceleration = None
        if hpi_cagr_5yr is not None and hpi_cagr_2yr is not None:
            hpi_acceleration = hpi_cagr_2yr - hpi_cagr_5yr

        results.append({
            "cbsa_geoid": geoid,
            "hpi_cagr_5yr": hpi_cagr_5yr,
            "hpi_cagr_2yr": hpi_cagr_2yr,
            "hpi_acceleration": hpi_acceleration,
        })

    return pd.DataFrame(results)


def read_laus_unemployment_history(laus_path: Path) -> pd.DataFrame:
    """
    Read LAUS unemployment data for trend analysis.
    Returns unemployment rates for 2021 (post-COVID baseline), 2023, 2024.
    """
    if not laus_path.exists():
        return pd.DataFrame(columns=["cbsa_geoid", "unemp_2021", "unemp_2023", "unemp_2024"])

    df = pd.read_excel(laus_path, header=1)

    # Check required columns - use 2021 as post-COVID baseline
    required_years = ["2021", "2023", "2024"]
    available_years = [y for y in required_years if str(y) in df.columns]

    if "LAUS area code" not in df.columns or not available_years:
        return pd.DataFrame(columns=["cbsa_geoid"] + [f"unemp_{y}" for y in required_years])

    df["LAUS area code"] = df["LAUS area code"].astype(str).str.strip()
    df["cbsa_geoid"] = df["LAUS area code"].apply(
        lambda x: x[4:9] if x.startswith("MT") and len(x) >= 9 else None
    )
    df = df[df["cbsa_geoid"].notna()].copy()

    result = df[["cbsa_geoid"]].copy()
    for year in required_years:
        if year in df.columns:
            result[f"unemp_{year}"] = pd.to_numeric(df[year], errors="coerce")
        else:
            result[f"unemp_{year}"] = None

    return result.drop_duplicates(subset=["cbsa_geoid"])


def compute_unemployment_trend(row: pd.Series) -> str:
    """
    Classify unemployment trend as improving/flat/worsening.
    Uses 2021 (post-COVID baseline) vs 2024.
    """
    u2021 = row.get("unemp_2021")
    u2024 = row.get("unemp_2024")

    if pd.isna(u2021) or pd.isna(u2024):
        return "unknown"

    delta = u2024 - u2021
    if delta < -1.0:  # Significant improvement from 2021 levels
        return "improving"
    elif delta > 1.0:  # Worsening from 2021 levels
        return "worsening"
    else:
        return "flat"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Gate 5.1: Build CBSA forward indicators table."
    )
    parser.add_argument(
        "--econ",
        default="OUT/outputs/tables/cbsa_economic_context.csv",
        help="Gate 4.5 economic context (has population momentum).",
    )
    parser.add_argument(
        "--gateway",
        default="OUT/outputs/tables/cbsa_gateway_with_intl_context.csv",
        help="Gate 4 gateway context.",
    )
    parser.add_argument(
        "--cainc1-msa",
        default="IN/Datasets/CAINC1/CAINC1_MSA_1969_2023.csv",
        help="BEA CAINC1 MSA file.",
    )
    parser.add_argument(
        "--cainc1-mic",
        default="IN/Datasets/CAINC1/CAINC1_MIC_1969_2023.csv",
        help="BEA CAINC1 MIC file.",
    )
    parser.add_argument(
        "--laus",
        default="IN/Datasets/LAUS Labor Force/LAUS.xlsx",
        help="BLS LAUS Excel file.",
    )
    parser.add_argument(
        "--hpi",
        default="IN/Information/hpi_at_metro.xlsx",
        help="FHFA HPI Excel file.",
    )
    parser.add_argument(
        "--out",
        default="OUT/outputs/tables/cbsa_forward_indicators.csv",
        help="Output forward indicators CSV.",
    )
    args = parser.parse_args()

    econ_path = Path(args.econ)
    gateway_path = Path(args.gateway)
    cainc1_msa = Path(args.cainc1_msa)
    cainc1_mic = Path(args.cainc1_mic)
    laus_path = Path(args.laus)
    hpi_path = Path(args.hpi)
    out_path = Path(args.out)

    if not econ_path.exists():
        raise SystemExit(f"Missing input: {econ_path}")

    # Load base economic context (has population momentum)
    econ = pd.read_csv(econ_path)
    econ["cbsa_geoid"] = econ["cbsa_geoid"].astype(str)

    # Load gateway context for network metrics
    if gateway_path.exists():
        gateway = pd.read_csv(gateway_path)
        gateway["cbsa_geoid"] = gateway["cbsa_code"].astype(str)
    else:
        gateway = pd.DataFrame()

    # Get candidate CBSAs
    candidate_geoids = set(econ["cbsa_geoid"].unique())

    # --- Income CAGR from CAINC1 ---
    income_years = ["2018", "2021", "2023"]
    cainc1_paths = [p for p in [cainc1_msa, cainc1_mic] if p.exists()]
    income_history = read_cainc1_income_history(cainc1_paths, income_years)

    if not income_history.empty:
        income_history["cbsa_geoid"] = income_history["cbsa_geoid"].astype(str)
        income_history = income_history[income_history["cbsa_geoid"].isin(candidate_geoids)]

        # Compute income CAGRs
        income_history["income_cagr_5yr"] = (
            (income_history["income_2023"] / income_history["income_2018"]) ** (1 / 5) - 1
        )
        income_history["income_cagr_2yr"] = (
            (income_history["income_2023"] / income_history["income_2021"]) ** (1 / 2) - 1
        )
        income_history["income_acceleration"] = (
            income_history["income_cagr_2yr"] - income_history["income_cagr_5yr"]
        )

        # US average income growth (approximate from BEA national data: ~4% nominal)
        us_income_cagr_5yr = 0.04
        income_history["income_vs_us_growth"] = (
            income_history["income_cagr_5yr"] - us_income_cagr_5yr
        )

    # --- Unemployment trend from LAUS ---
    laus_data = read_laus_unemployment_history(laus_path)
    if not laus_data.empty:
        laus_data["cbsa_geoid"] = laus_data["cbsa_geoid"].astype(str)
        laus_data = laus_data[laus_data["cbsa_geoid"].isin(candidate_geoids)]
        laus_data["unemployment_trend"] = laus_data.apply(compute_unemployment_trend, axis=1)
        laus_data["unemployment_latest"] = laus_data["unemp_2024"]

    # --- Build forward indicators table ---
    df = econ[["cbsa_geoid", "cbsa_name"]].copy()

    # Population momentum (from Gate 4.5)
    df = df.merge(
        econ[["cbsa_geoid", "population_growth_5yr", "population_growth_2yr", "population_acceleration"]],
        on="cbsa_geoid",
        how="left"
    )
    df = df.rename(columns={
        "population_growth_5yr": "pop_cagr_5yr",
        "population_growth_2yr": "pop_cagr_2yr",
        "population_acceleration": "pop_acceleration",
    })

    # Income & economic upgrading
    if not income_history.empty:
        df = df.merge(
            income_history[["cbsa_geoid", "income_cagr_5yr", "income_cagr_2yr",
                           "income_acceleration", "income_vs_us_growth"]],
            on="cbsa_geoid",
            how="left"
        )
    else:
        df["income_cagr_5yr"] = None
        df["income_cagr_2yr"] = None
        df["income_acceleration"] = None
        df["income_vs_us_growth"] = None

    # Business share from econ context
    df = df.merge(
        econ[["cbsa_geoid", "business_services_share"]],
        on="cbsa_geoid",
        how="left"
    )
    df = df.rename(columns={"business_services_share": "business_share_recent"})

    # Business share delta would require baseline ACS data - flag as unavailable
    df["business_share_delta"] = None  # Requires multi-year ACS comparison

    # Housing momentum (FHFA HPI)
    hpi_data = read_fhfa_hpi(hpi_path, candidate_geoids)
    if not hpi_data.empty:
        hpi_data["cbsa_geoid"] = hpi_data["cbsa_geoid"].astype(str)
        df = df.merge(hpi_data, on="cbsa_geoid", how="left")
        df["hpi_data_available"] = df["hpi_cagr_5yr"].notna()
    else:
        df["hpi_cagr_5yr"] = None
        df["hpi_cagr_2yr"] = None
        df["hpi_acceleration"] = None
        df["hpi_data_available"] = False

    # Labor market risk
    if not laus_data.empty:
        df = df.merge(
            laus_data[["cbsa_geoid", "unemployment_latest", "unemployment_trend"]],
            on="cbsa_geoid",
            how="left"
        )
    else:
        df["unemployment_latest"] = None
        df["unemployment_trend"] = "unknown"

    # Data coverage flags
    df["pop_data_available"] = df["pop_cagr_5yr"].notna()
    df["income_data_available"] = df["income_cagr_5yr"].notna()
    df["unemployment_data_available"] = df["unemployment_latest"].notna()

    # Write output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    # Summary
    print(f"Wrote {out_path}")
    print(f"  CBSAs: {len(df)}")
    print(f"  Population data: {df['pop_data_available'].sum()}/{len(df)}")
    print(f"  Income data: {df['income_data_available'].sum()}/{len(df)}")
    print(f"  Unemployment data: {df['unemployment_data_available'].sum()}/{len(df)}")
    print(f"  HPI data: {df['hpi_data_available'].sum()}/{len(df)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
