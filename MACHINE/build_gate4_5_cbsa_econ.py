#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def _sanitize_col(name: str) -> str:
    return name.replace("\ufeff", "").strip().strip('"')


def _to_numeric(series: pd.Series) -> pd.Series:
    cleaned = (
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("%", "", regex=False)
        .replace({"*****": None, "(X)": None, "nan": None})
    )
    return pd.to_numeric(cleaned, errors="coerce")


def _read_acs(path: Path, wanted: list[str]) -> pd.DataFrame:
    header = pd.read_csv(path, nrows=0, encoding="utf-8")
    mapping = {_sanitize_col(col): col for col in header.columns}

    missing = [col for col in wanted if col not in mapping]
    if missing:
        raise ValueError(f"Missing ACS columns in {path.name}: {', '.join(missing)}")

    usecols = [mapping[col] for col in wanted]
    df = pd.read_csv(path, usecols=usecols, dtype=str, encoding="utf-8")
    df = df.rename(columns={mapping[col]: col for col in wanted})

    df = df[df["GEO_ID"].str.startswith("310M700US", na=False)].copy()
    df["cbsa_geoid"] = df["GEO_ID"].str[-5:]
    return df


def _read_cainc1(paths: list[Path]) -> pd.DataFrame:
    frames = []
    for path in paths:
        df = pd.read_csv(
            path,
            encoding="latin-1",
            dtype=str,
            usecols=["GeoFIPS", "GeoName", "LineCode", "2018", "2021", "2023"],
        )
        df["GeoFIPS"] = (
            df["GeoFIPS"].astype(str).str.strip().str.strip('"').str.zfill(5)
        )
        df = df[df["LineCode"].isin(["1", "2", "3"])].copy()
        df["source"] = path.name
        frames.append(df)

    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.drop_duplicates(subset=["GeoFIPS", "LineCode"], keep="first")

    name_map = (
        combined[["GeoFIPS", "GeoName"]]
        .drop_duplicates(subset=["GeoFIPS"])
        .set_index("GeoFIPS")
    )

    line1 = combined[combined["LineCode"] == "1"].set_index("GeoFIPS")
    line2 = combined[combined["LineCode"] == "2"].set_index("GeoFIPS")
    line3 = combined[combined["LineCode"] == "3"].set_index("GeoFIPS")

    # Population momentum metrics
    pop_2018 = _to_numeric(line2["2018"])
    pop_2021 = _to_numeric(line2["2021"])
    pop_2023 = _to_numeric(line2["2023"])

    # 5-year CAGR (2018 -> 2023)
    pop_growth_5yr = (pop_2023 / pop_2018) ** (1 / 5) - 1
    pop_growth_5yr = pop_growth_5yr.where((pop_2018 > 0) & (pop_2023 > 0))

    # 2-year CAGR (2021 -> 2023)
    pop_growth_2yr = (pop_2023 / pop_2021) ** (1 / 2) - 1
    pop_growth_2yr = pop_growth_2yr.where((pop_2021 > 0) & (pop_2023 > 0))

    # Population acceleration (2yr - 5yr): positive = accelerating growth
    pop_acceleration = pop_growth_2yr - pop_growth_5yr

    per_capita = _to_numeric(line3["2023"])
    personal_income = _to_numeric(line1["2023"]) * 1000

    df = pd.DataFrame(
        {
            "cbsa_geoid": pop_growth_5yr.index,
            "cbsa_name_bea": name_map.loc[pop_growth_5yr.index, "GeoName"],
            "population_growth_5yr": pop_growth_5yr.values,
            "population_growth_2yr": pop_growth_2yr.reindex(pop_growth_5yr.index).values,
            "population_acceleration": pop_acceleration.reindex(pop_growth_5yr.index).values,
            "per_capita_income": per_capita.reindex(pop_growth_5yr.index).values,
            "personal_income_total": personal_income.reindex(pop_growth_5yr.index).values,
        }
    )
    return df.reset_index(drop=True)


def _read_laus(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["cbsa_geoid", "unemployment_rate_2024"])

    df = pd.read_excel(path, header=1)
    if "LAUS area code" not in df.columns or "2024" not in df.columns:
        return pd.DataFrame(columns=["cbsa_geoid", "unemployment_rate_2024"])

    df["LAUS area code"] = df["LAUS area code"].astype(str).str.strip()
    df["cbsa_geoid"] = df["LAUS area code"].apply(
        lambda x: x[4:9] if x.startswith("MT") and len(x) >= 9 else None
    )
    df["unemployment_rate_2024"] = pd.to_numeric(df["2024"], errors="coerce")
    df = df[df["cbsa_geoid"].notna()]

    return df[["cbsa_geoid", "unemployment_rate_2024"]].drop_duplicates(
        subset=["cbsa_geoid"]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Build CBSA economic context table.")
    parser.add_argument(
        "--dp05",
        default="IN/Datasets/DP5/ACSDP5Y2023.DP05-Data.csv",
        help="ACS DP05 data file.",
    )
    parser.add_argument(
        "--dp03",
        default="IN/Datasets/DP03/ACSDP5Y2023.DP03-Data.csv",
        help="ACS DP03 data file.",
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
        default="IN/Datasets/LAUS.xlsx",
        help="BLS LAUS Excel file (optional).",
    )
    parser.add_argument(
        "--candidates",
        default="OUT/outputs/tables/cbsa_gateway_with_intl_context.csv",
        help="Optional CBSA candidates list to filter output.",
    )
    parser.add_argument(
        "--out",
        default="OUT/outputs/tables/cbsa_economic_context.csv",
        help="Output CSV.",
    )
    args = parser.parse_args()

    dp05_path = Path(args.dp05)
    dp03_path = Path(args.dp03)
    cainc1_msa_path = Path(args.cainc1_msa)
    cainc1_mic_path = Path(args.cainc1_mic)
    laus_path = Path(args.laus)
    candidates_path = Path(args.candidates)
    out_path = Path(args.out)

    for path in [dp05_path, dp03_path]:
        if not path.exists():
            raise SystemExit(f"Missing input: {path}")

    dp05 = _read_acs(dp05_path, ["GEO_ID", "NAME", "DP05_0001E"])
    dp05["population"] = _to_numeric(dp05["DP05_0001E"])
    dp05 = dp05[["cbsa_geoid", "NAME", "population"]].rename(
        columns={"NAME": "cbsa_name"}
    )

    dp03 = _read_acs(
        dp03_path,
        ["GEO_ID", "NAME", "DP03_0062E", "DP03_0027PE", "DP03_0040PE"],
    )
    dp03["median_household_income"] = _to_numeric(dp03["DP03_0062E"])
    dp03["business_services_share"] = _to_numeric(dp03["DP03_0027PE"])
    dp03["finance_share"] = _to_numeric(dp03["DP03_0040PE"])
    dp03 = dp03[
        [
            "cbsa_geoid",
            "NAME",
            "median_household_income",
            "business_services_share",
            "finance_share",
        ]
    ].rename(columns={"NAME": "cbsa_name_dp03"})

    bea_paths = [p for p in [cainc1_msa_path, cainc1_mic_path] if p.exists()]
    bea = _read_cainc1(bea_paths) if bea_paths else pd.DataFrame()

    laus = _read_laus(laus_path)

    merged = dp05.merge(dp03, on="cbsa_geoid", how="left").merge(
        bea, on="cbsa_geoid", how="left"
    )
    merged = merged.merge(laus, on="cbsa_geoid", how="left")

    merged["cbsa_name"] = (
        merged["cbsa_name"]
        .fillna(merged["cbsa_name_dp03"])
        .fillna(merged.get("cbsa_name_bea"))
    )

    if candidates_path.exists():
        candidates = pd.read_csv(candidates_path, usecols=["cbsa_code"])
        candidate_geoids = set(candidates["cbsa_code"].astype(str))
        merged = merged[merged["cbsa_geoid"].isin(candidate_geoids)].copy()

    final = merged[
        [
            "cbsa_geoid",
            "cbsa_name",
            "population",
            "population_growth_5yr",
            "population_growth_2yr",
            "population_acceleration",
            "median_household_income",
            "per_capita_income",
            "personal_income_total",
            "business_services_share",
            "finance_share",
            "unemployment_rate_2024",
        ]
    ].copy()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    final.to_csv(out_path, index=False)

    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
