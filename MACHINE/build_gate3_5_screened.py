#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import duckdb


def main() -> int:
    parser = argparse.ArgumentParser(description="Apply Gate 3.5 screening rules.")
    parser.add_argument(
        "--in",
        dest="input_path",
        default="OUT/outputs/tables/us_airport_gateway_metrics.csv",
        help="Input Gate 3 metrics CSV.",
    )
    parser.add_argument(
        "--out",
        default="OUT/outputs/tables/us_gateway_airports_screened.csv",
        help="Output screened CSV.",
    )
    parser.add_argument("--min-pax", type=float, default=500_000, help="Min dom_pax_latest.")
    parser.add_argument("--min-cagr", type=float, default=0.03, help="Min dom_pax_cagr_5yr.")
    parser.add_argument(
        "--min-dest-delta",
        type=float,
        default=10,
        help="Min dom_dest_delta_5yr.",
    )
    parser.add_argument(
        "--max-volatility",
        type=float,
        default=0.6,
        help="Max volatility_3yr.",
    )
    parser.add_argument(
        "--no-stability",
        action="store_true",
        help="Ignore stability in gateway_candidate.",
    )
    args = parser.parse_args()

    input_path = Path(args.input_path)
    out_path = Path(args.out)

    if not input_path.exists():
        raise SystemExit(f"Missing input: {input_path}")

    out_path.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(database=":memory:")

    candidate_expr = (
        "passes_scale AND passes_growth AND passes_breadth"
        if args.no_stability
        else "passes_scale AND passes_growth AND passes_breadth AND passes_stability"
    )

    query = f"""
    SELECT
      *,
      CASE WHEN dom_pax_latest >= {args.min_pax} THEN TRUE ELSE FALSE END AS passes_scale,
      CASE WHEN dom_pax_cagr_5yr >= {args.min_cagr} THEN TRUE ELSE FALSE END AS passes_growth,
      CASE WHEN dom_dest_delta_5yr >= {args.min_dest_delta} THEN TRUE ELSE FALSE END AS passes_breadth,
      CASE
        WHEN volatility_3yr IS NOT NULL AND volatility_3yr <= {args.max_volatility}
          THEN TRUE
        ELSE FALSE
      END AS passes_stability,
      CASE WHEN {candidate_expr} THEN TRUE ELSE FALSE END AS gateway_candidate
    FROM read_csv_auto('{input_path.as_posix()}', header=true)
    """.strip()

    con.execute(
        "COPY (" + query + ") TO ? (FORMAT CSV, HEADER TRUE)",
        [str(out_path)],
    )

    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
