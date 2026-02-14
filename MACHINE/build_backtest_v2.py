#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from datetime import date
from pathlib import Path

import duckdb


ERROR_BUCKET_COLUMNS = [
    "carrier",
    "orig",
    "dest",
    "launch_period",
    "decision_lag_q",
    "score",
    "demand_score",
    "network_score",
    "competition_score",
    "stability_score",
    "success_h2",
    "label_tier",
]

COMPONENTS = ["demand_score", "network_score", "competition_score", "stability_score"]


def _scan_sql(path: Path) -> str:
    sql_path = str(path).replace("'", "''")
    if path.suffix.lower() == ".parquet":
        return f"parquet_scan('{sql_path}')"
    return f"read_csv_auto('{sql_path}', header=true)"


def _format_value(value: object, *, decimals: int = 3) -> str:
    if value is None:
        return "NA"
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.{decimals}f}"
    return str(value)


def _markdown_table(headers: list[str], rows: list[tuple]) -> str:
    header_line = "| " + " | ".join(headers) + " |"
    divider_line = "| " + " | ".join(["---"] * len(headers)) + " |"
    body_lines = [
        "| " + " | ".join(_format_value(value) for value in row) + " |" for row in rows
    ]
    return "\n".join([header_line, divider_line, *body_lines])


def _write_csv(path: Path, headers: list[str], rows: list[tuple]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)


def _describe_columns(con: duckdb.DuckDBPyConnection, scan_sql: str) -> list[str]:
    rows = con.execute(f"DESCRIBE SELECT * FROM {scan_sql} LIMIT 1").fetchall()
    return [row[0] for row in rows]


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _component_means(rows: list[tuple], columns: list[str]) -> dict[str, float | None]:
    means: dict[str, float | None] = {}
    for component in COMPONENTS:
        if component not in columns:
            continue
        idx = columns.index(component)
        values = [row[idx] for row in rows if isinstance(row[idx], (int, float))]
        means[component] = _mean(values)
    return means


def _query_deciles(
    con: duckdb.DuckDBPyConnection, table_name: str, score_col: str
) -> tuple[list[tuple], list[str]]:
    query = f"""
        WITH ranked AS (
          SELECT
            *,
            NTILE(10) OVER (ORDER BY {score_col}) AS decile
          FROM {table_name}
        )
        SELECT
          decile,
          COUNT(*) AS n,
          AVG(CASE WHEN success_h2 THEN 1 ELSE 0 END) AS success_rate,
          AVG({score_col}) AS avg_score,
          AVG(demand_score) AS avg_demand,
          AVG(network_score) AS avg_network,
          AVG(competition_score) AS avg_competition,
          AVG(stability_score) AS avg_stability
        FROM ranked
        GROUP BY 1
        ORDER BY decile
    """.strip()
    cursor = con.execute(query)
    return cursor.fetchall(), [col[0] for col in cursor.description]


def _query_hit(
    con: duckdb.DuckDBPyConnection, table_name: str, score_col: str
) -> tuple[tuple, list[str]]:
    query = f"""
        WITH ranked AS (
          SELECT
            *,
            PERCENT_RANK() OVER (ORDER BY {score_col}) AS p
          FROM {table_name}
        )
        SELECT
          AVG(CASE WHEN p >= 0.90 THEN CAST(success_h2 AS DOUBLE) ELSE NULL END) AS hit_at_10pct,
          AVG(CASE WHEN p >= 0.80 THEN CAST(success_h2 AS DOUBLE) ELSE NULL END) AS hit_at_20pct,
          SUM(CASE WHEN p >= 0.90 THEN 1 ELSE 0 END) AS n_top_10pct,
          SUM(CASE WHEN p >= 0.80 THEN 1 ELSE 0 END) AS n_top_20pct,
          COUNT(*) AS n_total
        FROM ranked
    """.strip()
    cursor = con.execute(query)
    return cursor.fetchone(), [col[0] for col in cursor.description]


def _hit_table_rows(hit_row: tuple) -> list[tuple]:
    return [
        ("hit@10%", hit_row[0], hit_row[2]),
        ("hit@20%", hit_row[1], hit_row[3]),
    ]


def _build_conclusion(
    deciles_rows: list[tuple],
    hit_row: tuple,
    score_col: str,
) -> str:
    decile_success = {row[0]: row[2] for row in deciles_rows}
    d1 = decile_success.get(1)
    d10 = decile_success.get(10)
    hit_at_10pct = hit_row[0]

    if d1 is None or d10 is None:
        gradient = None
        calibration_text = "Directional calibration is unclear due to missing decile stats."
    else:
        gradient = d10 - d1
        if d10 >= d1:
            calibration_text = (
                f"**Positive gradient ({gradient:+.3f})**: "
                f"success rises from decile 1 ({_format_value(d1)}) to decile 10 ({_format_value(d10)}), "
                f"with hit@10% at {_format_value(hit_at_10pct)}."
            )
        else:
            calibration_text = (
                f"**Negative gradient ({gradient:+.3f})**: "
                f"success drops from decile 1 ({_format_value(d1)}) to decile 10 ({_format_value(d10)}), "
                f"with hit@10% at {_format_value(hit_at_10pct)}."
            )

    return calibration_text


def main() -> int:
    parser = argparse.ArgumentParser(description="Build backtest v2 report with configurable score column.")
    parser.add_argument(
        "--snapshots",
        default="OUT/data/processed/decision_snapshots.parquet",
        help="Decision snapshots parquet path.",
    )
    parser.add_argument(
        "--outcomes",
        default="OUT/data/processed/route_outcomes.parquet",
        help="Route outcomes parquet path.",
    )
    parser.add_argument(
        "--score-col",
        default="route_score_v2",
        help="Score column to use for ranking (default: route_score_v2).",
    )
    parser.add_argument(
        "--out-report",
        default="OUT/outputs/reports/backtest_v2.md",
        help="Backtest report markdown output path.",
    )
    parser.add_argument(
        "--out-deciles-csv",
        default="OUT/outputs/tables/backtest_v2_deciles.csv",
        help="Optional deciles CSV output path.",
    )
    parser.add_argument("--no-deciles-csv", action="store_true", help="Skip deciles CSV output.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs.")
    args = parser.parse_args()

    snapshots_path = Path(args.snapshots)
    outcomes_path = Path(args.outcomes)
    score_col = args.score_col
    out_report = Path(args.out_report)
    out_deciles_csv = None if args.no_deciles_csv else Path(args.out_deciles_csv)

    if not snapshots_path.exists():
        raise SystemExit(f"Missing input: {snapshots_path}")
    if not outcomes_path.exists():
        raise SystemExit(f"Missing input: {outcomes_path}")

    outputs = [out_report]
    if out_deciles_csv is not None:
        outputs.append(out_deciles_csv)

    if not args.overwrite:
        existing = [path for path in outputs if path.exists()]
        if existing:
            existing_list = ", ".join(str(path) for path in existing)
            raise SystemExit(f"Outputs already exist: {existing_list}. Re-run with --overwrite.")

    if args.overwrite:
        for path in outputs:
            if path.exists():
                path.unlink()

    out_report.parent.mkdir(parents=True, exist_ok=True)
    if out_deciles_csv is not None:
        out_deciles_csv.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(database=":memory:")
    snapshots_sql = _scan_sql(snapshots_path)
    outcomes_sql = _scan_sql(outcomes_path)

    # Verify score column exists
    snapshots_columns = _describe_columns(con, snapshots_sql)
    if score_col not in snapshots_columns:
        raise SystemExit(
            f"Score column '{score_col}' not found in snapshots. "
            f"Available: {', '.join(snapshots_columns)}"
        )

    outcomes_columns = _describe_columns(con, outcomes_sql)
    has_config_hash = "config_hash" in outcomes_columns
    has_config_version = "config_version" in outcomes_columns

    # Check if we have v2 weights info
    has_weights_v2 = "weights_v2_json" in snapshots_columns
    has_config_version_snap = "config_version" in snapshots_columns

    snap_select = [
        "UPPER(TRIM(carrier)) AS carrier",
        "UPPER(TRIM(orig)) AS orig",
        "UPPER(TRIM(dest)) AS dest",
        "CAST(launch_period AS VARCHAR) AS launch_period",
        "CAST(launch_period_id AS INTEGER) AS launch_period_id",
        "CAST(decision_lag_q AS INTEGER) AS decision_lag_q",
        "CAST(decision_period_id AS INTEGER) AS decision_period_id",
        "CAST(demand_score AS DOUBLE) AS demand_score",
        "CAST(network_score AS DOUBLE) AS network_score",
        "CAST(competition_score AS DOUBLE) AS competition_score",
        "CAST(stability_score AS DOUBLE) AS stability_score",
        f"CAST({score_col} AS DOUBLE) AS score",
    ]
    if has_weights_v2:
        snap_select.append("CAST(weights_v2_json AS VARCHAR) AS weights_v2_json")
    if has_config_version_snap:
        snap_select.append("CAST(config_version AS VARCHAR) AS snap_config_version")

    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW snap AS
        SELECT {", ".join(snap_select)}
        FROM {snapshots_sql}
        WHERE {score_col} IS NOT NULL
        """.strip()
    )

    out_select = [
        "UPPER(TRIM(carrier)) AS carrier",
        "UPPER(TRIM(orig)) AS orig",
        "UPPER(TRIM(dest)) AS dest",
        "CAST(launch_period AS VARCHAR) AS launch_period",
        "CAST(label_ok AS BOOLEAN) AS label_ok",
        "CAST(label_tier AS VARCHAR) AS label_tier",
        "CAST(success_h2 AS BOOLEAN) AS success_h2",
    ]
    if has_config_hash:
        out_select.append("CAST(config_hash AS VARCHAR) AS config_hash")
    if has_config_version:
        out_select.append("CAST(config_version AS VARCHAR) AS config_version")
    con.execute(
        f"""
        CREATE OR REPLACE TEMP VIEW out AS
        SELECT {", ".join(out_select)}
        FROM {outcomes_sql}
        """.strip()
    )

    snapshots_rows = int(con.execute("SELECT COUNT(*) FROM snap").fetchone()[0])
    label_ok_count = int(con.execute("SELECT COUNT(*) FROM out WHERE label_ok").fetchone()[0])

    # Get weights info
    weights_v2_json = "unknown"
    if has_weights_v2:
        result = con.execute(
            "SELECT DISTINCT weights_v2_json FROM snap WHERE weights_v2_json IS NOT NULL LIMIT 1"
        ).fetchone()
        if result:
            weights_v2_json = result[0]

    config_version_snap = "unknown"
    if has_config_version_snap:
        result = con.execute(
            "SELECT DISTINCT snap_config_version FROM snap WHERE snap_config_version IS NOT NULL LIMIT 1"
        ).fetchone()
        if result:
            config_version_snap = result[0]

    con.execute(
        """
        CREATE OR REPLACE TEMP VIEW bt AS
        SELECT
          s.*,
          o.success_h2,
          o.label_ok,
          o.label_tier
        FROM snap s
        JOIN out o
          ON o.carrier = s.carrier
         AND o.orig = s.orig
         AND o.dest = s.dest
         AND o.launch_period = s.launch_period
        WHERE o.label_ok = TRUE
        """.strip()
    )

    bt_count = int(con.execute("SELECT COUNT(*) FROM bt").fetchone()[0])
    deciles_rows, deciles_columns = _query_deciles(con, "bt", "score")
    hit_row, hit_columns = _query_hit(con, "bt", "score")
    baseline_rate = con.execute(
        "SELECT AVG(CASE WHEN success_h2 THEN 1 ELSE 0 END) FROM bt"
    ).fetchone()[0]

    # Calculate gradient
    decile_success = {row[0]: row[2] for row in deciles_rows}
    d1 = decile_success.get(1)
    d10 = decile_success.get(10)
    gradient = (d10 - d1) if d1 is not None and d10 is not None else None

    conclusion = _build_conclusion(deciles_rows, hit_row, score_col)

    if out_deciles_csv is not None:
        _write_csv(out_deciles_csv, deciles_columns, deciles_rows)

    hit_table_rows = _hit_table_rows(hit_row)

    report_lines = [
        f"# Backtest v2 - {date.today().isoformat()}",
        "",
        "## Configuration",
        f"- score_col: `{score_col}`",
        f"- config_version: {config_version_snap}",
        f"- weights: {weights_v2_json}",
        "",
        "## Data summary",
        f"- snapshots rows (with score): {snapshots_rows}",
        f"- evaluation set: label_ok count ({label_ok_count})",
        f"- backtest rows: {bt_count}",
        f"- baseline success rate: {_format_value(baseline_rate)}",
        "",
        "## Key metrics",
        f"- **Gradient (d10 - d1)**: {_format_value(gradient)}",
        f"- **hit@10%**: {_format_value(hit_row[0])}",
        f"- **hit@20%**: {_format_value(hit_row[1])}",
        "",
        "## Decile calibration table",
        _markdown_table(deciles_columns, deciles_rows),
        "",
        "## Hit@K table",
        _markdown_table(["metric", "success_rate", "n"], hit_table_rows),
        "",
        "## Conclusion",
        conclusion,
        "",
    ]

    out_report.write_text("\n".join(report_lines), encoding="utf-8")

    print(f"Wrote {out_report}")
    if out_deciles_csv is not None:
        print(f"Wrote {out_deciles_csv}")

    # Print key metrics to console
    print(f"\n=== V2.0 Backtest Results ({score_col}) ===")
    print(f"Gradient (d10 - d1): {_format_value(gradient)}")
    print(f"hit@10%: {_format_value(hit_row[0])}")
    print(f"Baseline: {_format_value(baseline_rate)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
