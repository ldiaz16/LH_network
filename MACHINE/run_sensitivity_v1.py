#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import duckdb


def _load_config(path: Path) -> dict[str, int | str]:
    if not path.exists():
        raise SystemExit(f"Missing config: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise SystemExit("Config JSON must be an object.")
    required = [
        "min_dep",
        "min_pax",
        "label_ok_h2_min",
        "label_ok_lf_min",
        "label_tier_a_h2",
        "label_tier_a_lf",
    ]
    missing = [key for key in required if key not in data]
    if missing:
        raise SystemExit(f"Config missing keys: {', '.join(missing)}")
    return data


def _config_hash(config: dict[str, int | str]) -> str:
    payload = json.dumps(config, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def _compute_metrics(con: duckdb.DuckDBPyConnection, snapshots_path: Path, outcomes_path: Path) -> dict:
    base_query = f"""
        WITH bt AS (
          SELECT
            s.route_score_v1,
            o.success_h2
          FROM parquet_scan('{snapshots_path.as_posix()}') s
          JOIN parquet_scan('{outcomes_path.as_posix()}') o
            ON o.carrier = s.carrier
           AND o.orig = s.orig
           AND o.dest = s.dest
           AND o.launch_period = s.launch_period
          WHERE o.label_ok = TRUE
        ),
        ranked AS (
          SELECT
            *,
            NTILE(10) OVER (ORDER BY route_score_v1) AS decile,
            PERCENT_RANK() OVER (ORDER BY route_score_v1) AS p
          FROM bt
        )
        SELECT
          COUNT(*) AS n,
          AVG(CASE WHEN success_h2 THEN 1 ELSE 0 END) AS success_rate,
          AVG(CASE WHEN p >= 0.90 THEN CAST(success_h2 AS DOUBLE) ELSE NULL END) AS hit_at_10,
          AVG(CASE WHEN p >= 0.80 THEN CAST(success_h2 AS DOUBLE) ELSE NULL END) AS hit_at_20,
          AVG(CASE WHEN decile = 1 THEN CAST(success_h2 AS DOUBLE) ELSE NULL END) AS decile1,
          AVG(CASE WHEN decile = 10 THEN CAST(success_h2 AS DOUBLE) ELSE NULL END) AS decile10
        FROM ranked
    """.strip()
    row = con.execute(base_query).fetchone()
    label_ok_count = con.execute(
        f"SELECT COUNT(*) FROM parquet_scan('{outcomes_path.as_posix()}') WHERE label_ok"
    ).fetchone()[0]
    decile1 = row[4]
    decile10 = row[5]
    gradient = None
    if decile1 is not None and decile10 is not None:
        gradient = decile10 - decile1
    return {
        "snapshot_n": row[0],
        "label_ok_count": label_ok_count,
        "success_rate": row[1],
        "hit_at_10": row[2],
        "hit_at_20": row[3],
        "decile1": decile1,
        "decile10": decile10,
        "gradient": gradient,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run sensitivity checks for v1 thresholds.")
    parser.add_argument(
        "--config",
        default="IN/Information/v1_config.json",
        help="Base config JSON path.",
    )
    parser.add_argument(
        "--facts",
        default="OUT/data/processed/route_quarter_facts.parquet",
        help="Route-quarter facts parquet path.",
    )
    parser.add_argument(
        "--launches",
        default="OUT/data/processed/route_launch_events.parquet",
        help="Route launch events parquet path.",
    )
    parser.add_argument(
        "--snapshots",
        default="OUT/data/processed/decision_snapshots.parquet",
        help="Decision snapshots parquet path.",
    )
    parser.add_argument(
        "--out-dir",
        default="OUT/outputs/sensitivity",
        help="Output directory for sensitivity reports.",
    )
    parser.add_argument("--python", default="python3", help="Python executable for subprocess.")
    args = parser.parse_args()

    config_path = Path(args.config)
    base_config = _load_config(config_path)

    scenarios = [
        ("base", {}),
        ("min_pax_800", {"min_pax": 800}),
        ("min_pax_1200", {"min_pax": 1200}),
        ("min_dep_8", {"min_dep": 8}),
        ("min_dep_16", {"min_dep": 16}),
        ("label_ok_6_4", {"label_ok_h2_min": 6, "label_ok_lf_min": 4}),
    ]

    out_dir = Path(args.out_dir)
    outcomes_dir = out_dir / "data"
    reports_dir = out_dir / "reports"
    tables_dir = out_dir / "tables"
    outcomes_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(database=":memory:")
    results: list[dict[str, object]] = []

    for name, overrides in scenarios:
        config = dict(base_config)
        config.update(overrides)
        config_hash = _config_hash(config)

        outcomes_parquet = outcomes_dir / f"route_outcomes_{name}.parquet"
        outcomes_csv = tables_dir / f"route_outcomes_{name}.csv"
        build_cmd = [
            args.python,
            "MACHINE/build_route_outcomes.py",
            "--facts",
            str(args.facts),
            "--launches",
            str(args.launches),
            "--out-parquet",
            str(outcomes_parquet),
            "--out-csv",
            str(outcomes_csv),
            "--min-dep",
            str(config["min_dep"]),
            "--min-pax",
            str(config["min_pax"]),
            "--label-ok-h2-min",
            str(config["label_ok_h2_min"]),
            "--label-ok-lf-min",
            str(config["label_ok_lf_min"]),
            "--label-tier-a-h2",
            str(config["label_tier_a_h2"]),
            "--label-tier-a-lf",
            str(config["label_tier_a_lf"]),
            "--overwrite",
        ]
        print(f"\n==> Building outcomes for {name}")
        subprocess.run(build_cmd, check=True)

        metrics = _compute_metrics(con, Path(args.snapshots), outcomes_parquet)
        results.append(
            {
                "scenario": name,
                "config_hash": config_hash,
                "min_dep": int(config["min_dep"]),
                "min_pax": int(config["min_pax"]),
                "label_ok_h2_min": int(config["label_ok_h2_min"]),
                "label_ok_lf_min": int(config["label_ok_lf_min"]),
                "label_ok_count": metrics["label_ok_count"],
                "snapshot_n": metrics["snapshot_n"],
                "success_rate": metrics["success_rate"],
                "hit_at_10": metrics["hit_at_10"],
                "hit_at_20": metrics["hit_at_20"],
                "decile1": metrics["decile1"],
                "decile10": metrics["decile10"],
                "gradient": metrics["gradient"],
            }
        )

    # Write CSV
    csv_path = tables_dir / "sensitivity_v1.csv"
    headers = [
        "scenario",
        "config_hash",
        "min_dep",
        "min_pax",
        "label_ok_h2_min",
        "label_ok_lf_min",
        "label_ok_count",
        "snapshot_n",
        "success_rate",
        "hit_at_10",
        "hit_at_20",
        "decile1",
        "decile10",
        "gradient",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        f.write(",".join(headers) + "\n")
        for row in results:
            f.write(",".join(str(row.get(h, "")) for h in headers) + "\n")

    # Write markdown summary
    report_path = reports_dir / "sensitivity_v1.md"
    lines = [
        "# Sensitivity v1",
        "",
        "## Scenarios",
        "| scenario | min_dep | min_pax | label_ok_h2_min | label_ok_lf_min | label_ok_count | hit@10 | decile1 | decile10 | gradient |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in results:
        lines.append(
            "| {scenario} | {min_dep} | {min_pax} | {label_ok_h2_min} | {label_ok_lf_min} | "
            "{label_ok_count} | {hit_at_10:.3f} | {decile1:.3f} | {decile10:.3f} | {gradient:.3f} |".format(
                scenario=row["scenario"],
                min_dep=row["min_dep"],
                min_pax=row["min_pax"],
                label_ok_h2_min=row["label_ok_h2_min"],
                label_ok_lf_min=row["label_ok_lf_min"],
                label_ok_count=row["label_ok_count"],
                hit_at_10=row["hit_at_10"] or 0.0,
                decile1=row["decile1"] or 0.0,
                decile10=row["decile10"] or 0.0,
                gradient=row["gradient"] or 0.0,
            )
        )

    hit_vals = [row["hit_at_10"] for row in results if row["hit_at_10"] is not None]
    grad_vals = [row["gradient"] for row in results if row["gradient"] is not None]
    if hit_vals:
        lines.extend(
            [
                "",
                "## Stability summary",
                f"- hit@10 range: {min(hit_vals):.3f} to {max(hit_vals):.3f}",
                f"- decile gradient range: {min(grad_vals):.3f} to {max(grad_vals):.3f}",
            ]
        )

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"\nWrote {csv_path}")
    print(f"Wrote {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
