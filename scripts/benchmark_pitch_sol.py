#!/usr/bin/env python3
"""Run a reproducible local benchmark on a Pitch Sol TRIOS TXT export."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tga.compare import run_dtg_source_comparison  # noqa: E402
from tga.parser import parse_trios_txt  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark dtg_source_comparison on the ET212 Pitch Sol full-signal TXT file."
    )
    parser.add_argument("txt_file", type=Path, help="Path to the TRIOS TXT export")
    parser.add_argument("--fit-mode", choices=("fast", "balanced", "thorough"), default="balanced")
    parser.add_argument("--event-start-c", type=float, default=550.0)
    parser.add_argument("--analysis-end-c", type=float, default=1000.0)
    parser.add_argument(
        "--dtg-sources",
        nargs="+",
        choices=("instrument", "calculated", "hybrid"),
        default=("instrument", "calculated", "hybrid"),
    )
    parser.add_argument("--objective-mode", default="auto_noise_normalized")
    parser.add_argument("--o-si-ratio", type=float, default=1.139)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--max-rows", type=int, default=60000)
    parser.add_argument("--json-output", type=Path, help="Optional path for the complete result JSON")
    parser.add_argument(
        "--assert-targets",
        action="store_true",
        help="Return exit code 2 unless a candidate reaches Weight RMSE <=1 and common DTG RMSE <=0.05 without severe component issues.",
    )
    return parser


def candidate_row(candidate: dict[str, Any]) -> dict[str, Any]:
    diagnostics = candidate["diagnostics"]
    dtg_values = [candidate["calculated_dtg_rmse"]]
    if candidate["instrument_dtg_rmse"] is not None:
        dtg_values.append(candidate["instrument_dtg_rmse"])
    return {
        "candidate_id": candidate["candidate_id"],
        "source_mode": candidate["source_mode"],
        "objective": candidate["objective"],
        "weight_rmse": candidate["weight_rmse"],
        "dtg_rmse_objective": candidate["dtg_rmse_objective"],
        "instrument_dtg_rmse": candidate["instrument_dtg_rmse"],
        "calculated_dtg_rmse": candidate["calculated_dtg_rmse"],
        "common_dtg_rmse": sum(dtg_values) / len(dtg_values),
        "bound_hits": diagnostics["bound_hits"],
        "component_bound_hits": diagnostics.get("component_bound_hits", diagnostics["bound_hits"]),
        "near_zero_components": diagnostics["near_zero_components"],
        "selected_seed": diagnostics.get("selected_seed"),
        "initialization_count": diagnostics.get("initialization_count", 1),
        "warnings": candidate["warnings"],
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.txt_file.is_file():
        print(f"Benchmark file not found: {args.txt_file}", file=sys.stderr)
        return 1
    parsed = parse_trios_txt(
        args.txt_file.read_text(encoding="utf-8-sig", errors="replace"),
        filename=args.txt_file.name,
        max_rows=args.max_rows,
    )
    settings = {
        "event_start_c": args.event_start_c,
        "analysis_end_c": args.analysis_end_c,
        "dtg_sources": list(args.dtg_sources),
        "fit_mode": args.fit_mode,
        "objective_mode": args.objective_mode,
        "o_si_ratio": args.o_si_ratio,
        "random_seed": args.random_seed,
    }
    started = time.perf_counter()
    result = run_dtg_source_comparison(parsed, settings)
    elapsed = time.perf_counter() - started
    rows = [candidate_row(candidate) for candidate in result["candidates"]]
    recommended = next(row for row in rows if row["candidate_id"] == result["recommended_candidate_id"])
    target_met = any(
        row["weight_rmse"] <= 1.0
        and row["common_dtg_rmse"] <= 0.05
        and row["component_bound_hits"] < 2
        and row["near_zero_components"] == 0
        for row in rows
    )
    report = {
        "benchmark_file": str(args.txt_file.resolve()),
        "sample": result["sample"],
        "settings": settings,
        "elapsed_seconds": elapsed,
        "recommended_candidate_id": result["recommended_candidate_id"],
        "target_met": target_met,
        "recommended": recommended,
        "candidates": rows,
        "warnings": result["warnings"],
    }
    print(json.dumps(report, indent=2, allow_nan=False))
    if args.json_output:
        args.json_output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    return 2 if args.assert_targets and not target_met else 0


if __name__ == "__main__":
    raise SystemExit(main())
