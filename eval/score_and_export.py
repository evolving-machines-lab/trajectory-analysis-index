#!/usr/bin/env python3
"""Score all evaluated systems across Public Dev + Private Same + Private Unseen and export HF Space JSON."""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tai.export_space import export_space_data
from tai.score import score_all_systems
from tai.variants import VARIANTS, filter_suites


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _dedupe_latest(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    for r in rows:
        rid = r.get("request_id")
        if rid:
            # Prefer ok=True over earlier ok=False if both exist
            prev = by_id.get(rid)
            if prev is None or (not prev.get("ok") and r.get("ok")) or r.get("ok"):
                by_id[rid] = r
    return list(by_id.values())


def main() -> None:
    suites = {
        "public_dev": _load_jsonl(ROOT / "public_suites" / "public_dev.jsonl.gz"),
        "private_same": _load_jsonl(ROOT / "private_suites" / "private_same.jsonl.gz"),
        "private_unseen": _load_jsonl(ROOT / "private_suites" / "private_unseen.jsonl.gz"),
    }
    registry: dict[str, dict[str, Any]] = json.loads((ROOT / "eval" / "seed_registry.json").read_text(encoding="utf-8"))

    system_results: dict[str, dict[str, list[dict[str, Any]]]] = {}
    system_metadata: dict[str, dict[str, Any]] = {}

    results_root = ROOT / "results"
    for sid, meta in registry.items():
        sdir = results_root / sid
        if not sdir.exists():
            continue
        sp_map = {
            sp: _dedupe_latest(_load_jsonl(sdir / f"{sp}.jsonl"))
            for sp in ("public_dev", "private_same", "private_unseen")
        }
        if sum(len(v) for v in sp_map.values()) == 0:
            continue
        system_results[sid] = sp_map
        system_metadata[sid] = meta

    def _score(v_suites: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
        return score_all_systems(
            suites=v_suites,
            system_results=system_results,
            system_metadata=system_metadata,
            n_boot=2000,
            seed=20261221,
            tie_margin=1.5,
        )

    # Full is the headline; RL and General rescore the same results on a fixed domain subset.
    variant_reports: dict[str, dict[str, Any]] = {}
    variant_suites: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for vid in VARIANTS:
        variant_suites[vid] = filter_suites(suites, vid)
        variant_reports[vid] = _score(variant_suites[vid])
    report = variant_reports["full"]

    # Overlay dedicated single-process Track A latency benchmark if present
    lat_path = results_root / "track_a_latency.json"
    lat_map = json.loads(lat_path.read_text(encoding="utf-8")) if lat_path.exists() else {}
    for vrep in variant_reports.values():
        for sys_entry in vrep.get("systems", []):
            sid = sys_entry["system_id"]
            if sid in lat_map and lat_map[sid].get("median_latency_ms"):
                sys_entry["efficiency"]["median_latency_ms"] = round(float(lat_map[sid]["median_latency_ms"]), 1)
                if lat_map[sid].get("p95_latency_ms"):
                    sys_entry["efficiency"]["p95_latency_ms"] = round(float(lat_map[sid]["p95_latency_ms"]), 1)

    scored_out = results_root / "scored_report.json"
    scored_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for vid, vrep in variant_reports.items():
        if vid != "full":
            (results_root / f"scored_report_{vid}.json").write_text(json.dumps(vrep, indent=2), encoding="utf-8")

    # Export public HF Space JSON with strict anti-leakage guard
    idx_path, meth_path = export_space_data(
        scored_report=report,
        variant_reports=variant_reports,
        variant_suites=variant_suites,
        out_dir=ROOT / "space" / "data",
        repo_root=ROOT,
    )

    print(f"Exported:\n  {idx_path}\n  {meth_path}\n  {scored_out}\n")
    for vid, vrep in variant_reports.items():
        print(f"\n== {VARIANTS[vid]['label']} ==")
        _print_table(vrep)


def _print_table(report: dict[str, Any]) -> None:
    print(f"{'Rank':<5} {'TG':<3} {'Track':<5} {'System':<38} {'Full':>6} {'Pub':>6} {'PSame':>6} {'PUn':>6} {'ECE':>6} {'Lat(ms)':>8} {'$/100':>7} {'Cov':>6}")
    print("-" * 112)
    for i, s in enumerate(report["systems"], 1):
        sc = s["scores"]
        ef = s["efficiency"]
        cal = s["calibration"]
        cov = s["coverage"]["overall"] * 100.0
        print(
            f"{i:<5} {sc['tie_group']:<3} {s['track']:<5} {s['name'][:37]:<38} "
            f"{sc['full']:6.1f} {sc['public_dev']:6.1f} {sc['private_same']:6.1f} {sc['private_unseen']:6.1f} "
            f"{cal['ece']:6.3f} {ef['median_latency_ms']:8.0f} {ef['cost_per_100_usd']:7.3f} {cov:5.1f}%"
        )


if __name__ == "__main__":
    main()
