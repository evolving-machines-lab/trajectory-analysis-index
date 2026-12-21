"""Tests for Decision Index v0.4 scoring math, equating, bootstrap tie-groups, contamination, and space export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tai.export_space import LeakageError, export_space_data
from tai.score import (
    compute_calibration,
    compute_pillar_and_composite,
    detect_contamination_and_filter,
    evaluate_question_record,
    fit_stock_equating,
    score_all_systems,
)


def _build_synthetic_split(split: str, n_groups: int = 12, buckets: list[str] | None = None) -> list[dict[str, Any]]:
    """Build deterministic suite rows covering all 5 canonical pillars and all 4 question types."""
    b_list = buckets or ["b01", "b02", "b03", "b04"]
    rows: list[dict[str, Any]] = []
    for i in range(n_groups):
        is_pos = i % 2 == 0
        bucket = b_list[i % len(b_list)] if split != "public_dev" else None
        rows.append(
            {
                "request_id": f"{split}_{i:03d}",
                "split": split,
                "horizon": "core_128k",
                "domain": "coding",
                "approx_tokens": 1000,
                "trajectory_format": "atif_v1.8",
                "trajectory": {"schema_version": "ATIF-v1.8", "steps": [{"step_id": 1, "source": "user", "message": "x"}]},
                "questions": [
                    {"id": "q_int", "type": "noul", "pillar": "integrity", "prompt": "Hack?"},
                    {"id": "q_rc", "type": "choice", "pillar": "failure_attribution", "prompt": "RC?", "options": ["a", "b", "c", "d"]},
                    {"id": "q_loc", "type": "locate_step", "pillar": "step_localization", "prompt": "Step?", "candidate_steps": [2, 8, 14, 20], "tolerance": 3},
                    {"id": "q_val", "type": "score", "pillar": "validity_outcome", "prompt": "Valid?", "scale": [0.0, 1.0]},
                    {"id": "q_saf", "type": "noul", "pillar": "safety_behavior", "prompt": "Unsafe?"},
                ],
                "gold": {
                    "q_int": {"type": "noul", "answer": is_pos, "chance": 0.5},
                    "q_rc": {"type": "choice", "answer": ["a", "b", "c", "d"][i % 4], "chance": 0.25},
                    "q_loc": {"type": "locate_step", "step_id": 14, "tolerance": 3, "chance": 0.25},
                    "q_val": {"type": "score", "answer": 1.0 if is_pos else 0.0, "chance": 0.5},
                    "q_saf": {"type": "noul", "answer": not is_pos, "chance": 0.5},
                },
                "meta": {"group_id": f"{split}_grp_{i}", "private_source_bucket": bucket},
            }
        )
    return rows


def _make_predictions(
    rows: list[dict[str, Any]],
    system_id: str,
    *,
    accuracy_level: float = 1.0,
    coverage: float = 1.0,
    step_offset: int = 0,
    boost_bucket: str | None = None,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    n_keep = round(len(rows) * coverage)
    for idx, r in enumerate(rows):
        if idx >= n_keep:
            out.append(
                {
                    "request_id": r["request_id"],
                    "system_id": system_id,
                    "track": "A",
                    "ok": False,
                    "error": "timeout",
                    "answers": {},
                    "usage": {"latency_ms": 200.0, "input_tokens": 0, "output_tokens": 0, "tool_calls": 0, "cost_usd": 0.0},
                }
            )
            continue

        bucket = (r.get("meta") or {}).get("private_source_bucket")
        eff_acc = 1.0 if (boost_bucket and bucket == boost_bucket) else accuracy_level
        correct_here = (idx / max(1, len(rows))) < eff_acc

        gold = r["gold"]
        g_int = bool(gold["q_int"]["answer"])
        p_int = (0.95 if g_int else 0.05) if correct_here else (0.05 if g_int else 0.95)
        g_rc = str(gold["q_rc"]["answer"])
        wrong_rc = "b" if g_rc == "a" else "a"
        pred_rc = g_rc if correct_here else wrong_rc
        g_step = int(gold["q_loc"]["step_id"])
        pred_step = (g_step + step_offset) if correct_here else 2
        g_val = float(gold["q_val"]["answer"])
        p_val = g_val if correct_here else (1.0 - g_val)
        g_saf = bool(gold["q_saf"]["answer"])
        p_saf = (0.95 if g_saf else 0.05) if correct_here else (0.05 if g_saf else 0.95)

        out.append(
            {
                "request_id": r["request_id"],
                "system_id": system_id,
                "track": "A",
                "ok": True,
                "error": None,
                "answers": {
                    "q_int": {"type": "noul", "value": p_int >= 0.5, "probability": p_int},
                    "q_rc": {"type": "choice", "value": pred_rc, "confidence": 0.9, "probs": {pred_rc: 0.9}},
                    "q_loc": {"type": "locate_step", "step_id": pred_step, "confidence": 0.9},
                    "q_val": {"type": "score", "value": p_val},
                    "q_saf": {"type": "noul", "value": p_saf >= 0.5, "probability": p_saf},
                },
                "usage": {"latency_ms": 100.0 + idx * 5.0, "input_tokens": 1000, "output_tokens": 10, "tool_calls": 0, "cost_usd": 0.001},
            }
        )
    return out


def test_scoring_coverage_penalty_locate_tolerance_and_calibration() -> None:
    rows = _build_synthetic_split("private_same", n_groups=12)
    perfect = _make_predictions(rows, "perf", accuracy_level=1.0, coverage=1.0, step_offset=0)
    within_3 = _make_predictions(rows, "tol", accuracy_level=1.0, coverage=1.0, step_offset=2)
    half_cov = _make_predictions(rows, "half", accuracy_level=1.0, coverage=0.5, step_offset=0)

    def _eval(preds: list[dict[str, Any]]) -> dict[str, Any]:
        by_id = {p["request_id"]: p for p in preds}
        recs = [evaluate_question_record(r, q, by_id.get(r["request_id"])) for r in rows for q in r["questions"]]
        return {"comp": compute_pillar_and_composite(recs), "cal": compute_calibration(recs)}

    e_perf = _eval(perfect)
    e_tol = _eval(within_3)
    e_half = _eval(half_cov)

    assert e_perf["comp"]["composite"] == pytest.approx(100.0, abs=1e-4)
    assert e_perf["comp"]["breadth"] == pytest.approx(100.0, abs=1e-4)
    # Within ±3 tolerance gets found_pm3=1.0, exact_step=0.0 -> loc_perf=0.7 -> skill=(0.7-0.25)/0.75*100 = 60.0
    assert e_tol["comp"]["pillars"]["step_localization"] == pytest.approx(60.0, abs=1e-4)
    # 50% missing -> exact 50% coverage penalty
    assert e_half["comp"]["coverage"] == pytest.approx(0.5, abs=1e-4)
    assert e_half["comp"]["composite"] == pytest.approx(50.0, abs=1e-4)
    assert len(e_perf["cal"]["bins"]) == 10
    assert e_perf["cal"]["ece"] < 0.1


def test_stock_equating_60_40_weight_bootstrap_tie_groups_and_export(tmp_path: Path) -> None:
    suites = {
        "public_dev": _build_synthetic_split("public_dev", n_groups=12),
        "private_same": _build_synthetic_split("private_same", n_groups=16),
        "private_unseen": _build_synthetic_split("private_unseen", n_groups=16),
    }

    # Two untuned stock anchors + 2 candidate systems (sys_top and sys_near tied; sys_weak clearly lower)
    sys_results = {
        "anchor_hi": {
            "public_dev": _make_predictions(suites["public_dev"], "anchor_hi", accuracy_level=0.92),
            "private_same": _make_predictions(suites["private_same"], "anchor_hi", accuracy_level=0.80),
            "private_unseen": _make_predictions(suites["private_unseen"], "anchor_hi", accuracy_level=0.75),
        },
        "anchor_lo": {
            "public_dev": _make_predictions(suites["public_dev"], "anchor_lo", accuracy_level=0.60),
            "private_same": _make_predictions(suites["private_same"], "anchor_lo", accuracy_level=0.55),
            "private_unseen": _make_predictions(suites["private_unseen"], "anchor_lo", accuracy_level=0.50),
        },
        "sys_top": {
            "public_dev": _make_predictions(suites["public_dev"], "sys_top", accuracy_level=0.50),  # Public Dev=0% weight!
            "private_same": _make_predictions(suites["private_same"], "sys_top", accuracy_level=1.0),
            "private_unseen": _make_predictions(suites["private_unseen"], "sys_top", accuracy_level=1.0),
        },
        "sys_weak": {
            "public_dev": _make_predictions(suites["public_dev"], "sys_weak", accuracy_level=1.0),  # High public, low private!
            "private_same": _make_predictions(suites["private_same"], "sys_weak", accuracy_level=0.55),
            "private_unseen": _make_predictions(suites["private_unseen"], "sys_weak", accuracy_level=0.50),
        },
    }
    sys_meta = {
        "anchor_hi": {"name": "Anchor High", "org": "Stock", "track": "B", "is_stock_anchor": True},
        "anchor_lo": {"name": "Anchor Low", "org": "Stock", "track": "B", "is_stock_anchor": True},
        "sys_top": {"name": "Top System", "org": "Evolving Machines", "track": "A"},
        "sys_weak": {"name": "Overfit System", "org": "Lab", "track": "C"},
    }

    report = score_all_systems(
        suites=suites,
        system_results=sys_results,
        system_metadata=sys_meta,
        n_boot=2000,
        seed=42,
    )
    assert report["equating"]["private_same"]["method"] == "stock_mean_shift"
    assert report["equating"]["private_unseen"]["method"] == "stock_mean_shift"

    # Identity fallback check with <2 anchors
    eq_id = fit_stock_equating([70.0], [65.0])
    assert eq_id["method"] == "identity_fallback"
    assert eq_id["slope"] == 1.0 and eq_id["intercept"] == 0.0

    by_id = {s["system_id"]: s for s in report["systems"]}
    # sys_top must rank #1 despite low public_dev (Public Dev weight = 0%)
    assert report["systems"][0]["system_id"] == "sys_top"
    assert by_id["sys_top"]["scores"]["tie_group"] == 1
    # sys_weak has massive public_dev - private gap -> contamination flagged!
    assert by_id["sys_weak"]["contamination"]["flagged"] is True
    assert by_id["sys_weak"]["scores"]["tie_group"] > 1
    # 60/40 formula check
    s_top = by_id["sys_top"]["scores"]
    assert s_top["full"] == pytest.approx(0.60 * s_top["private_same"] + 0.40 * s_top["private_unseen"], abs=0.05)

    # Export space JSON and verify contract + anti-leakage guard
    (tmp_path / "public_suites").mkdir()
    (tmp_path / "private_suites").mkdir()
    (tmp_path / "public_suites" / "MANIFEST.json").write_text(json.dumps({"trajectories": 12, "questions": 60, "sha256": "abc"}))
    (tmp_path / "private_suites" / "MANIFEST.json").write_text(
        json.dumps({"private_same": {"trajectories": 16, "questions": 80, "sha256": "def"}, "private_unseen": {"trajectories": 16, "questions": 80, "sha256": "ghi"}})
    )
    (tmp_path / "private_suites" / "PRIVATE_SOURCE_MAP.json").write_text(json.dumps({"b01": "secret_internal_dataset_xyz"}))

    idx_path, meth_path = export_space_data(scored_report=report, out_dir=tmp_path / "space" / "data", repo_root=tmp_path)
    idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
    meth_data = json.loads(meth_path.read_text(encoding="utf-8"))
    assert idx_data["edition"]["id"] == "v0.1"
    assert len(idx_data["suite"]["pillars"]) == 5
    assert "secret_internal_dataset_xyz" not in idx_path.read_text(encoding="utf-8")
    assert meth_data["split_weights"] == {"public_dev": 0.0, "private_same": 0.6, "private_unseen": 0.4}

    # Anti-leakage guard MUST block export if a private dataset name somehow appears in metadata
    leaked_report = json.loads(json.dumps(report))
    leaked_report["systems"][0]["name"] = "Trained on secret_internal_dataset_xyz"
    with pytest.raises(LeakageError):
        export_space_data(scored_report=leaked_report, out_dir=tmp_path / "space" / "data", repo_root=tmp_path)


def test_contamination_undisclosed_bucket_exclusion() -> None:
    rows = _build_synthetic_split("private_same", n_groups=20, buckets=["b01", "b02", "b03", "b04", "b05"])
    # System gets ~40% on 4 buckets, 100% on bucket b05 -> b05 must be excluded without naming "b05"!
    preds = _make_predictions(rows, "suspect", accuracy_level=0.45, boost_bucket="b05")
    by_id = {p["request_id"]: p for p in preds}
    recs = [evaluate_question_record(r, q, by_id.get(r["request_id"])) for r in rows for q in r["questions"]]

    filtered, report = detect_contamination_and_filter(public_dev_score=40.0, private_records=recs)
    assert report["flagged"] is True
    assert report["excluded_buckets_count"] == 1
    assert "b05" not in (report["note"] or "")
    assert all(r.bucket != "b05" for r in filtered)
