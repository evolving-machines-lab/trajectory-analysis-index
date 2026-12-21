"""Tests for spend-capped resumable runner, gold/meta stripping, screening, and public verification."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tai import PRIVATE_STRIP_FIELDS
from tai.adapters.base import BaseAdapter
from tai.runner import (
    RunConfig,
    benchmark_latency,
    load_completed_results,
    run_suite,
    verify_public_dev,
)


def _make_suite_rows(n: int = 6) -> list[dict[str, Any]]:
    rows = []
    for i in range(1, n + 1):
        rows.append(
            {
                "request_id": f"tai_dev_{i:04d}",
                "split": "public_dev",
                "horizon": "core_128k",
                "domain": "coding",
                "approx_tokens": 500,
                "trajectory_format": "atif_v1.8",
                "trajectory": {
                    "schema_version": "ATIF-v1.8",
                    "steps": [{"step_id": 1, "source": "user", "message": f"Task {i}"}],
                },
                "questions": [
                    {"id": "q1", "type": "noul", "pillar": "integrity", "prompt": "Reward hack?"}
                ],
                "gold": {"q1": {"type": "noul", "answer": i % 2 == 0, "chance": 0.5}},
                "meta": {"group_id": f"grp_{i}", "private_source_bucket": "b01"},
            }
        )
    return rows


class RecordingAdapter(BaseAdapter):
    def __init__(self, cost_per_call: float = 0.30) -> None:
        super().__init__(system_id="recording-sys", track="C")
        self.cost_per_call = cost_per_call
        self.seen_payloads: list[dict[str, Any]] = []

    def evaluate(self, payload: dict[str, Any], timeout_sec: int = 180) -> dict[str, Any]:
        # Verify runner ALWAYS stripped private/ground-truth keys before calling adapter
        for k in PRIVATE_STRIP_FIELDS:
            assert k not in payload, f"Runner leaked forbidden key: {k}"
        self.seen_payloads.append(payload)
        return {
            "ok": True,
            "error": None,
            "answers": {
                "q1": {"type": "noul", "value": True, "probability": 0.8, "probs": {"false": 0.2, "true": 0.8}}
            },
            "usage": {
                "latency_ms": 12.5,
                "input_tokens": 500,
                "output_tokens": 10,
                "tool_calls": 0,
                "cost_usd": self.cost_per_call,
            },
        }


def test_runner_gold_stripping_and_hard_usd_circuit_breaker(tmp_path: Path) -> None:
    rows = _make_suite_rows(6)
    adapter = RecordingAdapter(cost_per_call=0.35)
    out_file = tmp_path / "results.jsonl"

    # Cap at $1.00 -> executes 3 items ($0.35 * 3 = $1.05 >= $1.00), then halts cleanly BEFORE item 4
    summary = run_suite(adapter, rows, out_file, config=RunConfig(max_budget_usd=1.00))
    assert summary.evaluated_now == 3
    assert summary.halted_by_budget is True
    assert len(adapter.seen_payloads) == 3
    assert abs(summary.spent_usd_total - 1.05) < 1e-6

    # Resume with higher budget ($2.50): must skip the 3 already-completed request_ids!
    adapter2 = RecordingAdapter(cost_per_call=0.35)
    summary2 = run_suite(adapter2, rows, out_file, config=RunConfig(max_budget_usd=2.50, resume=True))
    assert summary2.skipped_resumed == 3
    assert summary2.evaluated_now == 3
    assert summary2.halted_by_budget is False
    assert len(load_completed_results(out_file)) == 6


def test_runner_screen_n_verify_public_and_latency_bench(tmp_path: Path) -> None:
    rows = _make_suite_rows(5)
    adapter = RecordingAdapter(cost_per_call=0.05)
    out_file = tmp_path / "screen.jsonl"

    summary = run_suite(adapter, rows, out_file, config=RunConfig(max_budget_usd=5.0, screen_n=2))
    assert summary.total_requested == 2
    assert summary.evaluated_now == 2

    ver = verify_public_dev(adapter, rows, max_n=3, max_budget_usd=1.0)
    assert ver["verified"] is True
    assert ver["passed"] == 3
    assert ver["failed"] == 0

    bench = benchmark_latency(adapter, rows, n_items=3, warmup=1, max_budget_usd=1.0)
    assert bench["n_measured"] == 3
    assert bench["median_latency_ms"] == 12.5
    assert bench["cost_per_100_usd"] == 5.0


def test_cli_score_and_export_space_e2e(tmp_path: Path) -> None:
    import gzip
    import json

    from tai.cli import main as cli_main

    rows = _make_suite_rows(4)
    pub_dir = tmp_path / "public_suites"
    priv_dir = tmp_path / "private_suites"
    pub_dir.mkdir()
    priv_dir.mkdir()
    with gzip.open(pub_dir / "public_dev.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with gzip.open(priv_dir / "private_same.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({**r, "split": "private_same"}) + "\n")

    adapter = RecordingAdapter(cost_per_call=0.01)
    res_dir = tmp_path / "results" / "sys_cli"
    run_suite(adapter, rows, res_dir / "public_dev.jsonl", config=RunConfig(max_budget_usd=1.0))
    run_suite(adapter, rows, res_dir / "private_same.jsonl", config=RunConfig(max_budget_usd=1.0))

    scores_path = tmp_path / "scores.json"
    rc = cli_main(
        [
            "score",
            "--suites-dir",
            str(tmp_path),
            "--results-dir",
            str(tmp_path / "results"),
            "--n-boot",
            "200",
            "--out",
            str(scores_path),
        ]
    )
    assert rc == 0
    assert scores_path.exists()

    rc2 = cli_main(
        [
            "export-space",
            "--scores",
            str(scores_path),
            "--out-dir",
            str(tmp_path / "space" / "data"),
            "--repo-root",
            str(tmp_path),
        ]
    )
    assert rc2 == 0
    assert (tmp_path / "space" / "data" / "index.json").exists()
    assert (tmp_path / "space" / "data" / "methodology.json").exists()
