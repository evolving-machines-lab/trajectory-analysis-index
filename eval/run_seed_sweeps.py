#!/usr/bin/env python3
"""Resumable, spend-capped parallel seed evaluation runner for TAI v0.1.

Strictly enforces:
- Zero private leakage into adapter payloads (strips gold/meta/split/domain/approx_tokens).
- Per-system hard USD circuit breaker checked under lock BEFORE every request.
- Full resumability (skips already-succeeded request_ids; optionally retries prior errors).
- Zero OAuth `dario` calls (uses Edith API + OpenRouter API + local starter_agent HTTP only).
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tai.adapters.base import BaseAdapter, load_edith_credentials, load_openrouter_key, strip_private_payload
from tai.adapters.track_a import EdithAdapter, JevAdapter, RavenAdapter
from tai.adapters.track_b import FixedHarnessLLMAdapter
from tai.adapters.track_c import (
    HttpAgentAdapter,
    TraceSummaryAgent,
    TraceWatchSQLAgent,
    TwoStageGateAgent,
)
from tai.runner import benchmark_latency

SPLITS: dict[str, Path] = {
    "public_dev": ROOT / "public_suites" / "public_dev.jsonl.gz",
    "private_same": ROOT / "private_suites" / "private_same.jsonl.gz",
    "private_unseen": ROOT / "private_suites" / "private_unseen.jsonl.gz",
}


def load_suite(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_existing_results(path: Path, *, retry_errors: bool = False) -> tuple[dict[str, dict[str, Any]], float]:
    existing: dict[str, dict[str, Any]] = {}
    spent = 0.0
    if not path.exists():
        return existing, spent
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            rid = rec.get("request_id")
            spent += float((rec.get("usage") or {}).get("cost_usd") or 0.0)
            if rid:
                if retry_errors and not rec.get("ok"):
                    continue
                existing[rid] = rec
    return existing, spent


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def make_adapter(
    system_id: str,
    meta: dict[str, Any],
    *,
    edith_creds: tuple[str, str] | None,
    or_key: str | None,
    starter_url: str | None = None,
) -> BaseAdapter:
    if system_id == "edith-1.1":
        assert edith_creds is not None
        return EdithAdapter(base_url=edith_creds[0], api_key=edith_creds[1], system_id=system_id)
    if system_id == "typesafe-jev-1.16":
        assert or_key is not None
        return JevAdapter(api_key=or_key, system_id=system_id)
    if system_id == "langchain-raven-1":
        assert or_key is not None
        return RavenAdapter(api_key=or_key, system_id=system_id)
    if meta["track"] == "B":
        assert or_key is not None
        return FixedHarnessLLMAdapter(
            model=meta["model"],
            system_id=system_id,
            api_key=or_key,
            max_tokens=1536,
        )
    if system_id == "tracewatch-sql-haiku":
        assert or_key is not None
        return TraceWatchSQLAgent(
            model="anthropic/claude-haiku-5.5",
            system_id=system_id,
            api_key=or_key,
            max_turns=4,
            max_tokens=1536,
        )
    if system_id == "two-stage-jev-tracewatch":
        assert or_key is not None
        return TwoStageGateAgent(
            stage1_adapter=JevAdapter(api_key=or_key, system_id="typesafe-jev-1.16"),
            stage2_adapter=TraceWatchSQLAgent(
                model="anthropic/claude-haiku-5.5",
                system_id="tracewatch-sql-haiku",
                api_key=or_key,
                max_turns=4,
                max_tokens=1536,
            ),
            system_id=system_id,
            risk_threshold=0.25,
            choice_conf_threshold=0.72,
            score_uncertainty_band=(0.22, 0.78),
        )
    if system_id == "trace-summary-deepseek":
        assert or_key is not None
        return TraceSummaryAgent(
            map_model="deepseek/deepseek-v4.1-flash-1214",
            reduce_model="anthropic/claude-haiku-5.5",
            system_id=system_id,
            api_key=or_key,
            chunk_chars=18000,
        )
    if system_id == "starter-agent-heuristic":
        assert starter_url is not None
        return HttpAgentAdapter(endpoint_url=starter_url, system_id=system_id, watermark="tai-v01-starter")
    raise ValueError(f"Unknown system_id: {system_id}")


def run_system_across_splits(
    system_id: str,
    meta: dict[str, Any],
    adapter: BaseAdapter,
    *,
    splits: list[str],
    retry_errors: bool = False,
    timeout_sec: int = 90,
) -> dict[str, Any]:
    out_dir = ROOT / "results" / system_id
    out_dir.mkdir(parents=True, exist_ok=True)
    budget_cap = float(meta["budget_usd"])
    concurrency = int(meta.get("concurrency", 4))

    # Count existing spend across all splits for this system
    total_spent = 0.0
    existing_by_split: dict[str, dict[str, dict[str, Any]]] = {}
    for sp in splits:
        ex, sp_spent = load_existing_results(out_dir / f"{sp}.jsonl", retry_errors=retry_errors)
        existing_by_split[sp] = ex
        total_spent += sp_spent

    lock = threading.Lock()
    halted = False
    summary: dict[str, Any] = {"system_id": system_id, "budget_cap": budget_cap, "splits": {}}
    t_sys = time.monotonic()

    for sp in splits:
        rows = load_suite(SPLITS[sp])
        out_path = out_dir / f"{sp}.jsonl"
        done_map = existing_by_split[sp]
        todo = [r for r in rows if r["request_id"] not in done_map]
        ok_count = sum(1 for v in done_map.values() if v.get("ok"))
        err_count = sum(1 for v in done_map.values() if not v.get("ok"))
        print(
            f"[{system_id}] split={sp}: total={len(rows)} cached={len(done_map)} todo={len(todo)} "
            f"spent=${total_spent:.4f}/${budget_cap:.2f} conc={concurrency}",
            flush=True,
        )
        if not todo:
            summary["splits"][sp] = {"total": len(rows), "ok": ok_count, "err": err_count}
            continue

        # Rewrite file cleanly if retrying errors so duplicate failed rows don't pile up
        if retry_errors and out_path.exists():
            with open(out_path, "w", encoding="utf-8") as fw:
                for rec in done_map.values():
                    fw.write(json.dumps(rec, ensure_ascii=False) + "\n")

        completed_now = 0

        def worker(row: dict[str, Any]) -> dict[str, Any] | None:
            nonlocal total_spent, halted
            with lock:
                if halted or total_spent >= budget_cap:
                    halted = True
                    return None
            clean_wire = strip_private_payload(
                {
                    "request_id": row["request_id"],
                    "schema_version": "tai.v1",
                    "trajectory_format": row.get("trajectory_format", "atif_v1.8"),
                    "horizon": row.get("horizon", "core_128k"),
                    "trajectory": row["trajectory"],
                    "questions": row["questions"],
                    "limits": {"timeout_sec": timeout_sec},
                }
            )
            res = adapter.evaluate(clean_wire, timeout_sec=timeout_sec)
            rec = {
                "request_id": row["request_id"],
                "system_id": system_id,
                "track": meta["track"],
                "ok": bool(res.get("ok")),
                "error": res.get("error"),
                "answers": res.get("answers") or {},
                "usage": res.get("usage") or {
                    "latency_ms": 0.0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "tool_calls": 0,
                    "cost_usd": 0.0,
                },
            }
            c = float(rec["usage"].get("cost_usd") or 0.0)
            with lock:
                total_spent += c
                if total_spent >= budget_cap:
                    halted = True
            return rec

        with open(out_path, "a", encoding="utf-8") as fa:
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                futs = [pool.submit(worker, row) for row in todo]
                for fut in as_completed(futs):
                    rec = fut.result()
                    if rec is None:
                        continue
                    fa.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fa.flush()
                    completed_now += 1
                    if rec["ok"]:
                        ok_count += 1
                    else:
                        err_count += 1
                    if completed_now % 40 == 0 or completed_now == len(todo):
                        print(
                            f"  [{system_id}/{sp}] +{completed_now}/{len(todo)} ok={ok_count} err={err_count} "
                            f"spent=${total_spent:.4f}/${budget_cap:.2f} elapsed={time.monotonic()-t_sys:.0f}s",
                            flush=True,
                        )
        summary["splits"][sp] = {"total": len(rows), "ok": ok_count, "err": err_count, "halted": halted}
        if halted:
            print(f"  [{system_id}] HARD BUDGET CAP REACHED (${total_spent:.4f} >= ${budget_cap:.2f}), stopping cleanly.", flush=True)
            break

    summary["spent_usd"] = round(total_spent, 6)
    summary["elapsed_s"] = round(time.monotonic() - t_sys, 1)
    print(f"[{system_id}] DONE spent=${total_spent:.4f} elapsed={summary['elapsed_s']}s splits={summary['splits']}", flush=True)
    return summary


def run_latency_bench(registry: dict[str, Any], edith_creds: tuple[str, str], or_key: str) -> None:
    """Dedicated single-process latency pass (5 warmup + 40 timed stratified traces) for Track A."""
    rows = load_suite(SPLITS["public_dev"])
    # Sort by token length and pick 45 evenly spaced rows
    rows_sorted = sorted(rows, key=lambda r: int(r.get("approx_tokens") or 0))
    step = max(1, len(rows_sorted) // 45)
    sample = rows_sorted[::step][:45]
    out: dict[str, Any] = {}
    for sid in ["edith-1.1", "typesafe-jev-1.16", "langchain-raven-1"]:
        ad = make_adapter(sid, registry[sid], edith_creds=edith_creds, or_key=or_key)
        res = benchmark_latency(ad, sample, n_items=40, warmup=5, timeout_sec=60, max_budget_usd=0.5)
        out[sid] = res
        print(f"[latency] {sid}: {res}", flush=True)
    p = ROOT / "results" / "track_a_latency.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=["track_a", "track_b_1", "track_b_2", "track_c", "latency", "all"], required=True)
    ap.add_argument("--systems", nargs="*", help="Optional specific system_ids override")
    ap.add_argument("--splits", nargs="*", default=["public_dev", "private_same", "private_unseen"])
    ap.add_argument("--retry-errors", action="store_true")
    args = ap.parse_args()

    registry: dict[str, Any] = json.loads((ROOT / "eval" / "seed_registry.json").read_text(encoding="utf-8"))
    edith_creds = load_edith_credentials(allow_local_env=True)
    or_key = load_openrouter_key(allow_aws_secrets=True)

    if args.group == "latency":
        run_latency_bench(registry, edith_creds, or_key)
        return

    if args.systems:
        target_ids = args.systems
    elif args.group == "all":
        target_ids = list(registry.keys())
    else:
        target_ids = [sid for sid, m in registry.items() if m.get("group") == args.group]

    starter_proc = None
    starter_url = None
    if "starter-agent-heuristic" in target_ids:
        port = _free_port()
        starter_url = f"http://127.0.0.1:{port}/v1/trajectory-eval"
        env = dict(os.environ)
        env["STARTER_AGENT_MODE"] = "heuristic"
        env["PYTHONPATH"] = str(ROOT)
        starter_proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "starter_agent.server:app", "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
            cwd=str(ROOT),
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        time.sleep(2.0)

    try:
        all_summaries = []
        for sid in target_ids:
            meta = registry[sid]
            ad = make_adapter(sid, meta, edith_creds=edith_creds, or_key=or_key, starter_url=starter_url)
            s = run_system_across_splits(
                sid,
                meta,
                ad,
                splits=args.splits,
                retry_errors=args.retry_errors,
                timeout_sec=110 if meta["track"] == "C" else 75,
            )
            all_summaries.append(s)
        total_spend = sum(s["spent_usd"] for s in all_summaries)
        print(f"\n=== GROUP {args.group} COMPLETE | TOTAL SPENT: ${total_spend:.4f} ===", flush=True)
    finally:
        if starter_proc is not None:
            starter_proc.terminate()
            starter_proc.wait(timeout=5)


if __name__ == "__main__":
    main()
