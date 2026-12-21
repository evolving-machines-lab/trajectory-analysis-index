"""Spend-capped, resumable, leak-proof evaluation runner for TAI v0.1."""

from __future__ import annotations

import gzip
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from tai import PRIVATE_STRIP_FIELDS, SCHEMA_VERSION
from tai.adapters.base import BaseAdapter, strip_private_payload
from tai.schemas import ResultRow, TrajectoryEvalRequest, TrajectoryEvalResponse


def strip_private_fields(row: dict[str, Any]) -> dict[str, Any]:
    """Strip gold, meta, split, domain, approx_tokens and validate clean wire request."""
    clean = strip_private_payload(row)
    # Structural guarantee via Pydantic TrajectoryEvalRequest
    validated = TrajectoryEvalRequest.model_validate(clean)
    dumped = validated.model_dump(mode="json")
    for forbidden in PRIVATE_STRIP_FIELDS:
        assert forbidden not in dumped, f"Leaked forbidden field: {forbidden}"
    return dumped


def load_suite(path: str | Path) -> list[dict[str, Any]]:
    """Load a `.jsonl` or `.jsonl.gz` suite file into a list of dicts."""
    p = Path(path)
    opener = gzip.open if p.suffix == ".gz" else open
    rows: list[dict[str, Any]] = []
    with opener(p, "rt", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            rows.append(json.loads(s))
    return rows


def load_completed_results(out_path: str | Path) -> dict[str, dict[str, Any]]:
    """Load existing JSONL ResultRows keyed by request_id for resumable execution."""
    p = Path(out_path)
    if not p.exists():
        return {}
    done: dict[str, dict[str, Any]] = {}
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
                rid = rec.get("request_id")
                if isinstance(rid, str) and rid:
                    done[rid] = rec
            except json.JSONDecodeError:
                continue
    return done


@dataclass
class RunConfig:
    """Execution limits and controls for `run_suite`."""

    max_budget_usd: float = 10.0
    max_cost_per_trace_usd: float | None = None
    timeout_sec: int = 180
    screen_n: int | None = None
    resume: bool = True
    include_existing_spend_in_budget: bool = True


@dataclass
class RunSummary:
    """Summary returned after a suite evaluation run."""

    system_id: str
    track: str
    out_path: str
    total_requested: int
    skipped_resumed: int
    evaluated_now: int
    ok_count: int
    error_count: int
    spent_usd_total: float
    spent_usd_this_run: float
    halted_by_budget: bool = False
    halted_by_trace_cost: bool = False
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_suite(
    adapter: BaseAdapter,
    suite_rows: list[dict[str, Any]],
    out_path: str | Path,
    config: RunConfig | None = None,
) -> RunSummary:
    """Run `adapter` across `suite_rows` with hard USD circuit breaker and resumable JSONL output.

    ALWAYS strips `gold`, `meta`, `split`, `domain`, and `approx_tokens` before calling `adapter.evaluate`.
    """
    cfg = config or RunConfig()
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    target_rows = suite_rows[: cfg.screen_n] if (cfg.screen_n is not None and cfg.screen_n > 0) else list(suite_rows)
    existing = load_completed_results(out_file) if cfg.resume else {}

    existing_spend = sum(float((r.get("usage") or {}).get("cost_usd") or 0.0) for r in existing.values())
    spent_total = existing_spend if cfg.include_existing_spend_in_budget else 0.0
    spent_this_run = 0.0
    skipped = 0
    evaluated = 0
    ok_count = sum(1 for r in existing.values() if r.get("ok"))
    err_count = sum(1 for r in existing.values() if not r.get("ok"))
    halted_by_budget = False
    halted_by_trace_cost = False
    warnings: list[str] = []

    mode = "a" if (cfg.resume and out_file.exists()) else "w"
    with out_file.open(mode, encoding="utf-8") as fh:
        for row in target_rows:
            rid = str(row["request_id"])
            if cfg.resume and rid in existing:
                skipped += 1
                continue

            # Hard USD circuit breaker checked BEFORE every single request
            if spent_total >= cfg.max_budget_usd:
                halted_by_budget = True
                warnings.append(
                    f"Hard USD circuit breaker triggered before request {rid}: "
                    f"spent ${spent_total:.6f} >= cap ${cfg.max_budget_usd:.6f}."
                )
                break

            wire_payload = strip_private_fields(row)
            t0 = time.perf_counter()
            res = adapter.evaluate(wire_payload, timeout_sec=cfg.timeout_sec)
            wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            usage_raw = dict(res.get("usage") or {})
            if not usage_raw.get("latency_ms"):
                usage_raw["latency_ms"] = wall_ms
            trace_cost = float(usage_raw.get("cost_usd") or 0.0)

            spent_this_run += trace_cost
            spent_total += trace_cost
            evaluated += 1

            ok_flag = bool(res.get("ok"))
            error_msg = res.get("error")
            if cfg.max_cost_per_trace_usd is not None and trace_cost > cfg.max_cost_per_trace_usd:
                warnings.append(
                    f"Request {rid} cost ${trace_cost:.6f} exceeded max_cost_per_trace_usd "
                    f"(${cfg.max_cost_per_trace_usd:.6f})."
                )
                halted_by_trace_cost = True

            record = ResultRow(
                request_id=rid,
                system_id=adapter.system_id,
                track=adapter.track,  # type: ignore[arg-type]
                ok=ok_flag,
                error=str(error_msg) if error_msg else None,
                answers=res.get("answers") or {},
                usage=usage_raw,
            )
            fh.write(record.model_dump_json() + "\n")
            fh.flush()

            if ok_flag:
                ok_count += 1
            else:
                err_count += 1

            if halted_by_trace_cost:
                break

    return RunSummary(
        system_id=adapter.system_id,
        track=adapter.track,
        out_path=str(out_file),
        total_requested=len(target_rows),
        skipped_resumed=skipped,
        evaluated_now=evaluated,
        ok_count=ok_count,
        error_count=err_count,
        spent_usd_total=round(spent_total, 8),
        spent_usd_this_run=round(spent_this_run, 8),
        halted_by_budget=halted_by_budget,
        halted_by_trace_cost=halted_by_trace_cost,
        warnings=warnings,
    )


def verify_public_dev(
    adapter: BaseAdapter,
    suite_rows: list[dict[str, Any]],
    *,
    max_n: int | None = 20,
    max_budget_usd: float = 2.0,
    timeout_sec: int = 120,
) -> dict[str, Any]:
    """Run public-dev schema, coverage, calibration-bounds, and spend verification without writing gold."""
    rows = suite_rows[:max_n] if (max_n is not None and max_n > 0) else list(suite_rows)
    spent = 0.0
    passed = 0
    failed = 0
    schema_errors: list[str] = []
    latencies: list[float] = []
    halted_by_budget = False

    for row in rows:
        if spent >= max_budget_usd:
            halted_by_budget = True
            break
        wire = strip_private_fields(row)
        res = adapter.evaluate(wire, timeout_sec=timeout_sec)
        usage = res.get("usage") or {}
        spent += float(usage.get("cost_usd") or 0.0)
        latencies.append(float(usage.get("latency_ms") or 0.0))

        if not res.get("ok"):
            failed += 1
            schema_errors.append(f"{wire['request_id']}: adapter returned error={res.get('error')}")
            continue

        try:
            validated = TrajectoryEvalResponse.model_validate(
                {
                    "schema_version": SCHEMA_VERSION,
                    "request_id": wire["request_id"],
                    "system_id": adapter.system_id,
                    "answers": res.get("answers") or {},
                    "usage": usage,
                }
            )
            missing_qs = [q["id"] for q in wire["questions"] if q["id"] not in validated.answers]
            if missing_qs:
                failed += 1
                schema_errors.append(f"{wire['request_id']}: missing answers for {missing_qs}")
            else:
                passed += 1
        except Exception as exc:
            failed += 1
            schema_errors.append(f"{wire['request_id']}: schema validation failed: {exc}")

    return {
        "verified": failed == 0 and passed > 0 and not halted_by_budget,
        "system_id": adapter.system_id,
        "track": adapter.track,
        "checked": passed + failed,
        "passed": passed,
        "failed": failed,
        "halted_by_budget": halted_by_budget,
        "spent_usd": round(spent, 8),
        "median_latency_ms": round(float(np.median(latencies)), 2) if latencies else 0.0,
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2) if latencies else 0.0,
        "errors": schema_errors[:25],
    }


def benchmark_latency(
    adapter: BaseAdapter,
    suite_rows: list[dict[str, Any]],
    *,
    n_items: int = 10,
    warmup: int = 1,
    timeout_sec: int = 120,
    max_budget_usd: float = 2.0,
) -> dict[str, Any]:
    """Dedicated latency micro-benchmark mode with optional warmup and USD cap."""
    if not suite_rows:
        raise ValueError("suite_rows must be non-empty for latency benchmark.")

    spent = 0.0
    for i in range(min(warmup, len(suite_rows))):
        if spent >= max_budget_usd:
            break
        res = adapter.evaluate(strip_private_fields(suite_rows[i]), timeout_sec=timeout_sec)
        spent += float((res.get("usage") or {}).get("cost_usd") or 0.0)

    latencies: list[float] = []
    tokens: list[int] = []
    costs: list[float] = []
    ok_n = 0
    target = suite_rows[: min(n_items, len(suite_rows))]
    for row in target:
        if spent >= max_budget_usd:
            break
        t0 = time.perf_counter()
        res = adapter.evaluate(strip_private_fields(row), timeout_sec=timeout_sec)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        u = res.get("usage") or {}
        lat = float(u.get("latency_ms") or wall_ms)
        c = float(u.get("cost_usd") or 0.0)
        spent += c
        latencies.append(lat)
        tokens.append(int(u.get("input_tokens") or 0) + int(u.get("output_tokens") or 0))
        costs.append(c)
        if res.get("ok"):
            ok_n += 1

    arr = np.asarray(latencies, dtype=float) if latencies else np.asarray([0.0])
    return {
        "system_id": adapter.system_id,
        "track": adapter.track,
        "n_measured": len(latencies),
        "ok_count": ok_n,
        "min_latency_ms": round(float(np.min(arr)), 2),
        "median_latency_ms": round(float(np.median(arr)), 2),
        "p95_latency_ms": round(float(np.percentile(arr, 95)), 2),
        "max_latency_ms": round(float(np.max(arr)), 2),
        "mean_tokens": round(float(np.mean(tokens)), 1) if tokens else 0.0,
        "cost_per_100_usd": round(float(np.mean(costs)) * 100.0, 6) if costs else 0.0,
        "spent_usd": round(spent, 8),
    }
