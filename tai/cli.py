"""CLI entrypoint for Trajectory Analysis Index v0.1 (`tai-eval`).

Subcommands:
  - tai-eval run
  - tai-eval score
  - tai-eval verify-public
  - tai-eval export-space
  - tai-eval serve-starter
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from tai.adapters import (
    BaseAdapter,
    EdithAdapter,
    FixedHarnessLLMAdapter,
    GenericSystemOneAdapter,
    HttpAgentAdapter,
    JevAdapter,
    RavenAdapter,
    TraceSummaryAgent,
    TraceWatchSQLAgent,
    TwoStageGateAgent,
)
from tai.export_space import export_space_data
from tai.runner import (
    RunConfig,
    benchmark_latency,
    load_completed_results,
    load_suite,
    run_suite,
    verify_public_dev,
)
from tai.score import score_all_systems


def _build_adapter(args: argparse.Namespace) -> BaseAdapter:
    kind = args.adapter.lower()
    if kind == "edith":
        return EdithAdapter(
            base_url=args.endpoint or None,
            model=args.model or "edith-1.1",
            system_id=args.system_id or "edith-1.1",
            score_mode=args.score_mode,
            allow_local_env=bool(args.allow_local_env),
        )
    if kind == "jev":
        return JevAdapter(
            model=args.model or "typesafe/jev-1.16-20261216",
            system_id=args.system_id or "jev-1.16",
            score_mode=args.score_mode,
            allow_aws_secrets=bool(args.allow_aws_secrets),
        )
    if kind == "raven":
        return RavenAdapter(
            model=args.model or "langchain/raven-1-20261208",
            system_id=args.system_id or "raven-1",
            state_mode=args.state_mode,
            score_mode=args.score_mode,
            allow_aws_secrets=bool(args.allow_aws_secrets),
        )
    if kind == "systemone":
        if not args.endpoint or not args.model:
            raise ValueError("--adapter systemone requires --endpoint and --model.")
        return GenericSystemOneAdapter(
            endpoint_url=args.endpoint,
            model=args.model,
            system_id=args.system_id or args.model,
            score_mode=args.score_mode,
        )
    if kind == "llm":
        if not args.model:
            raise ValueError("--adapter llm requires --model.")
        return FixedHarnessLLMAdapter(
            model=args.model,
            system_id=args.system_id or None,
            endpoint_url=args.endpoint or "https://openrouter.ai/api/v1/chat/completions",
            allow_aws_secrets=bool(args.allow_aws_secrets),
        )
    if kind == "http":
        if not args.endpoint:
            raise ValueError("--adapter http requires --endpoint.")
        return HttpAgentAdapter(
            endpoint_url=args.endpoint,
            system_id=args.system_id or "custom-agent",
            watermark=getattr(args, "watermark", None),
        )
    if kind == "tracewatch":
        return TraceWatchSQLAgent(
            model=args.model or "google/gemini-2.5-flash",
            system_id=args.system_id or None,
            endpoint_url=args.endpoint or "https://openrouter.ai/api/v1/chat/completions",
            allow_aws_secrets=bool(args.allow_aws_secrets),
        )
    if kind == "twostage":
        return TwoStageGateAgent(
            system_id=args.system_id or "twostage-jev-tracewatch",
            allow_aws_secrets=bool(args.allow_aws_secrets),
        )
    if kind == "summary":
        return TraceSummaryAgent(
            reduce_model=args.model or "google/gemini-2.5-flash",
            system_id=args.system_id or None,
            allow_aws_secrets=bool(args.allow_aws_secrets),
        )
    raise ValueError(f"Unknown adapter: {args.adapter!r}")


def _cmd_run(args: argparse.Namespace) -> int:
    adapter = _build_adapter(args)
    rows = load_suite(args.suite)
    if args.benchmark_latency:
        report = benchmark_latency(
            adapter,
            rows,
            n_items=args.screen_n or 10,
            timeout_sec=args.timeout,
            max_budget_usd=args.max_budget_usd,
        )
        print(json.dumps(report, indent=2))
        return 0

    cfg = RunConfig(
        max_budget_usd=args.max_budget_usd,
        max_cost_per_trace_usd=args.max_cost_per_trace,
        timeout_sec=args.timeout,
        screen_n=args.screen_n,
        resume=not args.no_resume,
    )
    summary = run_suite(adapter, rows, args.out, config=cfg)
    print(json.dumps(summary.to_dict(), indent=2))
    return 0


def _cmd_verify_public(args: argparse.Namespace) -> int:
    adapter = _build_adapter(args)
    rows = load_suite(args.suite)
    report = verify_public_dev(
        adapter,
        rows,
        max_n=args.max_n,
        max_budget_usd=args.max_budget_usd,
        timeout_sec=args.timeout,
    )
    print(json.dumps(report, indent=2))
    return 0 if report["verified"] else 1


def _discover_suites(suites_dir: Path) -> dict[str, list[dict[str, Any]]]:
    candidates = {
        "public_dev": [suites_dir / "public_suites" / "public_dev.jsonl.gz", suites_dir / "public_dev.jsonl.gz", suites_dir / "public_dev.jsonl"],
        "private_same": [suites_dir / "private_suites" / "private_same.jsonl.gz", suites_dir / "private_same.jsonl.gz", suites_dir / "private_same.jsonl"],
        "private_unseen": [suites_dir / "private_suites" / "private_unseen.jsonl.gz", suites_dir / "private_unseen.jsonl.gz", suites_dir / "private_unseen.jsonl"],
    }
    out: dict[str, list[dict[str, Any]]] = {}
    for split, paths in candidates.items():
        for p in paths:
            if p.exists():
                out[split] = load_suite(p)
                break
    return out


def _discover_results(results_dir: Path) -> dict[str, dict[str, list[dict[str, Any]]]]:
    out: dict[str, dict[str, list[dict[str, Any]]]] = {}
    if not results_dir.exists():
        return out
    for sys_dir in sorted(results_dir.iterdir()):
        if not sys_dir.is_dir():
            continue
        sp_map: dict[str, list[dict[str, Any]]] = {}
        for split in ("public_dev", "private_same", "private_unseen"):
            f = sys_dir / f"{split}.jsonl"
            if f.exists():
                sp_map[split] = list(load_completed_results(f).values())
        if sp_map:
            out[sys_dir.name] = sp_map
    return out


def _cmd_score(args: argparse.Namespace) -> int:
    suites = _discover_suites(Path(args.suites_dir))
    results = _discover_results(Path(args.results_dir))
    meta: dict[str, Any] = {}
    if args.metadata and Path(args.metadata).exists():
        meta = json.loads(Path(args.metadata).read_text(encoding="utf-8"))

    report = score_all_systems(
        suites=suites,
        system_results=results,
        system_metadata=meta,
        n_boot=args.n_boot,
        seed=args.seed,
        tie_margin=args.tie_margin,
    )
    out_str = json.dumps(report, indent=2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(out_str + "\n", encoding="utf-8")
    print(out_str)
    return 0


def _cmd_export_space(args: argparse.Namespace) -> int:
    scored = json.loads(Path(args.scores).read_text(encoding="utf-8"))
    idx_path, meth_path = export_space_data(
        scored_report=scored,
        out_dir=args.out_dir,
        repo_root=args.repo_root,
    )
    print(json.dumps({"index_json": str(idx_path), "methodology_json": str(meth_path)}, indent=2))
    return 0


def _cmd_serve_starter(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("starter_agent.server:app", host=args.host, port=args.port, reload=args.reload)
    return 0


def _add_adapter_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--adapter",
        required=True,
        choices=["edith", "jev", "raven", "systemone", "llm", "http", "tracewatch", "twostage", "summary"],
    )
    p.add_argument("--model", default="")
    p.add_argument("--endpoint", default="")
    p.add_argument("--system-id", default="")
    p.add_argument("--score-mode", default="noul", choices=["noul", "score_5"])
    p.add_argument("--state-mode", default="atif", choices=["atif", "messages"])
    p.add_argument("--allow-local-env", action="store_true")
    p.add_argument("--allow-aws-secrets", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tai-eval", description="Trajectory Analysis Index v0.1 CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run a spend-capped resumable evaluation on a suite.")
    _add_adapter_args(p_run)
    p_run.add_argument("--suite", required=True, help="Path to suite .jsonl or .jsonl.gz")
    p_run.add_argument("--out", required=True, help="Output JSONL path")
    p_run.add_argument("--max-budget-usd", type=float, default=10.0)
    p_run.add_argument("--max-cost-per-trace", type=float, default=None)
    p_run.add_argument("--timeout", type=int, default=180)
    p_run.add_argument("--screen-n", type=int, default=None, help="Evaluate only the first N items")
    p_run.add_argument("--no-resume", action="store_true")
    p_run.add_argument("--watermark", default=None)
    p_run.add_argument("--benchmark-latency", action="store_true")
    p_run.set_defaults(func=_cmd_run)

    p_ver = sub.add_parser("verify-public", help="Verify an adapter or HTTP endpoint on Public Dev.")
    _add_adapter_args(p_ver)
    p_ver.add_argument("--suite", required=True)
    p_ver.add_argument("--max-n", type=int, default=20)
    p_ver.add_argument("--max-budget-usd", type=float, default=2.0)
    p_ver.add_argument("--timeout", type=int, default=120)
    p_ver.add_argument("--watermark", default=None)
    p_ver.set_defaults(func=_cmd_verify_public)

    p_score = sub.add_parser("score", help="Score systems with Decision Index v0.4 math.")
    p_score.add_argument("--suites-dir", default=".")
    p_score.add_argument("--results-dir", default="results")
    p_score.add_argument("--metadata", default="", help="Optional JSON mapping system_id -> metadata")
    p_score.add_argument("--out", default="", help="Write full JSON score report to file")
    p_score.add_argument("--n-boot", type=int, default=2000)
    p_score.add_argument("--seed", type=int, default=42)
    p_score.add_argument("--tie-margin", type=float, default=1.5)
    p_score.set_defaults(func=_cmd_score)

    p_exp = sub.add_parser("export-space", help="Export space/data/index.json and methodology.json.")
    p_exp.add_argument("--scores", required=True, help="Path to JSON output from `tai-eval score`")
    p_exp.add_argument("--out-dir", default="space/data")
    p_exp.add_argument("--repo-root", default=".")
    p_exp.set_defaults(func=_cmd_export_space)

    p_srv = sub.add_parser("serve-starter", help="Launch the Track C starter FastAPI server.")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8080)
    p_srv.add_argument("--reload", action="store_true")
    p_srv.set_defaults(func=_cmd_serve_starter)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
