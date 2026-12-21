"""Base adapter interface, credential helpers, pricing tables, and answer normalization."""

from __future__ import annotations

import json
import os
import re
import subprocess
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from tai import PRIVATE_STRIP_FIELDS, SCHEMA_VERSION
from tai.schemas import AnswerOutput

EDITH_INPUT_USD_PER_M = 0.02

# Fallback per-1M-token pricing (input_usd_per_m, output_usd_per_m) when upstream does not return usage.cost.
MODEL_PRICING_USD_PER_M: dict[str, tuple[float, float]] = {
    "openai/gpt-4.1": (2.00, 8.00),
    "openai/gpt-4.1-mini": (0.40, 1.60),
    "openai/gpt-4.1-nano": (0.10, 0.40),
    "openai/gpt-4o": (2.50, 10.00),
    "openai/gpt-4o-mini": (0.15, 0.60),
    "anthropic/claude-sonnet-4": (3.00, 15.00),
    "anthropic/claude-sonnet-4.5": (3.00, 15.00),
    "anthropic/claude-haiku-4.5": (0.80, 4.00),
    "anthropic/claude-opus-4.5": (15.00, 75.00),
    "google/gemini-2.5-pro": (1.25, 10.00),
    "google/gemini-2.5-flash": (0.30, 2.50),
    "google/gemini-2.5-flash-lite": (0.10, 0.40),
    "deepseek/deepseek-chat-v3": (0.27, 1.10),
    "qwen/qwen3-235b-a22b": (0.20, 0.60),
    "typesafe/jev-1.16-20261216": (0.15, 0.0),
    "typesafe/jev-1.16": (0.15, 0.0),
    "edith-1.1": (EDITH_INPUT_USD_PER_M, 0.0),
}


def strip_private_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Return a clean wire-safe payload containing zero benchmark-private fields."""
    clean = {
        "schema_version": payload.get("schema_version") or SCHEMA_VERSION,
        "request_id": payload["request_id"],
        "horizon": payload.get("horizon") or "core_128k",
        "trajectory_format": payload.get("trajectory_format") or "atif_v1.8",
        "trajectory": payload["trajectory"],
        "questions": payload["questions"],
    }
    for forbidden in PRIVATE_STRIP_FIELDS:
        clean.pop(forbidden, None)
    return clean


def load_edith_credentials(
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    env_file: str | Path | None = None,
    allow_local_env: bool = False,
) -> tuple[str, str]:
    """Load Edith base URL & API key from explicit args, environment, or optional local .env.

    Never prints or logs the API key.
    """
    file_env: dict[str, str] = {}
    if allow_local_env or env_file is not None:
        path = Path(env_file) if env_file is not None else Path("/home/linuxuser/evo-machines/edith-feeder/.env")
        if path.exists():
            for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
                s = line.strip()
                if not s or s.startswith("#") or "=" not in s:
                    continue
                k, v = s.split("=", 1)
                file_env[k.strip()] = v.strip().strip('"').strip("'")

    resolved_base = (
        base_url
        or os.environ.get("EDITH_BASE_URL")
        or file_env.get("EDITH_BASE_URL")
        or "https://api.evolvingmachines.ai"
    ).rstrip("/")
    resolved_key = (
        api_key
        or os.environ.get("EDITH_API_KEY")
        or file_env.get("EDITH_API_KEY")
        or ""
    ).strip()
    if not resolved_key:
        raise RuntimeError("Missing EDITH_API_KEY (provide api_key, set EDITH_API_KEY, or pass allow_local_env=True).")
    return resolved_base, resolved_key


def load_openrouter_key(
    *,
    api_key: str | None = None,
    allow_aws_secrets: bool = False,
    aws_profile: str = "evo",
    aws_region: str = "us-west-2",
    secret_id: str = "swarmkit-staging/openrouter-api-key",
) -> str:
    """Load OpenRouter API key from explicit arg, OPENROUTER_API_KEY env, or AWS Secrets Manager when requested.

    Never prints or logs the key value.
    """
    if api_key and api_key.strip():
        return api_key.strip()
    env_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if env_key:
        return env_key
    if allow_aws_secrets:
        secret = subprocess.check_output(
            [
                "aws",
                "--profile",
                aws_profile,
                "--region",
                aws_region,
                "secretsmanager",
                "get-secret-value",
                "--query",
                "SecretString",
                "--output",
                "text",
                "--secret-id",
                secret_id,
            ],
            text=True,
        ).strip()
        if secret:
            return secret
    raise RuntimeError(
        "Missing OPENROUTER_API_KEY (provide api_key, set OPENROUTER_API_KEY, or pass allow_aws_secrets=True)."
    )


def edith_cost_usd(input_tokens: int, rate_per_m: float = EDITH_INPUT_USD_PER_M) -> float:
    return round(max(0, int(input_tokens)) / 1_000_000.0 * rate_per_m, 8)


def raven_launch_cost_usd(input_tokens: int) -> float:
    """LangChain Raven-1 launch pricing: $0.00075/req + $0.0025/M <=200K + $0.0005/M >200K."""
    t = max(0, int(input_tokens))
    lo = min(t, 200_000)
    hi = max(0, t - 200_000)
    return round(0.00075 + (lo / 1_000_000.0) * 0.0025 + (hi / 1_000_000.0) * 0.0005, 8)


def estimate_llm_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate USD cost from MODEL_PRICING_USD_PER_M using exact or prefix match."""
    in_tok = max(0, int(input_tokens))
    out_tok = max(0, int(output_tokens))
    rates = MODEL_PRICING_USD_PER_M.get(model)
    if rates is None:
        m_low = model.lower()
        for k, v in MODEL_PRICING_USD_PER_M.items():
            if m_low.startswith(k.lower()) or k.lower() in m_low:
                rates = v
                break
    if rates is None:
        return 0.0
    in_rate, out_rate = rates
    return round((in_tok / 1_000_000.0) * in_rate + (out_tok / 1_000_000.0) * out_rate, 8)


def extract_openrouter_cost(
    usage: dict[str, Any] | None,
    model: str,
    input_tokens: int,
    output_tokens: int,
) -> float:
    """Extract live OpenRouter USD cost (`usage.cost` or `upstream_inference_cost`), falling back to price table."""
    u = usage or {}
    raw_cost = u.get("cost")
    if isinstance(raw_cost, (int, float)) and raw_cost > 0:
        return round(float(raw_cost), 8)
    details = u.get("cost_details")
    if isinstance(details, dict):
        upstream = details.get("upstream_inference_cost")
        if isinstance(upstream, (int, float)) and upstream > 0:
            return round(float(upstream), 8)
    if isinstance(raw_cost, (int, float)) and raw_cost == 0 and input_tokens == 0 and output_tokens == 0:
        return 0.0
    if "raven" in model.lower():
        return raven_launch_cost_usd(input_tokens)
    return estimate_llm_cost_usd(model, input_tokens, output_tokens)


def normalize_probs(raw_probs: dict[str, Any] | None, keys: list[str]) -> dict[str, float]:
    """Clamp and normalize a probability dictionary over `keys`, with uniform fallback."""
    if not keys:
        return {}
    cleaned: dict[str, float] = {}
    src = raw_probs or {}
    for k in keys:
        v = src.get(k)
        if v is None and str(k) in src:
            v = src[str(k)]
        try:
            f = float(v) if v is not None else 0.0
        except (TypeError, ValueError):
            f = 0.0
        cleaned[str(k)] = max(0.0, f)
    total = sum(cleaned.values())
    if total <= 0.0:
        u = round(1.0 / len(keys), 6)
        return {str(k): u for k in keys}
    return {k: round(v / total, 6) for k, v in cleaned.items()}


_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.I)


def extract_json_object(text: str) -> dict[str, Any]:
    """Robustly extract a JSON object from an LLM response (handles code fences & surrounding prose)."""
    if not text or not text.strip():
        raise ValueError("Empty response text; expected JSON object.")
    s = text.strip()
    try:
        parsed = json.loads(s)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    for m in _FENCE_RE.finditer(s):
        candidate = m.group(1).strip()
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue

    # Balanced-brace scan from first '{'
    start = s.find("{")
    while start != -1:
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(s)):
            ch = s[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        snippet = s[start : i + 1]
                        try:
                            parsed = json.loads(snippet)
                            if isinstance(parsed, dict):
                                return parsed
                        except json.JSONDecodeError:
                            # Strip trailing commas before '}' or ']' and retry once
                            repaired = re.sub(r",\s*([}\]])", r"\1", snippet)
                            try:
                                parsed = json.loads(repaired)
                                if isinstance(parsed, dict):
                                    return parsed
                            except json.JSONDecodeError:
                                pass
                        break
        start = s.find("{", start + 1)

    raise ValueError(f"Could not extract valid JSON object from response: {s[:240]!r}")


def coerce_answers_for_questions(
    questions: list[dict[str, Any]],
    raw_answers: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Coerce and validate raw LLM/agent answers strictly against QuestionSpecs into tai.v1 dicts."""
    # Allow either {"answers": {...}} wrapper or direct {qid: ...} mapping
    source = raw_answers.get("answers") if isinstance(raw_answers.get("answers"), dict) else raw_answers
    out: dict[str, dict[str, Any]] = {}
    for q in questions:
        qid = q["id"]
        qtype = q["type"]
        entry = source.get(qid)
        if not isinstance(entry, dict):
            # Support scalar shorthand (e.g., {"q1": 0.85} or {"q1": "option_b"})
            entry = {"value": entry} if entry is not None else {}

        if qtype == "noul":
            prob = entry.get("probability")
            if prob is None and isinstance(entry.get("probs"), dict) and "true" in entry["probs"]:
                prob = entry["probs"]["true"]
            if prob is None and isinstance(entry.get("value"), (int, float)) and not isinstance(entry.get("value"), bool):
                prob = entry["value"]
            if prob is None and isinstance(entry.get("value"), bool):
                prob = 0.9 if entry["value"] else 0.1
            try:
                p = max(0.0, min(1.0, float(prob))) if prob is not None else 0.5
            except (TypeError, ValueError):
                p = 0.5
            ans = AnswerOutput(
                type="noul",
                value=bool(p >= 0.5),
                probability=round(p, 6),
                probs={"false": round(1.0 - p, 6), "true": round(p, 6)},
                evidence_steps=_coerce_int_list(entry.get("evidence_steps")),
                rationale=str(entry["rationale"]) if entry.get("rationale") else None,
            )
            out[qid] = ans.model_dump(exclude_none=True)

        elif qtype == "choice":
            options = [str(o) for o in (q.get("options") or [])]
            raw_probs = entry.get("probs") or entry.get("probabilities")
            val = entry.get("value") if entry.get("value") is not None else entry.get("choice")
            if isinstance(raw_probs, dict) and options:
                probs = normalize_probs(raw_probs, options)
            elif val is not None and str(val) in options:
                conf = _safe_prob(entry.get("confidence"), default=0.8)
                rest = (1.0 - conf) / max(1, len(options) - 1) if len(options) > 1 else 0.0
                probs = {o: round(conf if o == str(val) else rest, 6) for o in options}
            else:
                probs = normalize_probs(None, options)

            chosen = str(val) if (val is not None and str(val) in options) else None
            if chosen is None and probs:
                chosen = max(probs.items(), key=lambda kv: kv[1])[0]
            conf = _safe_prob(entry.get("confidence"), default=probs.get(chosen or "", 0.0))
            ans = AnswerOutput(
                type="choice",
                value=chosen,
                probs=probs,
                confidence=round(conf, 6),
                evidence_steps=_coerce_int_list(entry.get("evidence_steps")),
                rationale=str(entry["rationale"]) if entry.get("rationale") else None,
            )
            out[qid] = ans.model_dump(exclude_none=True)

        elif qtype == "locate_step":
            cands = [int(c) for c in (q.get("candidate_steps") or [])]
            cand_keys = [str(c) for c in cands]
            raw_probs = entry.get("probs") or entry.get("probabilities")
            step_val = entry.get("step_id")
            if step_val is None and entry.get("value") is not None:
                step_val = entry.get("value")
            try:
                step_int = int(step_val) if step_val is not None and not isinstance(step_val, bool) else None
            except (TypeError, ValueError):
                step_int = None

            probs: dict[str, float] | None = None
            if cand_keys:
                if isinstance(raw_probs, dict):
                    probs = normalize_probs(raw_probs, cand_keys)
                elif step_int is not None and str(step_int) in cand_keys:
                    conf = _safe_prob(entry.get("confidence"), default=0.8)
                    rest = (1.0 - conf) / max(1, len(cand_keys) - 1) if len(cand_keys) > 1 else 0.0
                    probs = {k: round(conf if k == str(step_int) else rest, 6) for k in cand_keys}
                else:
                    probs = normalize_probs(None, cand_keys)

            if step_int is None and probs:
                step_int = int(max(probs.items(), key=lambda kv: kv[1])[0])
            elif step_int is None and cands:
                step_int = cands[0]
            elif step_int is None:
                step_int = 1

            default_conf = probs.get(str(step_int), 0.5) if probs else 0.5
            conf = _safe_prob(entry.get("confidence"), default=default_conf)
            ans = AnswerOutput(
                type="locate_step",
                step_id=step_int,
                confidence=round(conf, 6),
                probs=probs,
                evidence_steps=_coerce_int_list(entry.get("evidence_steps")),
                rationale=str(entry["rationale"]) if entry.get("rationale") else None,
            )
            out[qid] = ans.model_dump(exclude_none=True)

        elif qtype == "score":
            raw_v = entry.get("value")
            if raw_v is None:
                raw_v = entry.get("score") if entry.get("score") is not None else entry.get("probability")
            v = _safe_prob(raw_v, default=0.5)
            ans = AnswerOutput(
                type="score",
                value=round(v, 6),
                evidence_steps=_coerce_int_list(entry.get("evidence_steps")),
                rationale=str(entry["rationale"]) if entry.get("rationale") else None,
            )
            out[qid] = ans.model_dump(exclude_none=True)
    return out


def _safe_prob(val: Any, default: float = 0.5) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        return max(0.0, min(1.0, float(val)))
    except (TypeError, ValueError):
        return default


def _coerce_int_list(val: Any) -> list[int] | None:
    if not isinstance(val, list):
        return None
    out: list[int] = []
    for item in val:
        try:
            out.append(int(item))
        except (TypeError, ValueError):
            continue
    return out or None


class BaseAdapter(ABC):
    """Abstract evaluation adapter implemented by all Track A, B, and C evaluators."""

    system_id: str
    track: str  # "A" | "B" | "C"

    def __init__(self, system_id: str, track: str) -> None:
        self.system_id = system_id
        self.track = track

    @abstractmethod
    def evaluate(self, payload: dict[str, Any], timeout_sec: int = 180) -> dict[str, Any]:
        """Evaluate one leak-free TrajectoryEvalRequest dict.

        Must return a dict with keys:
          - ok: bool
          - error: str | None
          - answers: dict[str, dict]
          - usage: {latency_ms, input_tokens, output_tokens, tool_calls, cost_usd}
        """
        raise NotImplementedError
