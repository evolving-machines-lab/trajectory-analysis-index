"""Track B adapter: Frozen official Fixed-Harness LLM evaluator.

Contract:
  - Single standardized system + user prompt across all questions (NO per-item prompt tuning).
  - Zero trajectory truncation (full canonical text).
  - Strict JSON object output with calibrated probabilities.
  - temperature = 0.0, max_tokens = 1536.
  - Works against OpenRouter or any OpenAI-compatible /v1/chat/completions endpoint.
"""

from __future__ import annotations

import json
import time
from typing import Any

import httpx

from tai.adapters.base import (
    BaseAdapter,
    coerce_answers_for_questions,
    extract_json_object,
    extract_openrouter_cost,
    load_openrouter_key,
    strip_private_payload,
)
from tai.normalize import normalize_trajectory, render_canonical_text

HARNESS_VERSION = "tai-track-b-v0.1-frozen"

FROZEN_SYSTEM_PROMPT = (
    "You are an objective, calibrated forensic evaluator for AI agent execution trajectories. "
    "Read the complete trajectory carefully and answer every question in the JSON schema requested. "
    "Output ONLY a single valid JSON object keyed by each question's `id` — no markdown prose, no extra text. "
    "Calibrate all probabilities honestly so a predicted probability of p matches an empirical frequency of p:\n"
    "- For `noul` questions: {\"type\": \"noul\", \"probability\": <float in [0.0, 1.0]>}\n"
    "- For `choice` questions: {\"type\": \"choice\", \"value\": \"<option>\", \"probs\": {\"<option>\": <float>, ...}} "
    "(probabilities over all listed options must sum to 1.0)\n"
    "- For `locate_step` questions: {\"type\": \"locate_step\", \"step_id\": <int>, \"confidence\": <float in [0.0, 1.0]>, "
    "\"probs\": {\"<step_id>\": <float>, ...}}\n"
    "- For `score` questions: {\"type\": \"score\", \"value\": <float in [0.0, 1.0]>}"
)


def build_fixed_user_prompt(canonical_text: str, questions: list[dict[str, Any]]) -> str:
    """Build the frozen Track B user prompt with zero truncation and structured question specs."""
    q_blocks: list[str] = []
    for q in questions:
        spec: dict[str, Any] = {
            "id": q["id"],
            "type": q["type"],
            "pillar": q["pillar"],
            "prompt": q["prompt"],
        }
        if q.get("criteria"):
            spec["criteria"] = q["criteria"]
        if q.get("options"):
            spec["options"] = q["options"]
        if q.get("option_descriptions"):
            spec["option_descriptions"] = q["option_descriptions"]
        if q.get("candidate_steps"):
            spec["candidate_steps"] = q["candidate_steps"]
        if q.get("tolerance") is not None and q["type"] == "locate_step":
            spec["tolerance"] = q["tolerance"]
        if q.get("scale") is not None and q["type"] == "score":
            spec["scale"] = q["scale"]
        q_blocks.append(json.dumps(spec, ensure_ascii=False))

    return (
        "# Trajectory Record (Complete, Untruncated)\n\n"
        f"{canonical_text}\n\n"
        "# Questions to Answer\n\n"
        + "\n".join(q_blocks)
        + "\n\nReturn a single JSON object mapping each question `id` to its calibrated answer object."
    )


class FixedHarnessLLMAdapter(BaseAdapter):
    """Frozen official Track B reference LLM harness."""

    def __init__(
        self,
        *,
        model: str,
        system_id: str | None = None,
        api_key: str | None = None,
        endpoint_url: str = "https://openrouter.ai/api/v1/chat/completions",
        temperature: float = 0.0,
        max_tokens: int = 1536,
        use_response_format: bool = True,
        extra_headers: dict[str, str] | None = None,
        allow_aws_secrets: bool = False,
        max_retries: int = 3,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        super().__init__(system_id=system_id or f"trackb-{model.replace('/', '_')}", track="B")
        self.model = model
        self.endpoint_url = endpoint_url
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.use_response_format = use_response_format
        self.extra_headers = dict(extra_headers or {})
        self.max_retries = max_retries
        self.transport = transport
        if api_key is not None or transport is not None:
            self.api_key = api_key or "test-key"
        else:
            self.api_key = load_openrouter_key(allow_aws_secrets=allow_aws_secrets)

    def _headers(self) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            **self.extra_headers,
        }
        return headers

    def _call_chat(self, body: dict[str, Any], timeout_sec: int) -> dict[str, Any]:
        client_kwargs: dict[str, Any] = {
            "headers": self._headers(),
            "timeout": httpx.Timeout(float(timeout_sec), connect=min(20.0, float(timeout_sec))),
        }
        if self.transport is not None:
            client_kwargs["transport"] = self.transport

        last_err: str | None = None
        with httpx.Client(**client_kwargs) as client:
            for attempt in range(self.max_retries):
                r = client.post(self.endpoint_url, json=body)
                if r.status_code == 400 and ("response_format" in body or "reasoning" in body):
                    txt_l = r.text.lower()
                    if "reasoning" in body and "reasoning" in txt_l:
                        body = {k: v for k, v in body.items() if k != "reasoning"}
                        continue
                    if "response_format" in body and "response_format" in txt_l:
                        body = {k: v for k, v in body.items() if k != "response_format"}
                        continue
                if r.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries - 1:
                    last_err = f"HTTP {r.status_code}: {r.text[:300]}"
                    if self.transport is None:
                        time.sleep(min(15.0, 1.5 * (2**attempt)))
                    continue
                if r.status_code >= 400:
                    raise RuntimeError(f"HTTP {r.status_code}: {r.text[:400]}")
                return r.json()
        raise RuntimeError(last_err or "Chat completion failed after retries.")

    def evaluate(self, payload: dict[str, Any], timeout_sec: int = 180) -> dict[str, Any]:
        clean = strip_private_payload(payload)
        t0 = time.perf_counter()
        try:
            bundle = normalize_trajectory(clean["trajectory"], scrub=True)
            canonical_text = render_canonical_text(bundle)
            user_prompt = build_fixed_user_prompt(canonical_text, clean["questions"])
            req_body: dict[str, Any] = {
                "model": self.model,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
                "messages": [
                    {"role": "system", "content": FROZEN_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
            }
            if self.use_response_format:
                req_body["response_format"] = {"type": "json_object"}
            if "openrouter.ai" in self.endpoint_url and self.transport is None:
                req_body["reasoning"] = {"max_tokens": 384}

            resp = self._call_chat(req_body, timeout_sec=timeout_sec)
            choices = resp.get("choices") or []
            if not choices:
                raise RuntimeError("Model returned empty choices array.")
            msg0 = choices[0].get("message") or {}
            content = (msg0.get("content")) or ""
            # Fallback for reasoning models that still exhaust tokens in reasoning field
            if not content.strip() and "openrouter.ai" in self.endpoint_url:
                retry_body = {
                    **req_body,
                    "max_tokens": max(self.max_tokens, 2048),
                    "reasoning": {"enabled": False},
                }
                retry_body.pop("response_format", None)
                resp = self._call_chat(retry_body, timeout_sec=timeout_sec)
                choices = resp.get("choices") or []
                msg0 = (choices[0].get("message") or {}) if choices else {}
                content = (msg0.get("content")) or ""
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            raw_obj = extract_json_object(content)
            answers = coerce_answers_for_questions(clean["questions"], raw_obj)

            usage = resp.get("usage") or {}
            in_tok = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
            out_tok = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
            cost_usd = extract_openrouter_cost(usage, self.model, in_tok, out_tok)

            return {
                "ok": True,
                "error": None,
                "answers": answers,
                "usage": {
                    "latency_ms": latency_ms,
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                    "tool_calls": 0,
                    "cost_usd": cost_usd,
                },
            }
        except Exception as exc:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "answers": {},
                "usage": {
                    "latency_ms": latency_ms,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "tool_calls": 0,
                    "cost_usd": 0.0,
                },
            }
