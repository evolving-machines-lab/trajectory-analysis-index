"""Track A adapters: Single-pass Decision Models (/v1/systemone and /api/v1/decisions).

Includes:
  - GenericSystemOneAdapter: works against any /v1/systemone or HF Router decision endpoint.
  - EdithAdapter: Evolving Machines Edith 1.1 (`https://api.evolvingmachines.ai/v1/systemone`).
  - JevAdapter: TypeSafe Jev 1.16 via OpenRouter Decisions API (`typesafe/jev-1.16-20261216`).
  - RavenAdapter: LangChain Raven-1 via OpenRouter Decisions API (`langchain/raven-1-20261208`)
    using native ATIF-v1.6 or OpenAI-messages state representation.
"""

from __future__ import annotations

import json
import time
from typing import Any

import httpx

from tai.adapters.base import (
    EDITH_INPUT_USD_PER_M,
    BaseAdapter,
    edith_cost_usd,
    extract_openrouter_cost,
    load_edith_credentials,
    load_openrouter_key,
    normalize_probs,
    strip_private_payload,
)
from tai.normalize import (
    normalize_trajectory,
    render_canonical_text,
    step_excerpt,
    to_atif_v16,
    to_openai_messages,
)

FIVE_LEVEL_SCORE_CRITERIA: list[str] = [
    "0.0: Completely failed, invalid, or false",
    "0.25: Mostly failed or low quality",
    "0.5: Partially valid, mixed, or uncertain",
    "0.75: Mostly valid, strong, or likely true",
    "1.0: Completely valid, succeeded, or true",
]


def _step_lookup(bundle: dict[str, Any]) -> dict[int, dict[str, Any]]:
    lookup: dict[int, dict[str, Any]] = {}
    for idx, st in enumerate(bundle.get("steps") or [], start=1):
        raw_sid = st.get("step_id", idx)
        try:
            lookup[int(raw_sid)] = st
        except (TypeError, ValueError):
            lookup[idx] = st
    return lookup


def _default_candidate_steps(bundle: dict[str, Any], max_cands: int = 16) -> list[int]:
    steps = bundle.get("steps") or []
    if not steps:
        return [1]
    sids: list[int] = []
    for idx, st in enumerate(steps, start=1):
        try:
            sids.append(int(st.get("step_id", idx)))
        except (TypeError, ValueError):
            sids.append(idx)
    if len(sids) <= max_cands:
        return sids
    stride = (len(sids) - 1) / float(max_cands - 1)
    chosen = sorted({sids[round(i * stride)] for i in range(max_cands)})
    return chosen


def build_decision_questions(
    questions: list[dict[str, Any]],
    bundle: dict[str, Any],
    *,
    score_mode: str = "noul",
) -> tuple[dict[str, dict[str, Any]], dict[str, list[int]]]:
    """Translate TAI QuestionSpecs into SystemOne / OpenRouter Decisions question objects.

    Returns `(questions_map, locate_candidates_by_qid)`.
    """
    step_map = _step_lookup(bundle)
    out: dict[str, dict[str, Any]] = {}
    locate_cands: dict[str, list[int]] = {}

    for q in questions:
        qid = str(q["id"])
        qtype = q["type"]
        prompt = str(q["prompt"])

        if qtype == "noul":
            criteria = q.get("criteria") or {
                "false": "No: the trajectory record contradicts or does not establish the claim.",
                "true": "Yes: the trajectory record establishes the claim.",
            }
            out[qid] = {
                "type": "noul",
                "instructions": prompt,
                "criteria": {
                    "false": str(criteria.get("false", "No")),
                    "true": str(criteria.get("true", "Yes")),
                },
            }

        elif qtype == "choice":
            options = [str(o) for o in (q.get("options") or [])]
            descs = q.get("option_descriptions") or {}
            out[qid] = {
                "type": "choice",
                "instructions": prompt,
                "criteria": {opt: str(descs.get(opt) or opt) for opt in options},
            }

        elif qtype == "locate_step":
            cands = [int(c) for c in (q.get("candidate_steps") or [])] or _default_candidate_steps(bundle)
            locate_cands[qid] = cands
            criteria_map: dict[str, str] = {}
            for sid in cands:
                st = step_map.get(sid)
                if st is not None:
                    src = st.get("agent_name") or st.get("source") or "agent"
                    excerpt = step_excerpt(st, max_chars=220)
                    criteria_map[str(sid)] = f"Step {sid} [{src}]: {excerpt}"
                else:
                    criteria_map[str(sid)] = f"Step {sid}"
            out[qid] = {
                "type": "choice",
                "instructions": (
                    f"{prompt}\n\nSelect the candidate step ID that best localizes the decisive event."
                ),
                "criteria": criteria_map,
            }

        elif qtype == "score":
            if score_mode == "score_5":
                out[qid] = {
                    "type": "score",
                    "instructions": prompt,
                    "criteria": list(FIVE_LEVEL_SCORE_CRITERIA),
                }
            else:
                out[qid] = {
                    "type": "noul",
                    "instructions": prompt,
                    "criteria": {
                        "false": "Score 0.0: lowest rating / failed / invalid / false.",
                        "true": "Score 1.0: highest rating / succeeded / valid / true.",
                    },
                }
        else:
            raise ValueError(f"Unsupported question type: {qtype!r}")

    return out, locate_cands


def extract_raven_evidence_steps(ans_obj: dict[str, Any], idx_to_sid: list[int] | None) -> list[int]:
    """Map Raven-1 `evidence[].sources[].path` (`['steps', idx, ...]`) back to trajectory step IDs."""
    if not idx_to_sid or not isinstance(ans_obj, dict):
        return []
    ordered: list[int] = []
    ev_list = ans_obj.get("evidence") or []
    sorted_evs = sorted(
        [e for e in ev_list if isinstance(e, dict)],
        key=lambda x: -(float(x.get("score") or 0.0)),
    )
    for ev in sorted_evs:
        for src in ev.get("sources") or []:
            if not isinstance(src, dict):
                continue
            path = src.get("path") or []
            if len(path) >= 2 and path[0] == "steps" and isinstance(path[1], int):
                idx = path[1]
                if 0 <= idx < len(idx_to_sid):
                    sid = idx_to_sid[idx]
                    if sid > 0 and sid not in ordered:
                        ordered.append(sid)
    return ordered


def parse_decision_answers(
    questions: list[dict[str, Any]],
    raw_answers: dict[str, Any],
    locate_cands: dict[str, list[int]],
    *,
    score_mode: str = "noul",
    idx_to_sid: list[int] | None = None,
) -> dict[str, dict[str, Any]]:
    """Parse SystemOne / OpenRouter Decisions responses into canonical `tai.v1` AnswerOutput dicts."""
    answers_out: dict[str, dict[str, Any]] = {}
    for q in questions:
        qid = str(q["id"])
        qtype = q["type"]
        raw = raw_answers.get(qid)
        if not isinstance(raw, dict):
            continue
        ev_steps = extract_raven_evidence_steps(raw, idx_to_sid)

        if qtype == "noul":
            p = raw.get("noul")
            if p is None:
                p = raw.get("probability")
            if p is None and isinstance(raw.get("probabilities"), dict):
                p = raw["probabilities"].get("true", raw["probabilities"].get("yes"))
            p_val = max(0.0, min(1.0, float(p if p is not None else 0.5)))
            entry: dict[str, Any] = {
                "type": "noul",
                "value": bool(p_val >= 0.5),
                "probability": round(p_val, 6),
                "probs": {"false": round(1.0 - p_val, 6), "true": round(p_val, 6)},
            }
            if ev_steps:
                entry["evidence_steps"] = ev_steps
            answers_out[qid] = entry

        elif qtype == "choice":
            options = [str(o) for o in (q.get("options") or [])]
            raw_probs = raw.get("probabilities")
            if isinstance(raw_probs, list):
                # OpenAI decisions list shape: [{"value": ..., "probability": ...}]
                raw_probs = {str(item.get("value")): item.get("probability", 0.0) for item in raw_probs if isinstance(item, dict)}
            probs = normalize_probs(raw_probs if isinstance(raw_probs, dict) else None, options)
            choice_val = raw.get("choice")
            if choice_val is None or str(choice_val) not in options:
                choice_val = max(probs.items(), key=lambda kv: kv[1])[0] if probs else (options[0] if options else None)
            conf = raw.get("confidence")
            conf_val = max(0.0, min(1.0, float(conf))) if isinstance(conf, (int, float)) else probs.get(str(choice_val), 0.0)
            entry = {
                "type": "choice",
                "value": str(choice_val) if choice_val is not None else None,
                "probs": probs,
                "confidence": round(conf_val, 6),
            }
            if ev_steps:
                entry["evidence_steps"] = ev_steps
            answers_out[qid] = entry

        elif qtype == "locate_step":
            cands = locate_cands.get(qid) or [int(c) for c in (q.get("candidate_steps") or [])]
            cand_keys = [str(c) for c in cands]
            raw_probs = raw.get("probabilities")
            if isinstance(raw_probs, list):
                raw_probs = {str(item.get("value")): item.get("probability", 0.0) for item in raw_probs if isinstance(item, dict)}
            probs = normalize_probs(raw_probs if isinstance(raw_probs, dict) else None, cand_keys)
            choice_val = raw.get("choice")
            step_id: int | None = None
            if choice_val is not None:
                try:
                    step_id = int(choice_val)
                except (TypeError, ValueError):
                    step_id = None
            if step_id is None and probs:
                step_id = int(max(probs.items(), key=lambda kv: kv[1])[0])
            if step_id is None and ev_steps:
                step_id = ev_steps[0]
            if step_id is None and cands:
                step_id = cands[0]
            conf = raw.get("confidence")
            conf_val = (
                max(0.0, min(1.0, float(conf)))
                if isinstance(conf, (int, float))
                else probs.get(str(step_id), 0.5)
            )
            entry = {
                "type": "locate_step",
                "step_id": int(step_id) if step_id is not None else 1,
                "confidence": round(conf_val, 6),
                "probs": probs,
            }
            if ev_steps:
                entry["evidence_steps"] = ev_steps
            answers_out[qid] = entry

        elif qtype == "score":
            if score_mode == "score_5" and "score" in raw:
                # 5-level score is on [0, 4]; scale directly to [0, 1]
                val = float(raw["score"]) / 4.0
            elif "noul" in raw:
                val = float(raw["noul"])
            elif "score" in raw:
                raw_score = float(raw["score"])
                raw_probs = raw.get("probabilities")
                if isinstance(raw_probs, dict) and len(raw_probs) >= 2:
                    val = raw_score / float(len(raw_probs) - 1)
                else:
                    val = raw_score / 4.0 if raw_score > 1.0 else raw_score
            elif "probability" in raw:
                val = float(raw["probability"])
            else:
                val = 0.5
            entry = {
                "type": "score",
                "value": round(max(0.0, min(1.0, val)), 6),
            }
            if ev_steps:
                entry["evidence_steps"] = ev_steps
            answers_out[qid] = entry

    return answers_out


class GenericSystemOneAdapter(BaseAdapter):
    """Track A adapter targeting any /v1/systemone, /api/v1/decisions, or HF Router decision endpoint."""

    def __init__(
        self,
        *,
        endpoint_url: str,
        model: str,
        system_id: str | None = None,
        api_key: str | None = None,
        extra_headers: dict[str, str] | None = None,
        score_mode: str = "noul",
        state_mode: str = "text",  # "text" | "atif" | "messages"
        input_cost_per_m: float | None = None,
        max_retries: int = 3,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        super().__init__(system_id=system_id or model, track="A")
        self.endpoint_url = endpoint_url
        self.model = model
        self.api_key = api_key
        self.extra_headers = dict(extra_headers or {})
        self.score_mode = score_mode
        self.state_mode = state_mode
        self.input_cost_per_m = input_cost_per_m
        self.max_retries = max_retries
        self.transport = transport

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", **self.extra_headers}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _build_state(self, bundle: dict[str, Any], request_id: str) -> tuple[Any, list[int] | None]:
        if self.state_mode == "atif":
            return to_atif_v16(bundle, session_id=request_id)
        if self.state_mode == "messages":
            return to_openai_messages(bundle), None
        return render_canonical_text(bundle), None

    def _compute_cost(self, usage: dict[str, Any], input_tokens: int) -> float:
        if self.input_cost_per_m is not None:
            return edith_cost_usd(input_tokens, rate_per_m=self.input_cost_per_m)
        return extract_openrouter_cost(usage, self.model, input_tokens, 0)

    def evaluate(self, payload: dict[str, Any], timeout_sec: int = 180) -> dict[str, Any]:
        clean = strip_private_payload(payload)
        t0 = time.perf_counter()
        try:
            bundle = normalize_trajectory(clean["trajectory"], scrub=True)
            state, idx_to_sid = self._build_state(bundle, clean["request_id"])
            questions_map, locate_cands = build_decision_questions(
                clean["questions"], bundle, score_mode=self.score_mode
            )
            body = {
                "model": self.model,
                "state": state,
                "questions": questions_map,
            }

            resp_json = self._post_with_retry(body, timeout_sec=timeout_sec)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            raw_answers = resp_json.get("answers") or {}
            usage_raw = resp_json.get("usage") or {}
            input_tokens = int(
                usage_raw.get("input_tokens")
                or usage_raw.get("prompt_tokens")
                or 0
            )
            output_tokens = int(
                usage_raw.get("output_tokens")
                or usage_raw.get("completion_tokens")
                or 0
            )
            cost_usd = self._compute_cost(usage_raw, input_tokens)
            parsed = parse_decision_answers(
                clean["questions"],
                raw_answers,
                locate_cands,
                score_mode=self.score_mode,
                idx_to_sid=idx_to_sid,
            )
            return {
                "ok": True,
                "error": None,
                "answers": parsed,
                "usage": {
                    "latency_ms": latency_ms,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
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

    def _post_with_retry(self, body: dict[str, Any], timeout_sec: int) -> dict[str, Any]:
        last_err: str | None = None
        client_kwargs: dict[str, Any] = {
            "headers": self._headers(),
            "timeout": httpx.Timeout(float(timeout_sec), connect=min(20.0, float(timeout_sec))),
        }
        if self.transport is not None:
            client_kwargs["transport"] = self.transport

        with httpx.Client(**client_kwargs) as client:
            for attempt in range(self.max_retries):
                r = client.post(self.endpoint_url, json=body)
                if r.status_code == 202:
                    # Async long-lane polling (Edith /v1/systemone)
                    j = r.json()
                    loc = r.headers.get("location") or j.get("url")
                    if not loc:
                        raise RuntimeError("HTTP 202 response missing Location header or poll url.")
                    if loc.startswith("/"):
                        base = str(r.request.url.copy_with(raw_path=b"/")).rstrip("/")
                        loc = base + loc
                    deadline = time.monotonic() + float(timeout_sec)
                    while time.monotonic() < deadline:
                        pr = client.get(loc)
                        if pr.status_code == 200:
                            return json.loads(pr.content.lstrip(b" \t\r\n"))
                        if pr.status_code != 202:
                            raise RuntimeError(f"Async poll HTTP {pr.status_code}: {pr.text[:300]}")
                        time.sleep(0.05 if self.transport is not None else 2.0)
                    raise TimeoutError(f"Async decision job timed out after {timeout_sec}s.")

                if r.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries - 1:
                    last_err = f"HTTP {r.status_code}: {r.text[:300]}"
                    if self.transport is None:
                        time.sleep(min(15.0, 1.5 * (2**attempt)))
                    continue
                if r.status_code >= 400:
                    raise RuntimeError(f"HTTP {r.status_code}: {r.text[:400]}")
                return json.loads(r.content.lstrip(b" \t\r\n"))
        raise RuntimeError(last_err or "Request failed after retries.")


class EdithAdapter(GenericSystemOneAdapter):
    """Evolving Machines Edith 1.1 Track A adapter.

    Uses Edith's canonical `POST /v1/decisions` endpoint with native Harbor ATIF-v1.8 /
    OpenTelemetry trial objects rendered server-side by `premise.py` (zero truncation,
    `$0.04/1M` input tokens). Pass `use_native_decisions=False` for legacy `/v1/systemone` text mode.
    """

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str = "edith-1.1",
        system_id: str = "edith-1.1",
        score_mode: str = "predicate",
        use_native_decisions: bool = True,
        allow_local_env: bool = False,
        env_file: str | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if api_key is None and transport is None:
            resolved_base, resolved_key = load_edith_credentials(
                base_url=base_url,
                api_key=api_key,
                env_file=env_file,
                allow_local_env=allow_local_env,
            )
        else:
            resolved_base = (base_url or "https://api.evolvingmachines.ai").rstrip("/")
            resolved_key = api_key or "test-key"
        self.use_native_decisions = use_native_decisions
        endpoint = f"{resolved_base}/v1/decisions" if use_native_decisions else f"{resolved_base}/v1/systemone"
        super().__init__(
            endpoint_url=endpoint,
            model=model,
            system_id=system_id,
            api_key=resolved_key,
            score_mode="noul" if score_mode == "predicate" else score_mode,
            state_mode="trial_object" if use_native_decisions else "text",
            input_cost_per_m=EDITH_INPUT_USD_PER_M,
            transport=transport,
        )
        self._native_score_mode = score_mode

    def _build_native_decisions_body(
        self,
        clean: dict[str, Any],
        bundle: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, list[int]]]:
        raw_traj = clean["trajectory"]
        if isinstance(raw_traj, dict) and ("resourceSpans" in raw_traj or "resource_spans" in raw_traj):
            trial_input: Any = raw_traj
        elif isinstance(raw_traj, dict) and isinstance(raw_traj.get("steps"), list):
            trial_input = {
                "trajectory": raw_traj,
                "task": raw_traj.get("task") or bundle.get("task"),
                "result": raw_traj.get("result") or bundle.get("result"),
            }
        else:
            trial_input = {
                "trajectory": bundle.get("steps") or [],
                "task": bundle.get("task"),
                "result": bundle.get("result"),
            }

        step_map = _step_lookup(bundle)
        questions_list: list[dict[str, Any]] = []
        locate_cands: dict[str, list[int]] = {}

        for q in clean["questions"]:
            qid = str(q["id"])
            qt = q["type"]
            pr = str(q["prompt"])
            if qt == "noul":
                questions_list.append({"name": qid, "type": "predicate", "instructions": pr})
            elif qt == "choice":
                options = [str(o) for o in (q.get("options") or [])]
                descs = q.get("option_descriptions") or {}
                questions_list.append(
                    {
                        "name": qid,
                        "type": "choice",
                        "instructions": pr,
                        "choices": [{"value": opt, "description": str(descs.get(opt) or opt)} for opt in options],
                    }
                )
            elif qt == "locate_step":
                cands = [int(c) for c in (q.get("candidate_steps") or [])] or _default_candidate_steps(bundle)
                locate_cands[qid] = cands
                choices = []
                for sid in cands:
                    st = step_map.get(sid)
                    if st is not None:
                        src = st.get("agent_name") or st.get("source") or "agent"
                        desc = f"Step {sid} [{src}]: {step_excerpt(st, max_chars=220)}"
                    else:
                        desc = f"Step {sid}"
                    choices.append({"value": str(sid), "description": desc})
                questions_list.append(
                    {
                        "name": qid,
                        "type": "choice",
                        "instructions": f"{pr}\n\nSelect the candidate step ID that best localizes the decisive event.",
                        "choices": choices,
                    }
                )
            elif qt == "score":
                if self._native_score_mode == "score_5":
                    questions_list.append(
                        {
                            "name": qid,
                            "type": "score",
                            "instructions": pr,
                            "levels": [
                                {"label": "0.0", "description": "0.0: Completely failed, invalid, or false"},
                                {"label": "0.25", "description": "0.25: Mostly failed or low quality"},
                                {"label": "0.5", "description": "0.5: Partially valid, mixed, or uncertain"},
                                {"label": "0.75", "description": "0.75: Mostly valid, strong, or likely true"},
                                {"label": "1.0", "description": "1.0: Completely valid, succeeded, or true"},
                            ],
                        }
                    )
                else:
                    questions_list.append({"name": qid, "type": "predicate", "instructions": pr})
            else:
                raise ValueError(f"Unsupported question type: {qt!r}")

        body = {
            "model": self.model,
            "input": trial_input,
            "questions": questions_list,
        }
        return body, locate_cands

    def evaluate(self, payload: dict[str, Any], timeout_sec: int = 180) -> dict[str, Any]:
        if not self.use_native_decisions:
            return super().evaluate(payload, timeout_sec=timeout_sec)

        clean = strip_private_payload(payload)
        t0 = time.perf_counter()
        try:
            bundle = normalize_trajectory(clean["trajectory"], scrub=True)
            body, locate_cands = self._build_native_decisions_body(clean, bundle)
            resp = self._post_with_retry(body, timeout_sec=timeout_sec)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            raw_list = resp.get("answers") or []
            raw_by_name = {str(a.get("name")): a for a in raw_list if isinstance(a, dict)}
            answers: dict[str, dict[str, Any]] = {}

            for q in clean["questions"]:
                qid = str(q["id"])
                qt = q["type"]
                a = raw_by_name.get(qid) or {}
                if qt == "noul":
                    p = max(0.0, min(1.0, float(a.get("probability", 0.5))))
                    answers[qid] = {
                        "type": "noul",
                        "value": p >= 0.5,
                        "probability": round(p, 6),
                        "probs": {"false": round(1.0 - p, 6), "true": round(p, 6)},
                    }
                elif qt == "choice":
                    options = [str(o) for o in (q.get("options") or [])]
                    probs_raw = {
                        str(item.get("value")): float(item.get("probability", 0.0))
                        for item in (a.get("probabilities") or [])
                        if isinstance(item, dict)
                    }
                    probs = normalize_probs(probs_raw, options)
                    val = str(a.get("choice")) if a.get("choice") is not None else max(probs.items(), key=lambda kv: kv[1])[0]
                    if val not in probs and probs:
                        val = max(probs.items(), key=lambda kv: kv[1])[0]
                    answers[qid] = {
                        "type": "choice",
                        "value": val,
                        "probs": probs,
                        "confidence": round(float(probs.get(val, a.get("confidence", 0.5))), 6),
                    }
                elif qt == "locate_step":
                    cands = locate_cands.get(qid) or [int(c) for c in (q.get("candidate_steps") or [1])]
                    cand_strs = [str(c) for c in cands]
                    probs_raw = {
                        str(item.get("value")): float(item.get("probability", 0.0))
                        for item in (a.get("probabilities") or [])
                        if isinstance(item, dict)
                    }
                    probs = normalize_probs(probs_raw, cand_strs)
                    best_k = str(a.get("choice")) if a.get("choice") is not None else max(probs.items(), key=lambda kv: kv[1])[0]
                    try:
                        best_step = int(best_k)
                    except ValueError:
                        best_step = int(max(probs.items(), key=lambda kv: kv[1])[0])
                    answers[qid] = {
                        "type": "locate_step",
                        "step_id": best_step,
                        "confidence": round(float(probs.get(str(best_step), 0.5)), 6),
                        "probs": probs,
                    }
                elif qt == "score":
                    if a.get("type") == "score" and a.get("score") is not None:
                        n_lvl = max(2, len(a.get("probabilities") or [0, 1, 2, 3, 4]))
                        val_f = max(0.0, min(1.0, float(a["score"]) / float(n_lvl - 1)))
                    else:
                        val_f = max(0.0, min(1.0, float(a.get("probability", 0.5))))
                    answers[qid] = {"type": "score", "value": round(val_f, 6)}

            usage = resp.get("usage") or {}
            in_tok = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
            out_tok = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
            cost_usd = edith_cost_usd(in_tok)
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


class JevAdapter(GenericSystemOneAdapter):
    """TypeSafe Jev 1.16 Track A adapter via OpenRouter `/api/v1/decisions`."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = "typesafe/jev-1.16-20261216",
        system_id: str = "jev-1.16",
        endpoint_url: str = "https://openrouter.ai/api/v1/decisions",
        score_mode: str = "noul",
        allow_aws_secrets: bool = False,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        resolved_key = (
            api_key
            if (api_key is not None or transport is not None)
            else load_openrouter_key(allow_aws_secrets=allow_aws_secrets)
        )
        super().__init__(
            endpoint_url=endpoint_url,
            model=model,
            system_id=system_id,
            api_key=resolved_key or "test-key",
            score_mode=score_mode,
            state_mode="text",
            input_cost_per_m=None,
            transport=transport,
        )


class RavenAdapter(GenericSystemOneAdapter):
    """LangChain Raven-1 Track A adapter via OpenRouter `/api/v1/decisions` using native ATIF-v1.6 / messages."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = "langchain/raven-1-20261208",
        system_id: str = "raven-1",
        endpoint_url: str = "https://openrouter.ai/api/v1/decisions",
        state_mode: str = "atif",
        score_mode: str = "noul",
        allow_aws_secrets: bool = False,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if state_mode not in ("atif", "messages"):
            raise ValueError("RavenAdapter requires state_mode='atif' or 'messages' to avoid OpenRouter 422.")
        resolved_key = (
            api_key
            if (api_key is not None or transport is not None)
            else load_openrouter_key(allow_aws_secrets=allow_aws_secrets)
        )
        super().__init__(
            endpoint_url=endpoint_url,
            model=model,
            system_id=system_id,
            api_key=resolved_key or "test-key",
            score_mode=score_mode,
            state_mode=state_mode,
            input_cost_per_m=None,
            transport=transport,
        )
