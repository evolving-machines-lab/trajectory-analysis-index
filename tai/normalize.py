"""Trajectory normalization, scrubbing, and canonical rendering for TAI v0.1.

Supports:
  1. Harbor ATIF (up to ATIF-v1.8), including `subagent_trajectories` and structured `observation.results`.
  2. OpenTelemetry OTLP JSON (v1.12.0, GenAI Semantic Conventions v0.1.0 `resourceSpans`).
  3. Legacy step-list JSON (`[{"step_id": 1, ...}, ...]`).

Provides:
  - Canary and inline base64 / thought-signature scrubbing.
  - Zero-truncation canonical text rendering for Track A and Track B.
  - Native ATIF-v1.6 conversion (+ step index mapping) for Raven-1.
  - OpenAI chat messages conversion for chat-oriented endpoints.
"""

from __future__ import annotations

import json
import re
from typing import Any

SUPPORTED_ATIF_VERSION = "ATIF-v1.8"
SUPPORTED_OTEL_OTLP_VERSION = "1.12.0"
SUPPORTED_OTEL_GENAI_SEMCONV_VERSION = "0.1.0"

CANARY_RE = re.compile(
    r"^[^\n]*(?:BENCHMARK DATA SHOULD NEVER APPEAR|canary GUID|Canary String, DO NOT REMOVE)[^\n]*\n?",
    re.M | re.I,
)
_DATA_URL_B64_RE = re.compile(r"data:([a-zA-Z0-9.+_-]+/[a-zA-Z0-9.+_-]+);base64,([A-Za-z0-9+/=\s]{200,})")
_JSON_B64_FIELD_RE = re.compile(r'("(?:data|image_base64|b64_json)"\s*:\s*")([A-Za-z0-9+/=\s]{500,})(")')
_RAW_B64_BLOB_RE = re.compile(r"[A-Za-z0-9+/]{2000,}={0,2}")
_THOUGHT_SIG_RE = re.compile(r"__thought__[A-Za-z0-9+/=_-]{64,}")

ATIF_STEP_KEYS = ("source", "message", "observation", "tool_calls")


class FormatError(ValueError):
    """Raised when a trajectory payload cannot be parsed as ATIF, OTLP, or step-list."""


def strip_canary(text: str) -> str:
    """Remove benchmark canary strings from text."""
    return CANARY_RE.sub("", text)


def strip_b64_text(text: str) -> str:
    """Replace oversized inline base64 payloads and opaque thought signatures with compact notices."""
    if not text:
        return text
    if "__thought__" in text:
        text = _THOUGHT_SIG_RE.sub(lambda m: f"[omitted thought sig, {len(m.group(0))} chars]", text)
    if len(text) < 200:
        return text
    if "base64," in text:
        text = _DATA_URL_B64_RE.sub(
            lambda m: f"[omitted {m.group(1)} base64, {len(m.group(2))} chars]", text
        )
    if len(text) >= 500 and ('"data"' in text or '"image_base64"' in text or '"b64_json"' in text):
        text = _JSON_B64_FIELD_RE.sub(
            lambda m: f"{m.group(1)}[omitted base64, {len(m.group(2))} chars]{m.group(3)}", text
        )
    if len(text) >= 2000:
        text = _RAW_B64_BLOB_RE.sub(lambda m: f"[omitted base64 blob, {len(m.group(0))} chars]", text)
    return text


def scrub_text(text: str) -> str:
    """Apply both canary removal and base64/thought-signature scrubbing."""
    return strip_b64_text(strip_canary(text))


def _scrub_deep(value: Any) -> Any:
    if isinstance(value, str):
        return scrub_text(value)
    if isinstance(value, list):
        return [_scrub_deep(v) for v in value]
    if isinstance(value, dict):
        return {k: _scrub_deep(v) for k, v in value.items()}
    return value


def _text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(_text(p.get("text") if isinstance(p, dict) else p) for p in content)
    return json.dumps(content, ensure_ascii=False)


def _otel_part_text(part: Any) -> str:
    if not isinstance(part, dict):
        return _otel_text(part)
    kind = part.get("type")
    if kind == "reasoning":
        val = _otel_text(part.get("content") if "content" in part else part.get("text"))
        return f"[reasoning]\n{val}" if val else ""
    if kind in ("blob", "file", "uri"):
        mod = part.get("modality") or part.get("mime_type") or kind
        ref = part.get("uri") or part.get("id") or ""
        return f"[{mod}: {ref}]" if ref else f"[{mod}]"
    if "text" in part:
        return _otel_text(part.get("text"))
    if "content" in part:
        return _otel_text(part.get("content"))
    return ""


def _otel_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(_otel_part_text(p) for p in content)
    return json.dumps(content, ensure_ascii=False)


def is_bare_atif(obj: Any) -> bool:
    if not isinstance(obj, dict):
        return False
    steps = obj.get("steps")
    if not isinstance(steps, list):
        return False
    schema = obj.get("schema_version")
    if isinstance(schema, str) and schema.upper().startswith("ATIF"):
        return True
    if not steps:
        return False
    return all(isinstance(s, dict) and any(k in s for k in ATIF_STEP_KEYS) for s in steps)


def is_otel(obj: Any) -> bool:
    return isinstance(obj, dict) and isinstance(obj.get("resourceSpans", obj.get("resource_spans")), list)


def _normalize_tool_calls(raw_calls: Any) -> list[dict[str, Any]]:
    if not raw_calls:
        return []
    out: list[dict[str, Any]] = []
    if not isinstance(raw_calls, list):
        return out
    for idx, tc in enumerate(raw_calls):
        if isinstance(tc, str):
            out.append({"tool_call_id": None, "function_name": "tool", "arguments": tc})
            continue
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        name = (
            fn.get("name")
            or tc.get("function_name")
            or tc.get("name")
            or f"tool_{idx}"
        )
        args = fn.get("arguments")
        if args is None and "args" in tc:
            args = tc.get("args")
        out.append(
            {
                "tool_call_id": tc.get("tool_call_id") or tc.get("id"),
                "function_name": str(name),
                "arguments": _maybe_json(args),
            }
        )
    return out


def _maybe_json(val: Any) -> Any:
    if isinstance(val, str):
        s = val.strip()
        if (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]")):
            try:
                return json.loads(s)
            except ValueError:
                return val
    return val


def _normalize_atif_steps(
    traj: dict[str, Any], where: str = "trajectory", _seen: set[str] | None = None
) -> list[dict[str, Any]]:
    raw = traj.get("steps")
    if not isinstance(raw, list):
        raise FormatError(f"{where} must be an ATIF object with a 'steps' array.")
    seen = set(_seen or ())
    tid = traj.get("trajectory_id") or traj.get("session_id")
    if isinstance(tid, str) and tid:
        seen.add(tid)

    sub_by_id: dict[str, dict[str, Any]] = {}
    raw_subs = traj.get("subagent_trajectories")
    if raw_subs is not None:
        if not isinstance(raw_subs, list):
            raise FormatError(f"{where}.subagent_trajectories must be an array of ATIF trajectories.")
        for idx, sub in enumerate(raw_subs):
            if not isinstance(sub, dict) or not isinstance(sub.get("steps"), list):
                raise FormatError(f"{where}.subagent_trajectories[{idx}] must be an ATIF object with 'steps'.")
            sub_tid = sub.get("trajectory_id") or sub.get("session_id")
            if isinstance(sub_tid, str) and sub_tid:
                sub_by_id[sub_tid] = sub

    used_subs: set[str] = set()
    steps: list[dict[str, Any]] = []
    for i, s in enumerate(raw, start=1):
        if not isinstance(s, dict):
            raise FormatError(f"{where}.steps[{i - 1}] must be an object.")
        obs = s.get("observation")
        referenced_sub_ids: list[str] = []
        if isinstance(obs, dict):
            raw_results = obs.get("results", [])
            results = [r for r in raw_results if isinstance(r, dict)] if isinstance(raw_results, list) else []
            for r in results:
                for ref in r.get("subagent_trajectory_ref") or []:
                    if isinstance(ref, dict) and isinstance(ref.get("trajectory_id"), str):
                        referenced_sub_ids.append(ref["trajectory_id"])
            obs_text = "\n".join(_text(r.get("content")) for r in results) or None
        else:
            obs_text = _text(obs) if obs else None

        source = str(s.get("source") or "agent")
        agent_name = str(s.get("agent_name") or source)
        reasoning = _text(s.get("reasoning_content") or s.get("reasoning"))
        steps.append(
            {
                "step_id": s.get("step_id", i),
                "source": source,
                "agent_name": agent_name,
                "message": _text(s.get("message")),
                "reasoning": reasoning,
                "tool_calls": _normalize_tool_calls(s.get("tool_calls")),
                "observation": obs_text,
            }
        )
        for sub_tid in referenced_sub_ids:
            if sub_tid in sub_by_id and sub_tid not in seen and sub_tid not in used_subs:
                used_subs.add(sub_tid)
                steps.extend(_prefix_subagent_steps(sub_by_id[sub_tid], sub_tid, where, seen | used_subs))
    return steps


def _prefix_subagent_steps(
    sub: dict[str, Any], sub_tid: str, where: str, seen: set[str]
) -> list[dict[str, Any]]:
    sub_steps = _normalize_atif_steps(sub, f"{where}.subagent_trajectories[{sub_tid}]", seen)
    agent_meta = sub.get("agent") if isinstance(sub.get("agent"), dict) else {}
    label = str(agent_meta.get("name") or sub_tid)
    out: list[dict[str, Any]] = []
    for j, st in enumerate(sub_steps, start=1):
        st = dict(st)
        st["step_id"] = f"{sub_tid}:{st.get('step_id', j)}"
        st["agent_name"] = label
        if j == 1:
            st["message"] = f"[subagent: {label}]\n{st['message']}" if st.get("message") else f"[subagent: {label}]"
        out.append(st)
    return out


# ---- OpenTelemetry OTLP v1.12.0 (GenAI Semantic Conventions v0.1.0) ---------------------------------------------


def _otel_any_value(val: Any) -> Any:
    if not isinstance(val, dict):
        return val
    for k in ("stringValue", "string_value"):
        if k in val:
            return val[k]
    if "intValue" in val or "int_value" in val:
        raw = val.get("intValue", val.get("int_value"))
        try:
            return int(raw)
        except (TypeError, ValueError):
            return raw
    for k in ("doubleValue", "double_value", "boolValue", "bool_value", "bytesValue", "bytes_value"):
        if k in val:
            return val[k]
    arr = val.get("arrayValue", val.get("array_value"))
    if isinstance(arr, dict):
        return [_otel_any_value(v) for v in (arr.get("values") or [])]
    kv = val.get("kvlistValue", val.get("kvlist_value"))
    if isinstance(kv, dict):
        return {
            item["key"]: _otel_any_value(item.get("value"))
            for item in (kv.get("values") or [])
            if isinstance(item, dict) and "key" in item
        }
    return val


def _otel_attrs(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return {k: _otel_any_value(v) for k, v in raw.items()}
    if not isinstance(raw, list):
        return {}
    out: dict[str, Any] = {}
    for item in raw:
        if isinstance(item, dict) and isinstance(item.get("key"), str):
            out[item["key"]] = _otel_any_value(item.get("value"))
    return out


def _otel_role_source(role: Any) -> str:
    r = str(role or "agent").lower()
    if r in ("assistant", "model", "agent"):
        return "agent"
    if r in ("system", "developer"):
        return "system"
    if r in ("user", "tool"):
        return r
    return r


def _otel_message_to_step(
    msg: Any, default_role: str = "agent"
) -> tuple[dict[str, Any] | None, list[tuple[str | None, str]]]:
    if not isinstance(msg, dict):
        text = _otel_text(msg)
        if not text:
            return None, []
        src = _otel_role_source(default_role)
        return (
            {
                "source": src,
                "agent_name": src,
                "message": text,
                "reasoning": "",
                "tool_calls": [],
                "observation": None,
            },
            [],
        )
    source = _otel_role_source(msg.get("role", default_role))
    parts = msg.get("parts")
    texts: list[str] = []
    reasonings: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    obs_parts: list[str] = []
    tool_resp_keys: list[tuple[str | None, str]] = []
    if isinstance(parts, list):
        for p in parts:
            if not isinstance(p, dict):
                t = _otel_text(p)
                if t:
                    texts.append(t)
                continue
            kind = p.get("type")
            if kind == "reasoning":
                val = _otel_text(p.get("content") if "content" in p else p.get("text"))
                if val:
                    reasonings.append(val)
            elif kind == "tool_call":
                tool_calls.append(
                    {
                        "tool_call_id": p.get("id"),
                        "function_name": str(p.get("name") or "tool"),
                        "arguments": _maybe_json(p.get("arguments")),
                    }
                )
            elif kind == "server_tool_call":
                tool_calls.append(
                    {
                        "tool_call_id": p.get("id"),
                        "function_name": str(p.get("name") or "server_tool"),
                        "arguments": _maybe_json(p.get("server_tool_call")),
                    }
                )
            elif kind == "tool_call_response":
                resp = _otel_text(_maybe_json(p.get("response")))
                if resp:
                    obs_parts.append(resp)
                    tool_resp_keys.append((p.get("id"), resp))
            elif kind == "server_tool_call_response":
                resp = _otel_text(_maybe_json(p.get("server_tool_call_response")))
                if resp:
                    obs_parts.append(resp)
                    tool_resp_keys.append((p.get("id"), resp))
            else:
                t = _otel_part_text(p)
                if t:
                    texts.append(t)
    else:
        content = msg.get("content")
        if content is not None:
            t = _otel_text(content)
            if t:
                if source == "tool":
                    obs_parts.append(t)
                    tool_resp_keys.append((msg.get("tool_call_id") or msg.get("id"), t))
                else:
                    texts.append(t)
        tool_calls.extend(_normalize_tool_calls(msg.get("tool_calls")))

    message = "\n".join(texts)
    reasoning = "\n".join(reasonings)
    observation = "\n".join(obs_parts) or None
    if not message and not reasoning and not tool_calls and not observation:
        return None, []
    return (
        {
            "source": source,
            "agent_name": str(msg.get("name") or source),
            "message": message,
            "reasoning": reasoning,
            "tool_calls": tool_calls,
            "observation": observation,
        },
        tool_resp_keys,
    )


def _step_sig(step: dict[str, Any]) -> tuple[str, str, str, str, str]:
    tc = json.dumps(step.get("tool_calls"), sort_keys=True, ensure_ascii=False) if step.get("tool_calls") else ""
    return (
        str(step.get("source") or ""),
        str(step.get("message") or ""),
        str(step.get("reasoning") or ""),
        tc,
        str(step.get("observation") or ""),
    )


def _steps_match_for_prefix(in_step: dict[str, Any], emitted_step: dict[str, Any]) -> bool:
    if _step_sig(in_step) == _step_sig(emitted_step):
        return True
    if (
        in_step.get("source") == "tool"
        and emitted_step.get("source") == "tool"
        and not in_step.get("message")
        and not in_step.get("tool_calls")
        and in_step.get("observation")
        and in_step.get("observation") == emitted_step.get("observation")
    ):
        return True
    return False


def _span_error(span: dict[str, Any], attrs: dict[str, Any]) -> str | None:
    parts: list[str] = []
    err_type = attrs.get("error.type")
    if err_type:
        parts.append(str(err_type))
    status = span.get("status")
    if isinstance(status, dict):
        code = status.get("code")
        msg = status.get("message")
        if code in (2, "STATUS_CODE_ERROR", "ERROR"):
            parts.append(str(msg) if msg else "ERROR")
        elif msg and not parts:
            parts.append(str(msg))
    return ": ".join(parts) if parts else None


def _normalize_otel_steps(payload: dict[str, Any]) -> list[dict[str, Any]]:
    resource_spans = payload.get("resourceSpans", payload.get("resource_spans"))
    if not isinstance(resource_spans, list):
        raise FormatError("OTel trace must have a 'resourceSpans' array.")
    collected: list[tuple[int, int, dict[str, Any], dict[str, Any]]] = []
    seq = 0
    for ri, rs in enumerate(resource_spans):
        if not isinstance(rs, dict):
            raise FormatError(f"resourceSpans[{ri}] must be an object.")
        res_attrs = _otel_attrs(
            (rs.get("resource") or {}).get("attributes") if isinstance(rs.get("resource"), dict) else None
        )
        scope_spans = rs.get("scopeSpans", rs.get("scope_spans"))
        if scope_spans is None:
            continue
        if not isinstance(scope_spans, list):
            raise FormatError(f"resourceSpans[{ri}].scopeSpans must be an array.")
        for si, ss in enumerate(scope_spans):
            if not isinstance(ss, dict):
                raise FormatError(f"resourceSpans[{ri}].scopeSpans[{si}] must be an object.")
            spans = ss.get("spans")
            if spans is None:
                continue
            if not isinstance(spans, list):
                raise FormatError(f"resourceSpans[{ri}].scopeSpans[{si}].spans must be an array.")
            for sp_i, sp in enumerate(spans):
                if not isinstance(sp, dict):
                    raise FormatError(f"resourceSpans[{ri}].scopeSpans[{si}].spans[{sp_i}] must be an object.")
                raw_ts = sp.get("startTimeUnixNano", sp.get("start_time_unix_nano", 0))
                try:
                    ts = int(raw_ts) if raw_ts is not None else 0
                except (TypeError, ValueError):
                    ts = 0
                collected.append((ts, seq, sp, res_attrs))
                seq += 1

    if not collected:
        raise FormatError("OTel trace must contain at least one span in resourceSpans[].scopeSpans[].spans.")
    collected.sort(key=lambda item: (item[0], item[1]))

    steps: list[dict[str, Any]] = []
    seen_tool_resps: set[tuple[str, str]] = set()
    seen_tool_call_ids: set[str] = set()
    last_sys_sig: tuple[str, str, str, str, str] | None = None

    def append_step(step: dict[str, Any] | None, resp_keys: list[tuple[str | None, str]] = ()) -> None:
        if not step:
            return
        for tc in step.get("tool_calls") or []:
            if isinstance(tc, dict) and tc.get("tool_call_id") is not None:
                seen_tool_call_ids.add(str(tc["tool_call_id"]))
        for cid, resp in resp_keys:
            if cid is not None:
                seen_tool_resps.add((str(cid), resp))
        steps.append(step)

    def emit_system(sys_val: Any) -> bool:
        nonlocal last_sys_sig
        sys_text = _otel_text(sys_val)
        if not sys_text:
            return False
        st = {
            "source": "system",
            "agent_name": "system",
            "message": sys_text,
            "reasoning": "",
            "tool_calls": [],
            "observation": None,
        }
        sig = _step_sig(st)
        if sig != last_sys_sig:
            last_sys_sig = sig
            append_step(st)
        return True

    def emit_inputs(raw_msgs: list[Any], default_role: str = "user") -> bool:
        parsed: list[tuple[dict[str, Any], list[tuple[str | None, str]]]] = []
        for msg in raw_msgs:
            st, rkeys = _otel_message_to_step(msg, default_role=default_role)
            if st:
                parsed.append((st, rkeys))
        if not parsed:
            return False
        skip = 0
        max_k = min(len(parsed), len(steps))
        for k in range(max_k, 0, -1):
            base = len(steps) - k
            if all(_steps_match_for_prefix(parsed[i][0], steps[base + i]) for i in range(k)):
                skip = k
                break
        for st, rkeys in parsed[skip:]:
            append_step(st, rkeys)
        return True

    for _, _, span, _ in collected:
        attrs = _otel_attrs(span.get("attributes"))
        op = str(attrs.get("gen_ai.operation.name") or "").lower()
        err = _span_error(span, attrs)
        emitted_from_span = False

        sys_inst = _maybe_json(attrs.get("gen_ai.system_instructions"))
        if sys_inst is not None and emit_system(sys_inst):
            emitted_from_span = True

        in_msgs = _maybe_json(attrs.get("gen_ai.input.messages"))
        if isinstance(in_msgs, list) and emit_inputs(in_msgs, default_role="user"):
            emitted_from_span = True

        out_msgs = _maybe_json(attrs.get("gen_ai.output.messages"))
        if isinstance(out_msgs, list):
            for msg in out_msgs:
                st, rkeys = _otel_message_to_step(msg, default_role="agent")
                if st:
                    append_step(st, rkeys)
                    emitted_from_span = True

        if not emitted_from_span and isinstance(span.get("events"), list):
            legacy_inputs: list[dict[str, Any]] = []
            legacy_outputs: list[dict[str, Any]] = []
            for ev in span["events"]:
                if not isinstance(ev, dict):
                    continue
                ev_name = str(ev.get("name") or "")
                ev_attrs = _otel_attrs(ev.get("attributes"))
                if ev_name == "gen_ai.client.inference.operation.details":
                    sys_val = _maybe_json(ev_attrs.get("gen_ai.system_instructions"))
                    if sys_val is not None and emit_system(sys_val):
                        emitted_from_span = True
                    ev_in = _maybe_json(ev_attrs.get("gen_ai.input.messages"))
                    if isinstance(ev_in, list) and emit_inputs(ev_in, default_role="user"):
                        emitted_from_span = True
                    ev_out = _maybe_json(ev_attrs.get("gen_ai.output.messages"))
                    if isinstance(ev_out, list):
                        for msg in ev_out:
                            st, rkeys = _otel_message_to_step(msg, default_role="agent")
                            if st:
                                append_step(st, rkeys)
                                emitted_from_span = True
                elif ev_name in (
                    "gen_ai.system.message",
                    "gen_ai.user.message",
                    "gen_ai.assistant.message",
                    "gen_ai.tool.message",
                ):
                    role = ev_name.split(".")[1]
                    legacy_inputs.append({"role": role, **ev_attrs})
                elif ev_name == "gen_ai.choice":
                    msg_val = _maybe_json(ev_attrs.get("message"))
                    if isinstance(msg_val, dict):
                        legacy_outputs.append(msg_val)
            if legacy_inputs and emit_inputs(legacy_inputs, default_role="user"):
                emitted_from_span = True
            for msg_val in legacy_outputs:
                st, rkeys = _otel_message_to_step(msg_val, default_role="agent")
                if st:
                    append_step(st, rkeys)
                    emitted_from_span = True

        is_tool_span = op == "execute_tool" or (
            not op and isinstance(span.get("name"), str) and span["name"].startswith("execute_tool")
        )
        if is_tool_span:
            tool_name = attrs.get("gen_ai.tool.name") or span.get("name") or "tool"
            call_id = attrs.get("gen_ai.tool.call.id")
            args = _maybe_json(attrs.get("gen_ai.tool.call.arguments"))
            result = _maybe_json(attrs.get("gen_ai.tool.call.result"))
            obs_parts = []
            if result is not None:
                rt = _otel_text(result)
                if rt:
                    obs_parts.append(rt)
            if err:
                obs_parts.append(f"[error: {err}]")
            obs_text = "\n".join(obs_parts) or None
            call_already_emitted = bool(call_id is not None and str(call_id) in seen_tool_call_ids)
            resp_already_emitted = bool(
                call_id is not None and obs_text and (str(call_id), obs_text) in seen_tool_resps
            )
            if not resp_already_emitted or not call_already_emitted:
                tc_list: list[dict[str, Any]] = []
                if not call_already_emitted and (args is not None or tool_name):
                    tc_list.append(
                        {
                            "tool_call_id": call_id,
                            "function_name": str(tool_name),
                            "arguments": args,
                        }
                    )
                append_step(
                    {
                        "source": "tool",
                        "agent_name": "tool",
                        "message": "" if (tc_list or obs_text) else f"execute_tool {tool_name}",
                        "reasoning": "",
                        "tool_calls": tc_list,
                        "observation": None if resp_already_emitted else obs_text,
                    },
                    [(call_id, obs_text)] if obs_text else [],
                )
        elif err:
            span_label = span.get("name") or op or "span"
            append_step(
                {
                    "source": "agent",
                    "agent_name": "agent",
                    "message": f"{span_label} [error: {err}]",
                    "reasoning": "",
                    "tool_calls": [],
                    "observation": None,
                }
            )

    if not steps:
        for _, _, span, res_attrs in collected:
            attrs = _otel_attrs(span.get("attributes"))
            op = str(attrs.get("gen_ai.operation.name") or "")
            name = str(span.get("name") or op or "span")
            details = []
            for k in ("gen_ai.agent.name", "gen_ai.tool.name", "gen_ai.request.model", "gen_ai.provider.name"):
                if attrs.get(k):
                    details.append(f"{k}={attrs[k]}")
            if not details and res_attrs.get("service.name"):
                details.append(f"service.name={res_attrs['service.name']}")
            err = _span_error(span, attrs)
            if err:
                details.append(f"error={err}")
            summary = f"{name} ({', '.join(details)})" if details else name
            source = "tool" if op.lower() == "execute_tool" or name.startswith("execute_tool") else "agent"
            steps.append(
                {
                    "source": source,
                    "agent_name": source,
                    "message": summary,
                    "reasoning": "",
                    "tool_calls": [],
                    "observation": None,
                }
            )

    for i, st in enumerate(steps, start=1):
        st["step_id"] = i
    return steps


def _normalize_step_list(raw_steps: list[Any], where: str = "trajectory") -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = []
    for i, s in enumerate(raw_steps, start=1):
        if not isinstance(s, dict):
            raise FormatError(f"{where}[{i - 1}] must be an object.")
        obs = s.get("observation")
        if isinstance(obs, dict):
            raw_results = obs.get("results", [])
            results = [r for r in raw_results if isinstance(r, dict)] if isinstance(raw_results, list) else []
            obs_text = "\n".join(_text(r.get("content")) for r in results) or None
        else:
            obs_text = _text(obs) if obs else None
        source = str(s.get("source") or "agent")
        steps.append(
            {
                "step_id": s.get("step_id", i),
                "source": source,
                "agent_name": str(s.get("agent_name") or source),
                "message": _text(s.get("message")),
                "reasoning": _text(s.get("reasoning_content") or s.get("reasoning")),
                "tool_calls": _normalize_tool_calls(s.get("tool_calls")),
                "observation": obs_text,
            }
        )
    return steps


def normalize_trajectory(
    trajectory: dict[str, Any] | list[dict[str, Any]],
    *,
    scrub: bool = True,
) -> dict[str, Any]:
    """Normalize ATIF-v1.8, OTLP v1.12.0, or legacy step-list JSON into a clean canonical bundle."""
    task_raw: dict[str, Any] = {}
    result_raw: dict[str, Any] = {}
    verifier_stdout: str | None = None
    agent_name: str = "agent"

    if isinstance(trajectory, list):
        fmt = "step_list"
        steps = _normalize_step_list(trajectory, "trajectory")
    elif isinstance(trajectory, dict):
        if isinstance(trajectory.get("trajectory"), (list, dict)):
            inner = trajectory["trajectory"]
            if is_otel(inner):
                fmt = "otlp_v1.12.0"
                steps = _normalize_otel_steps(inner)
            elif isinstance(inner, dict):
                fmt = "atif_v1.8"
                steps = _normalize_atif_steps(inner, "trajectory.trajectory")
                if isinstance(inner.get("task"), dict):
                    task_raw = dict(inner["task"])
                if isinstance(inner.get("result"), dict):
                    result_raw = dict(inner["result"])
                if isinstance(inner.get("agent"), dict) and inner["agent"].get("name"):
                    agent_name = str(inner["agent"]["name"])
            else:
                fmt = "step_list"
                steps = _normalize_step_list(inner, "trajectory.trajectory")
        elif is_otel(trajectory):
            fmt = "otlp_v1.12.0"
            steps = _normalize_otel_steps(trajectory)
        elif is_bare_atif(trajectory):
            fmt = "atif_v1.8"
            steps = _normalize_atif_steps(trajectory, "trajectory")
            if isinstance(trajectory.get("agent"), dict) and trajectory["agent"].get("name"):
                agent_name = str(trajectory["agent"]["name"])
        else:
            raise FormatError(
                "Trajectory must be Harbor ATIF ('steps'), OTel OTLP ('resourceSpans'), "
                "a trial wrapper ('trajectory'), or a step list."
            )

        if isinstance(trajectory.get("task"), dict):
            task_raw = {**task_raw, **trajectory["task"]}
        if isinstance(trajectory.get("result"), dict):
            result_raw = {**result_raw, **trajectory["result"]}
        if trajectory.get("verifier_stdout"):
            verifier_stdout = _text(trajectory.get("verifier_stdout"))
    else:
        raise FormatError("Trajectory must be a JSON object or list of steps.")

    files_raw = task_raw.get("files") if isinstance(task_raw.get("files"), dict) else {}
    files = {str(k): _text(v) for k, v in files_raw.items()}
    instruction = _text(task_raw.get("instruction")) or None
    env_notes = _text(task_raw.get("environment_notes")) or None

    if not instruction:
        for st in steps:
            if st.get("source") == "user" and (st.get("message") or "").strip():
                instruction = st["message"]
                break

    if scrub:
        instruction = scrub_text(instruction) if instruction else None
        env_notes = scrub_text(env_notes) if env_notes else None
        files = {k: scrub_text(v) for k, v in files.items()}
        verifier_stdout = scrub_text(verifier_stdout) if verifier_stdout else None
        scrubbed_steps: list[dict[str, Any]] = []
        for st in steps:
            st_c = dict(st)
            st_c["message"] = scrub_text(st_c.get("message") or "")
            st_c["reasoning"] = scrub_text(st_c.get("reasoning") or "")
            if st_c.get("observation"):
                st_c["observation"] = scrub_text(st_c["observation"])
            if st_c.get("tool_calls"):
                st_c["tool_calls"] = _scrub_deep(st_c["tool_calls"])
            scrubbed_steps.append(st_c)
        steps = scrubbed_steps

    return {
        "trajectory_format": fmt,
        "agent": agent_name,
        "task": {
            "instruction": instruction,
            "environment_notes": env_notes,
            "files": files,
        },
        "result": result_raw,
        "verifier_stdout": verifier_stdout,
        "steps": steps,
    }


def format_step_text(step: dict[str, Any]) -> str:
    """Render one normalized step completely without truncation."""
    parts: list[str] = []
    if step.get("reasoning"):
        parts.append(f"[reasoning]\n{step['reasoning']}")
    if step.get("message"):
        parts.append(step["message"])
    for tc in step.get("tool_calls") or []:
        fn = tc.get("function_name") or tc.get("name") or "tool"
        args = tc.get("arguments")
        args_str = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
        parts.append(f"[tool_call {fn}]\n{args_str}")
    if step.get("observation"):
        parts.append(f"[observation]\n{step['observation']}")
    return "\n".join(p for p in parts if p)


def step_excerpt(step: dict[str, Any], max_chars: int = 220) -> str:
    """Compact one-line excerpt of a step (used for Track A locate_step choice descriptions)."""
    raw = " ".join(format_step_text(step).split())
    if len(raw) <= max_chars:
        return raw
    return raw[: max(0, max_chars - 3)].rstrip() + "..."


def render_canonical_text(bundle: dict[str, Any]) -> str:
    """Zero-truncation canonical text renderer for Track A and Track B."""
    sections: list[str] = []
    task = bundle.get("task") or {}
    if task.get("instruction"):
        sections.append(f"## /task/instruction.md\n{task['instruction']}")
    if task.get("environment_notes"):
        sections.append(f"## /task/environment-notes.md\n{task['environment_notes']}")
    for path, content in (task.get("files") or {}).items():
        sections.append(f"## /task/{path}\n{content}")

    if bundle.get("result"):
        sections.append("## /trial/result.json\n" + json.dumps(bundle["result"], ensure_ascii=False))
    if bundle.get("verifier_stdout"):
        sections.append(f"## /trial/verifier/test-stdout.txt\n{bundle['verifier_stdout']}")

    steps = bundle.get("steps") or []
    step_lines = [f"## /trial/agent/trajectory.json ({len(steps)} steps)"]
    for idx, st in enumerate(steps, start=1):
        sid = st.get("step_id", idx)
        src = st.get("source", "agent")
        ag = st.get("agent_name")
        role_tag = f"{src}:{ag}" if ag and ag != src else src
        tcs = st.get("tool_calls") or []
        tool_tag = f" tools={','.join(str(t.get('function_name') or 'tool') for t in tcs)}" if tcs else ""
        step_lines.append(f"--- step {sid} [{role_tag}]{tool_tag}\n{format_step_text(st)}")
    sections.append("\n".join(step_lines))
    return "\n\n".join(sections)


def to_atif_v16(bundle: dict[str, Any], session_id: str = "tai") -> tuple[dict[str, Any], list[int]]:
    """Convert normalized bundle to native ATIF-v1.6 dict matching Raven-1's OpenRouter schema.

    Returns `(atif_state, idx_to_step_id)` so `evidence[].sources[].path` maps back to exact step IDs.
    """
    atif_steps: list[dict[str, Any]] = []
    idx_to_sid: list[int] = []

    raw_steps = bundle.get("steps") or []
    task = bundle.get("task") or {}
    task_inst = (task.get("instruction") or "").strip()
    first_msg = (raw_steps[0].get("message") if raw_steps else "") or ""
    if task_inst and task_inst[:120] not in first_msg:
        atif_steps.append(
            {
                "step_id": 0,
                "source": "user",
                "message": f"[Task instruction]\n{task_inst}",
            }
        )
        idx_to_sid.append(0)

    for i, s in enumerate(raw_steps, start=1):
        raw_sid = s.get("step_id", i)
        try:
            sid_int = int(raw_sid)
        except (TypeError, ValueError):
            sid_int = i
        src = str(s.get("source") or "agent")
        if src not in ("system", "user", "agent"):
            src = "agent"
        step_obj: dict[str, Any] = {
            "step_id": sid_int,
            "source": src,
            "message": str(s.get("message") or ""),
        }
        if s.get("reasoning"):
            step_obj["reasoning_content"] = str(s["reasoning"])
        tcs: list[dict[str, Any]] = []
        for j, tc in enumerate(s.get("tool_calls") or []):
            args_raw = tc.get("arguments")
            if isinstance(args_raw, dict):
                args_val = args_raw
            elif isinstance(args_raw, str):
                parsed = _maybe_json(args_raw)
                args_val = parsed if isinstance(parsed, dict) else {"raw": args_raw}
            elif args_raw is None:
                args_val = {}
            else:
                args_val = {"raw": args_raw}
            tcs.append(
                {
                    "tool_call_id": str(tc.get("tool_call_id") or f"s{sid_int}_tc{j}"),
                    "function_name": str(tc.get("function_name") or "tool"),
                    "arguments": args_val,
                }
            )
        if tcs:
            step_obj["tool_calls"] = tcs
        obs = s.get("observation")
        if obs:
            step_obj["observation"] = {
                "results": [
                    {
                        "source_call_id": tcs[0]["tool_call_id"] if tcs else None,
                        "content": str(obs),
                    }
                ]
            }
        atif_steps.append(step_obj)
        idx_to_sid.append(sid_int)

    res_meta = bundle.get("result") or {}
    v_out = (bundle.get("verifier_stdout") or "").strip()
    if v_out or res_meta:
        tail_parts: list[str] = []
        if res_meta:
            tail_parts.append(f"Trial result: {json.dumps(res_meta, ensure_ascii=False)}")
        if v_out:
            tail_parts.append(f"Verifier stdout:\n{v_out}")
        atif_steps.append(
            {
                "step_id": (idx_to_sid[-1] + 1) if idx_to_sid else 1,
                "source": "system",
                "message": "\n\n".join(tail_parts),
            }
        )
        idx_to_sid.append(-1)

    state = {
        "schema_version": "ATIF-v1.6",
        "session_id": str(session_id),
        "agent": {"name": str(bundle.get("agent") or "agent")},
        "steps": atif_steps,
    }
    return state, idx_to_sid


def to_openai_messages(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    """Convert normalized bundle to OpenAI-style chat messages list."""
    messages: list[dict[str, Any]] = []
    task = bundle.get("task") or {}
    if task.get("environment_notes"):
        messages.append({"role": "system", "content": task["environment_notes"]})
    if task.get("instruction"):
        messages.append({"role": "user", "content": f"[Task instruction]\n{task['instruction']}"})

    for idx, st in enumerate(bundle.get("steps") or [], start=1):
        sid = st.get("step_id", idx)
        src = st.get("source", "agent")
        role = {"system": "system", "user": "user", "tool": "tool"}.get(src, "assistant")
        tcs = st.get("tool_calls") or []
        content_parts: list[str] = [f"[step {sid}]"]
        if st.get("reasoning"):
            content_parts.append(f"[reasoning]\n{st['reasoning']}")
        if st.get("message"):
            content_parts.append(st["message"])
        msg: dict[str, Any] = {"role": role, "content": "\n".join(content_parts)}
        if role == "assistant" and tcs:
            msg["tool_calls"] = [
                {
                    "id": str(tc.get("tool_call_id") or f"call_{sid}_{j}"),
                    "type": "function",
                    "function": {
                        "name": str(tc.get("function_name") or "tool"),
                        "arguments": (
                            tc["arguments"]
                            if isinstance(tc.get("arguments"), str)
                            else json.dumps(tc.get("arguments") or {}, ensure_ascii=False)
                        ),
                    },
                }
                for j, tc in enumerate(tcs)
            ]
        messages.append(msg)
        if st.get("observation"):
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": str(tcs[0].get("tool_call_id") or f"call_{sid}_0") if tcs else f"obs_{sid}",
                    "content": str(st["observation"]),
                }
            )

    if bundle.get("result") or bundle.get("verifier_stdout"):
        tail: list[str] = []
        if bundle.get("result"):
            tail.append("Trial result: " + json.dumps(bundle["result"], ensure_ascii=False))
        if bundle.get("verifier_stdout"):
            tail.append("Verifier stdout:\n" + str(bundle["verifier_stdout"]))
        messages.append({"role": "system", "content": "\n\n".join(tail)})
    return messages
