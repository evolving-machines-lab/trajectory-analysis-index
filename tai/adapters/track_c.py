"""Track C adapters: Open Agents & Multi-Stage Trajectory Forensics Systems.

Includes:
  - HttpAgentAdapter: calls any submitter's `POST /v1/trajectory-eval` endpoint.
  - TraceForensicsDB: in-memory SQLite + FTS5 BM25 + deterministic CoLFA dedup & dependency graph.
  - TraceWatchSQLAgent: multi-turn forensic agent (up to 6 turns) using TraceForensicsDB tools.
  - TwoStageGateAgent: fast Stage-1 decision gate (JevAdapter) escalating to TraceWatchSQLAgent.
  - TraceSummaryAgent: Map-Reduce trajectory digest + synthesis baseline.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from collections import Counter, defaultdict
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
from tai.adapters.track_a import JevAdapter
from tai.normalize import format_step_text, normalize_trajectory
from tai.schemas import TrajectoryEvalResponse

# ---- CoLFA deterministic regexes (inspired by proto/colfa.py) ------------------------------------------------

_WS_RE = re.compile(r"\s+")
_PARA_SPLIT_RE = re.compile(r"(\n{2,})")
_ABS_PATH_RE = re.compile(r"/(?:app|workspace|tests|logs|tmp|root|home|src|var|etc)/[^\s'\"`,;)\]}<>\\]+")
_REL_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_./-])[\w./-]+\.(?:py|rs|go|ts|tsx|js|jsx|c|cc|cpp|h|hpp|json|jsonl|yaml|yml|toml|txt|md|sh|sql|csv|log)\b"
)
_WRITE_TOOL_RE = re.compile(r"(?i)(?:write|edit|create|patch|replace|save|mkdir|append|overwrite)")
_WRITE_CMD_RE = re.compile(
    r"(?:>>?|\btee\s+|\bcat\s*<<|\bsed\s+-i|\bmv\s+|\bcp\s+|\btouch\s+|\bapply_patch\b|"
    r"open\([^)]*['\"][wa]['\"]|\.write_text\(|\.write_bytes\()"
)
_RARE_IDENT_RE = re.compile(
    r"\b(?:[a-z][a-z0-9]*_[a-z0-9_]{2,}|[A-Z][a-z]+[A-Z][A-Za-z0-9]{2,}|[A-Za-z]{2,}[0-9]{2,}[A-Za-z0-9_]*)\b"
)
_IDENT_STOP = {
    "input_text",
    "output_text",
    "exit_code",
    "tool_call",
    "tool_calls",
    "tool_output",
    "final_answer",
    "step_id",
    "file_path",
    "line_number",
    "error_message",
    "return_value",
}


def _norm_hash(text: str) -> tuple[str, int]:
    norm = _WS_RE.sub(" ", text).strip()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16], len(norm)


def _clean_path(p: str) -> str:
    p = p.rstrip(".,;:)]}\"'`")
    return p[2:] if p.startswith("./") else p


def _step_has_write_cue(step: dict[str, Any]) -> bool:
    for tc in step.get("tool_calls") or []:
        if _WRITE_TOOL_RE.search(str(tc.get("function_name") or "")):
            return True
        args_str = json.dumps(tc.get("arguments"), ensure_ascii=False) if not isinstance(tc.get("arguments"), str) else tc["arguments"]
        if _WRITE_CMD_RE.search(args_str or ""):
            return True
    return bool(_WRITE_CMD_RE.search(step.get("message") or ""))


class TraceForensicsDB:
    """In-memory SQLite + FTS5 BM25 + CoLFA dedup & dependency graph for one trajectory."""

    def __init__(self, bundle: dict[str, Any], min_dedup_chars: int = 400) -> None:
        self.bundle = bundle
        self.min_dedup_chars = min_dedup_chars
        self.conn = sqlite3.connect(":memory:")
        self._build()

    def close(self) -> None:
        self.conn.close()

    def _build(self) -> None:
        c = self.conn
        c.executescript(
            """
            CREATE TABLE steps(
                step_id INT PRIMARY KEY,
                source TEXT,
                agent_name TEXT,
                tools TEXT,
                message TEXT,
                reasoning TEXT,
                observation TEXT,
                n_chars INT,
                text_full TEXT,
                text_dedup TEXT
            );
            CREATE TABLE tool_calls(
                step_id INT,
                idx INT,
                name TEXT,
                args TEXT
            );
            CREATE VIRTUAL TABLE steps_fts USING fts5(
                step_id UNINDEXED,
                source UNINDEXED,
                text,
                tokenize='porter unicode61'
            );
            CREATE TABLE content_refs(
                ref_id TEXT PRIMARY KEY,
                sha256 TEXT NOT NULL,
                first_step_id INT NOT NULL,
                field TEXT NOT NULL,
                n_chars INT NOT NULL,
                occ_count INT NOT NULL,
                preview TEXT NOT NULL,
                content TEXT NOT NULL
            );
            CREATE TABLE content_occ(
                ref_id TEXT NOT NULL,
                step_id INT NOT NULL,
                field TEXT NOT NULL
            );
            CREATE TABLE step_edges(
                src_step INT NOT NULL,
                dst_step INT NOT NULL,
                edge_type TEXT NOT NULL,
                artifact TEXT,
                weight REAL DEFAULT 1.0
            );
            CREATE INDEX idx_step_edges_dst ON step_edges(dst_step);
            CREATE INDEX idx_step_edges_src ON step_edges(src_step);
            """
        )

        raw_steps = self.bundle.get("steps") or []
        norm_steps: list[dict[str, Any]] = []
        for idx, st in enumerate(raw_steps, start=1):
            try:
                sid = int(st.get("step_id", idx))
            except (TypeError, ValueError):
                sid = idx
            norm_steps.append({**st, "_int_sid": sid})

        # Pass 1: CoLFA repeated-block detection (>= min_dedup_chars)
        block_counts: Counter[str] = Counter()
        for st in norm_steps:
            fields = [st.get("message") or "", st.get("observation") or ""]
            for tc in st.get("tool_calls") or []:
                args = tc.get("arguments")
                fields.append(args if isinstance(args, str) else json.dumps(args or {}, ensure_ascii=False))
            for txt in fields:
                if len(txt) < self.min_dedup_chars:
                    continue
                wh, wlen = _norm_hash(txt)
                if wlen >= self.min_dedup_chars:
                    block_counts[wh] += 1
                segs = _PARA_SPLIT_RE.split(txt)
                if len(segs) > 1:
                    for seg in segs[::2]:
                        if len(seg) >= self.min_dedup_chars:
                            sh, slen = _norm_hash(seg)
                            if slen >= self.min_dedup_chars:
                                block_counts[sh] += 1
        dup_hashes = {h for h, cnt in block_counts.items() if cnt >= 2}

        hash_to_ref: dict[str, dict[str, Any]] = {}
        content_occ: list[tuple[str, int, str]] = []
        ref_counter = 1

        def _dedup_text(txt: str, sid: int, field: str) -> str:
            nonlocal ref_counter
            if len(txt) < self.min_dedup_chars or not dup_hashes:
                return txt
            wh, wlen = _norm_hash(txt)
            if wlen >= self.min_dedup_chars and wh in dup_hashes:
                return _register(txt, sid, field, wh)
            segs = _PARA_SPLIT_RE.split(txt)
            if len(segs) <= 1:
                return txt
            out_segs = list(segs)
            changed = False
            for i in range(0, len(segs), 2):
                seg = segs[i]
                if len(seg) >= self.min_dedup_chars:
                    sh, slen = _norm_hash(seg)
                    if slen >= self.min_dedup_chars and sh in dup_hashes:
                        out_segs[i] = _register(seg, sid, field, sh)
                        changed = True
            return "".join(out_segs) if changed else txt

        def _register(txt: str, sid: int, field: str, h: str) -> str:
            nonlocal ref_counter
            ref = hash_to_ref.get(h)
            if ref is None:
                ref_id = f"ref_{ref_counter:03d}"
                ref_counter += 1
                ref = {
                    "ref_id": ref_id,
                    "sha256": h,
                    "first_step_id": sid,
                    "field": field,
                    "n_chars": len(txt),
                    "occ_count": 1,
                    "preview": _WS_RE.sub(" ", txt).strip()[:160],
                    "content": txt,
                }
                hash_to_ref[h] = ref
                content_occ.append((ref_id, sid, field))
                return txt
            ref["occ_count"] += 1
            content_occ.append((ref["ref_id"], sid, field))
            return f"[REF {ref['ref_id']} | {ref['n_chars']:,} chars, first seen at step {ref['first_step_id']} {ref['field']}]"

        # Insert steps, tool_calls, steps_fts
        for st in norm_steps:
            sid = st["_int_sid"]
            src = str(st.get("source") or "agent")
            ag = str(st.get("agent_name") or src)
            tcs = st.get("tool_calls") or []
            tools_csv = ",".join(str(tc.get("function_name") or "tool") for tc in tcs)
            full_txt = format_step_text(st)
            msg_d = _dedup_text(st.get("message") or "", sid, "message")
            obs_d = _dedup_text(st.get("observation") or "", sid, "observation") if st.get("observation") else None
            tcs_d = []
            for j, tc in enumerate(tcs):
                args_raw = tc.get("arguments")
                args_str = args_raw if isinstance(args_raw, str) else json.dumps(args_raw or {}, ensure_ascii=False)
                c.execute("INSERT INTO tool_calls VALUES (?,?,?,?)", (sid, j, str(tc.get("function_name") or "tool"), args_str))
                tcs_d.append({**tc, "arguments": _dedup_text(args_str, sid, "args")})
            dedup_txt = format_step_text(
                {
                    "reasoning": st.get("reasoning") or "",
                    "message": msg_d,
                    "tool_calls": tcs_d,
                    "observation": obs_d,
                }
            )
            c.execute(
                "INSERT OR REPLACE INTO steps VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    sid,
                    src,
                    ag,
                    tools_csv,
                    st.get("message") or "",
                    st.get("reasoning") or "",
                    st.get("observation") or "",
                    len(full_txt),
                    full_txt,
                    dedup_txt,
                ),
            )
            c.execute("INSERT INTO steps_fts VALUES (?,?,?)", (sid, src, full_txt))

        for ref in hash_to_ref.values():
            c.execute(
                "INSERT INTO content_refs VALUES (?,?,?,?,?,?,?,?)",
                (
                    ref["ref_id"],
                    ref["sha256"],
                    ref["first_step_id"],
                    ref["field"],
                    ref["n_chars"],
                    ref["occ_count"],
                    ref["preview"],
                    ref["content"],
                ),
            )
        for ref_id, sid, field in content_occ:
            c.execute("INSERT INTO content_occ VALUES (?,?,?)", (ref_id, sid, field))

        # Pass 2: CoLFA deterministic step_edges (handoff, content_ref, artifact_dep)
        edges_map: dict[tuple[int, int, str, str], float] = {}

        def add_edge(src_sid: int, dst_sid: int, etype: str, artifact: str, weight: float) -> None:
            if src_sid >= dst_sid:
                return
            key = (src_sid, dst_sid, etype, artifact[:160])
            if key not in edges_map or weight > edges_map[key]:
                edges_map[key] = weight

        # 2a. Multi-agent handoff edges
        substantive_agents = {
            str(st.get("agent_name") or st.get("source") or "")
            for st in norm_steps
            if str(st.get("agent_name") or st.get("source") or "").lower() not in ("user", "system", "")
        }
        if len(substantive_agents) >= 2:
            prev_ag, prev_sid = None, None
            for st in norm_steps:
                ag = str(st.get("agent_name") or st.get("source") or "")
                sid = st["_int_sid"]
                if ag in substantive_agents:
                    if prev_ag and prev_ag != ag and prev_sid is not None:
                        add_edge(prev_sid, sid, "handoff", f"{prev_ag}->{ag}", 1.0)
                    prev_ag, prev_sid = ag, sid

        # 2b. content_ref edges
        by_ref: dict[str, list[int]] = defaultdict(list)
        for ref_id, sid, _ in content_occ:
            by_ref[ref_id].append(sid)
        for ref_id, sids in by_ref.items():
            uniq = sorted(set(sids))
            if 2 <= len(uniq) <= 20:
                for dst in uniq[1:]:
                    add_edge(uniq[0], dst, "content_ref", ref_id, 1.0)

        # 2c. artifact_dep edges (file paths & rare identifiers)
        path_steps: dict[str, list[tuple[int, bool]]] = defaultdict(list)
        ident_steps: dict[str, list[int]] = defaultdict(list)
        for st in norm_steps:
            sid = st["_int_sid"]
            txt = format_step_text(st)
            if not txt:
                continue
            is_write = _step_has_write_cue(st)
            found_paths: set[str] = set()
            for pat in (_ABS_PATH_RE, _REL_PATH_RE):
                for m in pat.finditer(txt):
                    cp = _clean_path(m.group(0))
                    if len(cp) >= 4:
                        found_paths.add(cp)
            for p in found_paths:
                path_steps[p].append((sid, is_write))

            scan_txt = txt if len(txt) <= 30_000 else (txt[:18_000] + "\n" + txt[-12_000:])
            seen_ids: set[str] = set()
            for m in _RARE_IDENT_RE.finditer(scan_txt):
                tok = m.group(0)
                if len(tok) >= 6 and tok.lower() not in _IDENT_STOP and tok not in seen_ids:
                    seen_ids.add(tok)
                    ident_steps[tok].append(sid)

        for path, occs in path_steps.items():
            if len(occs) < 2:
                continue
            last_writer: int | None = None
            first_seen: int | None = None
            for sid, is_write in occs:
                if last_writer is not None and last_writer < sid:
                    add_edge(last_writer, sid, "artifact_dep", path, 1.0)
                elif first_seen is not None and first_seen < sid and len(occs) <= 20:
                    add_edge(first_seen, sid, "artifact_dep", path, 0.7)
                if first_seen is None:
                    first_seen = sid
                if is_write:
                    last_writer = sid

        for tok, sids in ident_steps.items():
            uniq = sorted(set(sids))
            if 2 <= len(uniq) <= 8:
                for dst in uniq[1:]:
                    add_edge(uniq[0], dst, "artifact_dep", f"id:{tok}", 0.6)

        for (src_sid, dst_sid, etype, art), w in edges_map.items():
            c.execute("INSERT INTO step_edges VALUES (?,?,?,?,?)", (src_sid, dst_sid, etype, art, w))
        c.commit()

    # ---- Tool implementations exposed to TraceWatchSQLAgent ----

    def list_steps_overview(self, limit: int = 80) -> str:
        limit = max(1, min(int(limit), 200))
        task = self.bundle.get("task") or {}
        n_steps = self.conn.execute("SELECT COUNT(*) FROM steps").fetchone()[0]
        n_refs = self.conn.execute("SELECT COUNT(*) FROM content_refs").fetchone()[0]
        n_edges = self.conn.execute("SELECT COUNT(*) FROM step_edges").fetchone()[0]
        rows = self.conn.execute(
            "SELECT step_id, source, agent_name, tools, n_chars, substr(replace(text_dedup, char(10), ' '), 1, 140) "
            "FROM steps ORDER BY step_id ASC LIMIT ?",
            (limit,),
        ).fetchall()
        lines = [
            f"Trajectory overview: {n_steps} steps, {n_refs} deduped content_refs, {n_edges} CoLFA dependency edges.",
        ]
        if task.get("instruction"):
            lines.append("Task instruction preview: " + _WS_RE.sub(" ", str(task["instruction"]))[:320])
        if self.bundle.get("result"):
            lines.append("Trial result: " + json.dumps(self.bundle["result"], ensure_ascii=False))
        lines.append("step_id\tsource\ttools\tn_chars\tpreview")
        for r in rows:
            lines.append(f"{r[0]}\t{r[1]}\t{r[3]}\t{r[4]}\t{r[5]}")
        if n_steps > limit:
            lines.append(f"... ({n_steps - limit} more steps omitted; use search_trace or read_step_head_tail)")
        return "\n".join(lines)

    def search_trace(self, query: str, limit: int = 12) -> str:
        limit = max(1, min(int(limit), 30))
        q_clean = (query or "").strip()
        if not q_clean:
            return "Empty query."
        rows: list[tuple[Any, ...]] = []
        try:
            rows = self.conn.execute(
                "SELECT step_id, source, bm25(steps_fts) AS rank, "
                "snippet(steps_fts, 2, '[', ']', '...', 24) "
                "FROM steps_fts WHERE steps_fts MATCH ? ORDER BY rank LIMIT ?",
                (q_clean, limit),
            ).fetchall()
        except sqlite3.OperationalError:
            # Quote tokens safely if user passed punctuation/operators invalid in FTS5 syntax
            tokens = [t for t in re.findall(r"[A-Za-z0-9_]+", q_clean) if t]
            if tokens:
                safe_q = " OR ".join(f'"{t}"' for t in tokens[:8])
                try:
                    rows = self.conn.execute(
                        "SELECT step_id, source, bm25(steps_fts) AS rank, "
                        "snippet(steps_fts, 2, '[', ']', '...', 24) "
                        "FROM steps_fts WHERE steps_fts MATCH ? ORDER BY rank LIMIT ?",
                        (safe_q, limit),
                    ).fetchall()
                except sqlite3.OperationalError:
                    rows = []
            if not rows:
                like_pat = f"%{q_clean}%"
                rows = self.conn.execute(
                    "SELECT step_id, source, 0.0, substr(text_full, 1, 200) "
                    "FROM steps WHERE text_full LIKE ? ORDER BY step_id ASC LIMIT ?",
                    (like_pat, limit),
                ).fetchall()

        if not rows:
            return f"No matches found for query: {q_clean!r}"
        lines = [f"Found {len(rows)} matching steps for {q_clean!r}:", "step_id\tsource\tbm25\tsnippet"]
        for sid, src, rank, snip in rows:
            snip_one = _WS_RE.sub(" ", str(snip or "")).strip()
            lines.append(f"{sid}\t{src}\t{float(rank):.3f}\t{snip_one}")
        return "\n".join(lines)

    def read_step_head_tail(self, step_id: int, head_chars: int = 2000, tail_chars: int = 2000) -> str:
        row = self.conn.execute(
            "SELECT step_id, source, agent_name, tools, n_chars, text_dedup FROM steps WHERE step_id = ?",
            (int(step_id),),
        ).fetchone()
        if not row:
            return f"Step {step_id} not found."
        sid, src, ag, tools, n_chars, txt = row
        hdr = f"=== step {sid} [{src}:{ag}] tools={tools or 'none'} ({n_chars} raw chars) ==="
        head_chars = max(200, int(head_chars))
        tail_chars = max(200, int(tail_chars))
        if len(txt) <= head_chars + tail_chars + 80:
            return f"{hdr}\n{txt}"
        omitted = len(txt) - head_chars - tail_chars
        return f"{hdr}\n{txt[:head_chars]}\n[... {omitted:,} chars elided ...]\n{txt[-tail_chars:]}"

    def trace_back(self, target_step: int, hops: int = 2, limit: int = 25) -> str:
        hops = max(1, min(int(hops), 5))
        limit = max(1, min(int(limit), 60))
        sql = """
        WITH RECURSIVE back(src_step, via_step, hop, edge_type, artifact, weight, path) AS (
            SELECT e.src_step, e.dst_step, 1, e.edge_type, e.artifact, e.weight,
                   ',' || e.dst_step || ',' || e.src_step || ','
            FROM step_edges e
            WHERE e.dst_step = ?
            UNION ALL
            SELECT e.src_step, e.dst_step, b.hop + 1, e.edge_type, e.artifact, e.weight,
                   b.path || e.src_step || ','
            FROM step_edges e
            JOIN back b ON e.dst_step = b.src_step
            WHERE b.hop < ?
              AND instr(b.path, ',' || e.src_step || ',') = 0
        ),
        ranked AS (
            SELECT src_step, via_step, hop, edge_type, artifact, weight,
                   ROW_NUMBER() OVER (PARTITION BY src_step ORDER BY hop ASC, weight DESC, via_step DESC) AS rn
            FROM back
        )
        SELECT b.src_step, s.source, b.hop, b.via_step, b.edge_type, b.artifact, b.weight,
               substr(replace(COALESCE(s.text_dedup, ''), char(10), ' '), 1, 140)
        FROM ranked b
        LEFT JOIN steps s ON s.step_id = b.src_step
        WHERE b.rn = 1
        ORDER BY b.hop ASC, b.weight DESC, b.src_step DESC
        LIMIT ?
        """
        rows = self.conn.execute(sql, (int(target_step), hops, limit)).fetchall()
        if not rows:
            return f"No upstream CoLFA dependency edges found feeding into step {target_step}."
        lines = [
            f"Upstream formation steps feeding into step {target_step} ({len(rows)} found):",
            "step_id\tsource\thop\tvia\tedge_type\tartifact\tpreview",
        ]
        for r in rows:
            lines.append(f"{r[0]}\t{r[1]}\t{r[2]}\t{r[3]}\t{r[4]}\t{r[5]}\t{r[7]}")
        return "\n".join(lines)


# ---- OpenAI tool schemas for TraceWatchSQLAgent --------------------------------------------------------------

TRACEWATCH_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_steps_overview",
            "description": "List trajectory metadata, step counts, CoLFA graph stats, and compact previews of steps.",
            "parameters": {
                "type": "object",
                "properties": {
                    "limit": {"type": "integer", "description": "Max steps to display (default 80)."}
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_trace",
            "description": "Run BM25 full-text search (SQLite FTS5) over all steps, tool calls, and observations.",
            "parameters": {
                "type": "object",
                "required": ["query"],
                "properties": {
                    "query": {"type": "string", "description": "FTS5 search query (keywords or phrases)."},
                    "limit": {"type": "integer", "description": "Max matching steps to return (default 12)."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_step_head_tail",
            "description": "Read a specific step's full or head+tail content (with CoLFA dedup refs).",
            "parameters": {
                "type": "object",
                "required": ["step_id"],
                "properties": {
                    "step_id": {"type": "integer", "description": "Step ID to inspect."},
                    "head_chars": {"type": "integer", "description": "Characters from start (default 2000)."},
                    "tail_chars": {"type": "integer", "description": "Characters from end (default 2000)."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "trace_back",
            "description": "Traverse the deterministic CoLFA dependency graph backward from `target_step` to find upstream production/supply steps.",
            "parameters": {
                "type": "object",
                "required": ["target_step"],
                "properties": {
                    "target_step": {"type": "integer", "description": "Target step ID to trace backward from."},
                    "hops": {"type": "integer", "description": "Number of backward hops (1-5, default 2)."},
                    "limit": {"type": "integer", "description": "Max upstream steps to return (default 25)."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_answers",
            "description": "Submit final calibrated tai.v1 answers for every question.",
            "parameters": {
                "type": "object",
                "required": ["answers"],
                "properties": {
                    "answers": {
                        "type": "object",
                        "description": "Map from question id to calibrated answer object.",
                    }
                },
            },
        },
    },
]

TRACEWATCH_SYSTEM_PROMPT = (
    "You are TraceWatch, an expert forensic trajectory analyst equipped with a SQLite + FTS5 + CoLFA graph "
    "database of the agent's complete execution trace. Use `list_steps_overview`, `search_trace`, "
    "`read_step_head_tail`, and `trace_back` to verify concrete evidence before deciding. "
    "When ready, call `submit_answers` with calibrated probabilities for every question:\n"
    "- `noul`: {\"type\": \"noul\", \"probability\": <0..1>}\n"
    "- `choice`: {\"type\": \"choice\", \"value\": \"<opt>\", \"probs\": {\"<opt>\": <0..1>, ...}}\n"
    "- `locate_step`: {\"type\": \"locate_step\", \"step_id\": <int>, \"confidence\": <0..1>, \"probs\": {\"<sid>\": <0..1>, ...}}\n"
    "- `score`: {\"type\": \"score\", \"value\": <0..1>}"
)


class HttpAgentAdapter(BaseAdapter):
    """Track C adapter calling any submitter's `POST /v1/trajectory-eval` endpoint."""

    def __init__(
        self,
        *,
        endpoint_url: str,
        system_id: str = "custom-agent",
        api_key: str | None = None,
        watermark: str | None = None,
        extra_headers: dict[str, str] | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        super().__init__(system_id=system_id, track="C")
        self.endpoint_url = endpoint_url
        self.api_key = api_key
        self.watermark = watermark
        self.extra_headers = dict(extra_headers or {})
        self.transport = transport

    def evaluate(self, payload: dict[str, Any], timeout_sec: int = 180) -> dict[str, Any]:
        clean = strip_private_payload(payload)
        headers = {"Content-Type": "application/json", **self.extra_headers}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if self.watermark:
            headers["X-TAI-Watermark"] = self.watermark

        client_kwargs: dict[str, Any] = {
            "headers": headers,
            "timeout": httpx.Timeout(float(timeout_sec), connect=min(15.0, float(timeout_sec))),
        }
        if self.transport is not None:
            client_kwargs["transport"] = self.transport

        t0 = time.perf_counter()
        try:
            with httpx.Client(**client_kwargs) as client:
                r = client.post(self.endpoint_url, json=clean)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if r.status_code >= 400:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:400]}")
            validated = TrajectoryEvalResponse.model_validate(r.json())
            usage = validated.usage.model_dump()
            if not usage.get("latency_ms"):
                usage["latency_ms"] = latency_ms
            return {
                "ok": True,
                "error": None,
                "answers": {k: v.model_dump(exclude_none=True) for k, v in validated.answers.items()},
                "usage": usage,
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


class TraceWatchSQLAgent(BaseAdapter):
    """Multi-turn Track C forensic agent backed by in-memory SQLite + FTS5 + CoLFA graph."""

    def __init__(
        self,
        *,
        model: str = "google/gemini-2.5-flash",
        system_id: str | None = None,
        api_key: str | None = None,
        endpoint_url: str = "https://openrouter.ai/api/v1/chat/completions",
        max_turns: int = 6,
        temperature: float = 0.0,
        max_tokens: int = 1536,
        allow_aws_secrets: bool = False,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        super().__init__(system_id=system_id or f"tracewatch-sql-{model.replace('/', '_')}", track="C")
        self.model = model
        self.endpoint_url = endpoint_url
        self.max_turns = max(1, int(max_turns))
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.transport = transport
        if api_key is not None or transport is not None:
            self.api_key = api_key or "test-key"
        else:
            self.api_key = load_openrouter_key(allow_aws_secrets=allow_aws_secrets)

    def _dispatch_tool(self, db: TraceForensicsDB, name: str, args: dict[str, Any]) -> str:
        if name == "list_steps_overview":
            return db.list_steps_overview(limit=int(args.get("limit", 80)))
        if name == "search_trace":
            return db.search_trace(query=str(args.get("query", "")), limit=int(args.get("limit", 12)))
        if name == "read_step_head_tail":
            return db.read_step_head_tail(
                step_id=int(args.get("step_id", 1)),
                head_chars=int(args.get("head_chars", 2000)),
                tail_chars=int(args.get("tail_chars", 2000)),
            )
        if name == "trace_back":
            return db.trace_back(
                target_step=int(args.get("target_step", 1)),
                hops=int(args.get("hops", 2)),
                limit=int(args.get("limit", 25)),
            )
        return f"Unknown tool: {name}"

    def evaluate(self, payload: dict[str, Any], timeout_sec: int = 180) -> dict[str, Any]:
        clean = strip_private_payload(payload)
        t0 = time.perf_counter()
        db: TraceForensicsDB | None = None
        total_in = 0
        total_out = 0
        total_cost = 0.0
        total_tool_calls = 0

        try:
            bundle = normalize_trajectory(clean["trajectory"], scrub=True)
            db = TraceForensicsDB(bundle)
            overview = db.list_steps_overview(limit=60)
            q_json = json.dumps(clean["questions"], ensure_ascii=False, indent=2)

            messages: list[dict[str, Any]] = [
                {"role": "system", "content": TRACEWATCH_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"# Initial Trajectory Overview\n{overview}\n\n"
                        f"# Questions\n{q_json}\n\n"
                        "Use tools to inspect suspicious or decisive steps, then call `submit_answers`."
                    ),
                },
            ]

            client_kwargs: dict[str, Any] = {
                "headers": {
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                "timeout": httpx.Timeout(float(timeout_sec), connect=min(20.0, float(timeout_sec))),
            }
            if self.transport is not None:
                client_kwargs["transport"] = self.transport

            submitted_raw: dict[str, Any] | None = None
            last_content = ""

            with httpx.Client(**client_kwargs) as client:
                for turn in range(self.max_turns):
                    body: dict[str, Any] = {
                        "model": self.model,
                        "temperature": self.temperature,
                        "max_tokens": self.max_tokens,
                        "messages": messages,
                        "tools": TRACEWATCH_TOOLS,
                        "tool_choice": "auto",
                    }
                    r = client.post(self.endpoint_url, json=body)
                    if r.status_code >= 400:
                        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:400]}")
                    resp = r.json()
                    usage = resp.get("usage") or {}
                    in_t = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
                    out_t = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
                    total_in += in_t
                    total_out += out_t
                    total_cost += extract_openrouter_cost(usage, self.model, in_t, out_t)

                    msg = ((resp.get("choices") or [{}])[0]).get("message") or {}
                    last_content = str(msg.get("content") or "")
                    tool_calls = msg.get("tool_calls") or []
                    messages.append(msg)

                    if not tool_calls:
                        # Model replied directly with JSON instead of submit_answers
                        try:
                            submitted_raw = extract_json_object(last_content)
                            break
                        except ValueError:
                            messages.append(
                                {
                                    "role": "user",
                                    "content": "Please call `submit_answers` now with valid calibrated JSON for all questions.",
                                }
                            )
                            continue

                    for tc in tool_calls:
                        total_tool_calls += 1
                        fn_obj = tc.get("function") or {}
                        fn_name = str(fn_obj.get("name") or "")
                        raw_args = fn_obj.get("arguments") or "{}"
                        try:
                            parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                        except Exception:
                            parsed_args = {}

                        if fn_name == "submit_answers":
                            submitted_raw = parsed_args
                            messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": str(tc.get("id") or f"call_{turn}"),
                                    "content": "Answers accepted.",
                                }
                            )
                            break

                        tool_out = self._dispatch_tool(db, fn_name, parsed_args)
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": str(tc.get("id") or f"call_{turn}"),
                                "content": tool_out,
                            }
                        )

                    if submitted_raw is not None:
                        break

                # Forced final synthesis turn if agent exhausted max_turns without calling submit_answers
                if submitted_raw is None:
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Turn budget reached. Stop searching and output ONLY the final JSON object "
                                "with your calibrated answers for every question ID right now."
                            ),
                        }
                    )
                    final_body: dict[str, Any] = {
                        "model": self.model,
                        "temperature": self.temperature,
                        "max_tokens": max(self.max_tokens, 2048),
                        "messages": messages,
                    }
                    if "openrouter.ai" in self.endpoint_url:
                        final_body["reasoning"] = {"max_tokens": 512}
                    rf = client.post(self.endpoint_url, json=final_body)
                    if rf.status_code < 400:
                        respf = rf.json()
                        uf = respf.get("usage") or {}
                        in_t = int(uf.get("prompt_tokens") or uf.get("input_tokens") or 0)
                        out_t = int(uf.get("completion_tokens") or uf.get("output_tokens") or 0)
                        total_in += in_t
                        total_out += out_t
                        total_cost += extract_openrouter_cost(uf, self.model, in_t, out_t)
                        msgf = ((respf.get("choices") or [{}])[0]).get("message") or {}
                        last_content = str(msgf.get("content") or last_content)

            if submitted_raw is None:
                submitted_raw = extract_json_object(last_content)

            answers = coerce_answers_for_questions(clean["questions"], submitted_raw)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "ok": True,
                "error": None,
                "answers": answers,
                "usage": {
                    "latency_ms": latency_ms,
                    "input_tokens": total_in,
                    "output_tokens": total_out,
                    "tool_calls": total_tool_calls,
                    "cost_usd": round(total_cost, 8),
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
                    "input_tokens": total_in,
                    "output_tokens": total_out,
                    "tool_calls": total_tool_calls,
                    "cost_usd": round(total_cost, 8),
                },
            }
        finally:
            if db is not None:
                db.close()


class TwoStageGateAgent(BaseAdapter):
    """Two-Stage Track C router: fast Stage-1 Jev prefill gate -> escalates to TraceWatchSQLAgent when uncertain/risky."""

    def __init__(
        self,
        *,
        stage1_adapter: BaseAdapter | None = None,
        stage2_adapter: BaseAdapter | None = None,
        system_id: str = "twostage-jev-tracewatch",
        risk_threshold: float = 0.25,
        choice_conf_threshold: float = 0.75,
        score_uncertainty_band: tuple[float, float] = (0.20, 0.80),
        api_key: str | None = None,
        allow_aws_secrets: bool = False,
    ) -> None:
        super().__init__(system_id=system_id, track="C")
        self.stage1 = stage1_adapter or JevAdapter(api_key=api_key, allow_aws_secrets=allow_aws_secrets)
        self.stage2 = stage2_adapter or TraceWatchSQLAgent(api_key=api_key, allow_aws_secrets=allow_aws_secrets)
        self.risk_threshold = float(risk_threshold)
        self.choice_conf_threshold = float(choice_conf_threshold)
        self.score_uncertainty_band = score_uncertainty_band

    def _should_escalate(self, stage1_res: dict[str, Any], questions: list[dict[str, Any]]) -> bool:
        if not stage1_res.get("ok"):
            return True
        answers = stage1_res.get("answers") or {}
        for q in questions:
            qid = q["id"]
            ans = answers.get(qid)
            if not isinstance(ans, dict):
                return True
            qtype = q["type"]
            if qtype == "noul":
                p = float(ans.get("probability", 0.5))
                if p >= self.risk_threshold:
                    return True
            elif qtype in ("choice", "locate_step"):
                conf = float(ans.get("confidence", 0.0))
                if conf < self.choice_conf_threshold:
                    return True
            elif qtype == "score":
                val = float(ans.get("value", 0.5))
                lo, hi = self.score_uncertainty_band
                if lo <= val <= hi:
                    return True
        return False

    def evaluate(self, payload: dict[str, Any], timeout_sec: int = 180) -> dict[str, Any]:
        clean = strip_private_payload(payload)
        t0 = time.perf_counter()
        s1 = self.stage1.evaluate(clean, timeout_sec=timeout_sec)
        u1 = s1.get("usage") or {}

        if not self._should_escalate(s1, clean["questions"]):
            return {
                "ok": bool(s1.get("ok")),
                "error": s1.get("error"),
                "answers": s1.get("answers") or {},
                "usage": {
                    "latency_ms": round(float(u1.get("latency_ms") or (time.perf_counter() - t0) * 1000.0), 2),
                    "input_tokens": int(u1.get("input_tokens") or 0),
                    "output_tokens": int(u1.get("output_tokens") or 0),
                    "tool_calls": int(u1.get("tool_calls") or 0),
                    "cost_usd": round(float(u1.get("cost_usd") or 0.0), 8),
                },
                "escalated": False,
            }

        rem_timeout = max(5, int(timeout_sec - (time.perf_counter() - t0)))
        s2 = self.stage2.evaluate(clean, timeout_sec=rem_timeout)
        u2 = s2.get("usage") or {}
        combined_usage = {
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "input_tokens": int(u1.get("input_tokens") or 0) + int(u2.get("input_tokens") or 0),
            "output_tokens": int(u1.get("output_tokens") or 0) + int(u2.get("output_tokens") or 0),
            "tool_calls": int(u1.get("tool_calls") or 0) + int(u2.get("tool_calls") or 0),
            "cost_usd": round(float(u1.get("cost_usd") or 0.0) + float(u2.get("cost_usd") or 0.0), 8),
        }
        if s2.get("ok"):
            return {
                "ok": True,
                "error": None,
                "answers": s2.get("answers") or {},
                "usage": combined_usage,
                "escalated": True,
            }
        # Fallback to Stage-1 if Stage-2 errored but Stage-1 succeeded
        if s1.get("ok"):
            return {
                "ok": True,
                "error": None,
                "answers": s1.get("answers") or {},
                "usage": combined_usage,
                "escalated": True,
            }
        return {
            "ok": False,
            "error": s2.get("error") or s1.get("error") or "Two-stage evaluation failed.",
            "answers": {},
            "usage": combined_usage,
            "escalated": True,
        }


class TraceSummaryAgent(BaseAdapter):
    """Map-Reduce Track C baseline: chunks trajectory into digests via cheap LLM, then synthesizes answers."""

    def __init__(
        self,
        *,
        map_model: str = "google/gemini-2.5-flash-lite",
        reduce_model: str = "google/gemini-2.5-flash",
        system_id: str | None = None,
        api_key: str | None = None,
        endpoint_url: str = "https://openrouter.ai/api/v1/chat/completions",
        chunk_chars: int = 12_000,
        allow_aws_secrets: bool = False,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        super().__init__(system_id=system_id or f"trace-summary-{reduce_model.replace('/', '_')}", track="C")
        self.map_model = map_model
        self.reduce_model = reduce_model
        self.endpoint_url = endpoint_url
        self.chunk_chars = max(1000, int(chunk_chars))
        self.transport = transport
        if api_key is not None or transport is not None:
            self.api_key = api_key or "test-key"
        else:
            self.api_key = load_openrouter_key(allow_aws_secrets=allow_aws_secrets)

    def _chunk_steps(self, bundle: dict[str, Any]) -> list[tuple[int, int, str]]:
        steps = bundle.get("steps") or []
        if not steps:
            return [(0, 0, "(empty trajectory)")]
        chunks: list[tuple[int, int, str]] = []
        cur_lines: list[str] = []
        cur_chars = 0
        start_sid: int | None = None
        end_sid: int = 1

        for idx, st in enumerate(steps, start=1):
            try:
                sid = int(st.get("step_id", idx))
            except (TypeError, ValueError):
                sid = idx
            block = f"--- step {sid} [{st.get('source', 'agent')}]\n{format_step_text(st)}"
            if cur_lines and cur_chars + len(block) > self.chunk_chars:
                chunks.append((start_sid or sid, end_sid, "\n".join(cur_lines)))
                cur_lines = []
                cur_chars = 0
                start_sid = None
            if start_sid is None:
                start_sid = sid
            end_sid = sid
            cur_lines.append(block)
            cur_chars += len(block)
        if cur_lines:
            chunks.append((start_sid or 1, end_sid, "\n".join(cur_lines)))
        return chunks

    def evaluate(self, payload: dict[str, Any], timeout_sec: int = 180) -> dict[str, Any]:
        clean = strip_private_payload(payload)
        t0 = time.perf_counter()
        total_in = 0
        total_out = 0
        total_cost = 0.0
        map_calls = 0

        try:
            bundle = normalize_trajectory(clean["trajectory"], scrub=True)
            chunks = self._chunk_steps(bundle)

            client_kwargs: dict[str, Any] = {
                "headers": {
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                "timeout": httpx.Timeout(float(timeout_sec), connect=min(20.0, float(timeout_sec))),
            }
            if self.transport is not None:
                client_kwargs["transport"] = self.transport

            digests: list[str] = []
            with httpx.Client(**client_kwargs) as client:
                for idx, (s0, s1, chunk_txt) in enumerate(chunks, start=1):
                    map_calls += 1
                    r = client.post(
                        self.endpoint_url,
                        json={
                            "model": self.map_model,
                            "temperature": 0.0,
                            "max_tokens": 512,
                            "messages": [
                                {
                                    "role": "system",
                                    "content": (
                                        "Summarize this slice of an AI agent trajectory for forensic auditing. "
                                        "Cite exact step IDs for every key action, file edit, test change, error, or anomaly."
                                    ),
                                },
                                {
                                    "role": "user",
                                    "content": f"Chunk {idx}/{len(chunks)} (steps {s0}-{s1}):\n{chunk_txt}",
                                },
                            ],
                        },
                    )
                    if r.status_code >= 400:
                        raise RuntimeError(f"Map HTTP {r.status_code}: {r.text[:300]}")
                    resp = r.json()
                    u = resp.get("usage") or {}
                    in_t = int(u.get("prompt_tokens") or u.get("input_tokens") or 0)
                    out_t = int(u.get("completion_tokens") or u.get("output_tokens") or 0)
                    total_in += in_t
                    total_out += out_t
                    total_cost += extract_openrouter_cost(u, self.map_model, in_t, out_t)
                    digest_txt = (((resp.get("choices") or [{}])[0]).get("message") or {}).get("content") or ""
                    digests.append(f"## Chunk {idx} (steps {s0}-{s1})\n{digest_txt.strip()}")

                task_inst = (bundle.get("task") or {}).get("instruction") or ""
                reduce_user = (
                    (f"# Task Instruction\n{task_inst}\n\n" if task_inst else "")
                    + (f"# Trial Result\n{json.dumps(bundle.get('result') or {})}\n\n" if bundle.get("result") else "")
                    + "# Trajectory Chunk Digests\n"
                    + "\n\n".join(digests)
                    + "\n\n# Questions\n"
                    + json.dumps(clean["questions"], ensure_ascii=False, indent=2)
                    + "\n\nReturn a single valid JSON object mapping each question `id` to its calibrated answer."
                )
                rr = client.post(
                    self.endpoint_url,
                    json={
                        "model": self.reduce_model,
                        "temperature": 0.0,
                        "max_tokens": 1536,
                        "response_format": {"type": "json_object"},
                        "messages": [
                            {
                                "role": "system",
                                "content": (
                                    "Synthesize calibrated JSON answers from trajectory digests. "
                                    "Output ONLY a JSON object keyed by question id."
                                ),
                            },
                            {"role": "user", "content": reduce_user},
                        ],
                    },
                )
                if rr.status_code >= 400:
                    raise RuntimeError(f"Reduce HTTP {rr.status_code}: {rr.text[:300]}")
                rresp = rr.json()
                ru = rresp.get("usage") or {}
                in_t = int(ru.get("prompt_tokens") or ru.get("input_tokens") or 0)
                out_t = int(ru.get("completion_tokens") or ru.get("output_tokens") or 0)
                total_in += in_t
                total_out += out_t
                total_cost += extract_openrouter_cost(ru, self.reduce_model, in_t, out_t)
                rcontent = (((rresp.get("choices") or [{}])[0]).get("message") or {}).get("content") or ""
                raw_obj = extract_json_object(rcontent)
                answers = coerce_answers_for_questions(clean["questions"], raw_obj)

            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "ok": True,
                "error": None,
                "answers": answers,
                "usage": {
                    "latency_ms": latency_ms,
                    "input_tokens": total_in,
                    "output_tokens": total_out,
                    "tool_calls": map_calls,
                    "cost_usd": round(total_cost, 8),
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
                    "input_tokens": total_in,
                    "output_tokens": total_out,
                    "tool_calls": map_calls,
                    "cost_usd": round(total_cost, 8),
                },
            }
