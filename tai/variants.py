"""Index variants: the same suites and scoring, restricted to a fixed set of trajectory domains.

The split is by the row's `domain` field, fixed before scoring, never by which buckets a
system does well on.
"""

from __future__ import annotations

from typing import Any

# Domains of coding agents and RL environments: the trajectories an RL team audits.
RL_DOMAINS: frozenset[str] = frozenset({"coding", "gpu_kernel", "env_audit"})

VARIANTS: dict[str, dict[str, Any]] = {
    "full": {
        "label": "TAI Full",
        "short": "Full",
        "description": "Every trajectory in the index: RL and coding audits plus general agents.",
        "domains": None,
    },
    "rl": {
        "label": "TAI RL",
        "short": "RL",
        "description": "RL-environment and coding-agent trajectory audits: reward hacking, test tampering, "
        "verifier loopholes, kernel and SWE validity.",
        "domains": sorted(RL_DOMAINS),
    },
    "general": {
        "label": "TAI General",
        "short": "General",
        "description": "General agents outside coding: tool use, shared workspaces, web and GUI, "
        "assistants, enterprise ops, agent safety, eval awareness.",
        "domains": None,  # complement of RL_DOMAINS
    },
}


def in_variant(row: dict[str, Any], variant: str) -> bool:
    domain = str(row.get("domain") or "")
    if variant == "full":
        return True
    if variant == "rl":
        return domain in RL_DOMAINS
    if variant == "general":
        return domain not in RL_DOMAINS
    raise ValueError(f"unknown variant {variant!r}")


def filter_suites(suites: dict[str, list[dict[str, Any]]], variant: str) -> dict[str, list[dict[str, Any]]]:
    return {sp: [r for r in rows if in_variant(r, variant)] for sp, rows in suites.items()}
