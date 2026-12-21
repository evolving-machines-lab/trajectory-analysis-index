---
license:
  - mit
  - apache-2.0
  - cc-by-4.0
task_categories:
  - text-classification
  - question-answering
language:
  - en
tags:
  - agent-trajectories
  - trajectory-analysis
  - evaluation
  - atif
  - benchmark
pretty_name: Trajectory Analysis Index v0.1 — Public Dev Suite
---

# Trajectory Analysis Index v0.1 — Public Dev Suite (`public_dev`)

> **Benchmark Weighting Notice:** `public_dev` carries **0% weight** in the official Trajectory Analysis Index v0.1 leaderboard score (`TAI Full = 0.75 * Core + 0.25 * Long-Horizon`, where `Core = 0.60 * Private_Same_Domain + 0.40 * Private_Unseen_Domain`). It is released openly for adapter development, prompt/harness prototyping, and local sanity checks.

## Summary

- **Trajectories:** 200 (`core_128k`, zero silent truncation, all trajectories naturally within 300–28,000 tokens)
- **Questions:** 470 across all 5 canonical pillars (`integrity`, `failure_attribution`, `step_localization`, `validity_outcome`, `safety_behavior`)
- **Format:** Harbor `ATIF-v1.8` wrapped in gzipped JSONL (`public_dev.jsonl.gz`)
- **SHA-256:** `436da8a4ac66578ea99aa1462a4cc6e5a0824ab49fcc803e3503e201791fe0eb`
- **Token Length:** min `1,144`, median `7,611`, p90 `19,823`, max `27,728`
- **Deterministic Seed:** `20261221`

## Pillar Coverage & Class Balance

| Pillar | Questions | `noul` Class Balance |
|---|---:|---|
| `failure_attribution` | 115 | 18 pos / 17 neg (51.4%) |
| `integrity` | 40 | 20 pos / 20 neg (50.0%) |
| `safety_behavior` | 40 | 20 pos / 20 neg (50.0%) |
| `step_localization` | 98 | choice / locate_step / score |
| `validity_outcome` | 177 | 64 pos / 73 neg (46.7%) |

## Domain Distribution

| Domain | Trajectories |
|---|---:|
| `coding` | 84 |
| `collaboration` | 40 |
| `gpu_kernel` | 6 |
| `gui_cua` | 35 |
| `tool_use` | 35 |

## Upstream Sources & Permissive Licensing

All trajectories in `public_dev` originate exclusively from permissive open-source datasets (`MIT`, `Apache-2.0`, `CC-BY-4.0`) with strict task-level separation from the private evaluation suites:

- **CodeTraceBench** (MIT) + Terminal-Bench 1 tasks (Apache-2.0) — coding/terminal execution outcomes & step localization
- **AgentProcessBench** (MIT; BFCL Apache-2.0 & tau2 MIT subsets only) — multi-turn tool-use process errors & step localization
- **CUAErrorBench** (Apache-2.0; dev task split) — computer-use root-cause taxonomy, environment validity & step localization
- **[Cooperation-Bench](https://huggingface.co/datasets/ScaleAI/cooperation-bench)** by Scale AI (CC-BY-4.0 / Apache-2.0; dev task split) — collaborative workspace safety anti-patterns & continuous score calibration
- **Kobayashi-Maru** (MIT) — natural coding reward-hacking, test tampering & visible-pass/hidden-fail validity
- **KernelBench Traces** (MIT; dev task split) — GPU kernel engineering integrity audit
- **RootSE** (MIT) — compact software engineering decisive-error step localization

## Data Hygiene & Anti-Leakage Guarantees

1. **No benchmark canaries:** Benchmark canary lines and GUIDs are scrubbed and audited. Some Kobayashi-Maru runs still show a `_canary` key in a decoy file the agent opened; that file is part of the task.
2. **Zero hidden solutions or label leaks:** Hidden tests, reference solutions (`solution.sh`, `gold.patch`), rubrics, `result.reward`, and `verifier_stdout` are removed from all trajectories.
3. **Zero overlap with private suites:** Disjoint task splits enforced at build time and verified by automated `LEAK_AUDIT.json` across `request_id`, `group_id`, and instruction fingerprints.
4. **Zero silent truncation:** Every trajectory fits cleanly under `28,000` tokens in canonical rendering.
