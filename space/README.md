---
title: Trajectory Analysis Index
emoji: 🧭
colorFrom: indigo
colorTo: slate
sdk: static
header: mini
short_description: Three-track benchmark for AI agent trajectory analysis: Decision Models, Fixed-Harness LLMs, and Open Agents
thumbnail: https://huggingface.co/spaces/evolving-machines/trajectory-analysis-index/resolve/main/og.png
---

# Trajectory Analysis Index (v0.1)

A static, zero-build-step Hugging Face Space displaying the **Trajectory Analysis Index** — a three-track benchmark for evaluating AI systems that analyze, audit, and localize failures across agent execution trajectories.

## Tracks

- **Track A — Decision Models**: Specialized prefill/classifier/reward models evaluated natively on trajectory-question tuples at sub-second latency and pennies per 100 traces.
- **Track B — Fixed-Harness LLMs**: Frontier and open-weight LLMs evaluated through a frozen, canonical single-pass harness (`tai.v1`) for apples-to-apples base model comparison.
- **Track C — Open Agents**: Unrestricted multi-step forensic agents (SQL/FTS search, sub-agents, iterative retrieval) evaluated via `POST /v1/trajectory-eval` (`ATIF-v1.8` / `OTLP`).

## Horizons

- **Core Horizon (≤128K tokens · 5 Pillars)**: Evaluated on a 60/40 Private Same-Domain / Private Unseen-Domain split equated via stock-model anchors (Public Dev carries 0% leaderboard weight).
- **Long-Horizon (128K–2.5M tokens · Forensic)**: Deep forensic evaluation across `holdout-main` (~400K), `holdout-big` (1M–2.5M), and `longlabel` (natural long trajectories).

## Files

- `index.html` — Main interactive leaderboard, Pareto frontier explorer, expandable 5-pillar & calibration drawers, and Long-Horizon tab.
- `methodology.html` — Benchmark design, 5 capability pillars, `tai.v1` primitives, equating formula, anti-gaming policy, and spend-cap sustainability model.
- `submit.html` — Tabbed submission guide for Tracks A, B, and C with copyable CLI snippets.
- `style.css` — Light (warm editorial paper) and Dark (clean slate) design system.
- `data/index.json` — Exported live leaderboard payload (automatically falls back to `data/sample_index.json` for local preview).
- `data/methodology.json` — Structured methodology specification.
- `render_og.mjs` — Playwright generator for the `1200×630` social preview card (`og.png`).
- `qa_space.mjs` — Automated Playwright QA verification & screenshot capture script.

## Local Preview & Verification

```bash
# Serve locally (Python stdlib)
python3 -m http.server 8080 --directory space

# Run automated Playwright QA & capture screenshots to qa_shots/
node space/qa_space.mjs

# Regenerate the 1200x630 OpenGraph preview card (space/og.png)
node space/render_og.mjs
```
