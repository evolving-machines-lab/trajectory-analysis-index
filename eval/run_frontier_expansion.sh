#!/usr/bin/env bash
# Optional post-launch expansion script: run heavier frontier Track B LLMs
# (Claude Sonnet 5.5, Claude Opus 5.5, Gemini 4 Neon) under explicit USD caps.
# Requires Tushar's go-ahead on spend (~$45-$70 total across these 3 frontier models).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="/home/linuxuser/evo-machines/detector-deploy/.venv/bin/python"

echo "Run individual frontier models via tai-eval with explicit --max-budget-usd:"
echo "  $PY -m tai.cli run --track B --model anthropic/claude-sonnet-5.5 --max-budget-usd 20 ..."
echo "  $PY -m tai.cli run --track B --model google/gemini-4-neon --max-budget-usd 25 ..."
echo "  $PY -m tai.cli run --track B --model anthropic/claude-opus-5.5 --max-budget-usd 35 ..."
echo "Then re-run: $PY eval/score_and_export.py && heavy-run -- node space/render_og.mjs"
