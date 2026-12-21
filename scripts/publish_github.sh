#!/usr/bin/env bash
# Create and push the public GitHub repository for Trajectory Analysis Index v0.1.
# Strictly verifies private_suites/ and results/ are NOT tracked in git before pushing.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

ORG="${GH_ORG:-evolving-machines-lab}"
REPO="${ORG}/trajectory-analysis-index"
VISIBILITY="${GH_VISIBILITY:---public}"

echo "==> Checking git status for forbidden private files..."
if git ls-files | grep -qE '^(private_suites|results|scratch|qa_shots)/'; then
  echo "ERROR: Private or scratch files are tracked in git! Aborting." >&2
  exit 1
fi
echo "Git hygiene check PASSED (0 private/scratch files tracked)."

if ! gh repo view "$REPO" >/dev/null 2>&1; then
  gh repo create "$REPO" "$VISIBILITY" \
    --description "Trajectory Analysis Index (v0.1): Three-track benchmark for AI agent trajectory analysis (Decision Models, Fixed-Harness LLMs, Open Agents)" \
    --source=. \
    --remote=origin \
    --push
else
  git remote set-url origin "https://github.com/${REPO}.git" 2>/dev/null || git remote add origin "https://github.com/${REPO}.git"
  git push -u origin main
fi

echo "==> GitHub Repo LIVE: https://github.com/${REPO}"
