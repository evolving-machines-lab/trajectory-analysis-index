#!/usr/bin/env bash
# Publish Trajectory Analysis Index v0.1 HF Static Space + Public Dev Dataset.
# Usage:
#   HF_TOKEN=hf_xxx HF_ORG=evolving-machines bash scripts/publish_hf.sh
# (Or HF_ORG=tshrjn to publish under personal account first)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="/home/linuxuser/evo-machines/detector-deploy/.venv/bin/python"
HF_ORG="${HF_ORG:-evolving-machines}"
SPACE_REPO="${HF_ORG}/trajectory-analysis-index"
DATASET_REPO="${HF_ORG}/trajectory-analysis-index-dev"

if [[ -z "${HF_TOKEN:-}" ]]; then
  echo "ERROR: Export HF_TOKEN (with write access) before running." >&2
  exit 1
fi

echo "==> [1/4] Running strict pre-publish anti-leakage check..."
"$PY" - <<'PY'
import json
from pathlib import Path

root = Path(".")
private_map = json.loads((root / "private_suites" / "PRIVATE_SOURCE_MAP.json").read_text())
public_dev_sources = {
    "codetracebench", "agentprocessbench", "rootse", "cuaerrorbench",
    "cooperation-bench", "kobayashimaru", "kernelbench-traces",
}
forbidden = {"private_source_map"}
buckets = private_map.get("buckets", {}) if isinstance(private_map, dict) else {}
stop_words = {
    "traj-data-search", "pools", "pool.jsonl.gz", "pool.jsonl", "tasks.jsonl.gz",
    "scratch", "hf_raw", "compact", "disjoint", "clean", "tasks", "holdout", "split",
}
for v in buckets.values():
    if isinstance(v, dict) and isinstance(v.get("source"), str) and len(v["source"]) >= 5:
        src = v["source"].lower()
        for part in src.replace("+", " ").replace(",", " ").replace("{", " ").replace("}", " ").split():
            if "/" not in part and "-" not in part and "_" not in part:
                continue
            for seg in part.split("/"):
                seg_c = seg.strip("()[].,:;")
                if (
                    len(seg_c) >= 6
                    and seg_c not in stop_words
                    and seg_c not in public_dev_sources
                    and not seg_c.endswith(".jsonl")
                    and not seg_c.endswith(".gz")
                ):
                    forbidden.add(seg_c)

for folder in [root / "space", root / "public_suites"]:
    for p in folder.rglob("*"):
        if not p.is_file() or p.suffix in {".png", ".gz", ".jpg", ".webp"}:
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore").lower()
        for tok in forbidden:
            if tok in txt:
                raise SystemExit(f"LEAK CHECK FAILED: found '{tok}' in {p}")
print("Anti-leakage check PASSED (0 hits in space/ and public_suites/).")
PY

echo "==> [2/4] Verifying live data/index.json exists..."
test -f "$ROOT/space/data/index.json"
test -f "$ROOT/space/og.png"

echo "==> [3/4] Uploading HF Static Space -> https://huggingface.co/spaces/${SPACE_REPO}"
"$PY" - "$SPACE_REPO" "$ROOT/space" <<'PY'
import os, sys
from huggingface_hub import HfApi
repo_id, folder = sys.argv[1], sys.argv[2]
api = HfApi(token=os.environ["HF_TOKEN"])
api.create_repo(repo_id=repo_id, repo_type="space", space_sdk="static", exist_ok=True, private=False)
api.upload_folder(
    repo_id=repo_id,
    repo_type="space",
    folder_path=folder,
    ignore_patterns=["qa_space.mjs", "render_og.mjs", "data/sample_index.json"],
    commit_message="Launch Trajectory Analysis Index v0.1",
)
print(f"Space LIVE: https://huggingface.co/spaces/{repo_id}")
PY

echo "==> [4/4] Uploading Public Dev Dataset -> https://huggingface.co/datasets/${DATASET_REPO}"
"$PY" - "$DATASET_REPO" "$ROOT/public_suites" <<'PY'
import os, sys
from huggingface_hub import HfApi
repo_id, folder = sys.argv[1], sys.argv[2]
api = HfApi(token=os.environ["HF_TOKEN"])
api.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True, private=False)
api.upload_file(path_or_fileobj=f"{folder}/DATASET_CARD.md", path_in_repo="README.md", repo_id=repo_id, repo_type="dataset")
api.upload_file(path_or_fileobj=f"{folder}/public_dev.jsonl.gz", path_in_repo="public_dev.jsonl.gz", repo_id=repo_id, repo_type="dataset")
api.upload_file(path_or_fileobj=f"{folder}/MANIFEST.json", path_in_repo="MANIFEST.json", repo_id=repo_id, repo_type="dataset")
print(f"Dataset LIVE: https://huggingface.co/datasets/{repo_id}")
PY

echo "==> ALL PUBLISHED SUCCESSFULLY!"
