#!/usr/bin/env bash
# Download everything AnySplat inference needs, so SLURM jobs can run offline.
#   assets/pretrained/hf_home    lhjiang/anysplat (2.8 GB) and facebook/VGGT-1B (5.4 GB, pulled by
#                                AnySplat's encoder constructor)
#   assets/pretrained/torch_hub  SuperPoint + LightGlue weights (PnP matching in run_scene.py)
#
# Usage: bash baselines/anysplat/prepare_checkpoints.sh <env-prefix>
set -euo pipefail

PREFIX="${1:?usage: prepare_checkpoints.sh <env-prefix>}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export HF_HOME="$REPO_ROOT/assets/pretrained/hf_home"
export TORCH_HOME="$REPO_ROOT/assets/pretrained/torch_hub"
mkdir -p "$HF_HOME" "$TORCH_HOME"

"$PREFIX/bin/python" - <<'EOF'
from huggingface_hub import snapshot_download
from lightglue import LightGlue, SuperPoint

# Revisions used for the paper. run_scene.py loads "main" offline, so download main and
# check that it still is the paper's revision.
PAPER_REVISION = {
    "lhjiang/anysplat": "d2e8c343672646041ad4ea518184968f94362f01",
    "facebook/VGGT-1B": "860abec7937da0a4c03c41d3c269c366e82abdf9",
}
for repo, rev in PAPER_REVISION.items():
    path = snapshot_download(repo)
    print(repo, "->", path)
    assert path.rstrip("/").endswith(rev), f"{repo}: main is no longer the paper's revision {rev}"
SuperPoint(max_num_keypoints=2048)
LightGlue(features="superpoint")
print("SuperPoint + LightGlue cached")
EOF
