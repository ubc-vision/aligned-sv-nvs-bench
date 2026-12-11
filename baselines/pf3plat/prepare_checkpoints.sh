#!/usr/bin/env bash
# Download everything PF3plat inference needs, so SLURM jobs can run offline.
#   assets/pretrained/pf3plat/realestate.ckpt  PF3plat RealEstate10K checkpoint, from the 4.8 GB
#                                              Google Drive bundle in upstream's README
#                                              ({acid,dl3dv,realestate}.ckpt; only realestate is used)
#   assets/pretrained/hf_home                  UniDepthV2 ViT-L (lpiccinelli/unidepth-v2-vitl14), at
#                                              the revision run_scene.py pins
#   assets/pretrained/torch_hub                SuperPoint + LightGlue weights (PF3plat's own copy of
#                                              LightGlue loads them through torch.hub)
#
# Usage: bash baselines/pf3plat/prepare_checkpoints.sh <env-prefix>
set -euo pipefail

PREFIX="${1:?usage: prepare_checkpoints.sh <env-prefix>}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEST="$REPO_ROOT/assets/pretrained/pf3plat"
SHA256=9c856fdcb3cabb437e110ad5eab4f7410f197a83eb815cf50e62efae9cebfcf1  # realestate.ckpt used for the paper

mkdir -p "$DEST"
if [ ! -f "$DEST/realestate.ckpt" ]; then
    "$PREFIX/bin/python" -m gdown 1ylrN8HNcnt2VdHkFnRBvgHIr9hBoJG1c -O "$DEST/weights.tar.xz"
    tar xJf "$DEST/weights.tar.xz" -C "$DEST"
fi
echo "$SHA256  $DEST/realestate.ckpt" | sha256sum -c -

export HF_HOME="$REPO_ROOT/assets/pretrained/hf_home"
export TORCH_HOME="$REPO_ROOT/assets/pretrained/torch_hub"
mkdir -p "$HF_HOME" "$TORCH_HOME"
"$PREFIX/bin/python" - <<'EOF'
import torch
from huggingface_hub import snapshot_download

# Same revision as UNIDEPTH_REVISION in run_scene.py.
print(snapshot_download("lpiccinelli/unidepth-v2-vitl14",
                        revision="7f1db1a68a7a8b65abcc43c1a16a12f745252db7"))
base = "https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv"
torch.hub.load_state_dict_from_url(f"{base}/superpoint_v1.pth")
torch.hub.load_state_dict_from_url(f"{base}/superpoint_lightglue.pth",
                                   file_name="superpoint_lightglue_v0-1_arxiv.pth")
print("UniDepthV2, SuperPoint and LightGlue cached")
EOF
