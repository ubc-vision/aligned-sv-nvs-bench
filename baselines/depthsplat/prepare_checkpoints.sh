#!/usr/bin/env bash
# Download everything DepthSplat (and MVSplat's PnP step) needs, so SLURM jobs can run offline.
#   assets/pretrained/depthsplat/   the two DepthSplat checkpoints the paper used (haofeixu/depthsplat):
#       depthsplat-gs-base-re10kdl3dv-448x768-randview2-6-f8ddd845.pth  native cells
#       depthsplat-gs-large-re10k-256x256-view2-e0f0f27a.pth            square cells
#   assets/pretrained/torch_hub     DINOv2 code at the pinned commit plus its ViT-B/ViT-L weights
#                                   (the encoder builds them through torch.hub, then the
#                                   checkpoint overwrites them), SuperPoint + LightGlue, and
#                                   torchvision's VGG16 (lpips)
#
# Usage: bash baselines/depthsplat/prepare_checkpoints.sh <env-prefix>
set -euo pipefail

PREFIX="${1:?usage: prepare_checkpoints.sh <env-prefix>}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEST="$REPO_ROOT/assets/pretrained/depthsplat"
REVISION=ed5116c11f7932fff3714989e2b65716730f6f87  # haofeixu/depthsplat
mkdir -p "$DEST"
export DEST REVISION
"$PREFIX/bin/python" - <<'PY'
import os
from huggingface_hub import hf_hub_download
for name in ["depthsplat-gs-base-re10kdl3dv-448x768-randview2-6-f8ddd845.pth",
             "depthsplat-gs-large-re10k-256x256-view2-e0f0f27a.pth"]:
    if not os.path.isfile(os.path.join(os.environ["DEST"], name)):
        hf_hub_download("haofeixu/depthsplat", name, revision=os.environ["REVISION"],
                        local_dir=os.environ["DEST"])
PY
( cd "$DEST" && sha256sum -c - <<'SUMS'
f8ddd845a76a2eabf79621b9757bddfb2817c28e886a6af9ad5f3c8bbd8603d6  depthsplat-gs-base-re10kdl3dv-448x768-randview2-6-f8ddd845.pth
e0f0f27a1213e69b0bfd7758e2408b2bcb2ce0928b3559a78c2ba2b934939c4b  depthsplat-gs-large-re10k-256x256-view2-e0f0f27a.pth
SUMS
)

export TORCH_HOME="$REPO_ROOT/assets/pretrained/torch_hub"
mkdir -p "$TORCH_HOME"
"$PREFIX/bin/python" - <<'PY'
import torch
# Same repo and ref as the patched src/model/encoder/unimatch/mv_unimatch.py, which then runs
# from this cache. skip_validation: torch 2.2 only accepts branch heads and tags here, not a
# commit hash.
for arch in ["vitb", "vitl"]:
    torch.hub.load("facebookresearch/dinov2:7b187bd4df8efce2cbcbbb67bd01532c19bf4c9c",
                   f"dinov2_{arch}14", trust_repo=True, skip_validation=True)
base = "https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv"
torch.hub.load_state_dict_from_url(f"{base}/superpoint_v1.pth")
torch.hub.load_state_dict_from_url(f"{base}/superpoint_lightglue.pth",
                                   file_name="superpoint_lightglue_v0-1_arxiv.pth")
# torchvision VGG16, which the lpips package loads for the model's (unused at test time) loss.
torch.hub.load_state_dict_from_url("https://download.pytorch.org/models/vgg16-397923af.pth",
                                   check_hash=True)
print("DINOv2, SuperPoint, LightGlue and VGG16 cached")
PY
