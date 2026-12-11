#!/usr/bin/env bash
# Download everything MVSplat inference needs, so SLURM jobs can run offline.
#   assets/pretrained/mvsplat/re10k.ckpt  MVSplat RealEstate10K checkpoint, from the Google Drive
#                                         folder linked in upstream's README (checked against the
#                                         paper's sha256)
#   assets/pretrained/torch_hub           SuperPoint + LightGlue weights for the PnP step, and
#                                         torchvision's VGG16 (lpips)
#
# Usage: bash baselines/mvsplat/prepare_checkpoints.sh <env-prefix>
set -euo pipefail

PREFIX="${1:?usage: prepare_checkpoints.sh <env-prefix>}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEST="$REPO_ROOT/assets/pretrained/mvsplat"
DRIVE_ID=1Y5OAJN9AX5yMjkbyxag5OnwacdjPnl-N   # re10k.ckpt in upstream's "Pretrained Models" folder
SHA256=83d0d9eaa753fa4a1f925288dc1f90b8c3297fad0ab0f6ed1f11a1c5946da25a

mkdir -p "$DEST"
if [ ! -f "$DEST/re10k.ckpt" ]; then
    curl -fL -o "$DEST/re10k.ckpt" \
        "https://drive.usercontent.google.com/download?id=$DRIVE_ID&export=download&confirm=t"
fi
echo "$SHA256  $DEST/re10k.ckpt" | sha256sum -c -

export TORCH_HOME="$REPO_ROOT/assets/pretrained/torch_hub"
mkdir -p "$TORCH_HOME"
"$PREFIX/bin/python" - <<'PY'
import torch
base = "https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv"
torch.hub.load_state_dict_from_url(f"{base}/superpoint_v1.pth")
torch.hub.load_state_dict_from_url(f"{base}/superpoint_lightglue.pth",
                                   file_name="superpoint_lightglue_v0-1_arxiv.pth")
# torchvision VGG16, which the lpips package loads for the model's (unused at test time) loss.
torch.hub.load_state_dict_from_url("https://download.pytorch.org/models/vgg16-397923af.pth",
                                   check_hash=True)
print("SuperPoint, LightGlue and VGG16 cached")
PY
