#!/usr/bin/env bash
# Download every weight the Flash3D jobs read, so they can run offline:
#   assets/pretrained/flash3d/model_re10k_v2.pth   Flash3D (HF einsafutdinov/flash3d, pinned revision)
#   assets/pretrained/hf/                          UniDepth v1 ViT-L weights (HF lpiccinelli/unidepth-v1-vitl14)
#   assets/pretrained/torch_hub/                   UniDepth code (torch.hub, pinned commit), torchvision
#                                                  ResNet-50 (encoder init) and VGG16 (lpips), SuperPoint
#                                                  and LightGlue
# Both Flash3D and UniDepth weights are checked against the sha256 of the files behind the paper.
#
# Usage: bash baselines/flash3d/prepare_checkpoints.sh <env-prefix>   (CPU only; run from anywhere)
set -euo pipefail

PREFIX="${1:?usage: prepare_checkpoints.sh <env-prefix>}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../.." && pwd)"
UPSTREAM="$HERE/upstream/flash3d"
[[ -d "$UPSTREAM" ]] || { echo "no $UPSTREAM; run scripts/baselines/clone_upstreams.sh flash3d" >&2; exit 1; }

PRETRAINED="$REPO_ROOT/assets/pretrained"
export TORCH_HOME="$PRETRAINED/torch_hub"
export HF_HOME="$PRETRAINED/hf"
mkdir -p "$PRETRAINED/flash3d" "$TORCH_HOME" "$HF_HOME"

cd "$UPSTREAM"
"$PREFIX/bin/python" - "$PRETRAINED/flash3d" <<'EOF'
import hashlib, sys
from pathlib import Path
import torch
from huggingface_hub import hf_hub_download

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()

# Flash3D, RealEstate10K model.
path = hf_hub_download("einsafutdinov/flash3d", "model_re10k_v2.pth",
                       revision="1431139679ff5abce63363f334b2c9e8999d62ed", local_dir=sys.argv[1])
assert sha256(path) == "4d717b5543941069fc120733ab4001e6d11fe73ea094d6c6054c5e8b48922420", path
print("flash3d:", path)

# UniDepth v1 ViT-L. The hub code downloads "main" (with HF_HUB_OFFLINE it resolves main from the
# cache), so fetch main and check that it is still the revision behind the paper.
path = hf_hub_download("lpiccinelli/unidepth-v1-vitl14", "pytorch_model.bin")
assert "/snapshots/1937d33086564a8cbb71adb7aaa546400083f8ea/" in path, f"unexpected revision: {path}"
assert sha256(path) == "da8f7910dbcf1d14d2d9f9699d791a740fad8c41ba2ab0ae5729dcff20efbb60", path
print("unidepth weights:", path)

# UniDepth code at the commit models/encoder/unidepth_encoder.py loads. torch.hub.list caches the
# repo without building the model (hubconf loads the weights onto CUDA, which a CPU node lacks).
torch.hub.list("lpiccinelli-eth/UniDepth:8d8cfe4c7ee15297099983607febf0d4f32eb3d6",
               trust_repo=True, skip_validation=True)

# ResNet-50 encoder init, exactly as models/encoder/resnet_encoder.py builds it.
from models.encoder.resnet_encoder import RESNETS
model, weights = RESNETS[50]
model(weights=weights)

# VGG16 for lpips, SuperPoint and LightGlue for the PnP step.
import lpips
lpips.LPIPS(net="vgg")
from lightglue import LightGlue, SuperPoint
SuperPoint(max_num_keypoints=2048)
LightGlue(features="superpoint")
print("torch hub cache:", torch.hub.get_dir())
EOF
echo "Flash3D checkpoints ready under $PRETRAINED"
