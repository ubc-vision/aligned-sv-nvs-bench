#!/usr/bin/env bash
# Download every weight the ViewCrafter jobs read, so they can run offline:
#   assets/pretrained/viewcrafter/model.ckpt                               ViewCrafter_25 (HF Drexubery/ViewCrafter_25)
#   assets/pretrained/viewcrafter/DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth  DUSt3R (naverlabs)
#   assets/pretrained/hf/                                                  OpenCLIP ViT-H-14 laion2b_s32b_b79k (HF laion/...)
# Each file is checked against the sha256 of the file behind the paper.
#
# Usage: bash baselines/viewcrafter/prepare_checkpoints.sh <env-prefix>   (CPU only; run from anywhere)
set -euo pipefail

PREFIX="${1:?usage: prepare_checkpoints.sh <env-prefix>}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../.." && pwd)"
PRETRAINED="$REPO_ROOT/assets/pretrained"
CKPT="$PRETRAINED/viewcrafter"
export HF_HOME="$PRETRAINED/hf"
mkdir -p "$CKPT" "$HF_HOME"

DUST3R=DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth
if [[ ! -f "$CKPT/$DUST3R" ]]; then
  curl -fL --retry 3 -o "$CKPT/$DUST3R.part" "https://download.europe.naverlabs.com/ComputerVision/DUSt3R/$DUST3R"
  mv "$CKPT/$DUST3R.part" "$CKPT/$DUST3R"
fi

"$PREFIX/bin/python" - "$CKPT" <<'EOF'
import hashlib, sys
from pathlib import Path
from huggingface_hub import hf_hub_download

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()

ckpt = Path(sys.argv[1])
dust3r = ckpt / "DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth"
assert sha256(dust3r) == "9f194a32e34fc124ed10f64115b8e848b7da87c2d1ed131d34b4806721c19dbd", dust3r
print("dust3r:", dust3r)

# ViewCrafter 25-frame model at 576x1024.
path = hf_hub_download("Drexubery/ViewCrafter_25", "model.ckpt",
                       revision="35af104d9781e9ed5cdaddfcfbbdca5835e1c36f", local_dir=ckpt)
assert sha256(path) == "5676e29d8f9d5b6c9bebdaaf6c2fa048c79fd31486937adfb10cc58c918ce422", path
print("viewcrafter:", path)

# OpenCLIP ViT-H-14 (image and text conditioning). open_clip downloads "main" at run time (with
# HF_HUB_OFFLINE it resolves main from the cache), so fetch main and check its revision.
path = hf_hub_download("laion/CLIP-ViT-H-14-laion2B-s32B-b79K", "open_clip_pytorch_model.bin")
assert "/snapshots/1c2b8495b28150b8a4922ee1c8edee224c284c0c/" in path, f"unexpected revision: {path}"
assert sha256(path) == "9a78ef8e8c73fd0df621682e7a8e8eb36c6916cb3c16b291a082ecd52ab79cc4", path
print("open_clip:", path)
EOF
echo "ViewCrafter checkpoints ready under $PRETRAINED"
