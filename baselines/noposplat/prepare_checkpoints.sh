#!/usr/bin/env bash
# Download everything NoPoSplat inference needs, so SLURM jobs can run offline.
#   assets/pretrained/noposplat/re10k.ckpt  NoPoSplat RealEstate10K checkpoint (botaoye/NoPoSplat on
#                                           Hugging Face, linked from upstream's README)
#   assets/pretrained/torch_hub             SuperPoint + LightGlue weights, loaded through torch.hub
#
# Usage: bash baselines/noposplat/prepare_checkpoints.sh <env-prefix>
set -euo pipefail

PREFIX="${1:?usage: prepare_checkpoints.sh <env-prefix>}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEST="$REPO_ROOT/assets/pretrained/noposplat"
REVISION=664ba9156f10a6203f0a0fad2f02c069c6894f4f                    # botaoye/NoPoSplat
SHA256=60d537c3d79554fe9954ac2bc277a6800bd4b56d682f6df90aa576f27dd50f07  # re10k.ckpt used for the paper

mkdir -p "$DEST"
export DEST REVISION
if [ ! -f "$DEST/re10k.ckpt" ]; then
    "$PREFIX/bin/python" - <<'EOF'
import os
from huggingface_hub import hf_hub_download
hf_hub_download("botaoye/NoPoSplat", "re10k.ckpt", revision=os.environ["REVISION"],
                local_dir=os.environ["DEST"])
EOF
fi
echo "$SHA256  $DEST/re10k.ckpt" | sha256sum -c -

export TORCH_HOME="$REPO_ROOT/assets/pretrained/torch_hub"
mkdir -p "$TORCH_HOME"
"$PREFIX/bin/python" - <<'EOF'
import torch
base = "https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv"
torch.hub.load_state_dict_from_url(f"{base}/superpoint_v1.pth")
torch.hub.load_state_dict_from_url(f"{base}/superpoint_lightglue.pth",
                                   file_name="superpoint_lightglue_v0-1_arxiv.pth")
print("SuperPoint and LightGlue cached")
EOF
