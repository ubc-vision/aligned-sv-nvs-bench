#!/usr/bin/env bash
# Build the SHARP env: python 3.10, torch 2.2.0 + CUDA 12.1, gsplat 1.4.0 (prebuilt wheel).
# The paper's SHARP numbers ran in the AnySplat env; every pip package here is pinned to it.
# SHARP needs no CUDA extension of its own. Nothing compiles.
#
# Usage: bash baselines/sharp/env/setup_env.sh <env-prefix>
set -euo pipefail

PREFIX="${1:?usage: setup_env.sh <env-prefix>}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CU=https://download.pytorch.org/whl/cu121

conda create -y -p "$PREFIX" python=3.10
PIP=("$PREFIX/bin/python" -m pip install --no-cache-dir)

"${PIP[@]}" torch==2.2.0 torchvision==0.17.0 --index-url "$CU"
"${PIP[@]}" "https://github.com/nerfstudio-project/gsplat/releases/download/v1.4.0/gsplat-1.4.0%2Bpt22cu121-cp310-cp310-linux_x86_64.whl"
"${PIP[@]}" --no-deps -r "$HERE/requirements.txt"

"$PREFIX/bin/python" -c "
import torch, gsplat, timm, pillow_heif, lightglue, cv2
print('torch', torch.__version__, 'cuda', torch.version.cuda, 'gsplat', gsplat.__version__)
"
echo "sharp env OK: $PREFIX"
