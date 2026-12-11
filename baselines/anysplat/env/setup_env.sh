#!/usr/bin/env bash
# Build the AnySplat env: python 3.10, torch 2.2.0 + CUDA 12.1, gsplat 1.4.0 (prebuilt wheel).
# Every pip package is pinned to the env that produced the paper numbers. Nothing compiles.
# pytorch3d is left out on purpose: upstream uses it only in training losses and its own
# post-optimisation trainer, neither of which run_scene.py touches.
#
# Usage: bash baselines/anysplat/env/setup_env.sh <env-prefix>
set -euo pipefail

PREFIX="${1:?usage: setup_env.sh <env-prefix>}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CU=https://download.pytorch.org/whl/cu121

conda create -y -p "$PREFIX" python=3.10
PIP=("$PREFIX/bin/python" -m pip install --no-cache-dir)

"${PIP[@]}" torch==2.2.0 torchvision==0.17.0 --index-url "$CU"
"${PIP[@]}" xformers==0.0.24 --index-url "$CU"
"${PIP[@]}" torch_scatter==2.1.2 -f https://data.pyg.org/whl/torch-2.2.0+cu121.html
"${PIP[@]}" "https://github.com/nerfstudio-project/gsplat/releases/download/v1.4.0/gsplat-1.4.0%2Bpt22cu121-cp310-cp310-linux_x86_64.whl"
"${PIP[@]}" --no-deps -r "$HERE/requirements.txt"

"$PREFIX/bin/python" -c "
import torch, torch_scatter, gsplat, lightglue, cv2, lightning, xformers
print('torch', torch.__version__, 'cuda', torch.version.cuda, 'gsplat', gsplat.__version__)
"
echo "anysplat env OK: $PREFIX"
