#!/usr/bin/env bash
# Build the LVSM env: python 3.11, torch 2.4.1 + CUDA 11.8 wheels, xformers 0.0.28, plus
# LightGlue (SuperPoint + LightGlue matching for the PnP step) at the commit whose package files
# equal the paper env's byte for byte. Every other pip package is pinned to the paper env.
# Nothing is compiled, so no CUDA toolkit is needed.
#
# Usage: bash baselines/lvsm/env/setup_env.sh <env-prefix>
set -euo pipefail

PREFIX="${1:?usage: setup_env.sh <env-prefix>}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CU=https://download.pytorch.org/whl/cu118
LIGHTGLUE=git+https://github.com/cvg/LightGlue.git@eb42fee2d71449efb0aa5c10549752b5d75384d8

CONDA="${CONDA_EXE:-conda}"  # the binary, not the shell function: its re-activation hooks break under set -u
"$CONDA" create -y -p "$PREFIX" python=3.11
PIP=("$PREFIX/bin/python" -m pip install --no-cache-dir)

"${PIP[@]}" torch==2.4.1 torchvision==0.19.1 xformers==0.0.28 --index-url "$CU"
"${PIP[@]}" --no-deps -r "$HERE/requirements.txt"
"${PIP[@]}" --no-deps "$LIGHTGLUE"

"$PREFIX/bin/python" -c "
import torch, xformers.ops, lightglue, lpips
print('torch', torch.__version__, 'cuda', torch.version.cuda)
"
echo "lvsm env OK: $PREFIX"
