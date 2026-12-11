#!/usr/bin/env bash
# Build the ViewCrafter env: python 3.11, torch 2.4.0 + CUDA 12.1, xformers 0.0.27.post2, plus
#   - pytorch3d v0.7.9 (point-cloud renderer), compiled here.
#   - LightGlue at the commit whose package files equal the paper env's byte for byte.
# Every other pip package is pinned to the paper env (requirements.txt).
#
# The pytorch3d build needs nvcc 12.1 and a host compiler it supports (gcc <= 12); both come from
# conda, so the system toolchain does not matter. TORCH_CUDA_ARCH_LIST defaults to Ampere
# (8.0, 8.6); a value inherited from your shell wins.
#
# Usage: bash baselines/viewcrafter/env/setup_env.sh <env-prefix>
set -euo pipefail

PREFIX="${1:?usage: setup_env.sh <env-prefix>}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CU=https://download.pytorch.org/whl/cu121
LIGHTGLUE=git+https://github.com/cvg/LightGlue.git@746fac2c042e05d1865315b1413419f1c1e7ba55
PYTORCH3D=git+https://github.com/facebookresearch/pytorch3d.git@33824be3cbc87a7dd1db0f6a9a9de9ac81b2d0ba  # tag v0.7.9

CONDA="${CONDA_EXE:-conda}"  # the binary, not the shell function: its re-activation hooks break under set -u
"$CONDA" create -y -p "$PREFIX" python=3.11
"$CONDA" install -y -p "$PREFIX" --override-channels -c nvidia/label/cuda-12.1.1 \
    cuda-nvcc cuda-cudart-dev cuda-libraries-dev cuda-cccl
"$CONDA" install -y -p "$PREFIX" --override-channels -c conda-forge gxx_linux-64=11
PIP=("$PREFIX/bin/python" -m pip install --no-cache-dir)

"${PIP[@]}" torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 xformers==0.0.27.post2 --index-url "$CU"
"${PIP[@]}" --no-deps -r "$HERE/requirements.txt"
"${PIP[@]}" --no-deps "$LIGHTGLUE"

# Compile and link against this env only (see the PF3plat env for why the flags are reset).
unset CFLAGS CXXFLAGS CPPFLAGS LIBRARY_PATH
export LDFLAGS="-L$PREFIX/lib -Wl,-rpath,$PREFIX/lib"
export CUDA_HOME="$PREFIX"
export CC="$PREFIX/bin/x86_64-conda-linux-gnu-gcc"
export CXX="$PREFIX/bin/x86_64-conda-linux-gnu-g++"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0;8.6}"
export FORCE_CUDA=1
"${PIP[@]}" --no-deps --no-build-isolation "$PYTORCH3D"
# The paper env's setuptools: pytorch_lightning 1.9 still imports pkg_resources, which setuptools >= 81 drops.
"${PIP[@]}" setuptools==70.3.0

"$PREFIX/bin/python" -c "
import torch, xformers, lightglue, pytorch3d
from pytorch3d.renderer import PointsRasterizer
print('torch', torch.__version__, 'cuda', torch.version.cuda, 'xformers', xformers.__version__,
      'pytorch3d', pytorch3d.__version__)
"
echo "viewcrafter env OK: $PREFIX"
