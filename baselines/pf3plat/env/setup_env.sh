#!/usr/bin/env bash
# Build the PF3plat env: python 3.10, torch 2.2.2 + CUDA 12.1, xformers 0.0.25.post1, plus two
# CUDA extensions compiled here:
#   - diff-gaussian-rasterization-w-pose (rmurai0610, from MonoGS): the rasterizer run_scene.py
#     renders with. It installs as `diff_gaussian_rasterization` and adds camera-pose gradients,
#     which TTO uses. Pinned to the commit whose Python side matches the paper env.
#   - pytorch3d 0.7.6 (upstream imports corresponding_points_alignment at module level). The
#     prebuilt wheel the paper env used is no longer downloadable, so it is built from the tag.
# Upstream pins torch 2.0.1; the paper numbers come from torch 2.2.2, like our other
# pixelSplat-lineage ports. Every pip package is pinned to the paper env.
#
# The build needs nvcc 12.1 and a host compiler it supports (gcc <= 12); both come from conda,
# so the system toolchain does not matter. TORCH_CUDA_ARCH_LIST defaults to Ampere (8.0, 8.6).
#
# Usage: bash baselines/pf3plat/env/setup_env.sh <env-prefix>
set -euo pipefail

PREFIX="${1:?usage: setup_env.sh <env-prefix>}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CU=https://download.pytorch.org/whl/cu121
RASTERIZER=git+https://github.com/rmurai0610/diff-gaussian-rasterization-w-pose.git@43e21bff91cd24986ee3dd52fe0bb06952e50ec7
PYTORCH3D=git+https://github.com/facebookresearch/pytorch3d.git@v0.7.6

CONDA="${CONDA_EXE:-conda}"  # the binary, not the shell function: its re-activation hooks break under set -u
"$CONDA" create -y -p "$PREFIX" python=3.10
"$CONDA" install -y -p "$PREFIX" --override-channels -c nvidia/label/cuda-12.1.1 \
    cuda-nvcc cuda-cudart-dev cuda-libraries-dev cuda-cccl
"$CONDA" install -y -p "$PREFIX" --override-channels -c conda-forge gxx_linux-64=11
PIP=("$PREFIX/bin/python" -m pip install --no-cache-dir)

"${PIP[@]}" torch==2.2.2 torchvision==0.17.2 --index-url "$CU"
"${PIP[@]}" --no-deps xformers==0.0.25.post1 --index-url "$CU"
"${PIP[@]}" --no-deps -r "$HERE/requirements.txt"

# Compile and link against this env only. Flags inherited from an activated conda env (e.g. a
# base env with compilers) would otherwise put that env's libcudart, possibly CUDA 11, into
# the extensions.
unset CFLAGS CXXFLAGS CPPFLAGS LIBRARY_PATH
export LDFLAGS="-L$PREFIX/lib -Wl,-rpath,$PREFIX/lib"
export CUDA_HOME="$PREFIX"
export CC="$PREFIX/bin/x86_64-conda-linux-gnu-gcc"
export CXX="$PREFIX/bin/x86_64-conda-linux-gnu-g++"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0;8.6}"
export FORCE_CUDA=1
"${PIP[@]}" --no-deps --no-build-isolation "$RASTERIZER"
"${PIP[@]}" --no-deps --no-build-isolation "$PYTORCH3D"

"$PREFIX/bin/python" -c "
import torch, xformers, open3d
from xformers.components.attention import NystromAttention
from pytorch3d.ops import corresponding_points_alignment
from diff_gaussian_rasterization import GaussianRasterizationSettings
assert 'projmatrix_raw' in GaussianRasterizationSettings._fields, 'not the w-pose rasterizer'
print('torch', torch.__version__, 'cuda', torch.version.cuda)
"
# Both extensions must link this env's CUDA 12 runtime, nothing outside the prefix.
for so in "$PREFIX"/lib/python3.10/site-packages/{diff_gaussian_rasterization,pytorch3d}/_C*.so; do
    ! ldd "$so" | grep -E "libcudart" | grep -v "libcudart.so.12" || { echo "bad cudart in $so" >&2; exit 1; }
done
echo "pf3plat env OK: $PREFIX"
