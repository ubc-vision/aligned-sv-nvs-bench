#!/usr/bin/env bash
# Build the Flash3D env: python 3.10, torch 2.2.2 + CUDA 11.8, xformers 0.0.25.post1, plus
#   - diff-gaussian-rasterization-w-pose (rmurai0610), unpatched, compiled here. Its camera-pose
#     gradients drive TTO. Pinned in scripts/baselines/rasterizers.tsv
#     (row diff-gaussian-rasterization-w-pose); the paper env's Python side equals that commit.
#   - LightGlue (SuperPoint + LightGlue matching for the PnP step). The paper env had it as an
#     editable install of a local checkout; that checkout's files equal this commit (a copy of it
#     installed into another env on 2026-06-04, before the paper runs, matches byte for byte).
# Every other pip package is pinned to the paper env (requirements.txt).
#
# The build needs nvcc 11.8 and a host compiler it supports (gcc <= 11); both come from conda,
# so the system toolchain does not matter. TORCH_CUDA_ARCH_LIST defaults to Ampere (8.0, 8.6);
# a value inherited from your shell wins, and CUDA 11.8 cannot build sm_100+.
#
# Usage: bash baselines/flash3d/env/setup_env.sh <env-prefix>
set -euo pipefail

PREFIX="${1:?usage: setup_env.sh <env-prefix>}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../../.." && pwd)"
CU=https://download.pytorch.org/whl/cu118
LIGHTGLUE=git+https://github.com/cvg/LightGlue.git@746fac2c042e05d1865315b1413419f1c1e7ba55

CONDA="${CONDA_EXE:-conda}"  # the binary, not the shell function: its re-activation hooks break under set -u
"$CONDA" create -y -p "$PREFIX" python=3.10
"$CONDA" install -y -p "$PREFIX" --override-channels -c nvidia/label/cuda-11.8.0 \
    cuda-nvcc cuda-cudart-dev cuda-libraries-dev cuda-cccl
"$CONDA" install -y -p "$PREFIX" --override-channels -c conda-forge gxx_linux-64=11
PIP=("$PREFIX/bin/python" -m pip install --no-cache-dir)

"${PIP[@]}" torch==2.2.2 torchvision==0.17.2 torchaudio==2.2.2 xformers==0.0.25.post1 --index-url "$CU"
"${PIP[@]}" --no-deps -r "$HERE/requirements.txt"
"${PIP[@]}" --no-deps "$LIGHTGLUE"

# Compile and link against this env only. Flags inherited from an activated conda env (e.g. a
# base env with compilers) would otherwise put that env's libcudart into the extension.
unset CFLAGS CXXFLAGS CPPFLAGS LIBRARY_PATH
export LDFLAGS="-L$PREFIX/lib -Wl,-rpath,$PREFIX/lib"
export CUDA_HOME="$PREFIX"
export CC="$PREFIX/bin/x86_64-conda-linux-gnu-gcc"
export CXX="$PREFIX/bin/x86_64-conda-linux-gnu-g++"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0;8.6}"
export FORCE_CUDA=1
BUILD="$(mktemp -d)"
bash "$REPO_ROOT/scripts/baselines/clone_rasterizer.sh" diff-gaussian-rasterization-w-pose "$BUILD/rasterizer"
"${PIP[@]}" --no-deps --no-build-isolation "$BUILD/rasterizer"

"$PREFIX/bin/python" -c "
import torch, xformers, lightglue, hydra, cv2
from diff_gaussian_rasterization import GaussianRasterizationSettings
assert 'projmatrix_raw' in GaussianRasterizationSettings._fields, 'not the w-pose rasterizer'
assert cv2.__version__ == '4.10.0', cv2.__version__
print('torch', torch.__version__, 'cuda', torch.version.cuda, 'xformers', xformers.__version__)
"
echo "flash3d env OK: $PREFIX"
