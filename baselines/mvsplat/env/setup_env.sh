#!/usr/bin/env bash
# Build the MVSplat env: python 3.10, torch 2.2.2 + CUDA 12.1 (the same recipe as baselines/depthsplat,
# since the paper ran both in one env), plus
#   - diff-gaussian-rasterization-w-pose (rmurai0610) with our low_pass patch, compiled here.
#     The patched cuda_splatting.py imports it as `diff_gaussian_rasterization`; its camera-pose
#     gradients drive TTO, and the wrapper sets the 2D low-pass term to 0.5. Pinned in
#     scripts/baselines/rasterizers.tsv (row diff-gaussian-rasterization-w-pose-lowpass).
#   - LightGlue (SuperPoint + LightGlue matching for the PnP step), at the commit whose package
#     files equal the paper env's byte for byte.
# Every other pip package is pinned to the paper env, whose pip freeze equals NoPoSplat's.
#
# The build needs nvcc 12.1 and a host compiler it supports (gcc <= 12); both come from conda,
# so the system toolchain does not matter. TORCH_CUDA_ARCH_LIST defaults to Ampere (8.0, 8.6);
# a value inherited from your shell wins, and CUDA 12.1 cannot build sm_90+ or sm_120.
#
# Usage: bash baselines/mvsplat/env/setup_env.sh <env-prefix>
set -euo pipefail

PREFIX="${1:?usage: setup_env.sh <env-prefix>}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../../.." && pwd)"
CU=https://download.pytorch.org/whl/cu121
LIGHTGLUE=git+https://github.com/cvg/LightGlue.git@edb2b838efb2ecfe3f88097c5fad9887d95aedad

CONDA="${CONDA_EXE:-conda}"  # the binary, not the shell function: its re-activation hooks break under set -u
"$CONDA" create -y -p "$PREFIX" python=3.10
"$CONDA" install -y -p "$PREFIX" --override-channels -c nvidia/label/cuda-12.1.1 \
    cuda-nvcc cuda-cudart-dev cuda-libraries-dev cuda-cccl
"$CONDA" install -y -p "$PREFIX" --override-channels -c conda-forge gxx_linux-64=11
PIP=("$PREFIX/bin/python" -m pip install --no-cache-dir)

"${PIP[@]}" torch==2.2.2 torchvision==0.17.2 torchaudio==2.2.2 --index-url "$CU"
"${PIP[@]}" --no-deps -r "$HERE/requirements.txt"
"${PIP[@]}" --no-deps "$LIGHTGLUE"

# Compile and link against this env only. Flags inherited from an activated conda env (e.g. a
# base env with compilers) would otherwise put that env's libcudart, possibly CUDA 11, into
# the extension.
unset CFLAGS CXXFLAGS CPPFLAGS LIBRARY_PATH
export LDFLAGS="-L$PREFIX/lib -Wl,-rpath,$PREFIX/lib"
export CUDA_HOME="$PREFIX"
export CC="$PREFIX/bin/x86_64-conda-linux-gnu-gcc"
export CXX="$PREFIX/bin/x86_64-conda-linux-gnu-g++"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0;8.6}"
export FORCE_CUDA=1
BUILD="$(mktemp -d)"
bash "$REPO_ROOT/scripts/baselines/clone_rasterizer.sh" diff-gaussian-rasterization-w-pose-lowpass "$BUILD/rasterizer"
"${PIP[@]}" --no-deps --no-build-isolation "$BUILD/rasterizer"

"$PREFIX/bin/python" -c "
import torch, lightglue, hydra
from diff_gaussian_rasterization import GaussianRasterizationSettings
assert 'projmatrix_raw' in GaussianRasterizationSettings._fields, 'not the w-pose rasterizer'
assert 'low_pass' in GaussianRasterizationSettings._fields, 'low_pass patch missing'
print('torch', torch.__version__, 'cuda', torch.version.cuda)
"
# The extension must link this env's CUDA 12 runtime, nothing outside the prefix.
for so in "$PREFIX"/lib/python3.10/site-packages/diff_gaussian_rasterization/_C*.so; do
    ! ldd "$so" | grep -E "libcudart" | grep -v "libcudart.so.12" || { echo "bad cudart in $so" >&2; exit 1; }
done
echo "mvsplat env OK: $PREFIX"
