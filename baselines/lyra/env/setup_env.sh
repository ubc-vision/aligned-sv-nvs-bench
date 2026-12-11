#!/usr/bin/env bash
# Build the env for Lyra stages 4 and 5 (run_scene.py): python 3.10, torch 2.6.0 + CUDA 12.4,
# gsplat 1.5.3 compiled here, LightGlue, OpenCV. Every pip package is pinned to the env behind
# the paper numbers. Stages 1 to 3 (diffusion and decoding) run in the container instead; see
# env/container/ and the README.
#
# gsplat's CUDA extension is compiled with nvcc 12.4 and gcc 12 from conda, so the system
# toolchain does not matter. TORCH_CUDA_ARCH_LIST defaults to Ampere (8.0, 8.6).
#
# Usage: bash baselines/lyra/env/setup_env.sh <env-prefix>
set -euo pipefail

PREFIX="${1:?usage: setup_env.sh <env-prefix>}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CU=https://download.pytorch.org/whl/cu124
GSPLAT=git+https://github.com/nerfstudio-project/gsplat.git@73fad53c31ec4d6b088470715a63f432990493de
LIGHTGLUE=git+https://github.com/cvg/LightGlue.git@746fac2c042e05d1865315b1413419f1c1e7ba55

CONDA="${CONDA_EXE:-conda}"  # the binary, not the shell function: its re-activation hooks break under set -u
"$CONDA" create -y -p "$PREFIX" python=3.10
"$CONDA" install -y -p "$PREFIX" --override-channels -c nvidia/label/cuda-12.4.1 \
    cuda-nvcc cuda-cudart-dev cuda-libraries-dev cuda-cccl
"$CONDA" install -y -p "$PREFIX" --override-channels -c conda-forge gxx_linux-64=12
PIP=("$PREFIX/bin/python" -m pip install --no-cache-dir)

"${PIP[@]}" torch==2.6.0 torchvision==0.21.0 --index-url "$CU"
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
export MAX_JOBS="${MAX_JOBS:-8}"
"${PIP[@]}" --no-deps --no-build-isolation "$GSPLAT"

"$PREFIX/bin/python" -c "
import torch, cv2, gsplat
from gsplat import csrc
from lightglue import LightGlue, SuperPoint
print('torch', torch.__version__, 'cuda', torch.version.cuda, 'gsplat', gsplat.__version__)
"
# The extension must link this env's CUDA 12 runtime, nothing outside the prefix.
for so in "$PREFIX"/lib/python3.10/site-packages/gsplat/csrc*.so; do
    ! ldd "$so" | grep -E "libcudart" | grep -v "libcudart.so.12" || { echo "bad cudart in $so" >&2; exit 1; }
done
echo "lyra env OK: $PREFIX"
