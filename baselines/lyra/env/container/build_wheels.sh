#!/usr/bin/env bash
# Build the GPU-dependent CUDA extensions as wheels, INSIDE a --gpus all
# container against lyra-base:latest. These packages' setup.py falls back to
# torch.cuda.get_device_capability() / torch.cuda.is_available() to decide what
# to compile; running `docker build` (no GPU passthrough at build time, ever)
# would silently give wrong-arch or CPU-only builds. Building the wheels here
# (docker run --gpus all) instead of at `docker build` time avoids that.
#
# TORCH_CUDA_ARCH_LIST=8.6;9.0 makes each wheel a fat binary for sm_86 and sm_90 (H100).
# apex is built from its default branch at build time; the paper image's apex wheel is
# apex-0.1 (see pip-freeze.txt), commit not recorded.
#
# Resumable: each step is skipped if its wheel is already in wheels/, so a run
# interrupted partway (e.g. a wall-clock-limited driver) can just be re-invoked.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WHEEL_DIR="${HERE}/wheels"
mkdir -p "${WHEEL_DIR}"

docker run --rm --gpus all \
    -e TORCH_CUDA_ARCH_LIST="8.6;9.0" \
    -e CUDA_HOME=/usr/local/cuda \
    -v "${WHEEL_DIR}:/wheels" \
    lyra-base:latest \
    bash -c '
        set -euxo pipefail
        python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
        PIP="python -m pip"

        # --no-deps everywhere below: all of these declare unpinned `torch`
        # (and other) install_requires, and plain `pip wheel` resolves + downloads
        # a *fresh* dependency closure for those (a different torch/CUDA build)
        # instead of reusing what lyra-base already has satisfied. We only want
        # the extension wheel itself; deps are already in the base image.

        if ! ls /wheels/causal_conv1d*.whl >/dev/null 2>&1; then
            $PIP wheel --no-cache-dir --no-deps --no-build-isolation -w /wheels \
                "git+https://github.com/Dao-AILab/causal-conv1d@v1.4.0"
        fi
        $PIP install --no-cache-dir --no-deps /wheels/causal_conv1d*.whl

        if ! ls /wheels/mamba_ssm*.whl >/dev/null 2>&1; then
            $PIP wheel --no-cache-dir --no-deps --no-build-isolation -w /wheels \
                "git+https://github.com/state-spaces/mamba@v2.2.4"
        fi

        # gsplat + fused-ssim: AOT/JIT CUDA extensions. setup.py imports torch at
        # build-requires-gathering time, which pip'"'"'s isolated build env doesn'"'"'t
        # have -> --no-build-isolation (same fix as causal-conv1d/mamba above).
        if ! ls /wheels/gsplat*.whl >/dev/null 2>&1; then
            $PIP wheel --no-cache-dir --no-deps --no-build-isolation -w /wheels \
                "git+https://github.com/nerfstudio-project/gsplat.git@73fad53c31ec4d6b088470715a63f432990493de"
        fi
        if ! ls /wheels/fused_ssim*.whl >/dev/null 2>&1; then
            $PIP wheel --no-cache-dir --no-deps --no-build-isolation -w /wheels \
                "git+https://github.com/rahul-goel/fused-ssim/@8bdb59feb7b9a41b1fab625907cb21f5417deaac"
        fi

        if ! ls /wheels/transformer_engine*.whl >/dev/null 2>&1; then
            $PIP wheel --no-cache-dir --no-deps --no-build-isolation -w /wheels "transformer-engine[pytorch]==1.12.0"
        fi

        # apex: classic setup.py install path (pip wheel hits a wheel-staging
        # egg-info collision per build_lyra_env.sh Step 6) -> build then repackage
        if ! ls /wheels/apex*.whl >/dev/null 2>&1; then
            [ -d /tmp/apex ] || git clone --depth 1 https://github.com/NVIDIA/apex /tmp/apex
            cd /tmp/apex && CUDA_HOME=$CUDA_HOME python setup.py bdist_wheel --cpp_ext --cuda_ext
            cp /tmp/apex/dist/*.whl /wheels/
        fi

        chmod -R a+rw /wheels
    '
ls -la "${WHEEL_DIR}"
