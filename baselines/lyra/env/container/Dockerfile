# Lyra baseline, stages 1 to 3: final image (base + CUDA-extension wheels).
#
# apex, transformer-engine, mamba_ssm, causal-conv1d, gsplat, and fused-ssim all
# compile CUDA kernels at *install* time, and their build scripts fall back to
# torch.cuda.get_device_capability()/is_available() for the target arch — never
# true during `docker build` (no GPU passthrough at build time, full stop).
# Building them directly here would risk silently broken (wrong-arch or
# CPU-only) extensions.
#
# Stage 1: Dockerfile.base builds the torch/CUDA base + every dependency that
#          does NOT need a live GPU (`docker build -f Dockerfile.base -t
#          lyra-base:latest .`).
# Stage 2: build_wheels.sh builds the six GPU-dependent extensions as wheels
#          INSIDE a `docker run --gpus all` container against lyra-base, with
#          TORCH_CUDA_ARCH_LIST=8.6;9.0 (sm_86 + sm_90 fat binary).
# Stage 3 (this file): bakes those wheels into the final image.
#
# Build:
#   docker build -f Dockerfile.base -t lyra-base:latest .
#   bash build_wheels.sh
#   docker build -t lyra:latest .
# Convert to Apptainer for a cluster without Docker:
#   apptainer build lyra.sif docker-daemon://lyra:latest
FROM lyra-base:latest

COPY wheels/causal_conv1d-*.whl \
     wheels/mamba_ssm-*.whl \
     wheels/gsplat-*.whl \
     wheels/fused_ssim-*.whl \
     wheels/transformer_engine-*-py3-none-any.whl \
     wheels/transformer_engine_cu12-*.whl \
     wheels/transformer_engine_torch-*.whl \
     wheels/apex-*.whl \
     /tmp/wheels/

# No import smoke-test here: gsplat/triton initialize a GPU driver on import,
# which is never present during `docker build` (same reason the extensions
# themselves can't be *compiled* here — see the header). Smoke-test with
# `docker run --gpus all` or `apptainer exec --nv` (see README) instead.
RUN python -m pip install --no-cache-dir --no-deps /tmp/wheels/*.whl

CMD ["/bin/bash"]
