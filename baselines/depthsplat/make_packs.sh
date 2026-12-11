#!/usr/bin/env bash
# Pack the canonical scenes into the .torch files DepthSplat and MVSplat read, with the
# converter our patch adds (upstream/depthsplat/src/scripts/convert_sv_nvs_from_dataset.py).
# Cameras come from each scene's sparse/0 (COLMAP); images are stored as PNG bytes. CPU only,
# about a minute per dataset. Against the paper's packs: same images and index, cameras equal
# to float32 rounding (<= 1.2e-7; the paper env's numpy came from conda).
#   assets/data/canonical/<dataset>/  ->  assets/data/torch/<dataset>/test/{*.torch,index.json}
# The DepthSplat wrapper takes the dataset name from the pack directory's name and reads the
# scene's split and co-visible masks from this repo's assets/, so keep one directory per dataset.
#
# Usage: bash baselines/depthsplat/make_packs.sh <env-prefix> [DATASET ...]
set -euo pipefail

PREFIX="${1:?usage: make_packs.sh <env-prefix> [DATASET ...]}"; shift
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../.." && pwd)"
DATASETS=("$@")
[[ ${#DATASETS[@]} -gt 0 ]] || DATASETS=(re10k re10k-viewcrafter dl3dv10 dtu tnt-viewcrafter)

cd "$HERE/upstream/depthsplat"
for d in "${DATASETS[@]}"; do
    out="$REPO_ROOT/assets/data/torch/$d"
    [[ ! -e "$out" ]] || { echo "$out exists; move it aside to rebuild" >&2; exit 1; }
    "$PREFIX/bin/python" -m src.scripts.convert_sv_nvs_from_dataset \
        --input_dir "$REPO_ROOT/assets/data/canonical/$d" --output_dir "$out" \
        --stage test --precomputed_camera_dir none
done
