#!/usr/bin/env bash
# Download everything LVSM inference needs, so SLURM jobs can run offline.
#   assets/pretrained/lvsm/scene_decoder_only_256.pt  LVSM decoder-only scene model, 256x256
#                                                     (coast01/LVSM on Hugging Face, linked from
#                                                     upstream's README; sha256 asserted)
#   assets/pretrained/torch_hub                       SuperPoint + LightGlue weights for the
#                                                     essential-matrix pose step
#
# Usage: bash baselines/lvsm/prepare_checkpoints.sh <env-prefix>
set -euo pipefail

PREFIX="${1:?usage: prepare_checkpoints.sh <env-prefix>}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEST="$REPO_ROOT/assets/pretrained/lvsm"
REVISION=d8aaea3abb9da87b805005f4f848ff09c8b2bced                    # coast01/LVSM
SHA256=9a47abed32661a327663ba31b59352b1d707ba0c142a6655aeeb3d7c8c4dc2ba  # the checkpoint behind the paper

mkdir -p "$DEST"
export DEST REVISION
if [ ! -f "$DEST/scene_decoder_only_256.pt" ]; then
    "$PREFIX/bin/python" - <<'PY'
import os
from huggingface_hub import hf_hub_download
hf_hub_download("coast01/LVSM", "scene_decoder_only_256.pt", revision=os.environ["REVISION"],
                local_dir=os.environ["DEST"])
PY
fi
echo "$SHA256  $DEST/scene_decoder_only_256.pt" | sha256sum -c -

# Build the matcher once, exactly as the wrapper does, so its weights land in the cache.
export TORCH_HOME="$REPO_ROOT/assets/pretrained/torch_hub"
mkdir -p "$TORCH_HOME"
"$PREFIX/bin/python" -c "
from lightglue import LightGlue, SuperPoint
SuperPoint(max_num_keypoints=2048); LightGlue(features='superpoint')
print('SuperPoint and LightGlue cached')
"
