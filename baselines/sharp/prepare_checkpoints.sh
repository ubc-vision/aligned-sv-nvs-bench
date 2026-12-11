#!/usr/bin/env bash
# Download everything SHARP inference needs, so SLURM jobs can run offline.
#   assets/pretrained/sharp/sharp_2572gikvuh.pt  the SHARP checkpoint (2.7 GB, Apple CDN, no login;
#                                                Apple ML research model license)
#   assets/pretrained/torch_hub                  SuperPoint + LightGlue weights (PnP matching)
#
# Usage: bash baselines/sharp/prepare_checkpoints.sh <env-prefix>
set -euo pipefail

PREFIX="${1:?usage: prepare_checkpoints.sh <env-prefix>}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEST="$REPO_ROOT/assets/pretrained/sharp"
CKPT=sharp_2572gikvuh.pt
SHA256=94211a75198c47f61fca7d739ba08a215418d8d398d48fddf023baccc24f073d  # file used for the paper

mkdir -p "$DEST"
[ -f "$DEST/$CKPT" ] || wget -O "$DEST/$CKPT" "https://ml-site.cdn-apple.com/models/sharp/$CKPT"
echo "$SHA256  $DEST/$CKPT" | sha256sum -c -

export TORCH_HOME="$REPO_ROOT/assets/pretrained/torch_hub"
mkdir -p "$TORCH_HOME"
"$PREFIX/bin/python" - <<'EOF'
from lightglue import LightGlue, SuperPoint

SuperPoint(max_num_keypoints=2048)
LightGlue(features="superpoint")
print("SuperPoint + LightGlue cached")
EOF
