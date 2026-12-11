#!/usr/bin/env bash
# Download the DUSt3R checkpoint used by src/data/ (CC BY-NC-SA 4.0, naver/dust3r).
# Usage: scripts/download_checkpoints.sh [DEST_DIR]   (default: assets/raw/checkpoints)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${1:-assets/raw/checkpoints}"
case "$DEST" in /*) ;; *) DEST="$REPO_ROOT/$DEST" ;; esac

NAME="DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth"
URL="https://download.europe.naverlabs.com/ComputerVision/DUSt3R/$NAME"
SHA256="9f194a32e34fc124ed10f64115b8e848b7da87c2d1ed131d34b4806721c19dbd"

mkdir -p "$DEST"
if [ -f "$DEST/$NAME" ] && echo "$SHA256  $DEST/$NAME" | sha256sum -c --status; then
    echo "$NAME already present, checksum OK"
    exit 0
fi
curl -fL --retry 3 -o "$DEST/$NAME" "$URL"
echo "$SHA256  $DEST/$NAME" | sha256sum -c
