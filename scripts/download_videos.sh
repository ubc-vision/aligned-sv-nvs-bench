#!/usr/bin/env bash
# Download the video-diffusion clips that src/data/build_pseudo.py turns into
# training scenes: one clip per scene, assets/videos/<dataset>/<scene>.mp4.
# 35 clips (re10k, re10k-viewcrafter, dtu). The dl3dv10 and tnt-viewcrafter clips are
# not redistributed, for license reasons.
# What they are and how they were made: DATA.md.
#
# Usage: scripts/download_videos.sh
# Env: ASSETS_ROOT (default: <repo>/assets), VIDEOS_BASE_URL (default below)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ASSETS_ROOT="${ASSETS_ROOT:-$REPO_ROOT/assets}"
VIDEOS_BASE_URL="${VIDEOS_BASE_URL:-https://www.cs.ubc.ca/research/kmyi_data/files/2025/aligned-sv-nvs-bench/videos}"

mkdir -p "$ASSETS_ROOT"
cd "$ASSETS_ROOT"
curl -fsSL -o SHA256SUMS.videos "$VIDEOS_BASE_URL/SHA256SUMS"
curl -fL --retry 3 -C - -o videos.tar "$VIDEOS_BASE_URL/videos.tar"
sha256sum -c SHA256SUMS.videos
tar -xf videos.tar   # -> videos/<dataset>/<scene>.mp4
echo "Done. $ASSETS_ROOT/videos.tar can be deleted."
