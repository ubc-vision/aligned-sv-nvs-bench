#!/usr/bin/env bash
# Download everything Lyra needs, at the revisions behind the paper numbers, so jobs can run
# offline (about 31 GB):
#   assets/pretrained/hf_home       nvidia/GEN3C-Cosmos-7B, nvidia/Cosmos-Tokenize1-CV8x8x8-720p,
#                                   nvidia/Lyra, Ruicheng/moge-vitl (MoGe is loaded by name at
#                                   run time, so HF_HUB_OFFLINE=1 resolves it to this revision)
#   assets/pretrained/lyra/checkpoints
#                                   symlinks with the names upstream expects (--checkpoint_dir
#                                   for diffusion; checkpoints/ under Lyra-1/ for the decoder)
#   assets/pretrained/torch_hub     SuperPoint + LightGlue weights for run_scene.py
#
# Not downloaded: T5-11B, the guardrail models and FLUX. The single-image path runs with
# --disable_prompt_encoder and never loads them. None of the four repos is gated.
#
# Usage: bash baselines/lyra/prepare_checkpoints.sh <lyra.sif> [<env-prefix>]
#   <lyra.sif>     the stage 1 to 3 container (env/container/); provides huggingface_hub
#   <env-prefix>   the stage 4 and 5 env (env/setup_env.sh); provides LightGlue. Leave it out
#                  on a machine that only runs stages 1 to 3.
set -euo pipefail

SIF="$(realpath "${1:?usage: prepare_checkpoints.sh <lyra.sif> [<env-prefix>]}")"
PREFIX="${2:-}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PRETRAINED="$REPO_ROOT/assets/pretrained"
mkdir -p "$PRETRAINED/hf_home" "$PRETRAINED/lyra/checkpoints/cosmos_predict1" "$PRETRAINED/torch_hub"

apptainer exec --no-home --env PYTHONNOUSERSITE=1 --env HF_HOME="$PRETRAINED/hf_home" \
    --bind "$PRETRAINED:$PRETRAINED" "$SIF" python - "$PRETRAINED" <<'EOF'
import os, sys
from huggingface_hub import snapshot_download

pretrained = sys.argv[1]
ckpt = os.path.join(pretrained, "lyra", "checkpoints")
# (repo, revision, files, links under checkpoints/)
repos = [
    ("nvidia/GEN3C-Cosmos-7B", "9bcfdb4f3924f41376daeadf6200826c12a3bf8e",
     ["model.pt", "config.json", "README.md"], ["Gen3C-Cosmos-7B"]),
    ("nvidia/Cosmos-Tokenize1-CV8x8x8-720p", "b6af495317c76f287a4131e9299936b1533f5f9f",
     ["*.pt", "*.jit", "config.json", "*.yaml", "README.md"],
     ["Cosmos-Tokenize1-CV8x8x8-720p", "cosmos_predict1/Cosmos-Tokenize1-CV8x8x8-720p"]),
    ("nvidia/Lyra", "240ecc75fedadd3d0056666c679d82348903806e",
     ["lyra_static.pt", "config.json", "README.md"], ["Lyra"]),
    ("Ruicheng/moge-vitl", "979e84da9415762c30e6c0cf8dc0962896c793df", None, []),
]
for repo, rev, patterns, links in repos:
    snap = snapshot_download(repo_id=repo, revision=rev, allow_patterns=patterns)
    # Offline runs resolve a repo name through refs/main.
    refs = os.path.join(os.path.dirname(os.path.dirname(snap)), "refs")
    os.makedirs(refs, exist_ok=True)
    with open(os.path.join(refs, "main"), "w") as f:
        f.write(rev)
    for link in links:
        dst = os.path.join(ckpt, link)
        if not os.path.lexists(dst):
            os.symlink(os.path.relpath(snap, os.path.dirname(dst)), dst)
        print(f"{dst} -> {os.readlink(dst)}")
    print(f"{repo} @ {rev}")
EOF

[ -n "$PREFIX" ] || { echo "no env prefix given: SuperPoint/LightGlue weights not cached"; exit 0; }
TORCH_HOME="$PRETRAINED/torch_hub" "$PREFIX/bin/python" -c "
from lightglue import LightGlue, SuperPoint
SuperPoint(max_num_keypoints=2048); LightGlue(features='superpoint')
print('SuperPoint and LightGlue cached')
"
