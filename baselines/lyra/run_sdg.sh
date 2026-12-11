#!/usr/bin/env bash
# Lyra stages 1 to 3 for one scene, inside the container (needs an ~80 GB GPU; the paper ran
# on one H100, about 35 minutes per scene):
#   1. GEN3C video diffusion from the scene's one train frame: all six camera trajectories,
#      one after the other, seeds 1 + trajectory index (see patches/0001-lyra.patch).
#   2-3. The Lyra decoder turns the six videos' latents into one set of 3D Gaussians.
#
# Output: <out>/<dataset>/<scene>/diffusion_output_generated/{0..5}/...   (videos, cameras,
#         MoGe intrinsics)
#         <out>/<dataset>/<scene>/decode/.../gaussians/gaussians_0.ply      (read by run_scene.py)
#
# Usage: bash baselines/lyra/run_sdg.sh --sif lyra.sif --dataset D --scene S --out DIR
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../.." && pwd)"
SIF="" DATASET="" SCENE="" OUT=""
DATA_ROOT="$REPO_ROOT/assets/data/canonical"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --sif) SIF="$(realpath "$2")"; shift 2 ;;
    --dataset) DATASET="$2"; shift 2 ;;
    --scene) SCENE="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --data-root) DATA_ROOT="$(realpath "$2")"; shift 2 ;;
    *) echo "unknown arg $1" >&2; exit 1 ;;
  esac
done
[[ -n "$SIF" && -n "$DATASET" && -n "$SCENE" && -n "$OUT" ]] || {
  echo "usage: run_sdg.sh --sif lyra.sif --dataset D --scene S --out DIR" >&2; exit 1; }

CODE="$HERE/upstream/lyra/Lyra-1"
PRETRAINED="$REPO_ROOT/assets/pretrained"
CKPT="$PRETRAINED/lyra/checkpoints"
[[ -d "$CODE" ]] || { echo "no $CODE; run scripts/baselines/clone_upstreams.sh lyra" >&2; exit 1; }
[[ -e "$CKPT/Lyra" ]] || { echo "no $CKPT; run baselines/lyra/prepare_checkpoints.sh" >&2; exit 1; }
# The decoder reads checkpoints/ relative to Lyra-1/.
[[ -e "$CODE/checkpoints" ]] || ln -s "$CKPT" "$CODE/checkpoints"

# The input is the scene's train frame. The canonical images/ holds exactly the split frames,
# so the train id's image is the one at its rank among the sorted split ids.
IMG="$(python3 - "$REPO_ROOT/assets/splits/$DATASET/$SCENE.json" "$DATA_ROOT/$DATASET/$SCENE/images" <<'EOF'
import json, os, re, sys
split = json.load(open(sys.argv[1]))
imgs = sorted([p for p in os.listdir(sys.argv[2]) if p.lower().endswith((".png", ".jpg"))],
              key=lambda p: [int(c) if c.isdigit() else c for c in re.split(r"(\d+)", p)])
ids = sorted(split["train_ids"] + split["test_ids"])
print(os.path.join(sys.argv[2], imgs[ids.index(split["train_ids"][0])]))
EOF
)"
SCENE_OUT="$(mkdir -p "$OUT/$DATASET/$SCENE" && realpath "$OUT/$DATASET/$SCENE")"
mkdir -p "$SCENE_OUT/diffusion_output_generated" "$SCENE_OUT/decode"
# Short private tmp: decoder DataLoader workers bind AF_UNIX sockets (108-character limit).
TMP="$(mktemp -d "${SLURM_TMPDIR:-/tmp}/lyra.XXXXXX")"
mkdir -p "$TMP/torch_home" "$TMP/mpl" "$TMP/cache" "$TMP/triton"   # $HOME is read-only under --no-home (Warp, Triton)
echo "[lyra] $DATASET/$SCENE input $IMG -> $SCENE_OUT"
nvidia-smi -L || true

RUN=(apptainer exec --nv --no-home
     --env PYTHONNOUSERSITE=1 --env HF_HOME="$PRETRAINED/hf_home" --env HF_HUB_OFFLINE=1
     --env PYTHONPATH="$CODE" --env TORCH_HOME="$TMP/torch_home" --env MPLCONFIGDIR="$TMP/mpl"
     --env TMPDIR="$TMP" --env XDG_CACHE_HOME="$TMP/cache" --env TRITON_CACHE_DIR="$TMP/triton"
     --bind "$TMP:$TMP" --bind "$REPO_ROOT:$REPO_ROOT" --bind "$DATA_ROOT:$DATA_ROOT:ro"
     --bind "$(realpath "$PRETRAINED"):$(realpath "$PRETRAINED"):ro"
     --bind "$SCENE_OUT:$SCENE_OUT" --pwd "$CODE")

# Stage 1: all six trajectories in one process. A rerun skips it once all six are complete.
done_trajs=0
for t in 0 1 2 3 4 5; do
  ls "$SCENE_OUT/diffusion_output_generated/$t/rgb/"* "$SCENE_OUT/diffusion_output_generated/$t/latent/"* \
     >/dev/null 2>&1 && done_trajs=$((done_trajs + 1))
done
if [[ $done_trajs -eq 6 ]]; then
  echo "[lyra] all six trajectories exist; skipping stage 1"
else
"${RUN[@]}" "$SIF" bash -c '
PORT=$(( 20000 + (${SLURM_JOB_ID:-$$} % 40000) ))
torchrun --nproc_per_node=1 --master_port=$PORT cosmos_predict1/diffusion/inference/gen3c_single_image_sdg.py "$@"
' _ \
    --checkpoint_dir "$CKPT" --num_gpus 1 \
    --input_image_path "$IMG" \
    --video_save_folder "$SCENE_OUT/diffusion_output_generated" \
    --foreground_masking --multi_trajectory --total_movement_distance_factor 1.0 \
    --disable_prompt_encoder \
    --offload_diffusion_transformer --offload_tokenizer --offload_text_encoder_model \
    --offload_prompt_upsampler --offload_guardrail_models
fi

# Stages 2-3: decode. LYRA_DATASET_ROOT (our patch) points the dataset at this scene's
# output, so several scenes can decode at once from one checkout.
"${RUN[@]}" --env LYRA_DATASET_ROOT="$SCENE_OUT/diffusion_output_generated" "$SIF" \
    accelerate launch sample.py --config configs/demo/lyra_static.yaml \
    dataset_name=lyra_static_demo_generated \
    out_dir_inference="$SCENE_OUT/decode" \
    save_gaussians=true save_gaussians_orig=true

ls -l "$SCENE_OUT"/decode/*/*/gaussians/gaussians_0.ply
echo "[lyra] $DATASET/$SCENE stage 1-3 done"
