# Flash3D baseline

[Flash3D](https://github.com/eldar/flash3d) (3DV 2025) predicts layered 3D Gaussians from one
image, on top of a frozen UniDepth depth network. We give it the one real train frame of each
scene and render the test views at our COLMAP cameras. Upstream is used at the commit pinned in
[`scripts/baselines/upstreams.tsv`](../../scripts/baselines/upstreams.tsv), plus one patch
(`patches/0001-flash3d.patch`) with our evaluation code.

**License.** Upstream Flash3D has no license file, so none of its code is redistributed here:
`scripts/baselines/clone_upstreams.sh` fetches it from GitHub and applies our patch locally.
The patch carries only our changes, with the standard three lines of diff context.

| File | Purpose |
|---|---|
| `gen_jobs.sh` | Writes one SLURM array script (one task per cell, dataset and scene) |
| `env/setup_env.sh`, `env/requirements.txt` | Conda env, pinned to the env behind the paper numbers |
| `prepare_checkpoints.sh` | Downloads the weights into `assets/pretrained/` |
| `patches/0001-flash3d.patch` | `evaluate_unifi.py` and `datasets/unified.py` (read our canonical scenes, write renders in our layout), PnP and TTO in `models/model.py`, configs |
| `upstream/flash3d/` | Upstream clone (gitignored), made by `scripts/baselines/clone_upstreams.sh` |

## Paper cells (Table 1, native resolution)

The model runs at 256×384; renders are resized to each dataset's native size for scoring.

| Cell | Paper row | Pose | Scored with |
|---|---|---|---|
| `masked_pnp_tto_native` | Our eval. protocol | PnP (SuperPoint + LightGlue) on co-visible matches, then photometric TTO on the co-visible mask | `--use_eval_mask` |
| `unmasked_tto_native` | Test-time optim. only | Photometric TTO over the full image from the ground-truth pose, no PnP | no mask |

## 1. Prerequisites

Set up the repo and build the canonical scenes first ([SETUP.md](../../SETUP.md), steps 1 to 4).
Run every command below from the repo root.

## 2. Upstream code

```bash
scripts/baselines/clone_upstreams.sh flash3d   # -> baselines/flash3d/upstream/flash3d, patch applied
```

## 3. Environment

Python 3.10, torch 2.2.2 + CUDA 11.8, xformers 0.0.25.post1. The script compiles the
[diff-gaussian-rasterization-w-pose](https://github.com/rmurai0610/diff-gaussian-rasterization-w-pose)
rasterizer, unpatched (row `diff-gaussian-rasterization-w-pose` in
[`scripts/baselines/rasterizers.tsv`](../../scripts/baselines/rasterizers.tsv)). It builds for
Ampere GPUs by default; set `TORCH_CUDA_ARCH_LIST` to change that.

```bash
bash baselines/flash3d/env/setup_env.sh /path/to/envs/flash3d
```

## 4. Checkpoints

```bash
bash baselines/flash3d/prepare_checkpoints.sh /path/to/envs/flash3d
```

| Weight | Source | Into |
|---|---|---|
| `model_re10k_v2.pth` | [einsafutdinov/flash3d](https://huggingface.co/einsafutdinov/flash3d), pinned revision, sha256 checked | `assets/pretrained/flash3d/` |
| UniDepth v1 ViT-L | [lpiccinelli/unidepth-v1-vitl14](https://huggingface.co/lpiccinelli/unidepth-v1-vitl14), sha256 checked | `assets/pretrained/hf/` |
| UniDepth code | `lpiccinelli-eth/UniDepth` at a pinned commit, via `torch.hub` | `assets/pretrained/torch_hub/` |
| ResNet-50, VGG16 (lpips), SuperPoint, LightGlue | torchvision and LightGlue | `assets/pretrained/torch_hub/` |

Jobs then run offline.

## 5. One scene

```bash
bash baselines/flash3d/gen_jobs.sh --env /path/to/envs/flash3d \
    --dataset re10k --scene 000c3ab189999a83     # writes run_baseline_flash3d.sh (2 tasks)
sbatch run_baseline_flash3d.sh

python -m src.eval.metrics_unifi --use_eval_mask \
    --canonical_gt_dir assets/data/canonical --dataset re10k --target_h 360 --target_w 640 \
    --base_path results/baselines/flash3d/masked_pnp_tto_native/re10k
python -m src.eval.metrics_unifi \
    --canonical_gt_dir assets/data/canonical --dataset re10k --target_h 360 --target_w 640 \
    --base_path results/baselines/flash3d/unmasked_tto_native/re10k
```

Scoring uses the main env from SETUP.md, not the Flash3D env. The native cells are scored
against the canonical ground truth at the dataset's evaluation size:

| Dataset | `--target_h` | `--target_w` |
|---|---|---|
| re10k | 360 | 640 |
| re10k-viewcrafter, dl3dv10 | 540 | 960 |
| dtu | 512 | 640 |
| tnt-viewcrafter | 576 | 1024 |

## 6. Full table

`gen_jobs.sh` without `--dataset`/`--scene` writes all 2 × 67 tasks; score each
`<cell>/<dataset>` as above. Paper PSNR (Table 1):

| Cell | RE10K (SV) | RE10K (VC) | DL3DV (SV) | DTU | T&T (VC) |
|---|---|---|---|---|---|
| `unmasked_tto_native` | 14.52 | 14.75 | 11.71 | 11.12 | 13.75 |
| `masked_pnp_tto_native` | 22.04 | 20.77 | 13.51 | 17.06 | 17.68 |

PnP and TTO are not bit-deterministic, so expect small run-to-run differences.

**The table predates a pose-lookup fix.** The Table 1 Flash3D runs used a version of
`datasets/unified.py` that tested `frame_id < len(poses)` against a dict keyed by frame id.
Every frame id at or above the scene's image count therefore got an identity pose: most of
DL3DV, and some RE10K and DTU frames. The patch here tests `frame_id in poses`. That changes the
`unmasked_tto_native` cells on 5 test scenes as follows (ours vs paper): re10k −0.14,
dl3dv10 +0.71, dtu +0.04; re10k-viewcrafter and tnt-viewcrafter are unchanged. Reverting that
one line reproduces the paper's unmasked cells within 0.03 dB.

## Notes

- **Inputs.** One input view (the train frame); every test view is a target. Generated (pseudo)
  frames are never used.
- **Outputs** per scene: `gt/`, `renders/`, `mask/`, plus Hydra's config and log, the PnP
  matches (`matches/`) and before/after comparisons (`debug_comparison/`).
