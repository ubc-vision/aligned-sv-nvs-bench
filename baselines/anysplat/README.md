# AnySplat baseline

[AnySplat](https://github.com/InternRobotics/AnySplat) (SIGGRAPH Asia 2025, MIT) predicts
pixel-aligned 3D Gaussians and the input camera from uncalibrated views in one forward pass.
We feed it the one real train frame of each scene and render the test views at our COLMAP
cameras. Upstream is used unmodified at the commit pinned in
[`scripts/baselines/upstreams.tsv`](../../scripts/baselines/upstreams.tsv).

| File | Purpose |
|---|---|
| `run_scene.py` | One scene: inference, camera alignment, optional PnP + TTO, renders |
| `cam_utils.py` | se(3) exponential map for TTO (same file as `baselines/pf3plat/`) |
| `gen_jobs.sh` | Writes one SLURM array script (one task per cell, dataset and scene) |
| `env/setup_env.sh`, `env/requirements.txt` | Conda env, pinned to the env behind the paper numbers |
| `prepare_checkpoints.sh` | Downloads the weights into `assets/pretrained/` |
| `upstream/AnySplat/` | Upstream clone (gitignored), made by `scripts/baselines/clone_upstreams.sh` |

## Paper cells (Table 1, native resolution)

| Cell | Paper row | Pose | Scored with |
|---|---|---|---|
| `masked_pnp_tto_native` | Our eval. protocol | PnP (SuperPoint + LightGlue) on co-visible matches, then photometric TTO on the co-visible mask | `--use_eval_mask` |
| `unmasked_tto_native` | Test-time optim. only | Photometric TTO over the full image, no PnP | no mask |

Both cells render over a grey (0.5) background.

## 1. Prerequisites

Set up the repo and build the canonical scenes first ([SETUP.md](../../SETUP.md), steps 1 to 4).
`run_scene.py` reads `assets/data/canonical/<dataset>/<scene>/` and `assets/splits/`.
Run every command below from the repo root.

## 2. Upstream code

```bash
scripts/baselines/clone_upstreams.sh anysplat   # -> baselines/anysplat/upstream/AnySplat
```

## 3. Environment

Python 3.10, torch 2.2.0 + CUDA 12.1, gsplat 1.4.0 from its prebuilt wheel. Nothing is compiled.
Put the env anywhere outside the repo:

```bash
bash baselines/anysplat/env/setup_env.sh /path/to/envs/anysplat
```

## 4. Checkpoints

`lhjiang/anysplat` (2.8 GB) and `facebook/VGGT-1B` (5.4 GB) go to `assets/pretrained/hf_home`,
and the SuperPoint and LightGlue weights to `assets/pretrained/torch_hub`. The script checks
that the Hugging Face revisions are the ones used for the paper. Jobs then run offline.

```bash
bash baselines/anysplat/prepare_checkpoints.sh /path/to/envs/anysplat
```

## 5. One scene

```bash
bash baselines/anysplat/gen_jobs.sh --env /path/to/envs/anysplat \
    --dataset re10k --scene 000c3ab189999a83     # writes run_baseline_anysplat.sh (2 tasks)
sbatch run_baseline_anysplat.sh

python -m src.eval.metrics_unifi --use_eval_mask \
    --base_path results/baselines/anysplat/masked_pnp_tto_native/re10k
python -m src.eval.metrics_unifi \
    --base_path results/baselines/anysplat/unmasked_tto_native/re10k
```

Each scene takes under 2 minutes and less than 4 GB of GPU memory. Scoring uses the main env
from SETUP.md, not the AnySplat env. Paper numbers for `re10k/000c3ab189999a83`:
16.29 dB masked (`masked_pnp_tto_native`), 16.88 dB unmasked (`unmasked_tto_native`).

## 6. Full table

```bash
bash baselines/anysplat/gen_jobs.sh --env /path/to/envs/anysplat   # 134 tasks
sbatch run_baseline_anysplat.sh

for d in re10k re10k-viewcrafter dl3dv10 dtu tnt-viewcrafter; do
  python -m src.eval.metrics_unifi --use_eval_mask \
      --base_path results/baselines/anysplat/masked_pnp_tto_native/$d \
      --output_csv results/baselines/anysplat/masked_pnp_tto_native/$d/metrics_unifi_masked.csv
  python -m src.eval.metrics_unifi \
      --base_path results/baselines/anysplat/unmasked_tto_native/$d \
      --output_csv results/baselines/anysplat/unmasked_tto_native/$d/metrics_unifi.csv
done
```

Paper PSNR (Table 1):

| Cell | RE10K (SV) | RE10K (VC) | DL3DV (SV) | DTU | T&T (VC) | Average |
|---|---|---|---|---|---|---|
| `unmasked_tto_native` | 19.40 | 19.03 | 13.54 | 12.82 | 14.81 | 15.92 |
| `masked_pnp_tto_native` | 20.72 | 19.80 | 14.24 | 17.18 | 16.73 | 17.74 |

PnP, TTO and the AnySplat forward pass are not bit-deterministic, so expect small run-to-run
differences.

## Notes

- **Input.** Upstream's `process_image` centre-crops to 448×448, which drops 44% of a 16:9
  frame. `run_scene.py` feeds the full frame resized to the nearest multiple of the ViT patch
  (640×360 becomes 798×448).
- **Intrinsics.** AnySplat unprojects its Gaussians with its own focal estimate, which does not
  match our calibrated camera. `run_scene.py` undoes the resulting anisotropic stretch of the
  Gaussian means and covariances, then renders with the COLMAP intrinsics.
- **PnP and TTO** follow our DepthSplat port: SuperPoint + LightGlue matches against the closest
  aligned view, `solvePnPRansac` (1000 iterations, 4 px, ≥ 6 inliers, falls back to the initial
  pose), then per-view se(3) TTO (Adam, lr 5e-3, cosine to 1e-4, 100 steps, patience 10, L1).
  The log prints `matcher: LightGlue` when the matcher loaded.
- **Outputs** per scene: `gt/`, `renders/`, `mask/` (`0000.png`, ... in `test_ids` order),
  plus `alignment.json`, `run_stats.json` and, with `--save-debug`, per-stage renders in `debug/`.
