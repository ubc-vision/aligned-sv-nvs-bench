# PF3plat baseline

[PF3plat](https://github.com/cvlab-kaist/PF3plat) ("Pose-Free Feed-Forward 3D Gaussian
Splatting", ICML 2025, MIT) predicts 3D Gaussians and relative cameras from unposed context
views. It needs two context views, so we pass the one real train frame of each scene twice and
render the test views at our COLMAP cameras. Upstream is used unmodified at the commit pinned in
[`scripts/baselines/upstreams.tsv`](../../scripts/baselines/upstreams.tsv).

| File | Purpose |
|---|---|
| `run_scene.py` | One scene: inference, camera alignment, optional PnP + TTO, renders |
| `cam_utils.py` | se(3) exponential map and pose update for TTO (written for this repo from the closed-form formulas) |
| `colmap_txt.py` | Minimal COLMAP text reader (`sparse/0`) |
| `gen_jobs.sh` | Writes one SLURM array script (one task per cell, dataset and scene) |
| `env/setup_env.sh`, `env/requirements.txt` | Conda env, pinned to the env behind the paper numbers |
| `prepare_checkpoints.sh` | Downloads the weights into `assets/pretrained/` |
| `upstream/PF3plat/` | Upstream clone (gitignored), made by `scripts/baselines/clone_upstreams.sh` |

## Paper cells (Table 2, 256×256)

PF3plat was trained at 256×256, and its encoder hard-codes that size, so it only has square
cells: the native frame is centre-cropped to a square and resized to 256×256.

| Cell | Paper row | Pose | Scored with |
|---|---|---|---|
| `masked_pnp_tto_square` | Our eval. protocol | PnP (SuperPoint + LightGlue) on co-visible matches, then photometric TTO on the co-visible mask | `--use_eval_mask` |
| `unmasked_tto_square` | Test-time optim. only | Photometric TTO over the full image, no PnP | no mask |

The RealEstate10K checkpoint is used for every dataset, the same handicap as the other
square baselines.

## 1. Prerequisites

Set up the repo and build the canonical scenes first ([SETUP.md](../../SETUP.md), steps 1 to 4).
`run_scene.py` reads `assets/data/canonical/<dataset>/<scene>/`, including the scene's
`train_test_split.json`. Run every command below from the repo root.

## 2. Upstream code

```bash
scripts/baselines/clone_upstreams.sh pf3plat   # -> baselines/pf3plat/upstream/PF3plat
```

## 3. Environment

Python 3.10, torch 2.2.2 + CUDA 12.1 (upstream pins torch 2.0.1; the paper numbers come from
2.2.2). The script compiles two CUDA extensions, the
[diff-gaussian-rasterization-w-pose](https://github.com/rmurai0610/diff-gaussian-rasterization-w-pose)
rasterizer (camera-pose gradients for TTO) and pytorch3d 0.7.6, with nvcc 12.1 and gcc 11
from conda. It builds for Ampere GPUs by default; set `TORCH_CUDA_ARCH_LIST` to change that.
Put the env anywhere outside the repo:

```bash
bash baselines/pf3plat/env/setup_env.sh /path/to/envs/pf3plat
```

## 4. Checkpoints

`realestate.ckpt` comes from the Google Drive bundle linked in upstream's README (4.8 GB,
unpacked into `assets/pretrained/pf3plat/`) and is checked against the paper's sha256.
UniDepthV2 goes to `assets/pretrained/hf_home`, and the SuperPoint and LightGlue weights to
`assets/pretrained/torch_hub`. Jobs then run offline.

```bash
bash baselines/pf3plat/prepare_checkpoints.sh /path/to/envs/pf3plat
```

## 5. One scene

```bash
bash baselines/pf3plat/gen_jobs.sh --env /path/to/envs/pf3plat \
    --dataset re10k --scene 000c3ab189999a83     # writes run_baseline_pf3plat.sh (2 tasks)
sbatch run_baseline_pf3plat.sh

python -m src.eval.metrics_unifi --use_eval_mask \
    --base_path results/baselines/pf3plat/masked_pnp_tto_square/re10k
python -m src.eval.metrics_unifi \
    --base_path results/baselines/pf3plat/unmasked_tto_square/re10k
```

A scene takes under a minute and about 4 GB of GPU memory. Scoring uses the main env from
SETUP.md, not the PF3plat env. Paper numbers for `re10k/000c3ab189999a83`: 17.82 dB masked
(`masked_pnp_tto_square`), 17.89 dB unmasked (`unmasked_tto_square`).

## 6. Full table

```bash
bash baselines/pf3plat/gen_jobs.sh --env /path/to/envs/pf3plat   # 134 tasks
sbatch run_baseline_pf3plat.sh

for d in re10k re10k-viewcrafter dl3dv10 dtu tnt-viewcrafter; do
  python -m src.eval.metrics_unifi --use_eval_mask \
      --base_path results/baselines/pf3plat/masked_pnp_tto_square/$d \
      --output_csv results/baselines/pf3plat/masked_pnp_tto_square/$d/metrics_unifi_masked.csv
  python -m src.eval.metrics_unifi \
      --base_path results/baselines/pf3plat/unmasked_tto_square/$d \
      --output_csv results/baselines/pf3plat/unmasked_tto_square/$d/metrics_unifi.csv
done
```

Paper PSNR (Table 2):

| Cell | RE10K (SV) | RE10K (VC) | DL3DV (SV) | DTU | T&T (VC) | Average |
|---|---|---|---|---|---|---|
| `unmasked_tto_square` | 18.25 | 15.91 | 10.59 | 12.82 | 12.95 | 14.10 |
| `masked_pnp_tto_square` | 18.41 | 15.83 | 11.50 | 16.51 | 13.61 | 15.17 |

PnP and TTO are not bit-deterministic, so expect small run-to-run differences.

## Notes

- **Two context views.** Upstream's pose module recovers an identity relative pose for two
  identical views, which is correct, and its internal PnP falls back to the identity on
  degenerate matches. Generated (pseudo) frames are never used.
- **Frame.** The Gaussians live in the first context camera's frame. COLMAP targets are mapped in
  relative to the train camera.
- **Renderer.** `run_scene.py` renders with the w-pose rasterizer through its own
  `render_gaussians` (adapted from NoPoSplat), not upstream's `render_cuda`, and TTO optimises
  camera-side se(3) deltas through the rasterizer's pose gradients.
- **PnP and TTO** follow our DepthSplat port: SuperPoint + LightGlue matches between the train
  view and the target, `solvePnPRansac` on the predicted context depth (1000 iterations, 4 px,
  ≥ 6 inliers, falls back to the initial pose), then TTO (Adam, lr 5e-3, cosine to 1e-4, 100
  steps, L1). The log prints `matcher: LightGlue` when the matcher loaded.
- **UniDepthV2 revision.** The vendored UniDepthV2 expects an older config layout than the
  Hugging Face repo's current `main`, so `run_scene.py` pins revision `7f1db1a`.
- **Outputs** per scene: `gt/`, `renders/`, `mask/` (`0000.png`, ... in `test_ids` order).
  Per-stage renders go to `<results>/<cell>/<dataset>/pnp_refined/<scene>/`.
