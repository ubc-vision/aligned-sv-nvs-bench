# SHARP baseline

[SHARP](https://github.com/apple/ml-sharp) ("Sharp Monocular View Synthesis", Apple, 2025)
regresses 3D Gaussians from a single image in one forward pass. It is natively single-view, so
the one real train frame of each scene is exactly its input; we render the test views at our
COLMAP cameras. Upstream is used unmodified at the commit pinned in
[`scripts/baselines/upstreams.tsv`](../../scripts/baselines/upstreams.tsv).

Licenses: the code is under Apple's sample-code license and the checkpoint under Apple's ML
research model license (research use only). See `upstream/ml-sharp/LICENSE` and `LICENSE_MODEL`.

| File | Purpose |
|---|---|
| `run_scene.py` | One scene: inference, camera alignment, optional PnP + TTO, renders |
| `cam_utils.py` | se(3) exponential map for TTO (same file as `baselines/pf3plat/`) |
| `gen_jobs.sh` | Writes one SLURM array script (one task per cell, dataset and scene) |
| `env/setup_env.sh`, `env/requirements.txt` | Conda env, pinned to the env behind the paper numbers |
| `prepare_checkpoints.sh` | Downloads the weights into `assets/pretrained/` |
| `upstream/ml-sharp/` | Upstream clone (gitignored), made by `scripts/baselines/clone_upstreams.sh` |

## Paper cells (Table 1, native resolution)

| Cell | Paper row | Pose | Scored with |
|---|---|---|---|
| `masked_pnp_tto_native` | Our eval. protocol | PnP (SuperPoint + LightGlue) on co-visible matches, then photometric TTO on the co-visible mask | `--use_eval_mask` |
| `unmasked_tto_native` | Test-time optim. only | Photometric TTO over the full image, no PnP | no mask |

Both cells compose the saved renders over a grey (0.5) background.

## 1. Prerequisites

Set up the repo and build the canonical scenes first ([SETUP.md](../../SETUP.md), steps 1 to 4).
`run_scene.py` reads `assets/data/canonical/<dataset>/<scene>/` and `assets/splits/`.
Run every command below from the repo root.

## 2. Upstream code

```bash
scripts/baselines/clone_upstreams.sh sharp   # -> baselines/sharp/upstream/ml-sharp
```

## 3. Environment

Python 3.10, torch 2.2.0 + CUDA 12.1, gsplat 1.4.0 from its prebuilt wheel. Nothing is compiled.
Put the env anywhere outside the repo:

```bash
bash baselines/sharp/env/setup_env.sh /path/to/envs/sharp
```

## 4. Checkpoints

The checkpoint (`sharp_2572gikvuh.pt`, 2.7 GB) goes to `assets/pretrained/sharp/` and is checked
against the paper's sha256. The SuperPoint and LightGlue weights go to `assets/pretrained/torch_hub`.

```bash
bash baselines/sharp/prepare_checkpoints.sh /path/to/envs/sharp
```

## 5. One scene

```bash
bash baselines/sharp/gen_jobs.sh --env /path/to/envs/sharp \
    --dataset re10k --scene 000c3ab189999a83     # writes run_baseline_sharp.sh (2 tasks)
sbatch run_baseline_sharp.sh

python -m src.eval.metrics_unifi --use_eval_mask \
    --base_path results/baselines/sharp/masked_pnp_tto_native/re10k
python -m src.eval.metrics_unifi \
    --base_path results/baselines/sharp/unmasked_tto_native/re10k
```

SHARP predicts at 1536×1536 internally. A re10k scene takes about 70 s and 7 GB of GPU
memory on an RTX A5000; the paper's sweep used 24 GB cards for every dataset. Scoring uses the main env from
SETUP.md, not the SHARP env. Paper numbers for `re10k/000c3ab189999a83`: 15.84 dB masked
(`masked_pnp_tto_native`), 17.50 dB unmasked (`unmasked_tto_native`).

## 6. Full table

```bash
bash baselines/sharp/gen_jobs.sh --env /path/to/envs/sharp   # 134 tasks
sbatch run_baseline_sharp.sh

for d in re10k re10k-viewcrafter dl3dv10 dtu tnt-viewcrafter; do
  python -m src.eval.metrics_unifi --use_eval_mask \
      --base_path results/baselines/sharp/masked_pnp_tto_native/$d \
      --output_csv results/baselines/sharp/masked_pnp_tto_native/$d/metrics_unifi_masked.csv
  python -m src.eval.metrics_unifi \
      --base_path results/baselines/sharp/unmasked_tto_native/$d \
      --output_csv results/baselines/sharp/unmasked_tto_native/$d/metrics_unifi.csv
done
```

Paper PSNR (Table 1):

| Cell | RE10K (SV) | RE10K (VC) | DL3DV (SV) | DTU | T&T (VC) | Average |
|---|---|---|---|---|---|---|
| `unmasked_tto_native` | 20.77 | 19.45 | 13.57 | 12.83 | 15.55 | 16.43 |
| `masked_pnp_tto_native` | 21.29 | 20.03 | 14.41 | 16.16 | 16.84 | 17.74 |

PnP and TTO are not bit-deterministic, so expect small run-to-run differences.

## Notes

- **Frame.** Upstream unprojects the Gaussians with identity extrinsics, so the model frame is
  the train camera's frame (OpenCV convention). COLMAP targets are mapped in as
  `w2c_train @ c2w_target`.
- **Focal.** Upstream's CLI guesses the focal from EXIF (30 mm fallback). `run_scene.py` passes
  the COLMAP `fx` instead and corrects the remaining mismatch (fy ≠ fx, off-centre principal
  point) with one linear map on camera-frame coordinates.
- **Colour.** SHARP predicts linear RGB; renders go through `GSplatRenderer(color_space="linearRGB")`.
- **PnP and TTO** follow our DepthSplat port: SuperPoint + LightGlue matches against the closest
  aligned view, `solvePnPRansac` (1000 iterations, 4 px, ≥ 6 inliers, falls back to the initial
  pose), then per-view se(3) TTO (Adam, lr 5e-3, cosine to 1e-4, 100 steps, patience 10, L1).
  `--tto-trans depthnorm` scales the translation step by the scene's median depth. The log
  prints `matcher: LightGlue` when the matcher loaded.
- **Outputs** per scene: `gt/`, `renders/`, `mask/` (`0000.png`, ... in `test_ids` order),
  plus `alignment.json`, `run_stats.json` and, with `--save-debug`, per-stage renders in `debug/`.
