# NoPoSplat baseline

[NoPoSplat](https://github.com/cvg/NoPoSplat) ("No Pose, No Problem", ICLR 2025, MIT) predicts
3D Gaussians from two unposed context views. We pass the one real train frame of each scene as
both context views and render the test views at our COLMAP cameras. Upstream is used at the
commit pinned in [`scripts/baselines/upstreams.tsv`](../../scripts/baselines/upstreams.tsv),
plus one patch that adds an inference config (`patches/0001-noposplat.patch`, new file only).

| File | Purpose |
|---|---|
| `evaluate_unifi.py` | Our evaluation wrapper: inference, optional PnP, TTO, renders, for the scenes of one dataset |
| `gen_jobs.sh` | Writes one SLURM array script (one task per cell, dataset and scene) |
| `env/setup_env.sh`, `env/requirements.txt` | Conda env, pinned to the env behind the paper numbers |
| `prepare_checkpoints.sh` | Downloads the weights into `assets/pretrained/` |
| `patches/0001-noposplat.patch` | Adds `config/inference.yaml` (encoder, decoder, test settings) to upstream |
| `upstream/NoPoSplat/` | Upstream clone (gitignored), made by `scripts/baselines/clone_upstreams.sh` |

## Paper cells (Table 2, 256×256)

NoPoSplat runs at 256×256 only: the native frame is centre-cropped to a square and resized.

| Cell | Paper row | Pose | Scored with |
|---|---|---|---|
| `masked_pnp_tto_square` | Our eval. protocol | PnP (SuperPoint + LightGlue against the Gaussian means) on co-visible matches, then photometric TTO on the co-visible mask | `--use_eval_mask` |
| `unmasked_tto_square` | Test-time optim. only | Photometric TTO over the full image from the ground-truth pose, no PnP | no mask |

The RealEstate10K checkpoint is used for every dataset, the same handicap as the other
square baselines.

## 1. Prerequisites

Set up the repo and build the canonical scenes first ([SETUP.md](../../SETUP.md), steps 1 to 4).
`evaluate_unifi.py` reads `assets/data/canonical/<dataset>/<scene>/`, including the scene's
`train_test_split.json`. Run every command below from the repo root.

## 2. Upstream code

```bash
scripts/baselines/clone_upstreams.sh noposplat   # -> baselines/noposplat/upstream/NoPoSplat, patch applied
```

## 3. Environment

Python 3.10, torch 2.2.2 + CUDA 12.1. The script compiles the
[diff-gaussian-rasterization-w-pose](https://github.com/rmurai0610/diff-gaussian-rasterization-w-pose)
rasterizer (camera-pose gradients for TTO) with nvcc 12.1 and gcc 11 from conda, at the commit
pinned in [`scripts/baselines/rasterizers.tsv`](../../scripts/baselines/rasterizers.tsv). It
builds for Ampere GPUs by default; set `TORCH_CUDA_ARCH_LIST` to change that (check that your
shell does not already export one CUDA 12.1 cannot build). Put the env anywhere outside the repo:

```bash
bash baselines/noposplat/env/setup_env.sh /path/to/envs/noposplat
```

Upstream's RoPE CUDA kernel is not compiled, as in the paper env; the log then prints
"cannot find cuda-compiled version of RoPE2D", and the PyTorch fallback is used.

## 4. Checkpoints

`re10k.ckpt` comes from [botaoye/NoPoSplat](https://huggingface.co/botaoye/NoPoSplat) (pinned
revision, checked against the paper's sha256), into `assets/pretrained/noposplat/`. The
SuperPoint and LightGlue weights go to `assets/pretrained/torch_hub`. Jobs then run offline.

```bash
bash baselines/noposplat/prepare_checkpoints.sh /path/to/envs/noposplat
```

## 5. One scene

```bash
bash baselines/noposplat/gen_jobs.sh --env /path/to/envs/noposplat \
    --dataset re10k --scene 000c3ab189999a83     # writes run_baseline_noposplat.sh (2 tasks)
sbatch run_baseline_noposplat.sh

python -m src.eval.metrics_unifi --use_eval_mask \
    --base_path results/baselines/noposplat/masked_pnp_tto_square/re10k
python -m src.eval.metrics_unifi \
    --base_path results/baselines/noposplat/unmasked_tto_square/re10k
```

A scene takes under a minute. Scoring uses the main env from SETUP.md, not the NoPoSplat env.
Paper numbers for `re10k/000c3ab189999a83`: 16.26 dB masked (`masked_pnp_tto_square`),
11.52 dB unmasked (`unmasked_tto_square`).

## 6. Full table

```bash
bash baselines/noposplat/gen_jobs.sh --env /path/to/envs/noposplat   # 134 tasks
sbatch run_baseline_noposplat.sh

for d in re10k re10k-viewcrafter dl3dv10 dtu tnt-viewcrafter; do
  python -m src.eval.metrics_unifi --use_eval_mask \
      --base_path results/baselines/noposplat/masked_pnp_tto_square/$d \
      --output_csv results/baselines/noposplat/masked_pnp_tto_square/$d/metrics_unifi_masked.csv
  python -m src.eval.metrics_unifi \
      --base_path results/baselines/noposplat/unmasked_tto_square/$d \
      --output_csv results/baselines/noposplat/unmasked_tto_square/$d/metrics_unifi.csv
done
```

Paper PSNR (Table 2):

| Cell | RE10K (SV) | RE10K (VC) | DL3DV (SV) | DTU | T&T (VC) | Average |
|---|---|---|---|---|---|---|
| `unmasked_tto_square` | 13.42 | 12.29 | 11.31 | 9.41 | 11.51 | 11.59 |
| `masked_pnp_tto_square` | 18.31 | 17.25 | 12.81 | 13.16 | 14.02 | 15.11 |

PnP and TTO are not bit-deterministic, so expect small run-to-run differences.

## Notes

- **Context views.** NoPoSplat needs two views; both are the train frame. Every test view is
  a target. Generated (pseudo) frames are never used.
- **Near/far** are upstream's fixed 0.1 and 100 (the encoder is pose-free, so there is no scene
  scale to normalise by). The render background is grey (0.5).
- **PnP** matches the train view against each target with SuperPoint + LightGlue, lifts the
  train-view keypoints to 3D through the per-pixel Gaussian means, and runs PnP-RANSAC; a
  failed PnP falls back to the ground-truth pose. **TTO** optimises se(3) deltas for 100 steps
  (lr 5e-3) with upstream's `update_pose`.
- **Outputs** per scene: `gt/`, `renders/`, `mask/`, named by frame id (`000004.png`, ...).
  Scenes without a co-visible mask get an all-ones `mask/`.
