# DepthSplat baseline

[DepthSplat](https://github.com/cvg/depthsplat) (CVPR 2025, MIT) predicts 3D Gaussians from
posed context views with a multi-view depth network on a DINOv2 backbone. We pass the one real
train frame of each scene as every context view and render the test views at our COLMAP
cameras. Upstream is used at the commit pinned in
[`scripts/baselines/upstreams.tsv`](../../scripts/baselines/upstreams.tsv), plus one patch
(`patches/0001-depthsplat.patch`) with our evaluation code.

| File | Purpose |
|---|---|
| `make_packs.sh` | Packs the canonical scenes into the `.torch` files DepthSplat reads |
| `gen_jobs.sh` | Writes one SLURM array script (one task per cell, dataset and scene) |
| `env/setup_env.sh`, `env/requirements.txt` | Conda env, pinned to the env behind the paper numbers |
| `prepare_checkpoints.sh` | Downloads the weights into `assets/pretrained/` |
| `patches/0001-depthsplat.patch` | Our test path: PnP, TTO, co-visible masks, renders in our layout, the pack converter |
| `upstream/depthsplat/` | Upstream clone (gitignored), made by `scripts/baselines/clone_upstreams.sh` |

## Paper cells

| Cell | Table | Model | Paper row | Scored with |
|---|---|---|---|---|
| `masked_pnp_tto_native` | 1 | base, re10k+dl3dv, 448×768 | Our eval. protocol | `--use_eval_mask`, canonical GT |
| `unmasked_tto_native` | 1 | base, re10k+dl3dv, 448×768 | Test-time optim. only | canonical GT |
| `masked_pnp_tto_square` | 2 | large, re10k, 256×256 | Our eval. protocol | `--use_eval_mask` |
| `unmasked_tto_square` | 2 | large, re10k, 256×256 | Test-time optim. only | no mask |

Native cells resize the frame to 448×768 and the renders back to the dataset's size; they are
scored against the canonical images and masks. Square cells centre-crop to a square, resize to
256×256 and are scored against their own saved `gt/` and `mask/`.

## 1. Prerequisites

Set up the repo and build the canonical scenes first ([SETUP.md](../../SETUP.md), steps 1 to 4).
Run every command below from the repo root.

## 2. Upstream code

```bash
scripts/baselines/clone_upstreams.sh depthsplat   # -> baselines/depthsplat/upstream/depthsplat, patch applied
```

## 3. Environment

Python 3.10, torch 2.2.2 + CUDA 12.1. The script compiles the
[diff-gaussian-rasterization-w-pose](https://github.com/rmurai0610/diff-gaussian-rasterization-w-pose)
rasterizer with the `low_pass` patch (row `diff-gaussian-rasterization-w-pose-lowpass` in
[`scripts/baselines/rasterizers.tsv`](../../scripts/baselines/rasterizers.tsv)), as the paper
run did. It builds for Ampere GPUs by default; set `TORCH_CUDA_ARCH_LIST` to change that.

```bash
bash baselines/depthsplat/env/setup_env.sh /path/to/envs/depthsplat
```

The same env runs the MVSplat baseline.

## 4. Checkpoints

The two checkpoints the paper used come from [haofeixu/depthsplat](https://huggingface.co/haofeixu/depthsplat)
(pinned revision, checked against their sha256) into `assets/pretrained/depthsplat/`. DINOv2
(code at a pinned commit, plus weights), SuperPoint and LightGlue go to
`assets/pretrained/torch_hub`. Jobs then run offline.

```bash
bash baselines/depthsplat/prepare_checkpoints.sh /path/to/envs/depthsplat
```

## 5. Packs

```bash
bash baselines/depthsplat/make_packs.sh /path/to/envs/depthsplat   # -> assets/data/torch/<dataset>/test/
```

CPU only, about a minute per dataset. Against the packs behind the paper: same images and
index, cameras equal to float32 rounding (at most 1.2e-7).

## 6. One scene

```bash
bash baselines/depthsplat/gen_jobs.sh --env /path/to/envs/depthsplat \
    --dataset dtu --scene scan103     # writes run_baseline_depthsplat.sh (4 tasks)
sbatch run_baseline_depthsplat.sh

R=results/baselines/depthsplat
C="--canonical_gt_dir assets/data/canonical --dataset dtu --target_h 512 --target_w 640"
python -m src.eval.metrics_unifi --use_eval_mask $C --base_path $R/masked_pnp_tto_native/dtu
python -m src.eval.metrics_unifi $C --base_path $R/unmasked_tto_native/dtu
python -m src.eval.metrics_unifi --use_eval_mask --base_path $R/masked_pnp_tto_square/dtu
python -m src.eval.metrics_unifi --base_path $R/unmasked_tto_square/dtu
```

Scoring uses the main env from SETUP.md, not the DepthSplat env. The native cells are scored at
each dataset's evaluation size (`--target_h`/`--target_w`): RE10K (SV) 360×640, RE10K (VC) and
DL3DV 540×960, DTU 512×640, T&T (VC) 576×1024.

## 7. Full table

`gen_jobs.sh` without `--dataset`/`--scene` writes all 4 × 67 tasks; score each
`<cell>/<dataset>` as above. Paper PSNR:

| Cell | RE10K (SV) | RE10K (VC) | DL3DV (SV) | DTU | T&T (VC) | Average |
|---|---|---|---|---|---|---|
| `unmasked_tto_native` | 16.66 | 16.45 | 12.77 | 10.67 | 13.59 | 14.03 |
| `masked_pnp_tto_native` | 17.82 | 17.64 | 13.20 | 13.51 | 14.39 | 15.31 |
| `unmasked_tto_square` | 17.47 | 16.10 | 12.39 | 12.01 | 13.49 | 14.29 |
| `masked_pnp_tto_square` | 17.95 | 16.81 | 12.53 | 14.64 | 14.15 | 15.22 |

PnP and TTO are not bit-deterministic, so expect small run-to-run differences.

## Notes

- **Context views.** Every context view is the train frame; every test view is a target.
  Generated (pseudo) frames are never used.
- **PnP** matches the train view against each target with SuperPoint + LightGlue, lifts the
  matches to 3D through the predicted depth, and runs PnP-RANSAC; a failed PnP falls back to the
  ground-truth pose. **TTO** optimises se(3) pose deltas photometrically, on the co-visible mask
  in the masked cells.
- **Outputs** per scene: `gt/`, `renders/`, `mask/` (`0000.png`, ...). Masks are copied from
  `assets/data/canonical/<dataset>/<scene>/masks/`; scenes without one get an all-ones mask.
