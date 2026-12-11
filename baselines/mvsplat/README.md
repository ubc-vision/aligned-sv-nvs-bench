# MVSplat baseline

[MVSplat](https://github.com/donydchen/mvsplat) (ECCV 2024, MIT) predicts 3D Gaussians from
posed context views through a cost volume. We pass the one real train frame of each scene as
both context views and render the test views at our COLMAP cameras. Upstream is used at the
commit pinned in [`scripts/baselines/upstreams.tsv`](../../scripts/baselines/upstreams.tsv),
plus one patch (`patches/0001-mvsplat.patch`) with our evaluation code.

| File | Purpose |
|---|---|
| `make_packs.sh` | Packs the canonical scenes into the `.torch` files MVSplat reads |
| `gen_jobs.sh` | Writes one SLURM array script (one task per cell, dataset and scene) |
| `env/setup_env.sh`, `env/requirements.txt` | Conda env, pinned to the env behind the paper numbers |
| `prepare_checkpoints.sh` | Downloads the weights into `assets/pretrained/` |
| `patches/0001-mvsplat.patch` | Our test path: PnP, TTO, co-visible masks, renders in our layout, the pack converter |
| `upstream/mvsplat/` | Upstream clone (gitignored), made by `scripts/baselines/clone_upstreams.sh` |

## Paper cells (Table 2, 256×256)

MVSplat runs at 256×256 only: the native frame is centre-cropped to a square and resized.

| Cell | Paper row | Pose | Scored with |
|---|---|---|---|
| `masked_pnp_tto_square` | Our eval. protocol | PnP (SuperPoint + LightGlue) on co-visible matches, then photometric TTO on the co-visible mask | `--use_eval_mask` |
| `unmasked_tto_square` | Test-time optim. only | Photometric TTO over the full image from the ground-truth pose, no PnP | no mask |

The RealEstate10K checkpoint is used for every dataset, the same handicap as the other
square baselines.

## 1. Prerequisites

Set up the repo and build the canonical scenes first ([SETUP.md](../../SETUP.md), steps 1 to 4).
Run every command below from the repo root.

## 2. Upstream code

```bash
scripts/baselines/clone_upstreams.sh mvsplat   # -> baselines/mvsplat/upstream/mvsplat, patch applied
```

## 3. Environment

Python 3.10, torch 2.2.2 + CUDA 12.1, the same pins as the DepthSplat baseline (the paper ran
both in one env). The script compiles the
[diff-gaussian-rasterization-w-pose](https://github.com/rmurai0610/diff-gaussian-rasterization-w-pose)
rasterizer with the `low_pass` patch (row `diff-gaussian-rasterization-w-pose-lowpass` in
[`scripts/baselines/rasterizers.tsv`](../../scripts/baselines/rasterizers.tsv)), as the paper
run did. It builds for Ampere GPUs by default; set `TORCH_CUDA_ARCH_LIST` to change that.

```bash
bash baselines/mvsplat/env/setup_env.sh /path/to/envs/mvsplat
```

## 4. Checkpoints

`re10k.ckpt` comes from the Google Drive folder linked in upstream's README (checked against the
paper's sha256), into `assets/pretrained/mvsplat/`. The SuperPoint and LightGlue weights go to
`assets/pretrained/torch_hub`. Jobs then run offline.

```bash
bash baselines/mvsplat/prepare_checkpoints.sh /path/to/envs/mvsplat
```

## 5. Packs

```bash
bash baselines/mvsplat/make_packs.sh /path/to/envs/mvsplat   # -> assets/data/torch/<dataset>/test/
```

CPU only, about a minute per dataset. Against the packs behind the paper: same images and
index, cameras equal to float32 rounding (at most 1.2e-7). They are the same packs the
DepthSplat baseline reads; skip this step if they already exist.

## 6. One scene

```bash
bash baselines/mvsplat/gen_jobs.sh --env /path/to/envs/mvsplat \
    --dataset re10k --scene 000c3ab189999a83     # writes run_baseline_mvsplat.sh (2 tasks)
sbatch run_baseline_mvsplat.sh

python -m src.eval.metrics_unifi --use_eval_mask \
    --base_path results/baselines/mvsplat/masked_pnp_tto_square/re10k
python -m src.eval.metrics_unifi \
    --base_path results/baselines/mvsplat/unmasked_tto_square/re10k
```

Scoring uses the main env from SETUP.md, not the MVSplat env.

## 7. Full table

`gen_jobs.sh` without `--dataset`/`--scene` writes all 2 × 67 tasks; score each
`<cell>/<dataset>` as above. Paper PSNR (Table 2):

| Cell | RE10K (SV) | RE10K (VC) | DL3DV (SV) | DTU | T&T (VC) | Average |
|---|---|---|---|---|---|---|
| `unmasked_tto_square` | 15.51 | 14.54 | 11.91 | 10.34 | 12.41 | 12.94 |
| `masked_pnp_tto_square` | 16.49 | 15.71 | 13.12 | 13.23 | 13.75 | 14.46 |

PnP and TTO are not bit-deterministic, so expect small run-to-run differences.

## Notes

- **Context views.** Both context views are the train frame; every test view is a target.
  Generated (pseudo) frames are never used.
- **TTO** optimises se(3) pose deltas photometrically with `src/misc/cam_utils.update_pose`
  (our own implementation, in the patch); a failed PnP falls back to the ground-truth pose.
- **Outputs** per scene: `gt/`, `renders/`, `mask/` (`0000.png`, ...). Masks are copied from
  `assets/data/canonical/<dataset>/<scene>/masks/`; scenes without one get an all-ones mask.
