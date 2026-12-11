# LVSM baseline

[LVSM](https://github.com/Haian-Jin/LVSM) (ICLR 2025) is a large view-synthesis transformer
that renders target views directly from posed input views, with no 3D representation. We use
the decoder-only scene model at 256×256, give it the one real train frame as its only input
view, and render the test views at our COLMAP cameras. Upstream is used at the commit pinned
in [`scripts/baselines/upstreams.tsv`](../../scripts/baselines/upstreams.tsv), plus one patch
(`patches/0001-lvsm.patch`) with our evaluation code.

**License.** LVSM is CC BY-NC-SA 4.0, and so is everything in this directory
([`LICENSE.md`](LICENSE.md)). It is excluded from the license of the rest of this repository.

> [!WARNING]
> **Run the masked cell on an RTX 3090.** The paper's Table 2 numbers come from a 3090. On an
> RTX A5000 the masked DTU cell was up to 0.5 dB off; on a 3090 every cell came within 0.15 dB.
> See [6. Full table](#6-full-table).

| File | Purpose |
|---|---|
| `gen_jobs.sh` | Writes one SLURM array script (one task per cell, dataset and scene) |
| `env/setup_env.sh`, `env/requirements.txt` | Conda env, pinned to the env behind the paper numbers |
| `prepare_checkpoints.sh` | Downloads the weights into `assets/pretrained/` |
| `patches/0001-lvsm.patch` | `inference_refine.py` (pose step, TTO, renders in our layout) and `data/dataset_canonical.py` (reads our square scenes) |
| `upstream/LVSM/` | Upstream clone (gitignored), made by `scripts/baselines/clone_upstreams.sh` |

## Paper cells (Table 2, 256×256)

| Cell | Paper row | Pose | Scored with |
|---|---|---|---|
| `masked_pnp_tto_square` | Our eval. protocol | Essential matrix from SuperPoint + LightGlue matches (train view vs masked target), then photometric TTO on the co-visible mask | `--use_eval_mask` |
| `unmasked_tto_square` | Test-time optim. only | Photometric TTO over the full image from the ground-truth pose | no mask |

LVSM predicts no 3D points, so there is no 3D–2D PnP. The masked cell substitutes a 2D–2D
essential-matrix pose; its translation scale comes from the initial camera baseline, and a
failed solve keeps the initial pose.

## 1. Prerequisites

Set up the repo, build the canonical scenes and **the square variant**
([SETUP.md](../../SETUP.md), steps 1 to 5). LVSM reads `assets/data/canonical_square/`.
Run every command below from the repo root.

## 2. Upstream code

```bash
scripts/baselines/clone_upstreams.sh lvsm   # -> baselines/lvsm/upstream/LVSM, patch applied
```

## 3. Environment

Python 3.11, torch 2.4.1 + CUDA 11.8 wheels, xformers 0.0.28. Nothing is compiled.

```bash
bash baselines/lvsm/env/setup_env.sh /path/to/envs/lvsm
```

## 4. Checkpoints

`scene_decoder_only_256.pt` comes from [coast01/LVSM](https://huggingface.co/coast01/LVSM)
(pinned revision, checked against the paper's sha256), into `assets/pretrained/lvsm/`. The
SuperPoint and LightGlue weights go to `assets/pretrained/torch_hub`. Jobs then run offline.

```bash
bash baselines/lvsm/prepare_checkpoints.sh /path/to/envs/lvsm
```

## 5. One scene

```bash
bash baselines/lvsm/gen_jobs.sh --env /path/to/envs/lvsm \
    --dataset re10k --scene 000c3ab189999a83     # writes run_baseline_lvsm.sh (2 tasks)
sbatch run_baseline_lvsm.sh

python -m src.eval.metrics_unifi --use_eval_mask \
    --base_path results/baselines/lvsm/masked_pnp_tto_square/re10k
python -m src.eval.metrics_unifi \
    --base_path results/baselines/lvsm/unmasked_tto_square/re10k
```

Scoring uses the main env from SETUP.md, not the LVSM env. Paper numbers for
`re10k/000c3ab189999a83`: 18.05 dB masked, 18.00 dB unmasked.

## 6. Full table

`gen_jobs.sh` without `--dataset`/`--scene` writes all 2 × 67 tasks; score each
`<cell>/<dataset>` as above. Paper PSNR (Table 2):

| Cell | RE10K (SV) | RE10K (VC) | DL3DV (SV) | DTU | T&T (VC) | Average |
|---|---|---|---|---|---|---|
| `unmasked_tto_square` | 19.76 | 19.54 | 13.37 | 12.58 | 16.16 | 16.28 |
| `masked_pnp_tto_square` | 20.17 | 20.72 | 13.74 | 15.45 | 17.36 | 17.49 |

The pose step and TTO are not bit-deterministic, so expect small run-to-run differences. The
masked cell is also GPU-sensitive. The paper ran it on an RTX 3090 (`--gres` for your 3090
partition). Rerun there on 5 scenes, it came within 0.15 dB of the paper per scene. An RTX A5000
was up to 0.5 dB off on DTU. The unmasked cell agrees on either GPU.

## Notes

- **Inputs.** One input view (the train frame); every test view is a target. Generated (pseudo)
  frames are never used.
- **Masks.** Co-visible masks come from `canonical_square/<dataset>/<scene>/masks/`, already at
  256×256. For DTU they are the co-visible masks ANDed with the IDR object masks, as built by
  the canonical stage.
- **Outputs** per scene: `gt/`, `renders/`, `mask/`. A sibling `<cell>_init/` directory holds the
  renders before the pose step and TTO.
