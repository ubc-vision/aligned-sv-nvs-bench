# aligned-sv-nvs-bench

Code and data for **Aligning Misaligned Benchmarks for Single View Novel View Synthesis**
(WACV 2027).

[Project page](https://ubc-vision.github.io/aligned-sv-nvs-bench/) ·
[Paper (arXiv)](https://arxiv.org/abs/2610.38349) ·
[Data downloads](https://www.cs.ubc.ca/research/kmyi_data/files/2025/aligned-sv-nvs-bench/)

This repository provides, for five single-view novel view synthesis benchmarks
(RealEstate10K, the ViewCrafter splits of RealEstate10K and Tanks and Temples, DL3DV and DTU;
67 scenes in total):

- **Aligned evaluation data.** Each scene keeps one real train frame and its test views, with
  DUSt3R cameras for all of them in one frame and a co-visibility mask per test view
  (`assets/data/canonical/`).
- **One scorer.** `src/eval/metrics_unifi.py` scores every method the same way, masked to the
  co-visible pixels or unmasked.
- **Our method** and **ten baselines**, each runnable from this repo.

## Install

Two conda environments: one for building the data and scoring (`environment.yml`) and one for
our method (`src/method/environment.yml`). See [SETUP.md](SETUP.md) and
[docs/method.md](docs/method.md#environment). Each baseline has its own environment, described
in its README.

The released evaluation data was built on Ampere GPUs (RTX 3090 / RTX A5000). Rebuilding it on
an Ampere GPU with this environment gives byte-identical files. Other GPU generations drift
slightly (see [SETUP.md](SETUP.md#reproducibility)).

## Data

```bash
scripts/download_checkpoints.sh   # DUSt3R checkpoint
export HF_TOKEN=<your token>      # DL3DV only; accept its terms on Hugging Face first
scripts/download_raw.sh           # the five raw benchmarks -> assets/raw/
scripts/download_videos.sh        # video-diffusion clips (training data only; no DL3DV / TnT)
```

[DATA.md](DATA.md) lists every source, license and citation.

- **DL3DV:** Hugging Face can skip files without an error. The script retries until every
  scene has its expected number of `images_4` frames. If it stops with "still incomplete",
  run it again until the counts match ([DATA.md](DATA.md#dl3dv-accept-the-terms-and-set-a-token)).
- **Tanks and Temples:** ids in `assets/splits/tnt-viewcrafter/*.json` are 0-based list
  positions, while canonical frame stems are 1-based (+1). For canonical files, take ids from
  the scene's `train_test_split.json`. Stem widths vary by dataset, so match the trailing
  integer instead of formatting a fixed width
  ([details](docs/data_tree_conventions.md#two-id-spaces-assetssplits-vs-the-canonical-tree-tnt-viewcrafter)).

Then build the evaluation data (stage 1) and our training data (stage 2), in the data env:

```bash
python -m src.data.build_canonical --dataset all --output run_build_canonical.sh
bash run_build_canonical.sh   # 67 scenes -> assets/data/canonical/
for d in re10k re10k-viewcrafter dtu; do   # the datasets with released clips
  python -m src.data.build_pseudo --dataset $d --output run_build_pseudo_$d.sh
  bash run_build_pseudo_$d.sh # 35 scenes in all -> assets/data/pseudo/
done
```

The DL3DV and Tanks and Temples video clips are not redistributed, for the same license
reason as their raw data, so this release has no pseudo scenes for them: training our
method on those two datasets needs clips you generate yourself
([DATA.md](DATA.md#video-diffusion-clips-training-data-only)). The evaluation data and the
baselines cover all five datasets.

Add `--slurm --conda-prefix "$CONDA_PREFIX"` (plus `--partition` etc.) to either generator to
get one sbatch array job instead, one task per scene.

## Reproduce one scene

Our method on RealEstate10K `000c3ab189999a83`. Train in the method env, score in the data env:

```bash
python -m src.method.train default \
    --data-dir assets/data/pseudo/re10k/000c3ab189999a83 \
    --result-dir results/ours/re10k/000c3ab189999a83 \
    --resize-height 360 --resize-width 640
python -m src.eval.metrics_unifi --use_eval_mask --base_path results/ours/re10k
```

Expected masked PSNR: **17.18 dB** (paper). A clean re-run on an RTX A5000 gave 17.19 dB. Other
scenes vary more from run to run (see below).

## Reproduce the full table

Train every scene at its dataset's native resolution (method env), then score each dataset
(data env):

```bash
declare -A HW=([re10k]="360 640" [re10k-viewcrafter]="540 960" [dtu]="512 640")
# With your own clips for them, also [tnt-viewcrafter]="540 960" [dl3dv10]="540 960".
for d in "${!HW[@]}"; do
  read -r H W <<< "${HW[$d]}"
  for s in assets/data/pseudo/$d/*/; do
    python -m src.method.train default --data-dir "$s" \
        --result-dir "results/ours/$d/$(basename "$s")" --resize-height $H --resize-width $W
  done
done
for d in "${!HW[@]}"; do
  python -m src.eval.metrics_unifi --use_eval_mask --base_path results/ours/$d \
      --output_csv results/ours/$d/metrics_unifi_masked.csv
done
```

Paper numbers for our method (masked, PnP + test-time pose optimization, native resolution):

| Dataset | Scenes | PSNR | SSIM | LPIPS |
|---|---|---|---|---|
| RealEstate10K | 10 | 22.26 | 0.808 | 0.270 |
| RealEstate10K (ViewCrafter split) | 10 | 21.30 | 0.807 | 0.280 |
| Tanks and Temples (ViewCrafter split) | 22 | 16.80 | 0.554 | 0.405 |
| DL3DV | 10 | 14.13 | 0.395 | 0.532 |
| DTU | 15 | 17.47 | 0.461 | 0.456 |

The Tanks and Temples and DL3DV rows were trained on clips this release can't include (see
above), so only the other three rows can be reproduced as released.

Training is not deterministic, even with the same data, seed and GPU (nondeterministic GPU
kernels). Single scenes can move by 1 dB or more between runs. In our repeats,
the largest spread was 0.75 dB on a RealEstate10K scene and 1.25 dB on a DTU scene. Dataset
means are stable: a clean re-run on RTX A5000 gave 22.23 dB on RealEstate10K, against 22.26.
The other evaluation cells (unmasked, TTO only, initial pose) are flags of
the same command: [docs/method.md](docs/method.md#run-the-headline-config).

## Baselines

Each baseline clones its upstream at the commit pinned in
[`scripts/baselines/upstreams.tsv`](scripts/baselines/upstreams.tsv)
(`scripts/baselines/clone_upstreams.sh`), applies our patch if it has one, and writes renders
that the shared scorer reads. Each README covers the environment, the weights, one scene with
its paper number, and the full table.

| Baseline | README | Paper table | Cells | Upstream license | GPU / note |
|---|---|---|---|---|---|
| AnySplat | [baselines/anysplat](baselines/anysplat/README.md) | 1 | native | MIT (VGGT weights: CC BY-NC 4.0) | |
| SHARP | [baselines/sharp](baselines/sharp/README.md) | 1 | native | Apple sample-code license; Apple ML research model license (weights) | |
| Flash3D | [baselines/flash3d](baselines/flash3d/README.md) | 1 | native | none published | |
| Lyra | [baselines/lyra](baselines/lyra/README.md) | 1 | native | Apache 2.0 (code); NVIDIA Open Model License (weights) | Stages 1–3 need an 80 GB GPU (paper: H100) and an Apptainer image |
| ViewCrafter | [baselines/viewcrafter](baselines/viewcrafter/README.md) | 1 | native | Apache 2.0 | Report only: diffusion samples depend on the GPU and sharding (paper: RTX 3090) |
| DepthSplat | [baselines/depthsplat](baselines/depthsplat/README.md) | 1, 2 | native, square | MIT | |
| MVSplat | [baselines/mvsplat](baselines/mvsplat/README.md) | 2 | square | MIT | |
| NoPoSplat | [baselines/noposplat](baselines/noposplat/README.md) | 2 | square | MIT | |
| PF3plat | [baselines/pf3plat](baselines/pf3plat/README.md) | 2 | square | MIT | |
| LVSM | [baselines/lvsm](baselines/lvsm/README.md) | 2 | square | CC BY-NC-SA 4.0 | Run the masked cell on an RTX 3090, as the paper did |

"Native" cells render at each dataset's resolution; "square" cells use the 256×256 center
crop (`assets/data/canonical_square/`, [SETUP.md](SETUP.md#5-build-the-256256-square-variant-optional)).
Rasterizer and weight licenses: [THIRD_PARTY.md](THIRD_PARTY.md).

## Evaluation

`src/eval/metrics_unifi.py` scores saved renders with PSNR, SSIM and LPIPS. It averages
over frames per scene, then over scenes, so every scene has equal weight. Run it from the
repo root:

```bash
# unmasked: Evaluator, 5% border crop
python -m src.eval.metrics_unifi --base_path <results>/<dataset> --output_csv metrics_unifi.csv

# masked: MaskedEvaluator, metrics averaged over the eval-mask pixels
python -m src.eval.metrics_unifi --base_path <results>/<dataset> --use_eval_mask \
    --output_csv metrics_unifi_masked.csv
```

- **Masked vs unmasked.** The masked score counts only the test-view pixels that the train
  frame can see (the co-visibility masks in `assets/data/canonical/<dataset>/<scene>/masks/`).
  It is the paper's evaluation protocol. The unmasked score is the conventional one.
- **Layout.** Each scene dir holds `test/ours_<S>/{gt,renders,mask}/` (or a flat
  `{gt,renders,mask}/`), paired by filename; see
  [docs/evaluation_protocol/04_output_standard.md](docs/evaluation_protocol/04_output_standard.md).
- **Canonical GT.** To score against the canonical GT and eval masks instead of the run's own
  `gt/` and `mask/`, add `--canonical_gt_dir assets/data/canonical --dataset <dataset>`.
  Renders are then paired with the scene's test ids in natural-sort order and resized to the
  GT resolution.

The full protocol is in [docs/evaluation_protocol/](docs/evaluation_protocol/README.md).

## License

Our code is Apache 2.0 ([LICENSE](LICENSE)), with these exceptions: everything in
`baselines/lvsm/` is CC BY-NC-SA 4.0, as LVSM itself; `src/data/utils/dust3r_image.py` is
CC BY-NC-SA 4.0; and the rasterizer patches in `scripts/baselines/rasterizers/` fall under the
Gaussian-Splatting License. Third-party code, model weights and datasets keep their own
licenses, several of them non-commercial (among them DUSt3R, which the data pipeline needs).
See [THIRD_PARTY.md](THIRD_PARTY.md) and [DATA.md](DATA.md).

## Citation

```bibtex
@inproceedings{tseng2027aligning,
  title     = {Aligning Misaligned Benchmarks for Single View Novel View Synthesis},
  author    = {Tseng, Yang-Che and Dong, Erqun and Kwak, Jeong-gi and Sharma, Gopal and
               Kheradmand, Shakiba and Garbin, Stephan and Isack, Hossam and Yi, Kwang Moo},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027}
}
```

## Acknowledgements

Our method builds on [gsplat](https://github.com/nerfstudio-project/gsplat), and the data
pipeline on [DUSt3R](https://github.com/naver/dust3r). We also thank the authors of
[MapAnything](https://github.com/facebookresearch/map-anything), and of every baseline and
dataset listed above, for releasing their code and data.
