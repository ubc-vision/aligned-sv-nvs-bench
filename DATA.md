# Raw data

`src/data/build_canonical.py` reads five benchmarks from `assets/raw/`. One script
fetches the exact files behind the paper's numbers:

```bash
export HF_TOKEN=<your token>       # dl3dv10 only, see below
scripts/download_raw.sh            # everything, about 5 GB plus a 709 MB zip
scripts/download_raw.sh dtu re10k  # or a subset
```

- **Mirrored by us**, one tar per dataset: `re10k`, `dtu`, `dtu_idrmasks` and
  `re10k-viewcrafter`, at `https://www.cs.ubc.ca/research/kmyi_data/files/2025/aligned-sv-nvs-bench/raw/`
  (`RAW_BASE_URL`). You can also fetch these by hand: `curl -O $RAW_BASE_URL/<dataset>.tar`,
  then check it against `SHA256SUMS` and run `tar -xf <dataset>.tar` inside `assets/raw/`.
- **Fetched from the official source**, because their terms don't let us re-host them:
  `tnt-viewcrafter` and `dl3dv10`. The script downloads them, lays them out the way the
  pipeline reads them, and checks every file against `scripts/raw_manifests/*.sha256`.
  A dataset that already matches its manifest is skipped.

The DUSt3R checkpoint comes from its official host: `scripts/download_checkpoints.sh`.
Built from these files on an Ampere GPU, the evaluation data matches the paper's byte for
byte; see [SETUP.md](SETUP.md#reproducibility).

### DL3DV: accept the terms and set a token

[DL3DV-Benchmark](https://huggingface.co/datasets/DL3DV/DL3DV-Benchmark) is gated.

1. Log in to Hugging Face, open the dataset page and accept the terms.
2. Create a read token (Settings → Access Tokens) and `export HF_TOKEN=<your token>`,
   or run `hf auth login`. Don't write the token into a file in this repo.
3. Run `scripts/download_raw.sh dl3dv10`. It needs `python3` with `huggingface_hub`,
   which the `aligned-bench` environment already has.

Hugging Face can skip files without reporting an error. The script therefore repeats the
download until each scene has the expected number of `images_4` frames, and it installs
nothing into `assets/raw/dl3dv10/` until all ten are complete:

| Scene | Frames | Scene | Frames |
|---|---|---|---|
| `165f5af8…` | 335 | `cd9c981e…` | 306 |
| `341b4ff3…` | 337 | `d4fbeba0…` | 324 |
| `3bb3bb4d…` | 316 | `e78f8ceb…` | 309 |
| `3bb894d1…` | 342 | `ed163282…` | 359 |
| `9e9a89ae…` | 410 | `f71ac346…` | 331 |

If it stops with "still incomplete", run the same command again until the counts match.
Files already downloaded are reused (`assets/raw/_downloads/dl3dv10`).

## Sources and licenses

The mirror redistributes its four tars unchanged, for research use. The original sources
and their terms:

| `assets/raw/` | Scenes | Fetched from | Original source | Data license |
|---|---|---|---|---|
| `re10k/` | 10 | Mirror, `re10k.tar` | 10 shards of the [pixelSplat](https://github.com/dcharatan/pixelsplat) RealEstate10K test set, plus its full `index.json` | Camera poses: CC BY 4.0 (Google). Frames: YouTube videos, each under its own terms |
| `dtu/` | 15 (+ scan1) | Mirror, `dtu.tar` | DTU test shards converted with [MVSplat](https://github.com/donydchen/mvsplat)'s `convert_dtu.py` | [DTU](https://roboimagedata.compute.dtu.dk/?page_id=36): free for research, cite. No redistribution terms stated |
| `dtu_idrmasks/` | 25 | Mirror, `dtu_idrmasks.tar` | RegNeRF object masks (from IDR and DVR), via the [DNGaussian backup](https://drive.google.com/drive/folders/1OEmJcbP0XUVfG647mdYWxEy9yOw7L_Si) | Not stated |
| `dl3dv10/` | 10 | Official: Hugging Face (gated) | [DL3DV-Benchmark](https://huggingface.co/datasets/DL3DV/DL3DV-Benchmark): `<scene>/gaussian_splat/images_4/` only, 3,369 files, 3.1 GB | DL3DV terms of use (non-commercial) |
| `re10k-viewcrafter/` | 10 | Mirror, `re10k-viewcrafter.tar` | [Stable Virtual Camera benchmark](https://github.com/Stability-AI/stable-virtual-camera/releases/tag/benchmark) | Zip: not stated. Poses CC BY 4.0, frames from YouTube |
| `tnt-viewcrafter/` | 22 | Official: SEVA `benchmark.zip` on GitHub (sha256 `f0364ed2…6b0592`) | Same SEVA benchmark: `reconfusion_export/tnt-viewcrafter/`, 571 files, 526 MB | Tanks and Temples: the license page states both CC BY 4.0 and non-commercial research use |

Notes:

- **re10k, dtu:** both are `.torch` packs, not image folders.
  [docs/data/torch_packs.md](docs/data/torch_packs.md) covers their format and sources, and
  how to rebuild them without the mirror.
- **re10k:** `index.json` lists all 7,286 pixelSplat test scenes, but only the 10 shards
  holding our scenes are included.
- **dl3dv10:** the 10 scenes are the `dl3dv10` split of the SEVA benchmark. Only
  `images_4/` is fetched. The COLMAP model (`sparse/0`) isn't needed, because the build
  takes its cameras from DUSt3R (`--camera_source dust3r`, the default).
- **tnt-viewcrafter:** the script extracts only `<scene>/images/` and
  `<scene>/transforms.json` from the zip and leaves out SEVA's `train_test_split_1.json`.
  Our splits are in `assets/splits/`.
- **re10k-viewcrafter:** the `transforms.json` files differ slightly from SEVA's zip (pose
  jitter ≤ 0.015). This doesn't matter: the pipeline reads only image names and sizes from
  them, and poses come from DUSt3R. Images are byte-identical to the zip.

## Video-diffusion clips (training data only)

`src/data/build_pseudo.py` builds the training scenes from one generated video per
scene. Evaluation doesn't need them. We release the exact clips behind the paper for
the three datasets whose terms allow it:

```bash
scripts/download_videos.sh   # videos.tar (20 MB, 35 clips) -> assets/videos/<dataset>/<scene>.mp4
```

| Dataset | Clips in `videos.tar` |
|---|---|
| re10k | 10 |
| re10k-viewcrafter | 10 |
| dtu | 15 |
| dl3dv10 | none (10 scenes) |
| tnt-viewcrafter | none (22 scenes) |

- **DL3DV and Tanks and Temples clips are not redistributed.** Each clip is conditioned
  on a real benchmark frame, and these two datasets' terms don't permit redistribution,
  the same reason their raw data is fetched from the official sources instead of
  mirrored. Without the clips, `build_pseudo` can't build their pseudo scenes, so our
  method can't be trained on them from this release. To train on them, generate one clip
  per scene yourself from its real train frame (recipe below). Those scenes won't match
  the paper's, so expect different numbers. Evaluation data for all five datasets
  (stage 1) and every baseline are unaffected.
- **Host:** `https://www.cs.ubc.ca/research/kmyi_data/files/2025/aligned-sv-nvs-bench/videos/`
  (`VIDEOS_BASE_URL`), with a `SHA256SUMS` that the script checks.

- **How they were made:** each clip was generated from the scene's single real train
  frame with an off-the-shelf image-to-video model: Wan 2.2 for every dataset except
  DTU, where Wan 2.2 fails, and LTX-Video for DTU. The text prompts were written by a
  vision-language model. Clips with transition effects or
  "billboard" camera motion were rejected and regenerated (paper, Sec. 4). The
  generation and curation step isn't scripted in this repo and isn't deterministic,
  so to reproduce the paper, start from these clips.
- **Format:** 97 frames per clip. `build_pseudo` resizes them to the dataset's native
  resolution (see [docs/data/pseudo.md](docs/data/pseudo.md)).
- **Terms:** each clip is conditioned on a benchmark image, so that dataset's terms
  (table above) apply to it too.

## Citations

If you use this data, cite the original datasets: RealEstate10K (Zhou et al., SIGGRAPH 2018),
DTU (Jensen et al., CVPR 2014; Aanæs et al., IJCV 2016), DL3DV-10K (Ling et al., CVPR 2024)
and Tanks and Temples (Knapitsch et al., SIGGRAPH 2017). Also cite the works whose
preprocessing we reuse: pixelSplat (Charatan et al., CVPR 2024), MVSplat (Chen et al.,
ECCV 2024), RegNeRF (Niemeyer et al., CVPR 2022), IDR (Yariv et al., NeurIPS 2020),
DVR (Niemeyer et al., CVPR 2020), ViewCrafter (Yu et al., 2024) and Stable Virtual Camera
(Zhou et al., 2025).
