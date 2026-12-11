# Setup

How to rebuild the evaluation data (`assets/data/canonical/`) from the raw inputs, and
the training data (`assets/data/pseudo/`) from it plus the video-diffusion clips.

## Requirements

- Linux with an NVIDIA GPU. DUSt3R runs on every scene. The released evaluation data was
  built on Ampere GPUs (RTX 3090 / RTX A5000); use one to reproduce it byte for byte (see
  [Reproducibility](#reproducibility)). Also tested on an RTX 5090 (32 GB).
- An NVIDIA driver that supports CUDA 12.8. The CUDA toolkit comes with the PyTorch wheels.
- conda or mamba.
- Disk: about 6 GB for the raw data and 2.2 GB for the DUSt3R checkpoint. The training
  data (step 6) needs another 72 GB.

## 1. Environment

```bash
conda env create -f environment.yml   # creates the env "aligned-bench"
conda activate aligned-bench
```

`environment.yml` pins the package versions that produced the released data. DUSt3R
is installed from `naver/dust3r` at commit `bb9f9f5`. It pulls CroCo from the
`croco_module` branch of `naver/croco`, which should be commit `87244aa`. Check it with:

```bash
python -c "import importlib.metadata as m, json; print(json.loads(m.distribution('croco').read_text('direct_url.json'))['vcs_info']['commit_id'])"
```

## 2. DUSt3R checkpoint

```bash
scripts/download_checkpoints.sh   # -> assets/raw/checkpoints/, sha256-checked
```

To keep the checkpoint elsewhere, set `DUST3R_CHECKPOINT=/path/to/DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth`.

## 3. Raw data

```bash
export HF_TOKEN=<your token>   # dl3dv10 only
scripts/download_raw.sh        # all datasets -> assets/raw/, sha256-checked
```

Four datasets come from our mirror. `tnt-viewcrafter` and `dl3dv10` come from their
official sources. DL3DV is gated on Hugging Face: accept its terms on the
[dataset page](https://huggingface.co/datasets/DL3DV/DL3DV-Benchmark) first, and run the
script inside the environment from step 1 (it uses `huggingface_hub`). If the script
reports DL3DV as incomplete, run it again; see [DATA.md](DATA.md).

[DATA.md](DATA.md) lists the sources, licenses and citations. `assets/raw/` can also be
a symlink to an existing copy.

## 4. Build the evaluation data

Run the build from the repo root. The code lives in `src/data/` and runs as
`python -m src.data...`, and the default paths are relative to the repo root.

```bash
python -m src.data.build_canonical --dataset all --output run_build_canonical.sh
bash run_build_canonical.sh   # 67 scenes -> assets/data/canonical/
```

- **One dataset:** pass `--dataset dtu` (or `re10k`, `re10k-viewcrafter`, `dl3dv10`,
  `tnt-viewcrafter`) instead of `all`.
- **SLURM:** add `--slurm --conda-prefix "$CONDA_PREFIX"`, plus `--partition`, `--time`
  and `--account` as your cluster needs. This writes one sbatch array job, one task per
  scene.

## 5. Build the 256×256 square variant (optional)

`canonical_square` holds the same scenes and splits, center-cropped to the largest
square and resized to 256×256. Build the native tree (step 4) first: the square
build takes its intrinsics from `assets/data/canonical/`.

```bash
python -m src.data.build_canonical --dataset all --square --output run_build_canonical_square.sh
bash run_build_canonical_square.sh   # 67 scenes -> assets/data/canonical_square/
```

The square images are cropped before DUSt3R runs, so DUSt3R re-estimates intrinsics
on the square input and gets `fy/fx` wrong (about 4/3). The last command in the
generated script runs `fix_square_intrinsics.py`, which overwrites each square
`sparse/0/cameras.{txt,bin}` with the native intrinsics pushed through the same
center crop and uniform resize. It needs no GPU, and it skips (and logs) any scene
whose native `cameras.txt` is missing, so check its `fixed N scenes; skipped M`
summary.

- **SLURM:** with `--slurm`, the finalizer is not part of the array job. The script
  ends with a commented `sbatch --dependency=afterok:$JOBID ...` line. Submit that
  once the array job has an ID, so it runs after every scene is built.
- **Re-running the fix alone:** `python -m src.data.fix_square_intrinsics` (defaults to the
  two trees under `assets/data/`; `--dry-run` prints the changes without writing).

[docs/data_tree_conventions.md](docs/data_tree_conventions.md)
describes the output layout and its per-dataset filename conventions.

## 6. Build the training data (pseudo scenes)

Our method trains on "pseudo" scenes. Each one combines the frames of a generated video
with the real test views of its canonical scene. Build the native canonical tree
(step 4) first, then:

```bash
scripts/download_videos.sh   # 35 clips -> assets/videos/<dataset>/<scene>.mp4
for d in re10k re10k-viewcrafter dtu; do
  python -m src.data.build_pseudo --dataset $d --output run_build_pseudo_$d.sh
  bash run_build_pseudo_$d.sh  # 35 scenes in all -> assets/data/pseudo/
done
```

The clips for dl3dv10 and tnt-viewcrafter are not redistributed, for license reasons
([DATA.md](DATA.md#video-diffusion-clips-training-data-only)). `--dataset all` and
`--dataset dl3dv10` / `tnt-viewcrafter` need `assets/videos/<dataset>/<scene>.mp4` for
every scene of those datasets, so they only work once you have made those clips yourself.
Otherwise each of those scenes fails with "Video not found", and the sequential script
stops there (with `--dataset all`, before it reaches dtu).

Per scene, this extracts the 97 clip frames to `images/0_*.png`, copies the test frames,
test cameras and co-visible masks from the canonical scene, and runs DUSt3R on the
generated frames. DUSt3R writes the train cameras to `sparse/0/`, and its point maps,
which initialize the Gaussians, to `sparse/0/raw_dust3r/`. One scene took 3 to 5
minutes (median 3:11) on one GPU, and 0.8 to 1.4 GB of disk (72 GB for all 67 paper scenes).

- **One dataset:** pass `--dataset dtu` (or another name) instead of `all`.
- **SLURM:** add `--slurm --conda-prefix "$CONDA_PREFIX"`, as in step 4. It writes one
  array task per scene.
- **Extra flags** go to every scene's command, e.g. `--dust3r_model_path PATH`.

[docs/data/pseudo.md](docs/data/pseudo.md) describes the output layout and how close
a rebuild comes to the paper's scenes.

## Reproducibility

Images and splits are deterministic. DUSt3R's depths, masks and cameras are deterministic
for a given GPU architecture with this environment, not random from run to run. The
released evaluation data (`assets/data/canonical/`) was built on Ampere (RTX 3090 /
RTX A5000), and rebuilding it on Ampere gives byte-identical output. Other architectures
drift slightly: on a Blackwell RTX 5090, mask IoU stayed at 0.988 or higher, focal error
within 1% and pose error within 0.005.
