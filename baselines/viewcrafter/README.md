# ViewCrafter baseline (report only)

[ViewCrafter](https://github.com/Drexubery/ViewCrafter) (TPAMI 2025) renders a DUSt3R point cloud
of the input view along the target trajectory, then refines those renders with a video
diffusion model. We give it the one real train frame of each scene and our COLMAP target
cameras. Upstream is used at the commit pinned in
[`scripts/baselines/upstreams.tsv`](../../scripts/baselines/upstreams.tsv), plus one patch
(`patches/0001-viewcrafter.patch`) with our evaluation driver.

**Report only.** Diffusion sampling is seeded once per process, and the paper shards each
scene's test frames across processes. The numbers depend on the GPU and on the shard layout, so
a rerun is close to the paper's but not equal. Use this port to rerun the baseline and compare
the order of magnitude, not to reproduce Table 1 to 0.1 dB.

| File | Purpose |
|---|---|
| `gen_jobs.sh` | Writes two SLURM array scripts: Stage 1 (point-cloud paths, one task per scene) and Stage 2 (diffusion, one task per batch of test frames) |
| `env/setup_env.sh`, `env/requirements.txt` | Conda env, pinned to the env behind the paper numbers; compiles pytorch3d v0.7.9 |
| `prepare_checkpoints.sh` | Downloads the weights into `assets/pretrained/` |
| `patches/0001-viewcrafter.patch` | `run_scene.py` (driver), `evaluate_dust3r_stage.py` (Stage 1), `run_diffusion_and_metrics.py` (Stage 2), compatibility fixes |
| `upstream/ViewCrafter/` | Upstream clone (gitignored), made by `scripts/baselines/clone_upstreams.sh` |

## Paper cell (Table 1, native)

| Cell | Paper row | Pose | Scored with |
|---|---|---|---|
| `canonical_native` | ViewCrafter | The canonical scene's own cameras (`sparse/0`) and DUSt3R depths (`dust3r_depths/`), black render background, no PnP or TTO | `--use_eval_mask` (Table 1) |

## 1. Prerequisites

Set up the repo and build the canonical scenes first ([SETUP.md](../../SETUP.md), steps 1 to 4).
Run every command below from the repo root.

## 2. Upstream code

```bash
scripts/baselines/clone_upstreams.sh viewcrafter   # -> baselines/viewcrafter/upstream/ViewCrafter, patch applied
```

## 3. Environment

Python 3.11, torch 2.4.0 + CUDA 12.1, xformers 0.0.27.post2, pytorch3d v0.7.9 (compiled with
conda's nvcc 12.1 and gcc 11). It builds for Ampere GPUs by default; set `TORCH_CUDA_ARCH_LIST`
to change that.

```bash
bash baselines/viewcrafter/env/setup_env.sh /path/to/envs/viewcrafter
```

## 4. Checkpoints

```bash
bash baselines/viewcrafter/prepare_checkpoints.sh /path/to/envs/viewcrafter
```

| Weight | Source | Into |
|---|---|---|
| `model.ckpt` (ViewCrafter_25, 576×1024) | [Drexubery/ViewCrafter_25](https://huggingface.co/Drexubery/ViewCrafter_25), pinned revision, sha256 checked | `assets/pretrained/viewcrafter/` |
| DUSt3R ViT-L 512 DPT | naverlabs, sha256 checked | `assets/pretrained/viewcrafter/` |
| OpenCLIP ViT-H-14 `laion2b_s32b_b79k` | [laion/CLIP-ViT-H-14-laion2B-s32B-b79K](https://huggingface.co/laion/CLIP-ViT-H-14-laion2B-s32B-b79K), revision and sha256 checked | `assets/pretrained/hf/` |

Jobs then run offline.

## 5. One scene

```bash
bash baselines/viewcrafter/gen_jobs.sh --env /path/to/envs/viewcrafter \
    --dataset re10k --scene 000c3ab189999a83
jid=$(sbatch --parsable run_baseline_viewcrafter_paths.sh) \
  && sbatch --dependency=afterok:$jid run_baseline_viewcrafter_diffuse.sh

python -m src.eval.metrics_unifi --use_eval_mask \
    --canonical_gt_dir assets/data/canonical --dataset re10k --target_h 360 --target_w 640 \
    --base_path results/baselines/viewcrafter/canonical_native/re10k
```

## 6. Full table

`gen_jobs.sh` without `--dataset`/`--scene` writes 67 Stage-1 tasks and one Stage-2 task per
batch of test frames. Paper PSNR (Table 1, masked):

| RE10K (SV) | RE10K (VC) | DL3DV (SV) | DTU | T&T (VC) |
|---|---|---|---|---|
| 14.34 | 16.70 | 13.32 | 13.85 | 16.42 |

## Notes

- **Batches.** Stage 2 runs the test frames in batches of 11 (re10k) or 8 (the other datasets),
  as the paper did. Diffusion is seeded once per task, so changing the batch size changes the
  samples.
- **GPU.** The paper ran on RTX 3090s. Diffusion samples differ across GPU models.
- **Compatibility shims.** `sitecustomize.py` (put on `PYTHONPATH` by `run_scene.py`) aliases
  `PIL.Image.ANTIALIAS`, restores `torch.load(weights_only=False)` for the DUSt3R and ViewCrafter
  checkpoints, and stubs upstream's unused `ipdb` import.
- **License.** ViewCrafter's code is Apache-2.0; its bundled DUSt3R and CroCo are
  CC BY-NC-SA 4.0. The ViewCrafter weights follow upstream's terms.
