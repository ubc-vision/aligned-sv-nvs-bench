# Lyra baseline

[Lyra](https://github.com/nv-tlabs/lyra) (NVIDIA, code Apache-2.0) turns one image into explicit
3D Gaussians: GEN3C video diffusion (Cosmos) generates six camera trajectories from the image,
and a feed-forward decoder turns their latents into Gaussians. We run it on each scene's one
real train frame, then pose and render the test views. Upstream `Lyra-1/` is used at the commit
pinned in [`scripts/baselines/upstreams.tsv`](../../scripts/baselines/upstreams.tsv), with one
small patch.

| File | Purpose |
|---|---|
| `run_sdg.sh` | Stages 1 to 3 for one scene, in the container: diffusion, then decoding to Gaussians |
| `run_scene.py` | Stages 4 and 5 for one scene, in the conda env: optional PnP, TTO, renders |
| `cam_utils.py` | se(3) exponential map for TTO (same file as `baselines/pf3plat/`) |
| `gen_jobs.sh` | Writes one SLURM array script per stage (`--stage sdg` or `--stage render`) |
| `prepare_checkpoints.sh` | Downloads the weights into `assets/pretrained/` at the paper's revisions |
| `env/container/` | Container for stages 1 to 3 (`Dockerfile.base`, `build_wheels.sh`, `Dockerfile`) and its `pip-freeze.txt` |
| `env/setup_env.sh`, `env/requirements.txt` | Conda env for stages 4 and 5, pinned to the env behind the paper numbers |
| `patches/0001-lyra.patch` | Our upstream edits, applied by `clone_upstreams.sh` |
| `upstream/lyra/` | Upstream clone (gitignored), made by `scripts/baselines/clone_upstreams.sh` |

## Paper cells (Table 1, native resolution)

| Cell | Paper row | Pose | Scored with |
|---|---|---|---|
| `masked_pnp_tto_native` | Our eval. protocol | PnP (SuperPoint + LightGlue) on co-visible matches, then photometric TTO on the co-visible mask | `--use_eval_mask` |
| `unmasked_tto_native` | Test-time optim. only | Photometric TTO over the full image from the input camera, no PnP | no mask |

Both cells render the same Gaussians, so stages 1 to 3 run once per scene.

## 1. Prerequisites

Set up the repo and build the canonical scenes first ([SETUP.md](../../SETUP.md), steps 1 to 4).
Both stages read `assets/data/canonical/<dataset>/<scene>/` and `assets/splits/`. Run every
command below from the repo root.

**GPUs.** Stages 1 to 3 need about 43 GB of GPU memory even with every offload flag on; the
paper ran them on one H100 80 GB, about 35 minutes per scene. Stages 4 and 5 fit on a 24 GB
GPU and take a few minutes per scene.

## 2. Upstream code

```bash
scripts/baselines/clone_upstreams.sh lyra   # -> baselines/lyra/upstream/lyra/Lyra-1, patch applied
```

`patches/0001-lyra.patch` changes two files:

- `gen3c_single_image_sdg.py`: a `--traj-only` flag, and a per-trajectory seed (`seed + traj_idx`)
  so that one trajectory gives the same result alone or inside the full loop. `run_sdg.sh` runs
  all six trajectories in one process, as the paper did.
- `src/models/data/provider.py`: `LYRA_DATASET_ROOT` overrides the decoder's hard-coded
  relative dataset path, so several scenes can decode at once from one checkout.

## 3. Environments

Lyra needs two environments, as in the paper.

**Stages 1 to 3: container.** Python 3.11, torch 2.6.0 + CUDA 12.4, with transformer-engine,
apex, mamba-ssm, causal-conv1d, gsplat, fused-ssim and flash-attn. These CUDA extensions need a
live GPU to compile, which `docker build` never has, so the image is built in three steps on a
machine with Docker and a GPU, then converted for Apptainer:

```bash
cd baselines/lyra/env/container
docker build -f Dockerfile.base -t lyra-base:latest .
bash build_wheels.sh                  # docker run --gpus all -> wheels/*.whl
docker build -t lyra:latest .
apptainer build lyra.sif docker-daemon://lyra:latest
```

`pip-freeze.txt` is the `pip freeze` of the image behind the paper numbers. Two things in it
are not pinned by the recipe: apex is built from its default branch, and the image was built
before MoGe was pinned (the recipe now pins the MoGe commit the image recorded). On hosts where
`apptainer exec` loses the system CA bundle (HTTPS errors in `prepare_checkpoints.sh`), export
`APPTAINER_BIND=/etc/pki` first.

**Stages 4 and 5: conda.** Python 3.10, torch 2.6.0 + CUDA 12.4, gsplat 1.5.3 (compiled with
nvcc 12.4 and gcc 12 from conda; Ampere by default, set `TORCH_CUDA_ARCH_LIST` to change that),
LightGlue and OpenCV. A `TORCH_CUDA_ARCH_LIST` already set in your shell wins over the default,
and CUDA 12.4 can't build for Blackwell (sm_120), so set it to your GPUs' architectures
(Ampere or Hopper). Put the env anywhere outside the repo:

```bash
bash baselines/lyra/env/setup_env.sh /path/to/envs/lyra
```

## 4. Checkpoints

About 31 GB, none gated: GEN3C-Cosmos-7B, the Cosmos-Tokenize1-CV8x8x8-720p tokenizer, the
Lyra decoder and MoGe ViT-L, each at the revision behind the paper numbers, into
`assets/pretrained/hf_home`, with the links upstream expects in
`assets/pretrained/lyra/checkpoints`. T5-11B, the guardrail models and FLUX are not needed:
the single-image path runs with `--disable_prompt_encoder`. The SuperPoint and LightGlue
weights go to `assets/pretrained/torch_hub`. Jobs then run offline. Check each model card for
its license.

```bash
bash baselines/lyra/prepare_checkpoints.sh lyra.sif /path/to/envs/lyra
```

On a machine that only runs stages 1 to 3, leave out the env prefix.

## 5. One scene

```bash
# Stages 1 to 3 (H100-class GPU). Add --partition, --account, and --prelude 'module load apptainer'
# as your cluster needs.
bash baselines/lyra/gen_jobs.sh --stage sdg --sif lyra.sif --gres gpu:h100:1 \
    --dataset re10k --scene 000c3ab189999a83     # writes run_baseline_lyra_sdg.sh (1 task)
sbatch run_baseline_lyra_sdg.sh                  # -> results/baselines/lyra/_sdg/re10k/000c3ab189999a83/

# Stages 4 and 5 (any 24 GB GPU)
bash baselines/lyra/gen_jobs.sh --stage render --env /path/to/envs/lyra \
    --dataset re10k --scene 000c3ab189999a83     # writes run_baseline_lyra_render.sh (2 tasks)
sbatch run_baseline_lyra_render.sh

python -m src.eval.metrics_unifi --use_eval_mask \
    --base_path results/baselines/lyra/masked_pnp_tto_native/re10k
python -m src.eval.metrics_unifi \
    --base_path results/baselines/lyra/unmasked_tto_native/re10k
```

Scoring uses the main env from SETUP.md. Stages 1 to 3 can run on another cluster: copy
`_sdg/<dataset>/<scene>/` back (only `diffusion_output_generated/0/intrinsics/` and
`decode/.../gaussians/gaussians_0.ply` are read; the latter is 57,244,784 bytes, so check
the size after copying) and pass `--sdg-root` to `gen_jobs.sh --stage render`.

## 6. Full table

```bash
bash baselines/lyra/gen_jobs.sh --stage sdg --sif lyra.sif --gres gpu:h100:1   # 67 tasks
bash baselines/lyra/gen_jobs.sh --stage render --env /path/to/envs/lyra       # 134 tasks
```

Then score each dataset as in step 5. Paper PSNR (Table 1):

| Cell | RE10K (SV) | RE10K (VC) | DL3DV (SV) | DTU | T&T (VC) | Average |
|---|---|---|---|---|---|---|
| `unmasked_tto_native` | 17.50 | 16.20 | 12.34 | 12.68 | 15.38 | 14.82 |
| `masked_pnp_tto_native` | 21.66 | 21.02 | 14.68 | 17.98 | 19.27 | 18.92 |

Video diffusion is sampled, and PnP and TTO are not bit-deterministic, so a rerun of stages 1
to 3 gives different Gaussians and different numbers per scene.

## Notes

- **Frame and intrinsics.** The Gaussians live in the input camera's frame (identity pose) at
  MoGe's metric scale. Test views are rendered with the MoGe intrinsics of the input view,
  rescaled from 704×1280 to the GT size, as upstream renders novel views. The COLMAP cameras
  are not used, so no scale alignment is needed.
- **Background.** Renders use a grey (0.5) background (`--bg`), which fills Lyra's coverage
  holes inside the co-visible mask.
- **PnP and TTO** follow our other ports: SuperPoint + LightGlue matches between the rendered
  input view and the target, back-projected with the rendered depth, `solvePnPRansac`
  (1000 iterations, 4 px, ≥ 6 inliers, falls back to the identity pose), then TTO (Adam,
  lr 5e-3, cosine to 1e-4, up to 100 steps, L1) through gsplat's `viewmats` gradients.
- **Outputs** per scene: `gt/`, `renders/`, `mask/` (`0000.png`, ... in `test_ids` order);
  `--debug` adds the init, PnP and TTO renders under `debug/`.
