# Our method (3DGS on DUSt3R-initialized pseudo views)

The code behind the paper's "Ours" rows. It fits 3D Gaussian Splatting (gsplat) to one
scene and then renders the held-out test views. Test poses are found with PnP
(SuperPoint + LightGlue) and refined with test-time pose optimization.

The code is in `src/method/`. These are the only files `train.py` imports for the
headline run. That run takes its geometry from DUSt3R (`sparse/0/raw_dust3r`) and
imports nothing from MapAnything, so no MapAnything code ships. The research code's
MapAnything `--sfm-mode` choices were removed too: no paper result uses them.
`utils.load_raw_mapanything_outputs` only loads `.npy` files and keeps its old name.

| File | Role |
|---|---|
| `train.py` | Entry point (tyro CLI): training loop, test-view eval with test-time pose optimization, writes renders |
| `config.py` | `Config` dataclass: every flag and its default |
| `datasets/colmap.py` | Scene parser: COLMAP `sparse/0` (train) and `sparse/1` (test), `images/`, `test_covisible/`, raw point-map init |
| `datasets/normalize.py`, `datasets/traj.py` | World normalization and render trajectories |
| `model.py` | Gaussian parameters and optimizers |
| `losses.py` | Per-pixel SSIM residual (fused-ssim), image labels |
| `pose.py` | PnP (SuperPoint/DISK + LightGlue) and pose helpers |
| `evaluator.py` | `MaskedEvaluator` (masked PSNR/SSIM/LPIPS), `PoseManager` (closest-camera pose init for test views) |
| `utils.py` | Camera-opt module, raw point-map loader, misc helpers |
| `visual/image.py` | Mask compositing for saved renders |

`train.py`, `model.py`, `utils.py` and `datasets/` derive from gsplat's
`examples/simple_trainer.py` and its helpers (Apache 2.0).

## Input

Each scene is a stage-2 "pseudo" scene under `assets/data/pseudo/<dataset>/<scene>/`:

- `images/0_*.png`: pseudo-train frames, generated from the one real train frame by a
  video diffusion model
- `images/1_*.png`: the original test frames
- `sparse/0/`: DUSt3R COLMAP model
- `sparse/0/raw_dust3r/`: DUSt3R point maps (`--save_raw`)
- `sparse/1/`: test-view COLMAP model. It holds the test poses and the train-camera
  references that PnP starts from. Without it the parser finds no test views.
- `test_covisible/`: co-visible masks for the test frames

Build these with `python -m src.data.build_pseudo` ([SETUP.md](../SETUP.md), step 6;
layout in [data/pseudo.md](data/pseudo.md)).

## Run the headline config

Run from the repo root. Each command trains for 7000 steps and then evaluates in the
paper's protocol (masked, PnP+TTO, native resolution). The `Config` defaults are the
paper's config, so only the paths and the resolution are passed:

```bash
python -m src.method.train default \
    --data-dir assets/data/pseudo/re10k/000c3ab189999a83 \
    --result-dir results/ours/re10k/000c3ab189999a83 \
    --resize-height 360 --resize-width 640
```

The default init is "d3ru": DUSt3R geometry (`--sfm-mode dust3r`, `sparse/0`),
initialized from the raw DUSt3R point maps in `sparse/0/raw_dust3r/` (found
automatically) with no validity mask and no far-field mask
(`--no-raw-apply-valid-mask --no-raw-apply-ff-mask`). The paper's 67 saved run
configs match these defaults in every field that affects the result.

Native `--resize-height`/`--resize-width` per dataset:

| Dataset | H × W |
|---|---|
| re10k | 360 × 640 |
| re10k-viewcrafter, tnt-viewcrafter, dl3dv10 | 540 × 960 |
| dtu | 512 × 640 |

Renders go to `<result-dir>/test/ours_7000/{gt,renders,mask}/`. The PSNR/SSIM/LPIPS that
`train.py` logs are for inspection only. The paper's numbers come from scoring these
renders with the shared scorer.

Other evaluation cells reuse the same training flags:

- **unmasked:** add `--no-use-covisible-mask`
- **+TTO only:** add `--no-use-pnp-refinement`
- **init pose:** add `--no-eval-pose-opt --no-use-pnp-refinement`

To evaluate many cells from one training run, train with `--train-only`, then pass
`--ckpt <result-dir>/ckpts/ckpt_6999_rank0.pt` to each eval run. Those renders land under
`ours_6999/` instead.

## Environment

This needs its own env, separate from the data-build env in the repo-root
`environment.yml`, because this code needs `numpy<2`. `src/method/environment.yml` pins every
package to the version in the env that produced the paper's renders: Python 3.11.14 and
torch 2.9.1 built for CUDA 12.8. The env also installs the toolchain for the CUDA
extensions: the CUDA 12.8.0 toolkit (`nvcc`) and gcc 9 from conda-forge (the paper env
used CUDA 12.8.1). CUDA 12.8 is the first release that targets RTX 50xx (sm_120).

```bash
conda env create -f src/method/environment.yml   # creates "aligned-bench-method"
conda activate aligned-bench-method
```

Two steps follow. Run them in this order:

1. **numpy.** The paper env ran numpy 1.26.4 next to `opencv-python` 4.13.0.90, which
   declares `numpy>=2`, so pip can't install the two in one step. Install numpy after
   the env. pip prints a conflict warning for opencv; that's expected.

   ```bash
   python -m pip install --no-deps numpy==1.26.4
   ```

2. **CUDA extensions.** They compile against the installed torch, so they go in without
   build isolation. `TORCH_CUDA_ARCH_LIST` sets the GPU generations they're compiled
   for. Keep `12.0` in it for RTX 50xx cards; without it, kernels may not be built for
   sm_120 when you build on a machine without such a GPU.

   ```bash
   export TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0;12.0"
   python -m pip install --no-build-isolation --no-deps "git+https://github.com/nerfstudio-project/gsplat.git@v1.5.1"
   python -m pip install --no-build-isolation --no-deps "git+https://github.com/rahul-goel/fused-ssim.git@d99e3d27513fa3563d98f74fcd40fd429e9e9b0e"
   ```

- **fused-ssim** is the commit that InstantSplat pins, which the paper env was built from.
- **pycolmap** is the pure-Python `jensenz-sai/pycolmap` reader that provides
  `SceneManager`, not the PyPI `pycolmap`.
- **Weights:** downloaded on first use, so the first run needs network access.
  LightGlue fetches the SuperPoint and LightGlue weights. LPIPS (`lpips` and
  `torchmetrics`) fetches torchvision's ImageNet VGG16 backbone. The LPIPS
  linear-layer weights ship inside the packages.

How the pins were checked (2026-10-29): the saved `run.sh` of every paper "Ours" scene
names its Python env. The pip-installed versions come from that env's package list. The
LightGlue commit matches the installed source byte for byte, and pip resolves this file
to exactly those versions, apart from numpy (step 1). The pycolmap commit
comes from the env's install records.
