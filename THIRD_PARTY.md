# Third-party code, models and data

Our code is released under Apache 2.0 (`LICENSE`), except for the files listed with another
license under [Code included in this repository](#code-included-in-this-repository):
`src/data/utils/dust3r_image.py`, everything in `baselines/lvsm/`, the rasterizer patches
in `scripts/baselines/rasterizers/`, and the `extern/dust3r/` hunk of the ViewCrafter patch. Code, model weights and datasets from third parties keep
their own licenses, listed below. Several of them are **non-commercial**, and the default
data pipeline needs some of them, so the pipeline as a whole can only be used for
non-commercial research.

Each component a user downloads is listed once, in the first table that uses it. Ordinary
PyPI packages, pinned in the `environment.yml` and `env/requirements.txt` files, are not
listed. They keep their own licenses.

## Code included in this repository

| File | Origin | License |
|---|---|---|
| `src/data/utils/colmap_utils.py` | COLMAP `read_write_model.py` (ETH Zurich and UNC Chapel Hill) | BSD 3-Clause (header kept in the file) |
| `src/data/utils/dust3r_image.py` | DUSt3R `dust3r/utils/image.py` (Naver), via InstantSplat | **CC BY-NC-SA 4.0**, not Apache 2.0 (header in the file) |
| `src/data/utils/sfm_utils.py` | InstantSplat `utils/sfm_utils.py` (NVlabs) | Apache 2.0 |
| `src/method/` (`train.py`, `config.py`, `model.py`, `utils.py`, `datasets/`) | Derived from gsplat `examples/` (nerfstudio) | Apache 2.0 |
| `baselines/lvsm/` (all files, including its patch) | Our port of LVSM | **CC BY-NC-SA 4.0**, as LVSM itself ([`baselines/lvsm/LICENSE.md`](baselines/lvsm/LICENSE.md)). Excluded from this repository's Apache 2.0 license |
| `baselines/<name>/patches/*.patch` (other baselines) | Our changes to the pinned upstream, with three lines of upstream context per hunk | Our changes: Apache 2.0. Once applied, the patched upstream files remain under the upstream license (table below) |
| `extern/dust3r/dust3r/utils/image.py` hunk of `baselines/viewcrafter/patches/0001-viewcrafter.patch` | Our edit to DUSt3R's `center_crop_pil_image` as bundled in ViewCrafter (Naver); the hunk also carries the upstream lines it replaces | **CC BY-NC-SA 4.0**, as the DUSt3R file it modifies. Excluded from this repository's Apache 2.0 license |
| `scripts/baselines/rasterizers/*/*.patch` | Our edits to Inria-derived Gaussian rasterizers (a configurable low-pass term; added `#include`s) | **Gaussian-Splatting License** (Inria/MPII), non-commercial, as the code they modify |
| `cam_utils.py` in `baselines/{anysplat,lyra,pf3plat,sharp}/` and in the Flash3D patch | se(3) exponential map for test-time pose optimization, written for this repository from the closed-form formulas | Apache 2.0 |

## Code and weights used at runtime (not included; install or download separately)

| Component | Used by | License |
|---|---|---|
| DUSt3R / CroCo code (`naver/dust3r` @ `bb9f9f5`) and the `DUSt3R_ViTLarge_BaseDecoder_512_dpt` checkpoint (sha256 `9f194a32…c19dbd`) | Canonical build (depth, covisibility masks); pseudo build (train cameras, point maps); ViewCrafter baseline (point-cloud renders) | CC BY-NC-SA 4.0 |
| `lpips` (with its VGG linear-layer weights) | Scorer (masked LPIPS); `src/method` eval logging | BSD 2-Clause |
| `torchmetrics` | Scorer, SSIM and unmasked LPIPS | Apache 2.0 |
| torchvision VGG16 ImageNet weights (`vgg16-397923af.pth`, downloaded by both LPIPS implementations) | Scorer, LPIPS; DepthSplat, MVSplat, Flash3D (cached by `prepare_checkpoints.sh`) | BSD 3-Clause (torchvision) |
| gsplat (v1.5.1 for `src/method`; the v1.4.0 wheel for AnySplat and SHARP; `73fad53` for Lyra) | `src/method` (rasterization, densification); AnySplat, SHARP, Lyra | Apache 2.0 |
| fused-ssim (`rahul-goel/fused-ssim` @ `d99e3d2`; `8bdb59f` in the Lyra container) | `src/method` SSIM loss; Lyra | MIT |
| pycolmap (`jensenz-sai/pycolmap` @ `543266b`, the pure-Python `SceneManager` reader) | `src/method` scene parser | MIT |
| LightGlue code (`cvg/LightGlue`, commit pinned per env) and weights | `src/method` and every baseline, PnP matching | Apache 2.0 |
| SuperPoint weights (loaded through LightGlue) | `src/method` and every baseline, PnP keypoints | Magic Leap, non-commercial |

## Baseline upstreams (not included; cloned at a pinned commit)

`scripts/baselines/clone_upstreams.sh` clones each baseline's upstream code into
`baselines/<name>/upstream/` at the commit in `scripts/baselines/upstreams.tsv`, then applies
our patch, if any. None of it is vendored here. Flash3D publishes no license, so we ship only
our wrappers and our patch. Each license below was checked against the LICENSE file at the
pinned commit.

| Baseline | Upstream | License |
|---|---|---|
| AnySplat | InternRobotics/AnySplat | MIT |
| DepthSplat | cvg/depthsplat | MIT |
| Flash3D | eldar/flash3d | None published |
| LVSM | Haian-Jin/LVSM | CC BY-NC-SA 4.0 |
| Lyra | nv-tlabs/lyra (`Lyra-1/`) | Apache 2.0 (code) |
| MVSplat | donydchen/mvsplat | MIT |
| NoPoSplat | cvg/NoPoSplat | MIT |
| PF3plat | cvlab-kaist/PF3plat | MIT |
| SHARP | apple/ml-sharp | Apple sample-code license (code), Apple ML research model license (weights) |
| ViewCrafter | Drexubery/ViewCrafter | Apache 2.0 |

### Gaussian rasterizers

Pinned in `scripts/baselines/rasterizers.tsv` and built by each baseline's `env/setup_env.sh`.
Derived from Inria's `diff-gaussian-rasterization`; never vendored.

| Rasterizer | Used by | License |
|---|---|---|
| `rmurai0610/diff-gaussian-rasterization-w-pose` @ `43e21bf`, unpatched | PF3plat, NoPoSplat, Flash3D (rendering, TTO pose gradients) | Gaussian-Splatting License (Inria/MPII), non-commercial |
| The same commit with our `0001-low-pass.patch` | DepthSplat, MVSplat | Gaussian-Splatting License (Inria/MPII), non-commercial |

### Weights and runtime pieces

Downloaded or built by `baselines/<name>/prepare_checkpoints.sh` and `env/setup_env.sh`, in
addition to the upstreams and the shared components above. Each script checks the
revision or sha256 of the file behind the paper.

| Component | Pin | Used by | License |
|---|---|---|---|
| `lhjiang/anysplat` weights | HF rev `d2e8c34` | AnySplat | MIT |
| `facebook/VGGT-1B` weights | HF rev `860abec` | AnySplat (encoder) | CC BY-NC 4.0 |
| SHARP checkpoint `sharp_2572gikvuh.pt` | sha256 `94211a75…` | SHARP | Apple ML research model license (research use only) |
| PF3plat `realestate.ckpt` | sha256 `9c856fdc…` | PF3plat | Released with PF3plat (MIT) |
| UniDepth code (`lpiccinelli-eth/UniDepth`, via `torch.hub`) | `8d8cfe4` | Flash3D | CC BY-NC 4.0 |
| UniDepthV2 `lpiccinelli/unidepth-v2-vitl14` weights | HF rev `7f1db1a` | PF3plat | CC BY-NC 4.0 (UniDepth) |
| UniDepth v1 `lpiccinelli/unidepth-v1-vitl14` weights | HF rev `1937d33`, sha256 `da8f7910…` | Flash3D (frozen depth network) | CC BY-NC 4.0 (UniDepth) |
| pytorch3d | v0.7.6 (PF3plat), `33824be` = v0.7.9 (ViewCrafter) | PF3plat (imported by upstream), ViewCrafter (point-cloud renderer) | BSD 3-Clause |
| NoPoSplat `re10k.ckpt` (`botaoye/NoPoSplat`) | HF rev `664ba91`, sha256 `60d537c3…` | NoPoSplat | Released with NoPoSplat (MIT; the model card states no license) |
| DepthSplat checkpoints (`haofeixu/depthsplat`): `gs-base-re10kdl3dv-448x768`, `gs-large-re10k-256x256` | HF rev `ed5116c`, sha256 `f8ddd845…`, `e0f0f27a…` | DepthSplat | MIT |
| DINOv2 code and ViT-B/14, ViT-L/14 weights (`facebookresearch/dinov2`, via `torch.hub`) | `7b187bd` | DepthSplat (encoder backbone, overwritten by the checkpoint) | Apache 2.0 |
| MVSplat `re10k.ckpt` (Google Drive folder linked from upstream's README) | sha256 `83d0d9ea…` | MVSplat | Released with MVSplat (MIT) |
| LVSM `scene_decoder_only_256.pt` (`coast01/LVSM`) | HF rev `d8aaea3`, sha256 `9a47abed…` | LVSM | CC BY-NC-SA 4.0 |
| Flash3D `model_re10k_v2.pth` (`einsafutdinov/flash3d`) | HF rev `1431139`, sha256 `4d717b55…` | Flash3D | MIT (model card) |
| torchvision ResNet-50 ImageNet weights (`resnet50-11ad3fa6.pth`) | — | Flash3D (encoder init) | BSD 3-Clause (torchvision) |
| ViewCrafter `model.ckpt` (`Drexubery/ViewCrafter_25`) | HF rev `35af104`, sha256 `5676e29d…` | ViewCrafter | Apache 2.0 |
| OpenCLIP code and `laion/CLIP-ViT-H-14-laion2B-s32B-b79K` weights | HF rev `1c2b849`, sha256 `9a78ef8e…` | ViewCrafter (image conditioning) | MIT |
| `nvidia/GEN3C-Cosmos-7B` weights | HF rev `9bcfdb4` | Lyra | NVIDIA Open Model License |
| `nvidia/Cosmos-Tokenize1-CV8x8x8-720p` weights | HF rev `b6af495` | Lyra | NVIDIA Open Model License |
| `nvidia/Lyra` weights (`lyra_static.pt`) | HF rev `240ecc7` | Lyra | NVIDIA Open Model License |
| MoGe code (`microsoft/MoGe` @ `0744441`, with `utils3d` and `pipeline`) and `Ruicheng/moge-vitl` weights | HF rev `979e84d` | Lyra (monocular depth) | MIT |
| Lyra container (`baselines/lyra/env/container/`): `pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel` base, plus apex, transformer-engine, flash-attn, mamba-ssm, causal-conv1d | see `pip-freeze.txt` | Lyra | apex, flash-attn, causal-conv1d: BSD 3-Clause; transformer-engine, mamba-ssm: Apache 2.0 |

## Models used offline (not needed to run anything here)

| Model | Used for | License |
|---|---|---|
| Wan 2.2 | Generating the released clips (all datasets except DTU) | Apache 2.0 |
| LTX-Video (Lightricks) | Generating the released DTU clips | LTX-Video model license (research use only; see below) |

### LTX-Video (DTU clips)

The 15 DTU clips (`dtu/<scene>.mp4` in `videos.tar`) were generated with [LTX-Video](https://huggingface.co/Lightricks/LTX-Video) (HaCohen et al., 2024) by Lightricks Ltd., under its model license. The exact checkpoint was not recorded. The LTX-Video licenses permit redistributing generated outputs; we follow the strictest of their terms ([LTX Video 0.9 RAIL-M](https://huggingface.co/Lightricks/LTX-Video/blob/main/ltx-video-2b-v0.9.license.txt)):

- These clips are machine-generated (AI-generated) content. They are not real captures of the DTU scenes.
- Those terms limit use of the model to academic or research purposes. Use the DTU clips for academic or research purposes only, and not commercially.
- The clips are not covered by this repository's Apache-2.0 license. Lightricks does not endorse this work.
- Each clip is also conditioned on a DTU image, so the DTU terms in DATA.md apply too.

## Data

See [DATA.md](DATA.md) for the source and license of every raw dataset.
