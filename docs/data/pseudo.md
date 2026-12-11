# Training data: pseudo scenes (stage 2)

Our method fits 3D Gaussians to one scene. It uses two inputs: the frames of a video
generated from the scene's single real train frame, which only place the initial
Gaussians, and that real frame, which is the only thing it optimizes against. A "pseudo"
scene packs both, plus the real test views the method is evaluated on.

```
assets/splits/            assets/raw/               assets/videos/<dataset>/<scene>.mp4
      └──── build_canonical (stage 1) ────┘                         │
                      │                                             │
          assets/data/canonical/<dataset>/<scene>/                  │
                      └──────────── build_pseudo (stage 2) ─────────┘
                                         │
                         assets/data/pseudo/<dataset>/<scene>/  ──>  src.method.train
```

Build commands: [SETUP.md](../../SETUP.md), step 6. Clip provenance and terms:
[DATA.md](../../DATA.md).

## Layout

```
assets/data/pseudo/<dataset>/<scene>/
├── images/
│   ├── 0_000000.png … 0_000096.png   # the 97 clip frames, resized to native resolution
│   └── 1_<id:06d>.png                # real test frames (canonical test_ids)
├── sparse/
│   ├── 0/                            # DUSt3R on the 97 generated frames
│   │   ├── cameras.{txt,bin}         #   one shared PINHOLE camera
│   │   ├── images.{txt,bin}          #   one pose per 0_* frame
│   │   ├── points3D.{txt,bin}        #   empty (COLMAP placeholder)
│   │   ├── points3D.ply              #   DUSt3R confident points
│   │   ├── depths.npy                #   (97, H, W) depth at native resolution
│   │   └── raw_dust3r/               #   what training initializes from (below)
│   └── 1/                            # canonical test cameras (1_<id>.png) + the real train
│                                     #   camera as a reference entry with no image file
└── test_covisible/1_<id:06d>.png     # co-visible eval masks, copied from canonical masks/
```

`raw_dust3r/` holds DUSt3R's outputs at its own working resolution (512 px on the long side):
`pointmaps.npy`, `depths.npy`, `conf.npy`, `extrinsics.npy` (w2c), `intrinsics.npy`,
`valid_masks.npy`, `ff_predicted_masks.npy` and `images.npy`. With the default config
(`d3ru`), `src.method.train` finds this folder on its own and seeds the Gaussians from
every point map pixel, with no confidence or validity mask. It writes the resulting
cloud to `sparse/0/init_points.ply`.

The two sparse models are in different frames. `sparse/0` is DUSt3R's frame, estimated
from generated frames only. `sparse/1` is the canonical frame of the real test poses, and
it also carries the real train camera, the reference that PnP localizes the test views
against before test-time pose optimization (see
[evaluation_protocol](../evaluation_protocol/README.md)).

## Per-dataset settings

| Dataset | Scenes | Frames written at (W × H) | Clip source | Clips released |
|---|---|---|---|---|
| re10k | 10 | 640 × 360 | Wan 2.2 | yes |
| re10k-viewcrafter | 10 | 960 × 540 | Wan 2.2 | yes |
| dl3dv10 | 10 | 960 × 540 | Wan 2.2 (1280 × 720 clips) | no |
| dtu | 15 | 640 × 512 | LTX-Video | yes |
| tnt-viewcrafter | 22 | 1024 × 576 | Wan 2.2 | no |

The dl3dv10 and tnt-viewcrafter clips are not redistributed, because those datasets'
terms don't permit it ([DATA.md](../../DATA.md#video-diffusion-clips-training-data-only)).
`build_pseudo` builds those scenes only if you put your own clips at
`assets/videos/<dataset>/<scene>.mp4`. They won't match the paper's scenes.

Training then resizes to the resolutions in [method.md](../method.md) (tnt-viewcrafter
trains at 960 × 540).

## Options

`build_pseudo` passes any flag it doesn't know to every `extract_to_dust3r` command:

- `--dust3r_model_path PATH`: checkpoint (default `$DUST3R_CHECKPOINT`, else
  `assets/raw/checkpoints/`).
- `--scene_graph`, `--dust3r_iterations`, `--dust3r_lr`, `--dust3r_schedule`,
  `--dust3r_min_confidence`: DUSt3R global alignment. The defaults (`oneref-0`, 300,
  0.01, cosine, 3.0) are what the paper used.
- `--bg_mask`: also write `0_*_mask.png` black-border masks and give them to DUSt3R.
  Off by default. Of the paper's DTU scenes, only `scan103` was built with it; the
  other 14, and every other dataset, were built without it.
- `--no-save_raw`: skip `raw_dust3r/`. Don't use it for training: without the point
  maps, `train.py` falls back to `points3D.ply`, which is not the paper's init.

## Reproducibility

The frame extraction, test images, `sparse/1` and `test_covisible/` are deterministic.
DUSt3R's `sparse/0` cameras and `raw_dust3r/` arrays are deterministic for a given GPU
architecture, but change slightly across GPU models.

We rebuilt all 67 scenes from the paper's clips (2026-10-30; 35 of them are released)
and compared them with the scenes behind the paper:

- `images/` (generated and test frames), `sparse/1/` and `test_covisible/`: byte-identical
  in 67/67 scenes.
- dl3dv10: `sparse/0/` and `raw_dust3r/` byte-identical too.
- Other datasets, `sparse/0/` after a similarity alignment: focal within 0.41%, rotation
  within 1.3°, camera centres within 17% of the trajectory extent (median 0.6%; 6 of
  57 scenes above 5%); `raw_dust3r` depth median relative error at most 0.8%.

The method absorbs this. Training on the three scenes with the largest camera drift
gives masked PSNR (PnP+TTO, native) within the run-to-run spread of training on the
paper's own scenes:

| Scene | Paper | Paper scenes, retrained | Rebuilt scenes |
|---|---|---|---|
| re10k / `00beb03ef95dc637` | 25.37 | 25.39 | 25.40 |
| re10k-viewcrafter / `3` | 22.20 | 22.28 | 22.38 |
| tnt-viewcrafter / `Francis_1` | 16.64 | 16.26 | 16.89 |
