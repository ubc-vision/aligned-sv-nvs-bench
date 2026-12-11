# Qualitative viewer — RE10K scene 000c3ab189999a83, test frame 31 (paper Fig. 4, first row)

RE10K **SV** split (single-view RealEstate10K, not the ViewCrafter `re10k-viewcrafter` split). Reference (input) view is frame 0; frame 31 is the 4th of the scene's 11 held-out test frames (`assets/splits/re10k/000c3ab189999a83.json`). It is the same scene and frame as both halves of the paper's Fig. 4 RE10K row (`scripts/visual/gen_qualitative_native_squareframe.py`, `gen_qualitative_square.py`).

All PNGs are copied byte-for-byte from the monorepo's `results/final/` cells (no crop, no overlay). Native = 640×360, except ViewCrafter (see below). 256² = 256×256.

| Folder | Source cell (monorepo `results/`) |
|---|---|
| `gt/` | `assets/data/canonical/re10k/000c3ab189999a83/images/000031.png` (the GT all native scores use) |
| `gt-256/` | centre 360×360 crop of `gt/`, **LANCZOS-resized** to 256×256. Not a plain 256 crop. Byte-identical to `final_square/ours/*/test/ours_7000/gt/1_000031.png` |
| `flash3d/{tto-only,ours-protocol,mask}` | `final/flash3d/{unmasked_tto_native,masked_pnp_tto_native}/re10k/<scene>/{renders,mask}/frame_31.png` |
| `lyra/…` | `final/lyra/{unmasked_tto_native,masked_pnp_tto_native}/…/0003.png` (grey bg) |
| `sharp/…` | `final/sharp/{unmasked_tto_native,masked_pnp_tto_native}/…/0003.png` (grey bg) |
| `anysplat/…` | `final/anysplat/{unmasked_tto_native,masked_pnp_tto_native}/…/0003.png` (grey bg) |
| `depthsplat/…` | `final/depthsplat/{unmasked_tto_native,masked_pnp_tto_native}/…/0003.png` |
| `ours/…` | `final/ours/{unmasked_tto_native,masked_pnp_tto_native}/…/test/ours_7000/{renders,mask}/1_000031.png` |
| `viewcrafter/gt-pose/` | `final/viewcrafter/black/re10k/<scene>/renders/003.png` (black bg, the cell the paper reports) |
| `lvsm/…` (256²) | `final/lvsm/{unmasked_tto,masked_pnp_tto}/…/000004.png` (1-based numbering) |
| `pf3plat/…` (256²) | `final/pf3plat/{unmasked_tto_square,masked_pnp_tto_square}/…/0003.png` |
| `ours-256/…` (256²) | `final_square/ours/{unmasked_tto_square,masked_pnp_tto_square}/…/test/ours_7000/{renders,mask}/1_000031.png` |

Each render was identified by matching its cell's `gt/` image to canonical GT frame 31, not by filename (the methods use different numbering schemes).

## Metrics (`metrics.csv`)

These are per-image values from `metrics_unifi.py`, wrapped to record each frame. Each cell is scored exactly as its paper number is: `tto` = unmasked `Evaluator(crop_border=True)`; `ours` and `gt_pose` = masked `MaskedEvaluator`. Cells whose paper CSV is `metrics_unifi_canonical*.csv` (Flash3D, DepthSplat, Ours-native TTO-only, ViewCrafter) are scored against canonical GT at 640×360, with the render LANCZOS-resized. For all 20 cells, the 11-frame mean reproduces the stored per-scene CSV value to <1e-3 dB.

`ViewCrafter,gt_pose` is the masked score, matching its Tab. 1 cell. `gt_pose_unmasked` is included only for reference.

## Caveats

- **Mask coverage:** the co-visibility mask covers 98.9% of this frame at native resolution and 100% at 256². Greying out the excluded area will be barely visible here, so the TTO-only vs our-protocol gap on this view is almost entirely a pose effect. `ours/mask` is RGB and `flash3d/mask` is RGBA, but all native masks agree with the canonical mask (≥99.98%).
- **ViewCrafter** renders at its preset 1024×576, and its paper score uses a LANCZOS resize to 640×360. Downscale it before laying it over `gt/`.
- **DepthSplat** renders a slightly zoomed centre crop (its 448×768 run, upscaled to 640×360). The paper scores it against the full canonical GT anyway (so its numbers include that misregistration). `depthsplat/own-gt/` is DepthSplat's framing-matched GT, if you want a visually aligned overlay.
