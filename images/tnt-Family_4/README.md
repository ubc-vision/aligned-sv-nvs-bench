# Qualitative viewer: Tanks and Temples (ViewCrafter split) scene Family_4, test frame 4

This is the `tnt-viewcrafter` split. The input view is frame 0, and the scene has 24 held-out test frames (ids 1–24, from `assets/splits/tnt-viewcrafter/Family_4.json`). The viewer shows **frame 4**.

Split ids are list positions, and canonical image stems are one higher. Frame 4 is therefore canonical `images/0005.png`, `masks/000004_mask.png`, Flash3D `frame_5.png`, and Ours `1_000005.png`. Lyra, SHARP, AnySplat and DepthSplat name renders by test index, so frame 4 is `0003.png`.

The previous viewer pick, RE10K 01a5cc3805e94c21 frame 13, is still in `images/re10k-01a5cc3805e94c21/`.

## Why this frame

The frame was picked from every frame of the 12 native cells across all five datasets (6 methods × {TTO only, our protocol}; 1,651 frames). Eighteen frames pass all three requirements:
- every method gains under our protocol;
- Ours is best on PSNR under our protocol;
- the co-visibility mask covers at least 85% of the frame.

Of those eighteen, this frame has the cleanest Ours render, with no visible smear. RE10K 01a5cc frame 13 has larger gains, but its Ours render smears behind the plant.

| Method | TTO only | Our protocol | Gain |
|---|---|---|---|
| Flash3D | 15.85 | 22.71 | +6.86 |
| Lyra | 21.61 | 21.95 | +0.34 |
| SHARP | 23.36 | 23.66 | +0.30 |
| AnySplat | 16.53 | 22.59 | +6.06 |
| DepthSplat | 16.72 | 17.22 | +0.50 |
| **Ours** | 22.97 | **24.47** | +1.50 |

- **Ours is the best native method under our protocol on PSNR** (24.47; SHARP 23.66 next) and on SSIM (0.782; SHARP 0.746).
- **Ours is not best on LPIPS** (Ours 0.212; SHARP 0.150 is best).
- **Co-visibility mask** covers 96% of the frame.

## Files

All PNGs are copied byte for byte from the monorepo's `results/final/` cells, with no crop or overlay. Most are 1024×576; Ours is 960×540. `make_qual.py` bakes every viewer JPEG at 960×540.

| Folder (`*/frame_4.png`) | Source (monorepo `neurips-aio-clean/`) |
|---|---|
| `gt/` | `assets/data/canonical/tnt-viewcrafter/Family_4/images/0005.png` (canonical GT) |
| `flash3d/tto-only`, `flash3d/ours-protocol` | `results/final/flash3d/{unmasked_tto_native, masked_pnp_tto_native}/tnt-viewcrafter/Family_4/renders/frame_5.png` |
| `{lyra,sharp,anysplat,depthsplat}/{tto-only,ours-protocol}` | `results/final/<method>/{unmasked_tto_native, masked_pnp_tto_native}/tnt-viewcrafter/Family_4/renders/0003.png` |
| `ours/tto-only`, `ours/ours-protocol` | `results/final/ours/{unmasked_tto_native, masked_pnp_tto_native}/tnt-viewcrafter/Family_4/test/ours_7000/renders/1_000005.png` |
| `depthsplat/own-gt/` | `results/final/depthsplat/unmasked_tto_native/tnt-viewcrafter/Family_4/gt/0003.png` (DepthSplat's framing-matched GT) |

Each `mask/` holds the mask that the method's our-protocol score uses:
- Flash3D and DepthSplat use the canonical `masks/000004_mask.png`, because they are scored in canonical-GT mode.
- Lyra, SHARP, AnySplat and Ours use their cell's own `mask/` file.

Each render's frame was confirmed against canonical GT frame 4. Canonical-GT cells were checked by position; the other cells were checked by matching their `gt/` image. Neither check relied on filenames.

## Metrics (`metrics.csv`)

These are per-image values from `metrics_unifi.py`'s own loaders and evaluators. Each cell is scored exactly as its paper number is:
- `tto` uses unmasked `Evaluator(crop_border=True)`.
- `ours` uses masked `MaskedEvaluator(crop_border=False)`.
- Flash3D and DepthSplat (both cells) and Ours TTO-only are scored in canonical-GT mode.

For all 12 cells and 22 TnT scenes, the per-scene mean of these per-image values reproduces the stored per-scene CSV to 3.2e-7 dB. Only the six native methods are included.

## Caveats

- **The gains are uneven.** Lyra, SHARP and DepthSplat gain only +0.3 to +0.5 dB, and their TTO-only blends already look nearly aligned. The clear doubling is on Flash3D and AnySplat, and Ours shows mild doubling.
- **SHARP and AnySplat start TTO only with a depth-based scale.** Both wrappers rescale to canonical DUSt3R depth at the input view in both cells. See `baselines/sharp/run_scene.py` and `baselines/anysplat/run_scene.py` in the monorepo.
- **Part of each gain comes from the metric switch,** not the pose. The TTO-only score is unmasked with a border crop, while the our-protocol score is masked. Table 1 compares the same way.
- **DepthSplat renders a slightly zoomed centre crop.** For a visually aligned overlay, use `depthsplat/own-gt/`.
- **Lyra's LPIPS is essentially unchanged** (0.254 → 0.256), even though its PSNR rises by 0.34 dB.
