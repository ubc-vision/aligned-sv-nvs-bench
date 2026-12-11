# Qualitative viewer — RE10K scene 01a5cc3805e94c21, test frame 13

RE10K **SV** split (single-view RealEstate10K, not the ViewCrafter `re10k-viewcrafter` split). The input view is frame 0. The viewer pick is **frame 13**, the 2nd of the scene's 11 held-out test frames (`assets/splits/re10k/01a5cc3805e94c21.json`: 4, 13, 22, …). Frame 4 (the previous pick) and frame 22 (the pick before that) stay in this folder for reference; see `README_frame_4.md` and `metrics_frame_4.csv` / `metrics_frame_22.csv`.

## Why frame 13

- **Distance from the input (frame 0):** frame-index gap 13. The camera translates 0.096 canonical units (0.33× frame 0's median DUSt3R depth) and rotates 1.7°. Frame 4 is 0.063 units (0.22×) and 0.5°; frame 22 is 0.116 units (0.40×) and 2.7°. Poses are from the canonical `sparse/0` (DUSt3R), which shares a scale with `dust3r_depths/`.
- **All six native methods gain under our protocol, each by at least 1.4 dB:**

  | Method | TTO only | Our protocol | Gain |
  |---|---|---|---|
  | Flash3D | 12.53 | 20.93 | +8.40 |
  | Lyra | 19.15 | 20.59 | +1.43 |
  | SHARP | 19.15 | 21.93 | +2.78 |
  | AnySplat | 9.89 | 21.56 | +11.67 |
  | DepthSplat | 13.06 | 17.89 | +4.83 |
  | **Ours** | 17.52 | **22.66** | +5.14 |

- **Ours is the best native method under our protocol on PSNR** (22.66; SHARP 21.93 next). It is **not** best on LPIPS (Ours 0.211; SHARP 0.163, Flash3D 0.178, AnySplat 0.189) or SSIM (Ours 0.875; SHARP 0.887).
- **Co-visibility mask** covers 91.8% of the frame.
- Of the 109 RE10K test frames that have all 12 native cells, this is the only one that meets all three hard numeric requirements: every method gains, Ours is best on PSNR, and coverage is ≥ 85%. No frame has Ours best on LPIPS while every method gains and coverage is ≥ 85%.

## Files

All PNGs are copied byte for byte from the monorepo's `results/final/` cells (no crop, no overlay), 640×360. Frame 13 is test index 1, so the source names are `frame_13.png` (Flash3D), `0001.png` (Lyra, SHARP, AnySplat, DepthSplat) and `1_000013.png` (Ours).

| Folder (`*/frame_13.png`) | Source (monorepo `neurips-aio-clean/`) |
|---|---|
| `gt/` | `assets/data/canonical/re10k/01a5cc3805e94c21/images/000013.png` (the GT all native scores use) |
| `flash3d/tto-only` | `results/final/flash3d/unmasked_tto_native/re10k/<scene>/renders/frame_13.png` |
| `flash3d/{ours-protocol,mask}` | `results/final/flash3d/masked_pnp_tto_native/re10k/<scene>/{renders,mask}/frame_13.png` |
| `lyra/…` | `results/final/lyra/{unmasked_tto_native → tto-only, masked_pnp_tto_native → ours-protocol, mask}/re10k/<scene>/…/0001.png` (grey bg) |
| `sharp/…` | `results/final/sharp/…` as for Lyra, `0001.png` (grey bg) |
| `anysplat/…` | `results/final/anysplat/…` as for Lyra, `0001.png` (grey bg) |
| `depthsplat/…` | `results/final/depthsplat/…` as for Lyra, `0001.png` |
| `depthsplat/own-gt/` | `results/final/depthsplat/unmasked_tto_native/re10k/<scene>/gt/0001.png` (DepthSplat's framing-matched GT) |
| `ours/tto-only` | `results/final/ours/unmasked_tto_native/re10k/<scene>/test/ours_7000/renders/1_000013.png` |
| `ours/{ours-protocol,mask}` | `results/final/ours/masked_pnp_tto_native/re10k/<scene>/test/ours_7000/{renders,mask}/1_000013.png` |

Each `mask/` comes from the method's our-protocol cell. Each render's frame was confirmed by matching its cell's `gt/` image to canonical GT frame 13, not by filename. DepthSplat's `gt/` is its own zoomed crop, so it was matched against canonical GT cropped to 618×360 and upscaled.

## Metrics (`metrics.csv`)

Per-image values from `metrics_unifi.py`'s own loaders and evaluators, with each cell scored exactly as its paper number is:
- `tto` = unmasked `Evaluator(crop_border=True)`.
- `ours` = masked `MaskedEvaluator(crop_border=False)`.
- Flash3D (both cells), DepthSplat (both cells) and Ours TTO-only are scored in canonical-GT mode, the same as their `metrics_unifi_canonical*.csv`: canonical GT and canonical masks at 640×360, with the render LANCZOS-resized when needed (here every render is already 640×360).

For all 12 cells and 10 scenes, the per-scene mean of these per-image values reproduces the stored per-scene CSV to 1.7e-6 dB. Frame 4 reproduces the earlier `metrics_frame_4.csv` to 7e-5. Only the six native methods are included. ViewCrafter, LVSM, PF3plat and Ours-256 were not re-picked for this frame.

## Caveats

- **Ours render is not perfectly clean.** It has a mild smear in the disocclusion behind the plant and chair (left third) and a faint dark streak along the top edge of the right wall. The same artefact is much worse at frame 22 and absent at frame 4.
- **Ours' absolute quality drops with distance:** under our protocol, 25.50 dB / LPIPS 0.136 at frame 4 versus 22.66 / 0.211 here.
- **AnySplat's TTO-only render failed** at this frame (9.89 dB, visibly off-pose). Its +11.7 dB gain is mostly a failed TTO run, not a scale error. AnySplat's and SHARP's TTO-only cells already get a depth-based scale from canonical DUSt3R depth (see the note below), so this frame does not show a scale correction for them.
- **Part of every "gain" comes from the metric switch, not the pose.** The TTO-only render scored with the masked metric differs from the unmasked score by −1.0 to +1.6 dB. At this frame: Flash3D +1.05, Lyra +0.78, SHARP +1.64, AnySplat −0.99, DepthSplat +1.48, Ours +0.22. Gains from pose alone (both renders under the masked metric) are Flash3D +7.35, Lyra +0.66, SHARP +1.14, AnySplat +12.66, DepthSplat +3.35, Ours +4.92.
- **Lyra's and SHARP's TTO-only renders look close to aligned in the 50/50 blend**, so the doubled edges are subtle for those two. Flash3D, AnySplat, DepthSplat and Ours show clear doubling.
- **DepthSplat** renders a slightly zoomed centre crop (a 1.036× horizontal zoom). Use `depthsplat/own-gt/` for a visually aligned overlay.
- `flash3d/mask` is RGBA and differs from the canonical mask on 0.22% of pixels. Flash3D's paper score uses the canonical mask. `ours/mask` is RGB.

## Scale handling per method (why SHARP/AnySplat behave differently)

In the TTO-only cells, SHARP and AnySplat are already rescaled to the canonical scale. Each wrapper computes a scale `s` as the median ratio of canonical DUSt3R depth to rendered model depth at the input view, applies it in **both** cells, and uses COLMAP intrinsics in both. See `baselines/sharp/run_scene.py:470-516` and `baselines/anysplat/run_scene.py:399-467`; the SHARP `alignment.json` scale is 0.1226 in both cells for this scene. Flash3D and DepthSplat get no such rescale. Lyra's TTO-only cell starts from the input camera rather than the target pose (`baselines/lyra/run_scene.py:334-341`). See the session report for details.
