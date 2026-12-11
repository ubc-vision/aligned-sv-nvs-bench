# Qualitative viewer — RE10K scene 00cfc0ecd345deb4, test frame 22

RE10K **SV** split (single-view RealEstate10K, not the ViewCrafter `re10k-viewcrafter` split). Reference (input) view is frame 0; frame 22 is the 3rd of the scene's 11 held-out test frames (`assets/splits/re10k/00cfc0ecd345deb4.json`). This is **not** the Fig. 4 scene. It was picked from per-frame scores of every RE10K test view (`results/qualpick_1103/method/per_frame/re10k.jsonl`) because its numbers carry the story:

- Ours is the best method under our protocol at native (22.45; runner-up Flash3D 21.51) and at 256² (25.00; LVSM 23.81).
- SHARP beats Flash3D under TTO only (23.26 vs 13.40) and loses to it once aligned (19.53 vs 21.51). AnySplat flips the same way.
- Flash3D's TTO-only render is visibly rotated off the GT view.

At the scene level (all 11 frames), Ours also leads under our protocol: 22.45 native, 23.00 at 256².

All PNGs are copied byte-for-byte from the monorepo's `results/final/` cells (no crop, no overlay). Native = 640×360, except ViewCrafter (see below). 256² = 256×256.

| Folder | Source cell (monorepo `results/`) |
|---|---|
| `gt/` | `assets/data/canonical/re10k/00cfc0ecd345deb4/images/000022.png` (the GT all native scores use) |
| `gt-256/` | centre 360×360 crop of `gt/`, **LANCZOS-resized** to 256×256. Not a plain 256 crop. Byte-identical to `final_square/ours/*/test/ours_7000/gt/1_000022.png` |
| `flash3d/{tto-only,ours-protocol,mask}` | `final/flash3d/{unmasked_tto_native,masked_pnp_tto_native}/re10k/<scene>/{renders,mask}/frame_22.png` |
| `lyra/…` | `final/lyra/{unmasked_tto_native,masked_pnp_tto_native}/…/0002.png` (grey bg) |
| `sharp/…` | `final/sharp/{unmasked_tto_native,masked_pnp_tto_native}/…/0002.png` (grey bg) |
| `anysplat/…` | `final/anysplat/{unmasked_tto_native,masked_pnp_tto_native}/…/0002.png` (grey bg) |
| `depthsplat/…` | `final/depthsplat/{unmasked_tto_native,masked_pnp_tto_native}/…/0002.png` |
| `ours/…` | `final/ours/{unmasked_tto_native,masked_pnp_tto_native}/…/test/ours_7000/{renders,mask}/1_000022.png` |
| `viewcrafter/gt-pose/` | `final/viewcrafter/black/re10k/<scene>/renders/002.png` (black bg, the cell the paper reports) |
| `lvsm/…` (256²) | `final/lvsm/{unmasked_tto,masked_pnp_tto}/…/000003.png` (1-based numbering) |
| `pf3plat/…` (256²) | `final/pf3plat/{unmasked_tto_square,masked_pnp_tto_square}/…/0002.png` |
| `ours-256/…` (256²) | `final_square/ours/{unmasked_tto_square,masked_pnp_tto_square}/…/test/ours_7000/{renders,mask}/1_000022.png` |

Each render was identified by matching its cell's `gt/` image to canonical GT frame 22, not by filename (the methods use different numbering schemes).

## Metrics (`metrics.csv`)

These are per-image values from `metrics_unifi.py`, wrapped to record each frame. Each cell is scored exactly as its paper number is: `tto` = unmasked `Evaluator(crop_border=True)`; `ours` and `gt_pose` = masked `MaskedEvaluator`. Cells whose paper CSV is `metrics_unifi_canonical*.csv` (Flash3D, DepthSplat, Ours-native TTO-only, ViewCrafter) are scored against canonical GT at 640×360, with the render LANCZOS-resized. For all 20 cells, the 11-frame mean reproduces the stored per-scene CSV value to <1e-3 dB.

`ViewCrafter,gt_pose` is the masked score, matching its Tab. 1 cell. `gt_pose_unmasked` is included only for reference.

## Caveats

- **Mask coverage:** the co-visibility mask covers 98.4% of this frame at native resolution, so the native TTO-only vs our-protocol gap is almost entirely a pose effect. At 256², the LVSM and Ours-256 masks cover 85.9% (greying out is visible there). PF3plat's saved mask is all ones (100%), and its masked score used that mask as stored. `ours/mask` is RGB and `flash3d/mask` is RGBA; all native masks agree with the canonical mask.
- **ViewCrafter** renders at its preset 1024×576, and its paper score uses a LANCZOS resize to 640×360. Downscale it before laying it over `gt/`.
- **DepthSplat** renders a slightly zoomed centre crop (its 448×768 run, upscaled to 640×360). The paper scores it against the full canonical GT anyway (so its numbers include that misregistration). `depthsplat/own-gt/` is DepthSplat's framing-matched GT, if you want a visually aligned overlay.
