# Qualitative viewer — RE10K scene 01a5cc3805e94c21, test frame 4 (frame 22 kept for reference)

RE10K **SV** split (single-view RealEstate10K, not the ViewCrafter `re10k-viewcrafter` split). Reference (input) view is frame 0. The viewer shows **frame 4**, the 1st of the scene's 11 held-out test frames (`assets/splits/re10k/01a5cc3805e94c21.json`). It was picked from per-frame scores of every RE10K test view (`results/qualpick_1103/method/per_frame/re10k.jsonl`), requiring Ours to be best under our protocol on both PSNR and LPIPS with a clean render:

- Ours jumps 17.75 → 25.50 from TTO only to our protocol and is the best native method under our protocol (Flash3D 23.55 next), also on LPIPS (0.136) and SSIM (0.924).
- Flash3D (17.21 → 23.55), Lyra (22.84 → 23.38) and DepthSplat (15.59 → 18.22) also improve. SHARP (21.22 → 18.26) and AnySplat (24.44 → 18.15) drop.
- At 256², PF3plat improves (16.02 → 23.94); LVSM (22.16 → 21.26) and Ours (26.55 → 25.18) drop slightly, and Ours stays best.

`metrics.csv` is frame 4. `*/frame_22.png` and `metrics_frame_22.csv` are the earlier pick (frame 22: every native method improves, but the Ours render smears on the left), kept for reference. The provenance table below lists the frame-22 file names; frame 4 is test index 0, so its sources are `renders/frame_4.png` (Flash3D), `0000.png` (Lyra, SHARP, AnySplat, DepthSplat, PF3plat), `000.png` (ViewCrafter), `000001.png` (LVSM) and `1_000004.png` (Ours).

All PNGs are copied byte-for-byte from the monorepo's `results/final/` cells (no crop, no overlay). Native = 640×360, except ViewCrafter (see below). 256² = 256×256.

| Folder | Source cell (monorepo `results/`) |
|---|---|
| `gt/` | `assets/data/canonical/re10k/01a5cc3805e94c21/images/000022.png` (the GT all native scores use) |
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

- **Mask coverage (frame 4):** the co-visibility mask covers 94% of the frame at native resolution. `ours/mask` is RGB and `flash3d/mask` is RGBA; all native masks agree with the canonical mask.
- **ViewCrafter** renders at its preset 1024×576, and its paper score uses a LANCZOS resize to 640×360. Downscale it before laying it over `gt/`.
- **DepthSplat** renders a slightly zoomed centre crop (its 448×768 run, upscaled to 640×360). The paper scores it against the full canonical GT anyway (so its numbers include that misregistration). `depthsplat/own-gt/` is DepthSplat's framing-matched GT, if you want a visually aligned overlay.
