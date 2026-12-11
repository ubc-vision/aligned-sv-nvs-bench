# Flash3D renders — DTU scan110 (paper Fig. 1 scene)

The golden meditating frog statue, native 640×512. Reference (input) view is frame 25. Only test frame 32, the one the teaser shows, is kept here (`frame_32.png`); the other 24 held-out test frames are in the monorepo source cells below. `make_teaser.py` bakes the teaser JPEGs from it.

| Dir | Contents | Source cell (monorepo `results/final/flash3d/`) | Scene PSNR (all 25 frames) |
|---|---|---|---|
| `tto-only/` | Flash3D render, conventional test-time optimization | `unmasked_tto_native/dtu/scan110/renders` | 15.29 (unmasked) |
| `ours-protocol/` | Flash3D render, our protocol (masked PnP + TTO) | `masked_pnp_tto_native/dtu/scan110/renders` | 17.62 (masked) |
| `gt/` | Ground-truth test views | `masked_pnp_tto_native/dtu/scan110/gt` | — |

The scene PSNRs come from `metrics_unifi.py` (`metrics_unifi_canonical.csv` and `metrics_unifi_canonical_masked.csv`).
