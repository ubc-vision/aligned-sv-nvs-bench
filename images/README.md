Put the paper figures here with these exact names (the same crops as the Aligned NVS design system's Figures group):

- fig1-err-conventional.jpg
- fig1-err-ours.jpg
- dtu-scan110-gt.jpg, dtu-scan110-flash3d-{tto,ours}.jpg, teaser-scan110-{tto,ours}-error.jpg (teaser: Flash3D TTO only vs. PnP + TTO, frame 32 of `dtu-scan110-flash3d/`; regenerate with `python3 images/dtu-scan110-flash3d/make_teaser.py`)
- re10k-01a5cc-input.jpg
- re10k-01a5cc-gt.jpg
- re10k-01a5cc-tto-only.jpg
- re10k-01a5cc-ours-protocol.jpg
- qual/re10k/*.jpg, qual/tnt/*.jpg: the qualitative viewer, baked from `re10k-01a5cc3805e94c21/` frame 13 and `tnt-Family_4/` frame 4. Each folder holds the ground truth, each method's TTO-only and our-protocol renders, and their error overlays (`*-err.jpg`, teaser style, one shared scale; pixels outside the co-visible mask uncoloured on the our-protocol side). Regenerate with that folder's `make_qual.py`. The flat qual/*.jpg are older single-scene bakes the page no longer uses.
- fig4-re10k-gt.jpg
- fig4-re10k-flash3d.jpg
- fig4-re10k-viewcrafter.jpg
- fig4-re10k-lyra.jpg
- fig4-re10k-sharp.jpg
- fig4-re10k-ours.jpg
- fig4-re10k-lvsm-256.jpg
- fig4-re10k-pf3plat-256.jpg
- fig4-re10k-ours-256.jpg
