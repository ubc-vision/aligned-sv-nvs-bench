# DTU object masks (`idrmasks`)

Masked metrics on DTU are computed only over the object foreground, using the
official DTU evaluation masks released with
[RegNeRF](https://github.com/google-research/google-research/tree/master/regnerf)
(object masks from IDR/DVR, plus masks RegNeRF made for the remaining test scans).

1. Download `submission_data.zip` from
   [Google Drive](https://drive.google.com/file/d/1Yt5T3LJ9DZDiHbtd9PDFNHqJAd7wt-_E/view?usp=sharing),
   either in a browser or with `gdown`:

   ```bash
   pip install gdown
   ```

   ```bash
   gdown 1Yt5T3LJ9DZDiHbtd9PDFNHqJAd7wt-_E -O submission_data.zip
   ```

2. Unzip it:

   ```bash
   unzip submission_data.zip
   ```

   You should get this layout:

   ```
   submission_data/
   └── idrmasks/
       └── scan<N>/
           ├── <view:03d>.png        # flat layout (binary RGB), or
           └── mask/<view:03d>.png   # nested layout (anti-aliased grayscale)
       └── ...
   ```

   The view index is the 0-based DTU image index, zero-padded to 3 digits
   (`000.png`, `001.png`, ...). Some scans store masks directly under
   `scan<N>/` and others under `scan<N>/mask/`, so loaders should check both.

3. Point the code at the masks. You can pass either `submission_data/` or
   `submission_data/idrmasks/`.

**Mask convention.** 1 = include (white, object foreground), 0 = exclude
(black, background). Masks are binarized with `> 127`. The full-resolution
(1600×1200) masks are center-cropped to 1280×1024, then resized to the render
resolution with nearest-neighbor interpolation. When a test view has no
submission mask, that frame is dropped, not scored as zero. In the masked
setting, the DTU mask is intersected with the co-visibility mask.
