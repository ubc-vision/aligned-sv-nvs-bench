# Data tree filename & path conventions

Reference for the on-disk layout of the evaluation trees that `build_canonical.py`
writes under `assets/data/`, and the per-dataset filename conventions that any tool
reading them must handle. Nearly every reader bug we hit came from the same mistake:
**assuming a uniform filename when the convention is actually per-dataset.**

## Trees

`canonical_square` is the 256×256 square rebuild (`build_canonical.py --square`);
`canonical` is native resolution.

```
assets/data/
  canonical(_square)/<dataset>/<scene>/   images/ masks/ dust3r_depths/ sparse/ train.png train_test_split.json
```

Datasets: `re10k`, `re10k-viewcrafter`, `tnt-viewcrafter`, `dl3dv10`, `dtu`.

## Filename conventions

Most paths are uniform across datasets. **Only the canonical image/depth stem
varies**, across four schemes. Anything indexed by frame-id must not assume a fixed
zero-pad width.

| Artifact | Path | Convention | Uniform? |
|---|---|---|---|
| canonical image | `images/` | re10k, dtu → `{id:06d}.png`<br>tnt-viewcrafter → `{id:04d}.png`<br>dl3dv10 → `frame_{id:05d}.png`<br>re10k-viewcrafter → `frame_{id}.png` (**unpadded**) | **No — 4 schemes** |
| canonical depth | `dust3r_depths/images/` | same stem as the image, `.npy` | **No — same 4** |
| canonical mask | `masks/` | `{id:06d}_mask.png` | Yes (always 6-digit) |
| train view | scene root | `train.png`; the frame id is `train_test_split.json["train_ids"][0]` | Yes |

**Robust pattern:** resolve canonical image *and* depth by matching the trailing
integer of the stem, not by formatting `{id:06d}`:

```python
def find_by_id(directory, frame_id, ext):
    for p in sorted(Path(directory).glob(f"*.{ext}")):
        digits = "".join(c for c in p.stem if c.isdigit())
        if digits and int(digits) == frame_id:
            return p
    return None
```

Common traps:

- The canonical depth shares the image stem, and the train frame is not frame 0, so
  `000000.npy` is usually the wrong file. Look it up with `find_by_id` on the split's
  `train_id`.
- Frame ids are not list positions. dl3dv10 ids go well past the number of images
  (train 249, test ≤ 409, with about 43 images), so a dict keyed by frame id must be
  tested with `frame_id in d`, never `frame_id < len(d)`.

## Two id spaces: `assets/splits` vs the canonical tree (tnt-viewcrafter)

Each canonical scene has its own `train_test_split.json`. Its ids equal the image,
depth and mask filename ids on all 67 scenes. `assets/splits/<dataset>/<scene>.json`
uses the same ids on every dataset **except tnt-viewcrafter**:

| | train | test | first test image | first test mask |
|---|---|---|---|---|
| `assets/splits/tnt-viewcrafter/*.json` | `[0]` | `[1, …, n-1]` | — | — |
| `canonical/tnt-viewcrafter/<scene>/train_test_split.json` | `[1]` | `[2, …, n]` | `0002.png` | `000002_mask.png` |

The tnt split ids are 0-based positions in the raw `transforms.json` frame list, whose
files are `0001.png…`. `src/data/datasets/tnt/parse_dir.py` adds 1 before it copies
images, computes masks and writes the canonical `train_test_split.json`, so the
canonical tree is correct. `train.png` is byte-identical to `0001.png`.

**Rule:** to find a canonical file for a frame id, take the id from the canonical
scene's `train_test_split.json`, not from `assets/splits`. Formatting an
`assets/splits` id into a canonical name (`f"{tid:06d}_mask.png"`) is off by one on
tnt-viewcrafter. It does not fail: the first test frame has no file (`000001_mask.png`
does not exist), and every other frame gets the mask of the frame before it.

Readers that hit this:

| Reader | Effect on tnt-viewcrafter |
|---|---|
| Research-code `metrics_unifi.py --canonical_gt_dir` | GT images were right (matched by rank), masks were shifted; first test frame skipped |
| Research-code depthsplat / mvsplat `_save_canonical_mask`, lvsm `_canonical_mask_path` | saved `mask/` shifted by one; first frame falls back to an all-ones mask |
| `src/eval/metrics_unifi.py` (this repo) | correct: reads the canonical `train_test_split.json` and matches trailing integers |

Results that save per-target outputs by position rather than frame id need the same
care: a 0-based position `k` in tnt-viewcrafter `test_ids` is canonical stem `k + 2`.
Match outputs by the GT image they saved, not by an assumed offset.

## Near-white masks are real

`canonical mask` for re10k/vc/tnt is legitimately ~255 (mask convention `1 = include`); confirm by pixel
mean, not by eye.
