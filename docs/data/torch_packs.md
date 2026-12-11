# RE10K and DTU `.torch` packs

`re10k` and `dtu` aren't read from image folders. Their raw inputs are `.torch` packs in the
pixelSplat chunk format, and stage 1 (`src/data/datasets/{re10k,dtu}/parse_json.py`) reads
them through `src/data/utils/torch_data_reader.py`. This page records where the packs come
from and how to rebuild them without our mirror (`scripts/download_raw.sh re10k dtu`).

**Status.** The sources below are traced from the scripts that built the packs. A rebuild
has **not** yet been checked against our `assets/raw/` copy. The other raw inputs are
byte-verified; these two are not.

## Format

Each pack directory is one flat folder:

```
assets/raw/<re10k|dtu>/
├── index.json        # {scene key: shard filename}
├── 000000.torch
└── ...
```

`TorchDataReader(data_dir)` looks up the scene key in `index.json`, `torch.load`s that
shard, and picks the entry whose `key` matches. Each shard is a `list` of per-scene dicts:

| Field | Type | Meaning |
|---|---|---|
| `key` | str | Scene key. RE10K: the 16-hex scene id. DTU: `scan<N>_train` |
| `url` | str | Source video URL (RE10K), empty (DTU) |
| `timestamps` | int64 `[N]` | Frame id of each list position |
| `cameras` | float32 `[N, 18]` | `fx fy cx cy` normalized by image size, two zeros, then the 3×4 world-to-camera matrix, row-major |
| `images` | list of uint8 tensors | Encoded image bytes, not decoded pixels. RE10K: JPEG. DTU: PNG |

## RE10K

**Source.** The pixelSplat preprocessed RealEstate10K test set ("Acquiring Datasets" in the
[pixelSplat README](https://github.com/dcharatan/pixelsplat#acquiring-datasets)). The full
preprocessed sets are at <http://schadenfreude.csail.mit.edu:8000/>, and
[`real_estate_10k_tools`](https://github.com/dcharatan/real_estate_10k_tools) holds the
scripts that made them. The chunks are about 100 MB each, named `%06d.torch`, under
`test/` with an `index.json`.

**What we did.** We ran no conversion. Stage 1 was first run directly on the full
pixelSplat `re10k/test/` directory. The release mirror keeps pixelSplat's full
`index.json` (7,286 test scenes), but only the 10 shards that hold the 10 scenes in
`assets/splits/re10k/`. No script for that subset was committed, but copying the shards
named in `index.json` reproduces it.

**Rebuild.** Download pixelSplat's preprocessed `re10k/test/`, then copy out the shards
the splits need:

```bash
python - <<'EOF'
import json, shutil
from pathlib import Path

src = Path("path/to/pixelsplat/re10k/test")
dst = Path("assets/raw/re10k")
dst.mkdir(parents=True, exist_ok=True)
index = json.loads((src / "index.json").read_text())
scenes = [p.stem for p in Path("assets/splits/re10k").glob("*.json")]
for shard in sorted({index[s] for s in scenes}):
    shutil.copy2(src / shard, dst / shard)
shutil.copy2(src / "index.json", dst / "index.json")
EOF
```

## DTU

**Source.** The preprocessed DTU training data from [MVSNet](https://github.com/YoYo000/MVSNet),
`dtu_training.rar` (Google Drive id `1eDjh-_bxKKnEuz5h-HXS7EDJn59clx6V`). This is the same
file that [MVSplat](https://github.com/donydchen/mvsplat#dtu-for-testing-only),
[MatchNeRF](https://github.com/donydchen/matchnerf) and
[MVSNeRF](https://github.com/apchenstu/mvsnerf) link to. Our pre-release data toolkit
downloaded it with `gdown`.

**Conversion.** MVSplat's
[`src/scripts/convert_dtu.py`](https://github.com/donydchen/mvsplat/blob/main/src/scripts/convert_dtu.py).
We know of no modified copy. From the unpacked archive it reads:

- `Rectified/scan<N>_train/rect_{001..049}_3_r5000.png`: 49 views at lighting index 3, stored
  as PNG bytes. `timestamps` are `0..48`.
- `Cameras/train/{00000000..00000048}_cam.txt`: the intrinsics are scaled ×4. The camera
  files are written for images downsampled 4×, and the ×4 brings them to the 640×512 images.
  Translations are scaled by 1/200.

It writes 16 scenes in about 100 MB chunks, `scan1_train` plus our 15 test scans (MatchNeRF's
`val_all.txt` list), to `<output_dir>/test/` with an `index.json`. That `test/` folder is
`assets/raw/dtu/`. `scan1` is in the pack but in no split.

**Rebuild.**

```bash
pip install gdown
```

```bash
gdown 1eDjh-_bxKKnEuz5h-HXS7EDJn59clx6V -O dtu_training.rar
```

```bash
unrar x dtu_training.rar
```

Then, from a checkout of MVSplat, with `--input_dir` set to the unpacked folder that contains
`Cameras/` and `Rectified/`:

```bash
python src/scripts/convert_dtu.py --input_dir path/to/dtu_training --output_dir datasets/dtu
```

Copy the contents of `datasets/dtu/test/` (the shards and `index.json`) into `assets/raw/dtu/`.

## Checking a rebuild against the mirror

`torch.save` output isn't guaranteed to be byte-stable across PyTorch versions, and DTU
shard boundaries come from a size estimate. Compare decoded content per scene, not shard
hashes:

```python
import json
import torch
from pathlib import Path

def load(root, key):
    root = Path(root)
    shard = json.loads((root / "index.json").read_text())[key]
    return next(s for s in torch.load(root / shard) if s["key"] == key)

a, b = load("assets/raw/dtu", "scan8_train"), load("rebuilt/dtu", "scan8_train")
assert torch.equal(a["timestamps"], b["timestamps"])
assert torch.equal(a["cameras"], b["cameras"])
assert all(torch.equal(x, y) for x, y in zip(a["images"], b["images"], strict=True))
```

Run this for every scene in `assets/splits/<dataset>/`. A match on the encoded image bytes
and camera tensors means stage 1 sees identical input.
