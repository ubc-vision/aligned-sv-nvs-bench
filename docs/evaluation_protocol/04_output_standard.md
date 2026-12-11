# 3. Output file standard

This section is **normative** — any ported method must satisfy the MUST-level requirements to be considered protocol-compliant. Downstream tooling (`metrics_unifi.py`, `parse_result.py`, `compare_ab.py`, slide generators, paper tables) is written against this exact layout.

Key words: **MUST**, **MUST NOT**, **SHOULD**, **MAY** (RFC 2119-style).

### 3.1 Root path convention

A "run" is uniquely identified by the 4-tuple `(method_or_baseline, experiment, dataset, scene)`.

**MUST.** Results are written to the **repo top level** under:

```
<repo_root>/results/<kind>/<experiment>/<dataset>/<scene>/
   where <kind> ∈ { method, baselines/<name> }
```

**MUST NOT.** Never write results under `method/results/`, `method/gaussian_splats/results/`, or `baselines/<name>/results/`.

**Resolved examples:**

| Context | Relative path from cwd | Absolute result root |
|---------|-----------------------|----------------------|
| Our method, run from `method/gaussian_splats/` | `../../results/method/<exp>/<dataset>/<scene>/` | `<repo>/results/method/<exp>/<dataset>/<scene>/` |
| Baseline `cognvs`, run from `baselines/cognvs/` | `../../results/baselines/cognvs/<exp>/<dataset>/<scene>/` | `<repo>/results/baselines/cognvs/<exp>/<dataset>/<scene>/` |

**SHOULD.** `<experiment>` is a short, kebab-case or snake_case identifier that encodes the ablation factors, e.g. `init_all_rgb_real_geom_frozen` (factor-parseable by `parse_result.parse_exp_name_factors`) or `pnpmask_tto100` (free-form).

**Dataset names are canonical:**

```
re10k, dtu, dl3dv10, tnt-viewcrafter, re10k-viewcrafter
```

Use these exact spellings. `<scene>` is the scene's canonical id (RE10k hash, DTU `scan<N>`, etc.) — match the source dataset directory name verbatim.

### 3.2 Directory layout per scene

Normative tree under one scene root:

```
<scene>/                                               # run root
├── cfg.yml (or equivalent)        (MUST) resolved config snapshot — see §3.6
├── run.sh                         (SHOULD) exact CLI used
├── stats/                         (MAY)
│   ├── test_step<S>.json          (MAY)  inline eval stats at step S — convenience snapshot written by train.py; NOT consumed by metrics_unifi.py
│   ├── train_step<S>_rank<R>.json (MAY)  per-rank training losses
│   └── novel_views_step<S>.json   (MAY)  metadata for novel-view renders
├── tb/events.out.tfevents.*       (SHOULD) TensorBoard scalars
├── ckpts/                         (MAY for T1; MUST for T2) non-empty when claiming T2 — all serialized state needed to reproduce the run (any format: tensors, a sole `*.ply`, shards, etc.)
├── ply/                           (MAY)     extra Gaussian / point-cloud export path when tools or habit use it; may mirror or symlink files also under `ckpts/`
├── test/
│   └── ours_<S>/                  (MUST)   one subdir per eval step S
│       ├── gt/<name>.png          (MUST)   ground-truth frames
│       ├── renders/<name>.png     (MUST)   predicted frames
│       ├── mask/<name>.png        (MUST when use_covisible_mask=True)
│       ├── masked_render_vs_gt/<name>.png   (MAY) side-by-side debug
│       └── renders_vis/<name>.png (MAY, when cfg.depth_loss) GT | Render | Depth strip
├── submission_mask_drop_log_step<S>.json  (MUST for DTU) dropped-views log
└── debug/pnp_matches/<S>/<i>_<name>_comparison.png  (MAY, when cfg.debug)
```

**Legend.**
- **MUST** — required; omission makes the run non-compliant. Downstream tools will raise.
- **SHOULD** — strongly recommended; tools may degrade gracefully.
- **MAY** — optional quality-of-life.
- **MUST for T2** — required for runs that claim tier **T2 — Full** (§3.8); lower tiers may omit.

**Reproducibility (T2).** Tier T2 **MUST** include a **non-empty `ckpts/`** directory: that is the single canonical place for every file needed to reload or replay the trained representation (optimizer state optional unless your method requires it). Formats are method-specific — a pipeline whose only reloadable artifact is a point cloud still stores it **under `ckpts/`** (naming is up to the method). **`ply/`** remains optional: use it when you want a separate export path or compatibility with code that reads `result_dir/ply/`, and symlink or duplicate into `ckpts/` if needed so `ckpts/` stays authoritative. If something truly cannot live under `ckpts/`, document an absolute or scene-relative path in the resolved config (§3.6) **and** add a symlink or small manifest under `ckpts/` pointing to it, so there is still one obvious entry point.

**MUST NOT.** Do not add extra top-level directories next to `gt/`, `renders/`, `mask/` unless they are namespaced with a clear prefix (e.g. `debug_*`). Downstream glob-based tools assume unknown directories are not frame collections.

### 3.3 File naming rules

Per-frame files across `gt/`, `renders/`, and `mask/` MUST share the **same base filename** so that set-intersection matches them 1:1.

**MUST.**
- `gt/<name>.<ext>`, `renders/<name>.<ext>`, `mask/<name>.<ext>` use identical `<name>` and identical `<ext>`.
- `<name>` is the **test image name from the source dataset** (e.g. `1_000004.png` for sv-nvs-style COLMAP frames) — never a remapped integer index.
- `<ext>` is `.png` (preferred) or `.jpg` / `.jpeg`.

**MUST NOT.**
- Do not strip the extension from mask filenames. `mask/1_000004.png` — not `mask/1_000004_mask.png`, not `mask/1_000004`.

  > **Exception.** The *source* co-visible masks shipped with the dataset under `<scene>/test_covisible/` use the `<stem>_mask.png` suffix (e.g. `1_000004_mask.png`). When copying/symlinking into `test/ours_<S>/mask/`, **rename** to match the image filename — that is what `metrics_unifi.py` and `compare_ab.py` pair against `gt/`.

- Do not include the step number, rank, or scene name in per-frame filenames. Those go in the directory path.

**SHOULD.** Sort-order of filenames should match the dataset's natural visit order (COLMAP `images.txt` order for sv-nvs). This is what TB scalars and debug grids assume.

**Eval-step directory naming.** `test/ours_<S>/` uses `<S>` = the integer training step after which this eval was run, zero-padded to 4 digits where `cfg.eval_steps` places it (e.g. `ours_1000`, `ours_7000`). Multiple step directories MAY coexist; downstream tools pick the **latest step per scene** by default.

### 3.4 Image format spec (`gt/`, `renders/`, `mask/`)

| Property | `gt/`, `renders/` | `mask/` |
|----------|-------------------|---------|
| Encoding | 8-bit PNG (preferred) or 8-bit JPEG | 8-bit PNG only |
| Channels | 3 (RGB) | 1 (grayscale) or 3 (grayscale-replicated) |
| Colour space | sRGB, unlinearized | n/a |
| Bit depth | 8 bits per channel | 8 bits, binary `{0, 255}` |
| Resolution | **identical** across `gt/`, `renders/`, `mask/` for the same frame | **identical** to the matching `gt/`/`renders/` frame |
| Alpha channel | MUST NOT be present in `renders/` (save RGB only) | n/a |
| Pixel value range | `[0, 255]` | `{0, 255}` only — no soft masks |

**MUST.**
- `gt/` contains the **post-resize GT** — the exact pixels that the evaluator compared against. If `train.py` resized the source to `640×360`, `gt/` contains the `640×360` image, not the original.
- `renders/` resolution matches `gt/` exactly (no padding, no cropping). Same orientation, same channel order.
- `mask/` is interpreted with the threshold `px > 0.5 · 255` (i.e. `>127`) → `True`. Downstream code uses `np.array(...).convert("L") > 0` or `> 0.5`.
- Mask convention (see `02_protocols.md`): `255 = include` (co-visible/foreground), `0 = exclude`. Inverted masks are a silent error.

**MUST NOT.**
- Store masks as `.npy` or `.pkl` — tools only read PNG.
- Save 16-bit PNGs or HDR EXRs in `renders/` — the protocol scores 8-bit quantized outputs so that numbers are comparable to baselines that publish PNGs.
- Save `renders/` with transparency.

**SHOULD.**
- Save `gt/` from the *exact* tensor that fed the evaluator (`torchvision.utils.save_image(pixels, ...)`) to guarantee round-trip equivalence.
- For sanity, embed a checksum of `gt/` into the resolved config (`gt_sha256: <hex>`) so cross-method `gt/` drift can be detected automatically. (MAY.)

### 3.5 `stats/test_step<S>.json` schema (optional)

`stats/test_step<S>.json` is an **optional convenience artifact** written inline by `train.py` at end-of-eval. It is **not consumed by `metrics_unifi.py`** — the publication-grade scorer re-derives all metrics from the `gt/` + `pred/` + `mask/` PNG triplets (§3.7) and emits its own CSV. If your training script does not have a natural place to emit inline metrics, you may skip this file entirely; porters running only `metrics_unifi.py` do not need it. When emitted (recommended for debugging and for the legacy `parse_result.py --mode metrics/nested/export` fast-path), the file MUST follow the schema below.

A single JSON object with one key per metric plus bookkeeping fields. Example:

```json
{
  "psnr": 21.3456789,
  "ssim": 0.7898765,
  "lpips": 0.1234567,
  "ellipse_time": 0.0456,
  "num_GS": 198234
}
```

**MUST (when the file is emitted).**
- Exactly these keys at the top level: `psnr`, `ssim`, `lpips`.
- All metric values are **floats**, computed under the masking / cropping rules of `MaskedEvaluator(crop_border=False)` (Step 7).
- Values are averaged **over all test frames within this scene**. No cross-scene aggregation at this level — the scene-balanced roll-up is done later by `metrics_unifi.py` / `parse_result.py`.

**SHOULD.**
- `ellipse_time`: average seconds per test frame (end-to-end rendering + TTO + metric), as a float.
- `num_GS`: integer Gaussian count at eval time. For non-3DGS methods, set to the analogous model-size scalar (e.g. voxel count, token count) or `0`.

**MUST NOT.**
- Include per-frame lists in this file — per-frame scoring is re-derivable from `test/ours_<S>/{gt,renders,mask}/` by `metrics_unifi.py`.
- Store NaN / Inf. If a metric is undefined (e.g. all-zero mask), drop the frame from the aggregation rather than recording NaN.

**Additional files (informational):**

- `stats/train_step<S>_rank<R>.json` — per-rank training losses, free-form.
- `stats/novel_views_step<S>.json` — pose/frame metadata for free-trajectory renders; MUST NOT contain metric fields.

### 3.6 Resolved config and `run.sh`

**MUST.** The scene root includes **a** **resolved** config snapshot (post-CLI merge): the effective settings the run actually used, in **YAML or JSON**. Do not bury the only copy under a subdirectory (e.g. put a root-level file or symlink so tools can find it next to `stats/`).

**SHOULD.** Name it `cfg.yml` — this is what `method/gaussian_splats/train.py` writes and what most docs assume. Acceptable equivalents include `config_resolved.json` (used by some `parse_result.py` export paths), another `*.yml` / `*.yaml`, or a single merged JSON dump, as long as every flag referenced in the [Configuration cheat-sheet](06_porting_and_config.md) appears with its effective value.

**SHOULD.** `run.sh` is the single command line that produced the run, quoted verbatim, with a leading `#!/bin/bash` shebang. A porter may instead embed the command into the resolved config under a top-level `run_cmd:` key.

### 3.7 Compatibility note: `renders/` vs `pred/`

`method/gaussian_splats/train.py` writes renders to `test/ours_<S>/renders/<name>.png`. However, `evaluation/metrics_unifi.py` expects the directory to be called **`pred/`**:

```
<base_path>/
    <scene>/
        gt/
        pred/       ← metrics_unifi.py, NOT "renders/"
        mask/       ← optional
```

**Standard resolution:** `renders/` is canonical for the training-time layout (Step 7). Before invoking `metrics_unifi.py`, porters create a parallel "scored layout" alongside the run:

| Training layout (written by `train.py`) | metrics_unifi layout (consumed by `metrics_unifi.py`) |
|------------------------------------------|-------------------------------------------------------|
| `test/ours_<S>/gt/<name>.png`            | `<scene>/gt/<name>.png`                               |
| `test/ours_<S>/renders/<name>.png`       | `<scene>/pred/<name>.png`                             |
| `test/ours_<S>/mask/<name>.png`          | `<scene>/mask/<name>.png`                             |

**MUST.** The scored layout is created by **symlink** (never copy) to avoid duplicating ~GB of PNGs per experiment:

```bash
# From <repo_root>/results/method/<exp>/<dataset>/:
for scene in */; do
  S=$(ls "$scene/test/" | grep '^ours_' | sort -V | tail -1 | sed 's/ours_//')
  ln -sfn "test/ours_$S/gt"      "$scene/gt"
  ln -sfn "test/ours_$S/renders" "$scene/pred"
  ln -sfn "test/ours_$S/mask"    "$scene/mask"
done
```

**MAY.** A method's training script may write `pred/` directly at the scene root, skipping `test/ours_<S>/`. In that case, it MUST still record the step `S` in the directory path (via the `test/ours_<S>/` mirror, or by encoding `<S>` into the resolved config) and SHOULD still write the `test/ours_<S>/` tree so that per-step history is preserved.

### 3.8 Compliance tiers and validation

Two tiers a run can claim. T2 is a superset of T1.

| Tier | Required artifacts | Downstream capability unlocked |
|------|--------------------|-------------------------------|
| **T1 — Re-scorable** | Resolved config (§3.6; e.g. `cfg.yml`, `config_resolved.json`) + `test/ours_<S>/{gt,renders,mask}/<name>.png` for all test frames | `metrics_unifi.py --use_eval_mask` re-scoring + `compare_ab.py` + (when `stats/test_step<S>.json` is also present) the legacy `parse_result.py --mode metrics/nested/export` fast-path |
| **T2 — Full** | T1 + `run.sh` + `tb/` + non-empty `ckpts/` (§3.2 legend) + (DTU) `submission_mask_drop_log_step<S>.json` | T1 + `parse_result.py --mode plot` + reproducibility from saved state |

T1 is the **protocol-compliant minimum**: published numbers come from `metrics_unifi.py` (see [Aggregation](05_aggregation_and_tooling.md)), which requires the PNG triplets but does not read `stats/`. Runs that only emit `stats/test_step<S>.json` without the PNG triplets are **not protocol-compliant** and cannot be quoted in the paper — `metrics_unifi.py` has nothing to re-score.

**Validation one-liner.** Run this from `<repo_root>/results/<kind>/<exp>/<dataset>/<scene>/` to check T1:

```bash
test -f cfg.yml -o -f config_resolved.json -o -f config.yaml -o -f config.yml && \
S=$(ls test/ | grep '^ours_' | sort -V | tail -1 | sed 's/ours_//') && \
test -d "test/ours_$S/gt" -a -d "test/ours_$S/renders" -a -d "test/ours_$S/mask" && \
diff <(ls "test/ours_$S/gt")      <(ls "test/ours_$S/renders") && \
diff <(ls "test/ours_$S/renders") <(ls "test/ours_$S/mask")    && \
echo "T1 compliant"
```

The two `diff`s enforce the §3.3 naming rule (identical filename sets across `gt/`, `renders/`, `mask/`).
