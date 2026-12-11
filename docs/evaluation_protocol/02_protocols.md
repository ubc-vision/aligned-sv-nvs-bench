# 2. The reporting axes

This repository reports novel-view-synthesis numbers as a **four-axis
factorial** over `(method, mask, pose, resolution)`. Every paper /
rebuttal / ablation table cell must name its `(mask, pose, resolution)`
coordinates, and never compares cells across different coordinates as if
they were the same measurement. The per-step mechanics the cells share are
specified in [03_pipeline.md](03_pipeline.md); this document defines the
axes, says which cells are feasible per method, and shows how to produce
them from a single trained checkpoint.

---

## 2.1 The axes at a glance

### Mask axis — `unmasked` / `masked`
The co-visible mask $\Omega_\mathrm{c}$ governs the **whole pipeline**, not
just the final metric:

| Level | Step 2 (PnP matches) | Step 6 (TTO loss) | Step 7 (metric) | `metrics_unifi.py` |
|-------|----------------------|-------------------|-----------------|--------------------|
| `unmasked` | no $\Omega_\mathrm{c}$ filter | unmasked L1, full image | `Evaluator(crop_border=True)` (5 % crop) | *omit* `--use_eval_mask` |
| `masked` | filtered by $\Omega_\mathrm{c}$ before RANSAC | L1 over $\Omega_\mathrm{c}$ only | `MaskedEvaluator(crop_border=False)` | *set* `--use_eval_mask` |

### Pose axis — `init` / `+TTO` / `+PnP+TTO` / `GT`
How the target test pose $\mathbf{E}$ is obtained, as an increasing-refinement ladder plus a CogNVS-only `GT` column:

| Level | Target pose | `use_pnp_refinement` | `eval_pose_opt` |
|-------|-------------|----------------------|-----------------|
| `init` (reference only — not run) | dataset / closest-camera init $\mathbf{E}_0$, no refinement | `False` | `False` |
| `+TTO` | photometric $se(3)$ refinement of $\mathbf{E}_0$, no PnP | `False` | `True` |
| `+PnP+TTO` | masked PnP-RANSAC align → then TTO | `True` | `True` |
| `GT` | GT test pose fed directly (only applicable to CogNVS) | — | — |

**`init` is documented as a reference only.** It defines the unrefined
starting pose for the ladder but is **not run as an experiment** and is
**not reported** in tables, slides, or the paper. Only `+TTO`,
`+PnP+TTO`, and `GT` cells are produced.

`+PnP`-only (`use_pnp_refinement=True, eval_pose_opt=False`) is a valid
debug cell but not normally reported. Initializing or evaluating at the GT
*test* pose anywhere other than the `GT` column is **supervision leakage**
and is forbidden.

### Resolution axis — `preset` / `256²` / `native` (plus method-specific levels)
- `preset`: dataset-side preset — re10k 640×360, dtu 640×512,
  re10k-viewcrafter 960×540, tnt-viewcrafter 1024×576, dl3dv10 960×540.
  **Only `ours (GS)` supports this level**: baselines are
  feed-forward checkpoints locked to their training resolution and
  cannot render at an arbitrary dataset preset; only our per-scene GS
  optimization is resolution-flexible.
- `256²`: centre-square crop, all datasets (LVSM's native resolution).
- `native`: **method-native** — the resolution the method's checkpoint
  was trained at, applied uniformly across datasets. E.g. Flash3D
  256×384, DepthSplat base-arch 448×768, ViewCrafter 576×1024, LVSM
  256², CogNVS 480×720. For methods whose training resolution coincides
  with `preset` or `256²`, the `native` cell aliases that level rather
  than duplicating it.
- Additional method-specific levels exist where a single method exposes
  more than one checkpoint resolution. These are listed per method in § 2.2.1.

Like the other axes, resolution is reported independently: a feasible
`(mask, pose)` cell is produced at every resolution level the method
supports.

---

## 2.2 Feasibility grid

✓ = produce; ✗ = drop (footnote); △ = flagged best-effort substitute;
**ref** = reference column only (not run, not reported).

| Method | `init` | `+TTO` | `+PnP+TTO` | `GT` | `preset` | `256²` |
|--------|:---:|:---:|:---:|:---:|:---:|:---:|
| ours (GS) | ref | ✓ | ✓ | ✗ | ✓ | ✓ |
| flash3d | ref | ✓ | ✓ | ✗ | ✗ baseline-locked | ✗ fixed 256×384 |
| depthsplat | ref | ✓ | ✓ | ✗ | ✗ baseline-locked | ✓ |
| mvsplat ★ | ref | ✓ | ✓ | ✗ | ✗ baseline-locked | ✓ |
| lvsm | ref | ✓ | △ 2D-2D essential | ✗ | ✗ baseline-locked | ✓ |
| viewcrafter | ref | ✓ | ✓ | ✗ | ✗ baseline-locked | ✗ fixed 576×1024 |
| cognvs | ✗ | ✗ | ✗ no pose est. | ✓ | ✗ baseline-locked | ✗ |

★ **MVSplat TTO is non-conforming**: its +TTO numbers use a self-consistency loss on context views, not target-pose photometric. Not directly comparable to other +TTO/+PnP+TTO numbers.

**Flash3D has no 256² cell**: it is locked to its native 256×384 training
resolution for all datasets (aspect-distorting direct resize, not a
centre-square crop), so it cannot produce a comparable 256² square cell.

Both mask levels (`unmasked`/`masked`) are available for **every** method
wherever the pose cell is feasible: the co-visible / DTU masks are
dataset-side artifacts, not method outputs, so any saved render tree can be
scored either way (and, for methods that refine poses, masked vs unmasked
also re-runs Steps 2/6 — see § 2.3).

### 2.2.1 Per-method axis-option matrix

The same information, transposed: **one row per method, one column per
axis, each cell enumerating the options that method supports for that
axis.** The `method` axis is the row label itself; the remaining three
columns list the supported `mask` / `pose` / `resolution` levels.

| Method (`method` axis) | `mask` options | `pose` options | `resolution` options |
|------------------------|----------------|----------------|----------------------|
| ours (GS)    | `unmasked`, `masked` | `+TTO`, `+PnP+TTO` | `preset`, `256²`, `native` (=`preset`) |
| flash3d      | `unmasked`, `masked` | `+TTO`, `+PnP+TTO` | `256²`, `native` (256×384) ¹ |
| depthsplat   | `unmasked`, `masked` | `+TTO`, `+PnP+TTO` | `256²`, `native` (large-arch =`256²`; base-arch = 448×768) ² |
| mvsplat ★    | `unmasked`, `masked` | `+TTO` ★, `+PnP+TTO` ★ | `native` (=`256²`) |
| lvsm         | `unmasked`, `masked` | `+TTO`, `+PnP+TTO` △ | `native` (=`256²`) ³ |
| viewcrafter  | `unmasked`, `masked` | `+TTO`, `+PnP+TTO` | `native` (576×1024) only ⁴ |
| cognvs       | `unmasked`, `masked` | `GT` only ⁵ | `native` (480×720) only ⁶ |

★ MVSplat `+TTO` / `+PnP+TTO` use a non-conforming self-consistency loss on
context views (see § 2.5); not directly comparable to other methods' TTO.
△ LVSM `+PnP+TTO` is a best-effort 2D-2D essential-matrix substitute.

1. Flash3D's `native` is 256×384, an aspect-distorting direct resize (not
   a centre-square crop), used for every dataset.
2. DepthSplat ships two checkpoints. The large-arch checkpoint trains at
   256×256, so its `native` aliases `256²`. The base-arch (ViT-B)
   checkpoint `depthsplat-gs-base-re10kdl3dv-448x768-randview2-6-f8ddd845.pth`
   is fixed at 448×768 for every dataset; generated via
   `baselines/depthsplat/gen_jobs.sh --shape 448x768 --pose <p> --mask <m>`,
   which writes to `jobs/baselines/depthsplat/<mask>_<pose>_448_768/`.
   The wrapper auto-selects `experiment=custom_base` and the base-arch
   checkpoint whenever the requested shape is 448×768. `preset`/`256²`
   use the large-arch checkpoint via `experiment=custom` (the default).
3. LVSM's `native` is 256², so it has no separate `preset` cell.
4. ViewCrafter is fixed at 576×1024; the `256²` crop is infeasible.
5. CogNVS performs no pose estimation; only the `GT`-pose cell is feasible (only applicable to CogNVS).
6. CogNVS runs at its own fixed 480×720; neither `preset` nor `256²` applies.

The **`mask` axis is universal**: the co-visible / DTU masks are
dataset-side artifacts, so any method's saved renders can be scored both
`unmasked` and `masked` (toggle `--use_eval_mask`). Every method therefore
lists both mask options.

---

## 2.3 Why pose/mask cells need separate *runs*, not re-scorings

The mask and pose axes both change the *pose used to produce
`renders/<stem>.png`*, so they cannot be flipped post-hoc. $\Omega_\mathrm{c}$
is consumed at **three** places, two of which mutate the rendered pixels
before any metric:

1. **Step 2 — LightGlue correspondence filter.** Matches whose GT pixel
   falls outside $\Omega_\mathrm{c}$ are dropped *before* PnP. Toggling the
   mask changes the inlier set → PnP converges to a **different
   $\mathbf{E}_0$**.
2. **Step 6 — TTO photometric loss.** The $se(3)$ twist is fit against
   masked vs unmasked L1, driving the pose to a **different
   $\mathbf{E}^\star$**.
3. **Step 7 — metric.** The only post-hoc use — `metrics_unifi.py
   --use_eval_mask` toggles exactly this.

Likewise, moving along the pose axis (`init` → `+TTO` → `+PnP+TTO`) changes
$\mathbf{E}$ and hence the saved render. **Each saved `renders/` tree
belongs to exactly one `(mask, pose)` cell.** Re-scoring it as another cell
answers neither question.

> In short: the Step-7 metric is post-hoc; everything upstream (mask
> filtering, PnP, TTO) is not.

---

## 2.4 Shared-checkpoint workflow

Steps 1 and 3 are checkpoint-deterministic; only the per-test-frame
pose-refinement + metric block differs between cells. So all cells of one
method share **one trained checkpoint** — *train once, eval per cell*.

### Step A — train once (defaults emit the `(masked, +PnP+TTO)` cell)

```bash
cd method/gaussian_splats
python train.py \
    --data_dir <scene> \
    --result_dir ../../results/method/<exp>_masked_pnptto/<dataset>/<scene> \
    --max-steps 7000 --eval-steps 1750 3500 5250 7000 \
    --use_covisible_mask True \
    --use_pnp_refinement True \
    --eval_pose_opt True
```

The final checkpoint lives at `<result_dir>/ckpts/ckpt_7000_rank0.pt`.

### Step B — eval-only passes for the other cells

Pass `--ckpt <path>` to skip training and jump to the per-frame loop, and
point `--result_dir` at a *distinct* tree per cell so PNGs don't collide.
Example for the `(unmasked, +TTO)` cell:

```bash
python train.py \
    --data_dir <scene> \
    --result_dir ../../results/method/<exp>_unmasked_tto/<dataset>/<scene> \
    --ckpt ../../results/method/<exp>_masked_pnptto/<dataset>/<scene>/ckpts/ckpt_7000_rank0.pt \
    --use_covisible_mask False \
    --use_pnp_refinement False \
    --eval_pose_opt True
```

Set the two flags per the pose/mask tables in § 2.1 for each additional cell.

### Step C — score each tree post-hoc with the matching mask flag

`--use_eval_mask` is **cell-bound**, not a free knob: set it iff the cell's
mask axis is `masked`.

```bash
cd ../evaluation
# masked cell
python metrics_unifi.py \
    --base_path ../../results/method/<exp>_masked_pnptto/<dataset> \
    --use_eval_mask \
    --output_csv ../../results/method/<exp>_masked_pnptto/<dataset>/metrics_unifi.csv
# unmasked cell
python metrics_unifi.py \
    --base_path ../../results/method/<exp>_unmasked_tto/<dataset> \
    --output_csv ../../results/method/<exp>_unmasked_tto/<dataset>/metrics_unifi.csv
```

Cluster fan-out: `generate_all_datasets_sbatch.py` takes a preset JSON
under `method/examples/`. Author **one preset per cell** — e.g.
`unmasked_tto.json` / `masked_pnptto.json` — each with the flag combination
from § 2.1, and point `--result-base-dir` at a dedicated tree. Share one
training run by using `--ckpt` in the eval-only presets.

---

## 2.5 Config flag summary

All flags live in `method/gaussian_splats/config.py` (`Config` dataclass).
The axis-bound knobs are:

| Flag | Axis it realizes | Values |
|------|------------------|--------|
| `use_covisible_mask` | **mask** | `False` = unmasked, `True` = masked (Steps 2/6/7) |
| `use_pnp_refinement` | **pose** (PnP) | `False` / `True` (Step 4) |
| `eval_pose_opt` | **pose** (TTO) | `False` / `True` (Step 6) |
| `ckpt` | — | shared checkpoint path; skip training, eval only |

Within a cell, the remaining knobs keep their defaults. **TTO knobs are shared across Ours, Flash3D, NoPoSplat, and ViewCrafter** (TTO Standard v1 — see [03_pipeline.md §3.6](03_pipeline.md#36-step-6--test-time-optimization)):

| Flag (Ours) | Canonical value | Methods |
|-------------|-----------------|---------|
| `test_time_pose_opt_iter` | `100` | Ours / Flash3D `pose_align_steps` / NoPoSplat `--tto-steps` / ViewCrafter `tto_steps` |
| `eval_tto_lr` | `5e-3` (cosine → `1e-4`) | Ours / Flash3D `tto_lr` / NoPoSplat `--tto-lr` / ViewCrafter `tto_lr` |
| weight_decay | `1e-4` | all four methods |
| scheduler | `CosineAnnealingLR(T_max=100, eta_min=1e-4)` | all four methods |
| loss | masked L1 | all four methods (mask = all-ones for `unmasked` axis) |
| α-cull | **none** | all four methods — no alpha dependency |
| best-iterate | **required** | all four methods |

> **MVSplat TTO\*** — MVSplat's TTO (`src/scripts/eval_pnp_tto.py:tto_refine_poses`) optimises a *self-consistency* photometric loss on the **context** views, not the target-view pose. This is a fundamentally different objective and cannot be conformed to TTO Standard v1 without a full rewrite. MVSplat +TTO numbers are therefore **not directly comparable** to the standardised methods; they are marked with an asterisk (★) in all tables.

> **CogNVS** — gradient-free stochastic denoiser; TTO is inapplicable. May adopt a photometric re-scoring step in a future iteration; currently out of scope.

| Flag | Default | Used when |
|------|---------|-----------|
| `pnp_ransac_threshold` | `4.0` | any `+PnP` cell |
| `pnp_ransac_iterations` | `1000` | any `+PnP` cell |
| `pnp_ransac_confidence` | `0.99` | any `+PnP` cell |
| `pnp_min_inliers` | `6` | any `+PnP` cell |
| `lightglue_feature` | `"superpoint"` | any `+PnP` cell |
| `lightglue_max_keypoints` | `2048` | any `+PnP` cell |

### `metrics_unifi.py` flag

| Mask axis | `--use_eval_mask` | Evaluator |
|-----------|-------------------|-----------|
| `unmasked` | *omit* | `Evaluator(crop_border=True)` |
| `masked` | *set* | `MaskedEvaluator(crop_border=False)` |

---

## 2.6 Reporting convention

Every table row must be annotated with its `(mask, pose, resolution)`
coordinates. Two acceptable conventions:

- **Suffix convention** in the experiment name, using the literal
  `<mask>_<pose>_<h>_<w>` token emitted by every `gen_jobs.sh`. E.g.
  `<exp>_unmasked_tto_360_640`, `<exp>_masked_pnp_tto_540_960`,
  `<exp>_masked_pnp_tto_256_256`. Keeps `results/method/` self-describing
  and easy to group-by, and the shape is unambiguous per-row.
- **Explicit columns.** With `summarize_metrics.py`, add `mask`, `pose`,
  and `res` columns so cells stay distinct even when experiment names collide.

**Never** compare cells with different `(mask, pose, resolution)`
coordinates within the same table, A/B panel, or bar chart — the mask /
pose-refinement differential dwarfs any actual experimental variable. Hold
the cell fixed and vary only the method (or only the ablated factor).

---

## 2.7 Skip-condition matrix

| Condition | `unmasked` cells | `masked` cells |
|-----------|------------------|----------------|
| Co-visible mask PNG missing on disk | no-op (mask unused) | **fail loudly** — no masked signal; re-run data preprocessing |
| PnP fails (< `pnp_min_inliers` matches), in a `+PnP` cell | N/A (no PnP) | fall back to init pose, **skip TTO**, report unrefined |
| Mask has < 1 valid pixel | N/A | skip TTO; effectively drops the frame |
| DTU submission mask missing | drop frame (logged in `submission_mask_drop_log_step<S>.json`) | drop frame (intersect then drop) |

---

## 2.8 Commonly-reported cells

The cells most often quoted are the four `preset`/`256²` combinations of
the canonical pair:

| Mask | Pose | Resolution |
|------|------|------------|
| `unmasked` | `+TTO` | `preset` |
| `masked` | `+PnP+TTO` | `preset` |
| `unmasked` | `+TTO` | `256²` |
| `masked` | `+PnP+TTO` | `256²` |

Reporting the full grid additionally surfaces the single-axis cells —
`(masked, +TTO, preset)` (mask without PnP) and `(unmasked, +PnP+TTO,
preset)` (PnP without mask) — which isolate the *individual* contribution
of the mask and of PnP instead of changing both at once.

---

## 2.8a Protocol-name reference (documentation only)

`gen_jobs.sh` accepts only the orthogonal axis flags
`--mask {unmasked|masked} --pose {init|tto|pnp_tto|gt} --shape {native|HxW}`
and emits literal `<mask>_<pose>_<h>_<w>` directory tokens. The legacy
labels `_native`, `_256`, `_768`, `p1`, `p2` are **not** valid input to
any generator any more.

This table is the human-readable cross-reference for the most-quoted
shape-bucket protocols. Use it when speaking informally about a cell;
when filing a job or path, always use the literal token.

| Human label | Method-by-method literal token |
|-------------|--------------------------------|
| `masked_pnp_tto_native` | flash3d: `masked_pnp_tto_256_384` · viewcrafter: `masked_pnp_tto_576_1024` · cognvs: n/a (pose=gt only — see `masked_gt_480_720`) · mvsplat / lvsm / noposplat: `masked_pnp_tto_256_256` · depthsplat: `masked_pnp_tto_360_640` (re10k) / `masked_pnp_tto_512_640` (dtu) / `masked_pnp_tto_540_960` (others) · ours: `ours_masked_pnp_tto_<per-dataset native>` |
| `unmasked_tto_native`   | flash3d: `unmasked_tto_256_384` · viewcrafter: `unmasked_tto_576_1024` · mvsplat / lvsm / noposplat: `unmasked_tto_256_256` · depthsplat: `unmasked_tto_360_640` / `_512_640` / `_540_960` per dataset · ours: `ours_unmasked_tto_<per-dataset native>` |
| `masked_pnp_tto_256`    | depthsplat / mvsplat / lvsm / noposplat / ours: `masked_pnp_tto_256_256`. Flash3D is locked to 256×384 and has no comparable cell. ViewCrafter / CogNVS infeasible. |
| `unmasked_tto_256`      | depthsplat / mvsplat / lvsm / noposplat / ours: `unmasked_tto_256_256`. Flash3D infeasible. |
| `masked_gt_native`      | cognvs only: `masked_gt_480_720`. |
| `unmasked_gt_native`    | cognvs only: `unmasked_gt_480_720`. |
| `init_768` / `*_768`    | depthsplat only: `<mask>_<pose>_448_768` (`gen_jobs.sh --shape 448x768`; auto-selects base-arch ViT-B checkpoint). |

Per-baseline `native` resolutions (used for the literal `_h_w` suffix):

| Baseline | Native (h × w) | Per-dataset? |
|----------|----------------|--------------|
| flash3d  | 256 × 384      | no |
| viewcrafter | 576 × 1024  | no |
| cognvs   | 480 × 720      | no |
| mvsplat / lvsm / noposplat | 256 × 256 | no (table convention) |
| depthsplat | re10k 360×640, dtu 512×640, others 540×960 | yes |
| ours (GS)  | re10k 360×640, dtu 512×640, others 540×960 | yes |

---

## 2.9 Reference files

| Concern | File |
|---------|------|
| Per-step mathematical spec | [03_pipeline.md](03_pipeline.md) |
| Output layout every cell must emit | [04_output_standard.md](04_output_standard.md) |
| Aggregation + `metrics_unifi.py` recipe | [05_aggregation_and_tooling.md](05_aggregation_and_tooling.md) |
| Porting checklist | [06_porting_and_config.md](06_porting_and_config.md) |
| `unmasked`-cell evaluator | `method/gaussian_splats/evaluator.py::Evaluator` (`crop_border=True`) |
| `masked`-cell evaluator | `method/gaussian_splats/evaluator.py::MaskedEvaluator` (`crop_border=False`) |
| Checkpoint loading for eval-only | `method/gaussian_splats/train.py` — `--ckpt` in `config.py` |
| Post-hoc re-scorer | `evaluation/metrics_unifi.py` (`--use_eval_mask`) |
| Method-side pointer (kept for backlinks) | `method/gaussian_splats/docs/evaluation_protocols.md` |
