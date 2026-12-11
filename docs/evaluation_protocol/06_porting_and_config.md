# 5. Porting checklist

One-page condensed checklist for a new method or baseline. **All** items must be satisfied for the port to be considered protocol-compliant.

**Infrastructure.**
- [ ] `install lightglue`, `opencv-python`, `torchmetrics`, `lpips` in the method's environment.
- [ ] Outputs go to `<repo_root>/results/<method-or-baseline>/<exp>/<dataset>/<scene>/` — never under `method/results/` or `baselines/<name>/results/`.

**Step 1 — Initial render.**
- [ ] `PoseManager` (or equivalent) maintains `camera_id → pose` in the scene's coordinate frame.
- [ ] Test frames visited in spatial-traversal order (closest-first).

**Step 2 — 2D-2D matching.**
- [ ] LightGlue with SuperPoint, `max_keypoints=2048`.
- [ ] Mask-based correspondence filter applied before returning matches.

**Step 3 — 2D-3D lifting.**
- [ ] Position-map rasterization (or representation-specific equivalent) in **world frame**.
- [ ] Zero-valued positions treated as invalid and dropped.

**Step 4 — PnP.**
- [ ] `cv2.solvePnPRansac` with `pnp_ransac_threshold=4.0`, `iterations=1000`, `confidence=0.99`.
- [ ] Convert world→cam to cam→world before caching.
- [ ] `pnp_min_inliers=6`; fewer → fall back to dataset pose, skip TTO.

**Step 5 — Co-visible mask.**
- [ ] Load from `<scene>/test_covisible/<stem>_mask.png`, nearest-neighbour resize.
- [ ] `1 = include`, `0 = exclude`.
- [ ] Same mask used in Steps 2, 6, 7.
- [ ] DTU: intersect with submission mask; drop (don't zero-score) missing frames.

**Step 6 — TTO (TTO Standard v1 conformance checklist).**

All methods must conform to the TTO Standard v1 (see [03_pipeline.md §3.6](03_pipeline.md#36-step-6--test-time-optimization)). Tick every box before declaring the port done.

*Optimizer & schedule*
- [ ] `torch.optim.Adam([delta_params], lr=5e-3, weight_decay=1e-4)` — single param group, no rot/trans split.
- [ ] `CosineAnnealingLR(optimizer, T_max=100, eta_min=1e-4)`.
- [ ] `scheduler.step()` called **after** `optimizer.step()` each iteration.

*Iterations*
- [ ] Exactly **100** iterations. No early stopping, no twist-norm termination criterion (numerical clamps in the update function are fine).

*Loss*
- [ ] **Masked L1**: `(F.l1_loss(pred, gt, reduction='none') * mask).sum() / mask.sum().clamp(min=1)`.
- [ ] `mask` is the co-visible mask (or all-ones for the `unmasked` axis). The mask is **not** derived from renderer alpha — no `alpha < 1e-3` GT-pixel zeroing.
- [ ] Loss is computed per-pixel (not per-channel-mean first) and then spatially aggregated by the mask formula above.

*Init & pose update*
- [ ] Delta zero-initialised — iteration 0 renders the exact init pose `E_0`.
- [ ] Native pose update preserved (Ours: 6-D right-mul on c2w; Flash3D/NoPoSplat/ViewCrafter: se(3) exp left-mul on w2c). Do **not** change the update to match another method.
- [ ] Scene parameters (Gaussian means, quats, scales, colors, etc.) frozen — only the pose delta is learnable.

*Best-iterate*
- [ ] Track lowest loss over all 100 iters; restore the best-loss delta at the end (not the final iterate).

*Skip conditions*
- [ ] TTO is skipped (fall back to `E_0`) when: (a) TTO disabled by flag; (b) PnP failed and `E_0` is unavailable; (c) `mask.sum() < 1`.

*Init contract*
- [ ] `E_0` is always an **input argument** — TTO never calls PnP internally. PnP output is wired in by the caller before invoking the TTO loop.

**Step 7 — Metrics.**
- [ ] `MaskedEvaluator(crop_border=False)`; PSNR via explicit formula, SSIM via `return_full_image=True` + masked mean, LPIPS via `spatial=True` + masked mean.
- [ ] PNGs saved to `test/ours_<S>/{gt,renders,mask}/` following the [Output file standard](04_output_standard.md).

**Output file standard.**
- [ ] Result root obeys `<repo_root>/results/<kind>/<exp>/<dataset>/<scene>/` ([§ 3.1](04_output_standard.md#31-root-path-convention)).
- [ ] MUST-level directory layout present (resolved config per [§ 3.6](04_output_standard.md#36-resolved-config-and-runsh), e.g. `cfg.yml`; plus `test/ours_<S>/{gt,renders,mask}/`) — [§ 3.2](04_output_standard.md#32-directory-layout-per-scene).
- [ ] Filenames identical across `gt/`, `renders/`, `mask/`; source `<stem>_mask.png` renamed to `<stem>.png` ([§ 3.3](04_output_standard.md#33-file-naming-rules)).
- [ ] 8-bit PNG, RGB, no alpha; mask is binary `{0, 255}` with `255 = include` ([§ 3.4](04_output_standard.md#34-image-format-spec-gt-renders-mask)).
- [ ] *(Optional — for the `parse_result.py` fast-path only; not required for `metrics_unifi.py`.)* If `stats/test_step<S>.json` is emitted, keys are `psnr, ssim, lpips [+ ellipse_time, num_GS]`; no NaN/Inf ([§ 3.5](04_output_standard.md#35-statsteststepsjson-schema-optional)).
- [ ] Symlinks `gt/`, `pred/`, `mask/` at scene root for `metrics_unifi.py` consumption ([§ 3.7](04_output_standard.md#37-compatibility-note-renders-vs-pred)).
- [ ] Run the validation one-liner ([§ 3.8](04_output_standard.md#38-compliance-tiers-and-validation)) → "T1 compliant" before declaring the port done.

**Aggregation.**
- [ ] Paper-quoted numbers come from `metrics_unifi.py` (scene-balanced macro average), *not* from `stats/test_step<S>.json`.
- [ ] Use `metrics_unifi.py --use_eval_mask` **iff** the cell's mask axis is **`masked`**; omit the flag for `unmasked` cells.

**Factorial reporting (required for every new method / baseline).**
- [ ] Produce an output tree for **every `(mask, pose, resolution)` cell the method can structurally run** (see the feasibility grid in [02_protocols.md § 2.2](02_protocols.md#22-feasibility-grid)); drop infeasible cells (footnote) or fill with a flagged best-effort substitute. At minimum produce the canonical pair `(unmasked, +TTO, preset)` and `(masked, +PnP+TTO, preset)`.
- [ ] All cells may share a single trained checkpoint via `--ckpt`; only the per-test-frame eval loop is re-run. See [02_protocols.md § 2.4](02_protocols.md#24-shared-checkpoint-workflow).
- [ ] Annotate every reported number with its `(mask, pose, resolution)` coordinates (suffix in experiment name *or* explicit `mask`/`pose`/`res` columns).
- [ ] Never compare cells with different coordinates in a single row / panel.

**Verification.**
- [ ] Run `metrics_unifi.py` on the saved PNGs and inspect the CSV: per-scene `psnr / ssim / lpips` are finite, all test frames are present, and the scene-balanced overall row matches expectations. (If `stats/test_step<S>.json` is also emitted, it should agree with `metrics_unifi.py` up to the scene-balanced aggregation difference.)
- [ ] Sanity-check one scene's `debug/pnp_matches/<S>/` panel if available.

---

# 6. Configuration cheat-sheet

All flags live in `method/gaussian_splats/config.py` (`Config` dataclass).

```yaml
# --- Co-visible mask usage ---
use_covisible_mask: True            # load <scene>/test_covisible/*_mask.png

# --- PnP pose refinement ---
use_pnp_refinement: True
pnp_ransac_threshold: 4.0           # RANSAC inlier threshold (px)
pnp_ransac_iterations: 1000
pnp_ransac_confidence: 0.99
pnp_min_inliers: 6
lightglue_feature: "superpoint"     # or "disk"
lightglue_max_keypoints: 2048

# --- Test-time optimization ---
eval_pose_opt: True
test_time_pose_opt_iter: 100
eval_tto_lr: 5e-3                   # cosine-annealed to 1e-4
```

Cell → flag presets. Each row is one `(mask, pose)` cell; pick the
resolution via the data-loading config separately.

| Cell `(mask, pose)` | `use_covisible_mask` | `use_pnp_refinement` | `eval_pose_opt` | `metrics_unifi.py` flag | Note |
|---------------------|----------------------|----------------------|------------------|--------------------------|------|
| `unmasked, init` | `False` | `False` | `False` | *omit* | raw init pose — **reference only, not run / not reported** |
| `unmasked, +TTO` | `False` | `False` | `True` | *omit* | canonical pair |
| `unmasked, +PnP+TTO` | `False` | `True` | `True` | *omit* | PnP without mask (single-axis) |
| `masked, +TTO` | `True` | `False` | `True` | set | mask without PnP (single-axis) |
| `masked, +PnP+TTO` | `True` | `True` | `True` | set | canonical pair |
| `masked, +PnP only` | `True` | `True` | `False` | set | PnP, no TTO (debug) |

The `GT` pose level is not a flag combination — it feeds the GT
test pose directly and is **only applicable to CogNVS**, the sole
no-pose-estimation method.

CLI override:

```bash
python train.py --use_covisible_mask True --use_pnp_refinement True --eval_pose_opt True \
    --test_time_pose_opt_iter 200 --lightglue_feature disk ...
```

Reusing a checkpoint across cells (no re-training) — e.g. the
`unmasked, +TTO` cell from a `masked, +PnP+TTO` checkpoint:

```bash
python train.py --ckpt <result>/ckpts/ckpt_<S>_rank0.pt \
    --result_dir <new_result> \
    --use_covisible_mask False --use_pnp_refinement False --eval_pose_opt True \
    # ... cell flags above; other fields reconstructed from ckpt
```

---

# 7. Reference files

| Concern | File |
|---------|------|
| Authoritative paper write-up | `paper/sections/3_eval_protocol.tex` |
| Per-frame eval driver | `method/gaussian_splats/train.py::GaussianSplats.eval` |
| 2D-2D matching, PnP-RANSAC | `method/gaussian_splats/pose.py` |
| Position-map rasterization | `method/gaussian_splats/train.py::GaussianSplats.rasterize_positions` |
| Closest-camera lookup | `method/gaussian_splats/evaluator.py::PoseManager` |
| TTO delta module | `method/gaussian_splats/train.py` (TTO block) + `CameraOptModule` |
| `unmasked`-cell metrics (cropped) | `method/gaussian_splats/evaluator.py::Evaluator` (`crop_border=True`) |
| `masked`-cell metrics | `method/gaussian_splats/evaluator.py::MaskedEvaluator` (`crop_border=False`) |
| Co-visible mask generation (offline) | `method/data_processing/wai_processing/scripts/{covisibility,depth_consistency_confidence}.py`, `utils/covis_utils.py` |
| Co-visible mask loading (online) | `method/gaussian_splats/datasets/colmap.py::Dataset.__getitem__` |
| Post-hoc re-scoring | `method/evaluation/metrics_unifi.py` |
| Tables / plots / A-B | `method/evaluation/{parse_result,summarize_metrics,compare_ab}.py` |
| Baseline mask rules | `02_protocols.md` (mask axis) |
| CogNVS baseline port (reference) | `baselines/cognvs/eval/cognvs_pnp_tto_eval.py` |
| Other baseline ports | `baselines/{mvsplat,depthsplat,flash3d,lvsm}/` |
