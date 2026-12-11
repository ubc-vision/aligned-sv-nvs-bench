# 7. Canonical PnP standard

> **Note on `init`.** References to the `init` pose in this file
> (e.g. "fall back to the init pose on PnP failure") describe pipeline
> fallback behavior, not an experiment cell. The `init` pose level is
> **reference only — not run and not reported** (see `02_protocols.md`).

The **pose** axis (`02_protocols.md`) has a `+PnP+TTO` level whose first half
is feature-based pose estimation: match the best-effort render against the GT
test view, lift the matched render pixels to 3D, and solve PnP-RANSAC for the
target camera. Every method that produces an explicit 3D scene runs this
step, and **the numbers in the `+PnP+TTO` column are only comparable across
methods if the PnP step is run the same way.** This file pins that "same way".

The mechanics of the step (math, mask filter, lifting) are in
[`03_pipeline.md` §§ 3.2–3.4](03_pipeline.md). This file is the *conformance
spec*: the canonical defaults, the per-method deviations that are allowed, and
a checklist for porting.

> **Reference implementation:** `method/gaussian_splats/pose.py`
> (`find_2d_2d_correspondences` + `solve_pnp_for_camera_pose`). When in doubt,
> match `pose.py`.
>
> **Plan & full conformance contract:** [`docs/unified-pnp-pose-matching.md`](../unified-pnp-pose-matching.md).

---

## 7.0 The algorithm (what every method implements)

Conform the *behavior*, not the code. Per test frame:

1. **Best-effort initial pose.** Single-view split has one real input frame →
   the "closest-seen pose" is that input view's pose (`train_ids[0]` camera in
   `sparse/0`). Multi-context methods use the nearest context camera by
   camera-center distance. **Default / worst-case fallback = the input image's
   pose**, which is also the fallback when PnP fails (step 6). Render the
   target view from this pose to feed step 2.
2. **Feature match** render ↔ GT → matched pixel pairs `(u_render, u_gt)`.
3. **Mask filter** the matches by Ω_c (when present), *before* PnP.
4. **Lift `u_render` → 3D** in world frame. *(Per-method — the only step that
   legitimately differs.)*
5. **Solve** `cv2.solvePnPRansac` on `(pts3d, u_gt)`.
6. **Accept / output** c2w on success; fall back to the step-1 init pose on
   failure (never GT).

Steps **2, 3, 5, 6** must be identical across methods (parameters in §7.2);
step **1** is each method's existing init; step **4** is the per-method lift.

---

## 7.1 Why a standard is needed

Each method currently reimplements PnP independently, and they diverge on
**every knob that changes the estimated pose**. Audit as of this writing:

| Axis | **Ours** `pose.py` | Flash3D `models/model.py:835` | DepthSplat `model_wrapper.py:1122` | NoPoSplat `evaluate_unifi.py:300` | ViewCrafter `viewcrafter_pnp_tto.py:358` | CogNVS `cognvs_pnp_tto_eval.py:470` |
|---|---|---|---|---|---|---|
| Matcher | LightGlue (cfg; dflt SuperPoint) | **SIFT default**, LG optional | SuperPoint+LG | SuperPoint+LG | SIFT / LG | (see file) |
| `max_keypoints` | cfg (`2048`) | — | hard `2048` | hard `2048` | `2048` | — |
| Min matches / inliers | `6` | cfg | **`20`** | **`8` / `6`** | varies | `max(6, cfg)` |
| RANSAC reproj err | `4.0` | cfg | cfg | `4.0` | cfg | cfg |
| RANSAC iters | `1000` | cfg | cfg | **`200`** | cfg | cfg |
| RANSAC flags | iterative (default) | default | default | **`SOLVEPNP_SQPNP`** | default | default |
| LM refine | no | no | no | no | no | **`solvePnPRefineLM`** |
| Initial guess | none | none | **GT target extrinsics** | none | none | none |
| 3D source | rendered position-map | position-map | gaussian means | nearest gaussian mean | dust3r points | (see file) |
| Mask filter pre-PnP | yes | optional (`use_mask_for_pnp`) | (check) | **no** | optional | (check) |
| Pose returned | c2w | c2w | — | c2w | — | — |

The spread is real: min-inliers `6 → 20`, RANSAC iters `200 → 1000`, one
method uses SQPNP, one uses LM refinement, one **seeds RANSAC from the GT
extrinsics** (which leaks the answer into the pose init), one **skips the mask
entirely**. These differences move PSNR/SSIM independent of the method being
evaluated, so the `+PnP+TTO` column is not currently a fair comparison.

---

## 7.2 Canonical defaults

Adopt `pose.py`'s values as the default for **all** methods:

| Knob | Canonical default | Notes |
|------|-------------------|-------|
| Feature extractor | **SuperPoint**, `max_num_keypoints=2048` | `lightglue_feature="superpoint"` |
| Matcher | **LightGlue** (`features="superpoint"`) | SIFT is *not* the default — SIFT-vs-LG alone shifts PSNR |
| `pnp_min_inliers` | `6` | enforced both as min match count (pre-RANSAC) and min inliers (post) |
| `pnp_ransac_threshold` | `4.0` px | inlier reprojection error |
| `pnp_ransac_iterations` | `1000` | |
| `pnp_ransac_confidence` | `0.99` | |
| RANSAC algorithm | `cv2.solvePnPRansac`, **iterative** (default flag) | no SQPNP |
| LM refinement | **off** | no `solvePnPRefineLM` |
| Initial guess | **none** | never seed from GT extrinsics — that leaks the target pose |
| Mask filter | **on whenever a covisible mask exists** (P2/P4) | drop matches whose GT pixel is outside $\Omega_\mathrm{c}$, *before* PnP |
| Distortion coeffs | `None` | datasets are undistorted |
| Pose returned | **c2w** (`R_c2w = R.T`, `t_c2w = -R.T·tvec`) | |
| 3D source | each method's **own world-space scene geometry** | gaussian means / depth unprojection / position-map — adapt this step only |

### Per-method overrides (allowed, but must be declared)

A method **may** deviate from a canonical knob when its architecture forces it
— but every deviation must be (1) listed in the table below with a one-line
justification, and (2) noted in that method's `eval-protocol` skill. An
*undeclared* deviation is a bug.

| Method | Knob overridden | Value | Justification |
|--------|-----------------|-------|---------------|
| _(none yet — fill in as ports land)_ | | | |

The 3D-source row is **never** a deviation: every method legitimately lifts
2D→3D from its own geometry. Only matcher / RANSAC / inlier knobs count as
deviations.

---

## 7.3 Porting checklist (per method)

For each PnP-capable method (`ours`, `flash3d`, `depthsplat`, `mvsplat`,
`noposplat`, `viewcrafter`, `cognvs`):

- [ ] Feature extractor = SuperPoint, `max_num_keypoints=2048`; matcher =
      LightGlue(`superpoint`). Remove/disable any SIFT default.
- [ ] `pnp_min_inliers=6`, `reproj=4.0`, `iters=1000`, `confidence=0.99`.
- [ ] Plain `cv2.solvePnPRansac` — no `SOLVEPNP_SQPNP`, no `solvePnPRefineLM`,
      no `useExtrinsicGuess`/GT-extrinsic seeding.
- [ ] Mask filter applied **before** PnP whenever a covisible mask is present.
- [ ] Output **c2w**; on PnP failure, skip PnP and fall back to the init pose
      (do **not** silently use GT).
- [ ] Re-run the `(masked, +PnP+TTO, preset)` cell and re-score with
      `metrics_unifi.py --use_eval_mask`; record before/after PSNR/SSIM/LPIPS.
- [ ] Add any forced deviation to the §7.2 override table + the method's skill.

---

## 7.4 Validation comparison

The standard is validated by the three-way comparison the standard was
motivated by — **Flash3D vs Ours (GS) vs NoPoSplat** on the
`(masked, +PnP+TTO, preset)` cell. All three have explicit 3D geometry and
currently use *different* PnP settings (SIFT default / canonical / SQPNP+200).
After conforming all three to §7.2, re-score with
`metrics_unifi.py --use_eval_mask` and report the per-scene table. Agreement in
*ranking direction* before vs after is the sanity check that the standard
removed PnP-implementation confounds rather than the method signal.

---

## 7.5 Porting order

One method per PR, most-divergent first (largest expected delta):

1. **NoPoSplat** — SQPNP→iterative, `200→1000` iters, add mask filter, `8→6`.
2. **DepthSplat** — drop GT-extrinsic seeding, `min_inliers 20→6`.
3. **Flash3D** — force LightGlue (drop SIFT default), mask filter on.
4. **ViewCrafter** — pin matcher + RANSAC knobs.
5. **CogNVS** — drop `solvePnPRefineLM`.

(`ours` is the reference and needs no change. `mvsplat` shares DepthSplat's
gsplat path — port alongside DepthSplat.)
