# Unified PnP Pose Matching — Plan & Conformance Spec

**Goal.** Every method that runs the `+PnP+TTO` pose-axis cell estimates the
target camera pose with the **same algorithm and the same parameters**, so the
`+PnP+TTO` column is a fair comparison. The *code* may differ per method (the
repos diverge a lot); the **behavior** must not.

- Reference implementation: `method/gaussian_splats/pose.py`.
- Conformance spec (this doc) is mirrored in
  [`docs/evaluation_protocol/07_pnp_standard.md`](evaluation_protocol/07_pnp_standard.md),
  which also carries the divergence audit table.

---

## 1. The algorithm (what every method implements)

Per test frame:

1. **Best-effort initial pose / render.**
   - Single-view split has exactly one real input frame → the "closest-seen
     pose" is that input view's pose (`train_ids[0]` camera in `sparse/0`).
   - Multi-context methods: use the nearest context camera by camera-center
     distance.
   - **Default / worst-case fallback = the input image's pose.** This is also
     the fallback when PnP fails (step 6).
   - Render the target view from this pose to get the image fed to step 2.
2. **Feature match** render ↔ GT test image → matched 2D pixel pairs
   `(u_render, u_gt)`.
3. **Mask filter** the matches by the co-visible mask Ω_c (when present),
   *before* PnP.
4. **Lift `u_render` → 3D** in **world frame**. *(Per-method — the only step
   that legitimately differs.)*
5. **Solve** `cv2.solvePnPRansac` on `(pts3d, u_gt)`.
6. **Accept / output** c2w on success; fall back to the step-1 init pose on
   failure (never GT).

---

## 2. Conformance contract (steps 2, 3, 5, 6 must be identical)

| Step | **Must be identical across methods** | Allowed to differ |
|------|--------------------------------------|-------------------|
| **2 Match** | extractor = **SuperPoint**, `max_num_keypoints=2048`; matcher = **LightGlue(`features="superpoint"`)**; both images RGB in `[0,1]` shape `(1,3,H,W)`; keep matches with `score > 0`; **fail if `< pnp_min_inliers` (6) matches** | how the two images are produced |
| **3 Mask filter** | when Ω_c exists: keep only matches whose **GT** pixel `u_gt` falls **inside** the mask (`mask > 0`); applied **before** PnP; **fail if `< 6` survive**; convention **1 = include** | mask file path / loading |
| **5 Solve** | `cv2.solvePnPRansac(pts3d, u_gt, K_px, None)` with `reprojectionError=4.0`, `iterationsCount=1000`, `confidence=0.99`, **default iterative flag** (NOT `SOLVEPNP_SQPNP`), **no `useExtrinsicGuess`**, **no `solvePnPRefineLM`**; `K_px` in pixel units; distortion `None` | — |
| **6 Accept/output** | accept iff `success and inliers is not None and len(inliers) ≥ 6`; convert world→cam `(rvec,tvec)` to **c2w**: `R_c2w = R.T`, `t_c2w = -R.T @ tvec`; on failure fall back to **init pose, never GT** | tensor/dtype plumbing |

**Step 4 (2D→3D lifting)** is per-method: Gaussian means, depth unprojection,
or a rendered position-map are all valid, provided (a) points are in the
**world frame** that matches the poses, and (b) zero / invalid points are
dropped before PnP.

### Canonical parameter values

| Knob | Value |
|------|-------|
| `lightglue_feature` | `superpoint` |
| `lightglue_max_keypoints` | `2048` |
| `pnp_min_inliers` | `6` (min match count pre-RANSAC AND min inliers post) |
| `pnp_ransac_threshold` | `4.0` px |
| `pnp_ransac_iterations` | `1000` |
| `pnp_ransac_confidence` | `0.99` |
| RANSAC flag | iterative (default) |
| LM refine / extrinsic guess | off |

A method may override a knob only if its architecture forces it; the override
must be declared in `07_pnp_standard.md` §7.2 with a one-line justification.

---

## 3. Current divergence (what each method must change)

From the audit in `07_pnp_standard.md` §7.1:

| Method | Conforming steps to fix | Concrete change |
|--------|-------------------------|-----------------|
| **Ours (GS)** | — (reference) | none |
| **NoPoSplat** | 3, 5, 6 | add mask filter; `SQPNP→iterative`; `iters 200→1000`; match gate `8→6` |
| **DepthSplat** | 5, 6 | drop GT-extrinsic seeding (`useExtrinsicGuess`); `min_inliers 20→6` |
| **MVSplat** | 5, 6 | same as DepthSplat (shared gsplat path) |
| **Flash3D** | 2, 3 | force LightGlue (drop SIFT default); enable mask filter |
| **ViewCrafter** | 2, 5 | pin matcher to LightGlue; pin RANSAC knobs |
| **CogNVS** | 5 | drop `solvePnPRefineLM` |

---

## 4. Plan

**Phase 0 — Standard (done).** This doc + `07_pnp_standard.md`, cross-linked
from `03_pipeline.md`.

**Phase 1 — Conform, one method per PR**, most-divergent first:

1. **NoPoSplat** — `evaluate_unifi.py:300` (`estimate_target_pose_pnp`)
2. **DepthSplat** — `src/model/model_wrapper.py:1122+`
3. **MVSplat** — `src/scripts/eval_pnp_tto_svnvs.py` (alongside DepthSplat)
4. **Flash3D** — `models/model.py:835` (`find_2d_2d_correspondences`) + solver
5. **ViewCrafter** — `viewcrafter_pnp_tto.py:358`
6. **CogNVS** — `eval/cognvs_pnp_tto_eval.py:470`

Each PR: implement the §1 algorithm with §2 parameters (in the method's own
code style), re-run the `(masked, +PnP+TTO, native)` cell, re-score with
`metrics_unifi.py --use_eval_mask`, report before/after PSNR/SSIM/LPIPS, and
record any forced deviation in `07_pnp_standard.md` §7.2.

**Phase 2 — Validation.** Flash3D vs Ours vs NoPoSplat on
`(masked, +PnP+TTO, native)` after all three conform — confirms the standard
removed PnP-implementation confounds.
