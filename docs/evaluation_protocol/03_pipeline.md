# End-to-end diagram

> **Note on `init`.** The `init` pose level is documented here for
> reference only — it defines the unrefined starting pose used by the
> other cells and the fallback behavior when PnP fails. It is **not run
> as a standalone experiment** and **not reported** in tables, slides,
> or the paper. Wherever this document describes pipeline behavior
> "in the `init` cell" (Steps skipped, etc.), treat it as a description
> of the reference baseline, not an experiment to execute.

The seven-step per-test-frame pipeline below is **shared** across all
factorial cells. The **pose axis** selects how far the target pose is
refined: `init` (reference only) skips Steps 2-4 and 6, `+TTO` skips
Steps 2-4 (PnP), and
`+PnP+TTO` uses every step. The **mask axis** decides whether
$\Omega_\mathrm{c}$ is used in Steps 2, 6, and 7 (`masked`) or dropped
(`unmasked`). The reference path described in each card is the
`(masked, +PnP+TTO)` cell; a per-step "**Unmasked / lower-pose variant**"
callout tells you exactly what changes for the other cells.

```
┌─ Per-test-frame loop (in spatial traversal order) ─────────────────┐
│   [pose<+PnP : skip 2-4]   [pose<+TTO : skip 6]   [unmasked: no Ω_c]│
│  Step 1  Initial render @ closest-camera pose                       │
│  Step 2  LightGlue 2D-2D matches  [unmasked: no Ω_c filter]         │
│  Step 3  Rasterize position map → 2D-3D correspondences             │
│  Step 4  Masked PnP-RANSAC → E_0 ∈ SE(3)                            │
│                              [pose<+PnP: SKIP; E_0 = init pose]     │
│  Step 5  Ω_c loaded once per test frame, reused in 2/6/7            │
│                              [unmasked: mask not loaded]            │
│  Step 6  TTO: min_{ξ∈se(3)} Σ_{u∈Ω_c} ‖I_g(u) − I_r(u; exp(ξ)E_0)‖₁│
│                              [unmasked: sum over all u (unmasked L1)]│
│  Step 7  Final render + masked PSNR/SSIM/LPIPS                      │
│                              [unmasked: crop_border=True]           │
│                                                                     │
│  Save:  gt/, renders/, mask/  [+ optional stats/test_step<S>.json]  │
└─────────────────────────────────────────────────────────────────────┘
                     │
                     ▼
┌─ Post-hoc (all scenes / all datasets) ─────────────────────────────┐
│                                                                     │
│  metrics_unifi.py [masked: --use_eval_mask ; unmasked: omit flag]   │
│  frame-mean per scene  →  scene-mean overall                        │
│  (scene-balanced macro average — one scene, one vote)               │
└─────────────────────────────────────────────────────────────────────┘
```

---

# 3. Per-test-frame pipeline (all cells)

Each step below is a self-contained card: **Purpose → Inputs → Outputs → Algorithm → Hyperparameters → Reference code → Porting checklist → Pitfalls → Unmasked / lower-pose variant.**

The mask / pose **axis** definitions live in
[02_protocols.md § 2.1](02_protocols.md#21-the-axes-at-a-glance); the
**why-separate-runs** argument lives in [§ 2.3](02_protocols.md#23-why-posemask-cells-need-separate-runs-not-re-scorings).

Notation (mirrors `paper/sections/3_eval_protocol.tex`):

- $\mathbf{I}_g$ — ground-truth test frame.
- $\mathbf{I}_r(\cdot; \mathbf{E})$ — render at pose $\mathbf{E} \in SE(3)$.
- $\mathbf{u} \in \mathbb{R}^2$ — pixel coordinates; $\mathbf{u}_r, \mathbf{u}_g$ — points in rendered / GT views.
- $\mathbf{X}(\mathbf{u}) \in \mathbb{R}^3$ — back-projected 3D coord of rendered pixel $\mathbf{u}$.
- $\pi(\cdot)$ — perspective projection with intrinsics $\mathbf{K}$.
- $\Omega_\mathrm{c}$ — binary co-visible mask ($1$ = include).

### 3.1 Step 1 — Best-effort initial render

- **Purpose.** Produce *some* render to seed the correspondence matcher. Not part of the final metric.
- **Inputs.** Scene representation; candidate cam-to-world $\mathbf{E}^{(0)}$; intrinsics $\mathbf{K}$; resolution $(H, W)$.
- **Outputs.** RGB image $\mathbf{I}_r^{(0)}$ at shape $(H, W, 3)$.
- **Algorithm.**
  1. Build an ordered list of candidate poses by *ascending Euclidean distance* from the query test camera center to each already-resolved camera center (training refs + previously-solved test frames). See `PoseManager.list_closest_cameras`.
  2. For each candidate: render, run Steps 2-4; on success, cache the refined pose in `gaus_world_c2w[camera_id]` and break. On failure for *all* candidates, fall back to the dataset pose and skip TTO.
- **Hyperparameters.** None beyond the renderer's own.
- **Reference code.**

```1044:1063:method/gaussian_splats/train.py
            if is_need_pnp_refinement:
                camtoworld_list, cam_ids = self.pose_manager.list_closest_cameras(
                    q_camera_id=camera_id
                )
                pixels_rgb = pixels.permute(0, 3, 1, 2)
                for cam_idx in range(len(camtoworld_list)):
                    cam = camtoworld_list[cam_idx]
                    if cam is None:
                        continue
                    camtoworlds = torch.from_numpy(cam).to(device).unsqueeze(0)
                    initial_colors, _, _ = self.rasterize_splats(
                        camtoworlds=camtoworlds,
                        Ks=Ks,
                        width=width,
                        height=height,
                        sh_degree=cfg.sh_degree,
                        near_plane=cfg.near_plane,
                        far_plane=cfg.far_plane,
                    )
```

- **Porting checklist.**
  - [ ] Implement a `PoseManager`-equivalent that maintains `camera_id → pose` and supports nearest-neighbour lookup.
  - [ ] Order test frames in a spatial traversal (Prim-style expansion, not the dataset order) so subsequent frames can warm-start from resolved ones.
  - [ ] Initial pose must be in the **same coordinate frame** as your scene representation (not just the GT COLMAP frame!). Step 4 recovers the offset, but only if correspondence matching succeeds.
- **Pitfalls.**
  - Do not confuse "dataset pose" (GT test pose in world frame) with "initial pose" (what your method thinks it is). Using the GT test pose here leaks supervision.
  - If `list_closest_cameras` returns no resolved candidates (first test frame), use any training camera — the matcher will recover.
- **Unmasked / lower-pose variant.** None — the closest-camera seed is still needed
  because the lower-pose cells' `renders/` are also saved from this seed render
  when PnP / TTO are off. In the `init` cell
  (`use_pnp_refinement=False, eval_pose_opt=False`), the pose is just the
  init pose itself, so this step effectively renders once and moves on.

---

### 3.2 Step 2 — 2D-to-2D correspondences

- **Purpose.** Find pixel pairs $\{(\mathbf{u}_r^k, \mathbf{u}_g^k)\}_{k=1}^K$ between the rendered view and the GT test view. State-of-the-art local features are reliable here because both views show the *exact same* scene (pure viewpoint change).
- **Inputs.** `rendered_image`, `gt_image` as `(1, 3, H, W)` tensors in `[0, 1]`; optional `gt_mask` (the co-visible mask $\Omega_\mathrm{c}$).
- **Outputs.** `rendered_pts, gt_pts` — both `np.ndarray` of shape `(K, 2)` with `(x, y)` pixel coordinates, or `(None, None)` if matching failed.
- **Algorithm.**
  1. **Extract** keypoints + descriptors from both images with **SuperPoint** (or DISK).
  2. **Match** with **LightGlue**.
  3. Keep matches with confidence score `> 0`.
  4. **Filter by co-visible mask:** drop any correspondence whose GT pixel falls outside $\Omega_\mathrm{c}$. This is what keeps PnP from fitting on occluded evidence.
  5. If fewer than `pnp_min_inliers` survive, return `(None, None)`.
- **Hyperparameters.**

  | Flag | Default | Meaning |
  |------|---------|---------|
  | `lightglue_feature` | `"superpoint"` | `superpoint` or `disk` |
  | `lightglue_max_keypoints` | `2048` | max keypoints per image |
  | `pnp_min_inliers` | `6` | min surviving matches to continue |

- **Reference code.**

```116:162:method/gaussian_splats/pose.py
@torch.no_grad()
def find_2d_2d_correspondences(
    cfg,
    rendered_image,
    gt_image,
    matcher="lightglue",
    gt_mask: Optional[torch.Tensor] = None,
):
    """Find 2D-2D correspondences between rendered image and ground truth."""
    global TORCH_COMPILED

    if matcher == "lightglue":
        extractor_dict = {
            "disk": DISK,
            "superpoint": SuperPoint,
        }
        feature = cfg.lightglue_feature.lower()
        extractor = extractor_dict[feature](
            max_num_keypoints=cfg.lightglue_max_keypoints
        ).eval().to(rendered_image.device)
        matcher = LightGlue(features=feature).eval().to(rendered_image.device)
```

- **Porting checklist.**
  - [ ] Install `pip install lightglue` (or `git+https://github.com/cvg/LightGlue`).
  - [ ] Feed images in `[0, 1]` as `(1, 3, H, W)` — LightGlue's feature extractors expect that layout.
  - [ ] Apply the co-visible-mask filter *before* Step 4 — filtering after PnP defeats the purpose.
  - [ ] Compile with `matcher.compile(mode="reduce-overhead")` once, otherwise matching will be slow.
- **Pitfalls.**
  - Matching on a *cropped* GT image while the mask is at full resolution silently destroys alignment. Keep them at the same size (both at the output render size).
  - SuperPoint on heavily compressed JPEGs can hallucinate keypoints — reject anything with fewer than `pnp_min_inliers` survivors rather than plowing on.
- **Unmasked / lower-pose variant.** **Step 2 is not executed at all** when
  `use_pnp_refinement=False` (the `init` and `+TTO` pose cells): no matches
  are extracted, no mask filter is applied, and Step 4 is skipped entirely.
  In the `unmasked, +PnP+TTO` cell, Step 2 *does* run but with
  `use_covisible_mask=False`, so no $\Omega_\mathrm{c}$ filter is applied —
  matches on occluded regions survive and bias PnP. That cell is a
  deliberate ablation (PnP without the mask), not a substitute for the
  `masked, +PnP+TTO` cell.

---

### 3.3 Step 3 — 2D-to-3D lifting

- **Purpose.** Turn 2D-2D matches into 2D-3D pairs by back-projecting each rendered pixel to its 3D location in the model's coordinate frame.
- **Inputs.** Rendered view's `position_map` (any pixel-aligned map of 3D points); `rendered_pts` from Step 2.
- **Outputs.** `points_3d` of shape `(M, 3)` and `points_2d` of shape `(M, 2)` (GT pixel coords), where $M$ is the number of 2D-2D matches whose rendered pixel has a valid 3D position.
- **Algorithm (3DGS case).** Rasterize Gaussian centers using the *same* volumetric-rendering recipe as RGB:

  $$\mathbf{X}(\mathbf{u}) = \sum_i T_i(\mathbf{u})\,\alpha_i(\mathbf{u})\,\mathbf{x}_i$$

  where $\mathbf{x}_i$, $\alpha_i$, $T_i$ are the mean, opacity, and transmittance of the $i$-th Gaussian. Implementation: feed `colors = means` into the gsplat rasterizer (`GaussianSplats.rasterize_positions`). Output is `(1, H, W, 3)`.
- **Algorithm (other representations).** The step is representation-agnostic:

  | Representation | 3D lift |
  |----------------|---------|
  | 3DGS / Gaussians | expected means under volumetric weights (above) |
  | NeRF / density volumes | expected ray depth $\to$ back-project with $\mathbf{K}$ |
  | Mesh | ray-triangle intersection |
  | Purely image-space (e.g. LVSM) | **skip Step 3**, estimate relative pose from 2D-2D only (essential matrix) |
  | Monocular depth only | predicted depth $\to$ back-project |

- **Validity filter.** Drop pixels whose 3D coordinate is all-zero (no Gaussian contribution / invalid depth). Done inside `solve_pnp_for_camera_pose`:

```210:230:method/gaussian_splats/pose.py
    points_3d = []
    points_2d = []
    valid_indices = []

    for i, ((x_rend, y_rend), (x_gt, y_gt)) in enumerate(zip(rendered_pts, gt_pts)):
        x_int, y_int = int(round(x_rend)), int(round(y_rend))

        if 0 <= x_int < width and 0 <= y_int < height:
            pos = position_map[0, :, y_int, x_int]

            if not np.all(pos == 0):
                points_3d.append(pos)
                points_2d.append([x_gt, y_gt])
                valid_indices.append(i)
```

- **Reference code (3DGS position-map rasterization).**

```399:438:method/gaussian_splats/train.py
    def rasterize_positions(
        self,
        camtoworlds: Tensor,
        Ks: Tensor,
        width: int,
        height: int,
        **kwargs,
    ) -> Tensor:
        """Rasterize Gaussian splats but output the 3D positions instead of colors."""
        means = self.splats["means"]  # [N, 3]
        quats = self.splats["quats"]  # [N, 4]
        scales = torch.exp(self.splats["scales"])  # [N, 3]
        opacities = torch.sigmoid(self.splats["opacities"])  # [N,]
        
        # Use positions directly as colors
        position_colors = means  # [N, 3]
```

- **Porting checklist.**
  - [ ] Implement `rasterize_positions` (or equivalent): input a camera pose, output a `(H, W, 3)` world-space position map consistent with `rasterize_rgb`.
  - [ ] Make sure the position map is in the **same world frame** as the poses you pass into Step 4 — a coordinate mismatch silently produces garbage PnP.
  - [ ] Round rendered keypoint coords to `int` and skip zero-valued pixels.
- **Pitfalls.**
  - Some gsplat forks transform means into camera space internally; feeding those as "colors" yields a camera-space position map, which requires a different PnP formulation. Use *world-space* means.
  - If your method stores depth but not 3D means, back-project with the *rendered-view* `K` and `E`, not the GT view's.
- **Unmasked / lower-pose variant.** Not executed in the `init` / `+TTO`
  pose cells (no PnP → no need for a position map). The position-map
  rasteriser itself still exists in the codebase; it is simply never called.

---

### 3.4 Step 4 — Masked PnP-RANSAC

> **Cross-method conformance.** The flags below (matcher, inlier count, RANSAC
> settings) are the *canonical* PnP standard. They must be identical across
> every method that runs the `+PnP+TTO` pose cell, otherwise the column is not
> a fair comparison. See [`07_pnp_standard.md`](07_pnp_standard.md) for the
> conformance spec, the per-method deviation audit, and the porting checklist.

- **Purpose.** Solve the masked perspective-n-point problem

  $$\mathbf{E}_0 = \arg\min_{\mathbf{E} \in SE(3)} \sum_{k\,:\,\mathbf{u}_r^k \in \Omega_\mathrm{c}} \lVert \mathbf{u}_g^k - \pi(\mathbf{E}\,\mathbf{X}(\mathbf{u}_r^k)) \rVert^2$$

  to align the renderer's coordinate frame with the GT test view.
- **Inputs.** `points_3d`, `points_2d`, intrinsics `K`, image size.
- **Outputs.** `camtoworld ∈ SE(3)` and inlier indices, or `(None, None)` on failure.
- **Algorithm.** `cv2.solvePnPRansac`. On success, convert `(rvec, tvec)` (world→cam) to cam→world with `R_c2w = R.T`, `t_c2w = -R.T @ tvec`.
- **Hyperparameters.**

  | Flag | Default | Meaning |
  |------|---------|---------|
  | `pnp_ransac_threshold` | `4.0` | inlier reprojection error (px) |
  | `pnp_ransac_iterations` | `1000` | max RANSAC iterations |
  | `pnp_ransac_confidence` | `0.99` | RANSAC confidence |
  | `pnp_min_inliers` | `6` | required inliers to accept (also enforced pre-RANSAC as match count) |

- **Reference code.**

```232:258:method/gaussian_splats/pose.py
    success, rvec, tvec, inliers = cv2.solvePnPRansac(
        points_3d,
        points_2d,
        K_np,
        None,
        confidence=cfg.pnp_ransac_confidence,
        reprojectionError=cfg.pnp_ransac_threshold,
        iterationsCount=cfg.pnp_ransac_iterations,
    )

    if not success or inliers is None or len(inliers) < 6:
        print(
            f"PnP failed or too few inliers ({0 if inliers is None else len(inliers)})"
        )
        return None, None

    print(f"PnP successful with {len(inliers)} inliers out of {len(points_3d)} points")

    inlier_original_indices = [valid_indices[idx[0]] for idx in inliers]

    R, _ = cv2.Rodrigues(rvec)
    t = -R.T @ tvec
    R = R.T
```

- **Porting checklist.**
  - [ ] Use `cv2.solvePnPRansac` (not `solvePnP`) — RANSAC is essential for wide-baseline evaluation.
  - [ ] Pass `None` for distortion coefficients (images are already undistorted in our datasets).
  - [ ] Convert world→cam to cam→world; most evaluation code expects cam→world.
  - [ ] If PnP fails, *skip TTO* and report the unrefined-pose result for this frame.
- **Pitfalls.**
  - Feeding Step 2 matches **without** the mask filter makes PnP fit occluded background and produces visually plausible but metrically wrong poses.
  - RANSAC threshold of `4.0 px` assumes images are in the 256-720 px range; for 4K you may want to scale it up.
- **Unmasked / lower-pose variant.** **Step 4 is disabled entirely** in the
  `init` / `+TTO` pose cells (`use_pnp_refinement=False`). The initial pose
  $\mathbf{E}_0$ fed into Step 6 is simply the init (dataset/closest-camera)
  pose. The reported numbers therefore depend on the init pose living *in
  the same world frame as the renderer* — if the two frames disagree
  (e.g. a pose-predictor baseline), the `+PnP+TTO` pose cell is required to
  recover the offset.

---

### 3.5 Step 5 — Co-visible mask

- **Purpose.** Define $\Omega_\mathrm{c}$ — the set of pixels in the GT test view that are also visible in the input view. Used by Steps 2, 6, and 7.
- **Inputs (online).** `test_covisible/<image_stem>_mask.png` per test frame (white = co-visible, black = occluded/out-of-bounds).
- **Outputs (online).** `mask: torch.BoolTensor` of shape `(1, H, W)`, resized with `cv2.INTER_NEAREST` to match the rendered resolution.
- **Offline generation (produces the PNG masks).** The paper § *Determining co-visible regions* pipeline:
  1. Discard pixels whose back-projection falls outside the input image bounds.
  2. Threshold DUSt3R reprojection error with $\tau_\mathrm{pixel}$.
  3. Threshold relative-depth discrepancy between direct and re-warped depth with $\tau_\mathrm{depth}$.
  4. Morphological closing (fill discretization holes) + erosion (conservative boundary).

  Implementation: `method/data_processing/wai_processing/scripts/covisibility.py`, `depth_consistency_confidence.py`, and helpers in `utils/covis_utils.py`. This is run *once per dataset preprocessing*, not at eval time.
- **Mask convention.** **`1 = include`**, **`0 = exclude`** (see `02_protocols.md`). Every evaluator must honour this.
- **Special case — DTU submission masks.** DTU also ships official foreground masks; at eval time we load them, center-crop to `1280×1024`, resize to render resolution, and use them in place of the generic co-visible mask. Frames whose submission mask is missing are **dropped** (not zero-scored) and logged:

```1336:1348:method/gaussian_splats/train.py
        if world_rank == 0:
            if stage == "test" and cfg.use_dtu_submission_masks and self._is_dtu_scene:
                with open(f"{cfg.result_dir}/submission_mask_drop_log_step{step:04d}.json", "w") as f:
                    json.dump(
                        {
                            "step": step,
                            "scene": Path(cfg.data_dir).name,
                            "dropped_count": len(dropped_submission_views),
                            "dropped_views": dropped_submission_views,
                        },
                        f,
                        indent=2,
                    )
```

- **Reference code (online loading).**

```699:714:method/gaussian_splats/datasets/colmap.py
            # Load test covisible mask:
            # e.g. image: 1_000004.png -> mask: 1_000004_mask.png
            base_name, _ = os.path.splitext(image_name)
            mask_fname = f"{base_name}_mask.png"
            mask_path = os.path.join(self.parser.test_covisible_dir, mask_fname)
            
            mask = None
            if self.use_covisible_mask and os.path.exists(mask_path):
                mask_img = imageio.imread(mask_path)
                if mask_img.ndim == 3:
                    mask_img = mask_img[..., 0]
                mask = (mask_img > 0)
                if mask.shape[0] != height or mask.shape[1] != width:
                    # Resize mask to match image
                    mask = cv2.resize(mask.astype(np.uint8), (width, height), 
                                      interpolation=cv2.INTER_NEAREST).astype(bool)
```

- **Porting checklist.**
  - [ ] Point your data loader at `<dataset>/<scene>/test_covisible/` — masks are already present in all sv-nvs datasets.
  - [ ] Load as grayscale, threshold with `> 0` (some are soft), resize with **nearest neighbour** (never bilinear).
  - [ ] Feed the *exact same mask tensor* into Step 2 (correspondence filter), Step 6 (TTO loss support set), and Step 7 (metrics).
  - [ ] For DTU, additionally intersect with the submission mask at eval time.
  - [ ] Use `1 = include`, `0 = exclude`. Many codebases use the opposite — flip explicitly.
- **Pitfalls.**
  - Bilinear mask resize → fractional mask values → silent inclusion of occluded pixels.
  - Applying the mask *only* at metric time while Step 2 matched on the full image inflates PnP inlier count but biases the pose.
- **Unmasked / lower-pose variant.** **Mask not loaded.**
  `use_covisible_mask=False` tells the dataset loader to return a
  `mask=None` (or an all-ones tensor, depending on the code path) so
  that Steps 2, 6, 7 never consume $\Omega_\mathrm{c}$. The physical
  `test_covisible/*_mask.png` files may still be present on disk — they
  are simply not read. For DTU, the `unmasked` cells **still** honour the
  dataset's official submission masks (drop-frame policy above); those
  are a dataset convention, not part of the co-visible-mask machinery.

---

### 3.6 Step 6 — Test-time optimization

- **Purpose.** Refine $\mathbf{E}_0$ with a photometric objective parameterized in the Lie algebra $se(3)$:

  $$\min_{\boldsymbol{\xi} \in se(3)}\; \sum_{\mathbf{u} \in \Omega_\mathrm{c}} \lVert \mathbf{I}_g(\mathbf{u}) - \mathbf{I}_r(\mathbf{u}; \exp(\boldsymbol{\xi})\,\mathbf{E}_0) \rVert_1$$

- **Inputs.** PnP pose $\mathbf{E}_0$; GT frame $\mathbf{I}_g$; mask $\Omega_\mathrm{c}$; differentiable renderer.
- **Outputs.** Refined pose $\mathbf{E}^\star = \exp(\boldsymbol{\xi}^\star)\,\mathbf{E}_0$.

#### TTO Standard v1

All ported methods share these knobs exactly. The only remaining per-method deviation is the **native pose update** (parameterization and mul-side), which is preserved for numerical stability.

| Knob | Canonical value | Notes |
|------|-----------------|-------|
| Init pose `E_0` | **input argument** | from PnP / dataset / closest-cam; TTO never calls PnP |
| Delta init | zero | iter-0 render == init render |
| Optimizer | Adam, lr = `5e-3`, weight_decay = `1e-4` | single param group; no rot/trans split |
| Iterations | `100` | fixed; no early stopping |
| Schedule | `CosineAnnealingLR(T_max=100, eta_min=1e-4)` | |
| Loss | **masked L1** — `(L1_map * mask).sum() / mask.sum().clamp_min(1)` | unmasked cell passes all-ones mask |
| α-cull | **none** | no alpha dependency across methods |
| Best-iterate | **required** — restore lowest-loss delta | |
| Skip conditions | TTO disabled; PnP failed; `mask.sum() < 1` | |

#### Native deviations (pose update only)

| Method | Update | Mul-side |
|--------|--------|----------|
| Ours (GS) | 6-D rotation + 3-D translation (`CameraOptModule`) | right-mul on c2w |
| Flash3D | `se(3)` exp map (`update_pose`) | left-mul on w2c |
| NoPoSplat | `se(3)` exp map (`update_pose_single` / `SE3_exp`) | left-mul on w2c |
| ViewCrafter | `se(3)` exp map (`_SE3_exp_cam` / `_update_pose_c2w`) | left-mul on w2c (camera frame) |

All other knobs (optimizer, schedule, iterations, loss, best-iterate, no-α-cull) are **identical**.

MVSplat TTO is **non-conforming** (self-consistency objective on context views, not target-pose photometric); its +TTO numbers are not directly comparable — see asterisk footnote in § 2.2.

- **Algorithm.**
  1. Build a small `CameraOptModule(1)` (or equivalent) holding a learnable pose delta; zero-initialise it (identity delta).
  2. `Adam(lr=5e-3, weight_decay=1e-4)` + `CosineAnnealingLR(T_max=100, eta_min=1e-4)` over 100 iterations.
  3. Each iteration: render at the adjusted pose, compute **masked L1** `(L1_map * mask).sum() / mask.sum().clamp(min=1)`, backprop.
  4. Track the iteration with lowest masked-L1 loss; restore at the end.
- **Skip conditions.**
  - `eval_pose_opt = False`.
  - PnP failed (no $\mathbf{E}_0$) — fall back to init, skip TTO.
  - Co-visible mask has `< 1` valid pixel.
- **Hyperparameters (Ours).**

  | Flag | Default | Meaning |
  |------|---------|---------|
  | `eval_pose_opt` | `True` | enable TTO |
  | `test_time_pose_opt_iter` | `100` | Adam iterations |
  | `eval_tto_lr` | `5e-3` | initial LR (cosine → `1e-4`) |

- **Reference code** (`method/gaussian_splats/train.py` TTO block).

```python
            if is_need_tto:
                with torch.enable_grad():
                    pose_adjust = CameraOptModule(1).to(device)
                    pose_adjust.zero_init()
                    pose_optimizer = torch.optim.Adam(
                        pose_adjust.parameters(),
                        lr=cfg.eval_tto_lr,
                        weight_decay=1e-4,
                    )
                    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                        pose_optimizer, T_max=cfg.test_time_pose_opt_iter, eta_min=1e-4
                    )

                    best_loss = float("inf")
                    best_params = None
                    dummy_ids = torch.zeros_like(data["image_id"].to(device))

                    for _ in range(cfg.test_time_pose_opt_iter):
                        adjusted_camtoworlds = pose_adjust(camtoworlds, dummy_ids)

                        colors_iter, _, _ = self.rasterize_splats(
                            camtoworlds=adjusted_camtoworlds,
                            Ks=Ks, width=width, height=height,
                            sh_degree=cfg.sh_degree,
                            near_plane=cfg.near_plane, far_plane=cfg.far_plane,
                        )

                        loss_map = F.l1_loss(colors_iter, pixels, reduction="none").mean(dim=-1)
                        loss = (loss_map * pose_opt_mask).sum() / valid_pose_opt_pixels

                        loss.backward()
                        pose_optimizer.step()
                        pose_optimizer.zero_grad(set_to_none=True)
                        scheduler.step()

                        if loss.item() < best_loss:
                            best_loss = loss.item()
                            best_params = {k: v.clone() for k, v in pose_adjust.state_dict().items()}
```

- **Porting checklist.**
  - [ ] Pose delta zero-initialised so iteration 0 reproduces the init pose.
  - [ ] `Adam(lr=5e-3, weight_decay=1e-4)`, single param group (no rot/trans split).
  - [ ] `CosineAnnealingLR(T_max=100, eta_min=1e-4)`.
  - [ ] 100 iterations, no early stopping.
  - [ ] Loss = **masked L1**: `(F.l1_loss(..., reduction='none') * mask).sum() / mask.sum().clamp(min=1)`.
  - [ ] No α-cull (no `alpha < 1e-3` zeroing of GT pixels).
  - [ ] Retain the **best iterate** (lowest loss), not the last.
  - [ ] Freeze all scene parameters — only the pose delta is learnable.
- **Pitfalls.**
  - Including unmasked pixels in the loss → TTO wanders to cover hallucinated regions.
  - Forgetting `with torch.enable_grad():` inside an eval loop wrapped in `torch.no_grad()`.
  - LR too high (`1e-2`+) → pose diverges from PnP init on textured scenes.
- **Unmasked / lower-pose variant.**
  - In the `+TTO` (no PnP) cells, $\mathbf{E}_0$ is the **init pose** (not a
    PnP output), since Step 4 is disabled. In the `init` cell, Step 6 is
    skipped entirely.
  - With `use_covisible_mask=False`, the photometric loss is **unmasked
    L1** — realized by passing an all-ones mask into the standard formula.
    All other TTO knobs are **identical** across mask levels.

---

### 3.7 Step 7 — Final render + masked metrics

- **Purpose.** Produce the reported $(\mathrm{PSNR}, \mathrm{SSIM}, \mathrm{LPIPS})$ for this test frame, restricted to $\Omega_\mathrm{c}$.
- **Inputs.** Final pose $\mathbf{E}^\star$; GT $\mathbf{I}_g$; mask $\Omega_\mathrm{c}$; renderer.
- **Outputs.** Three scalars plus saved PNGs for offline re-scoring.
- **Algorithm.**
  1. Render at $\mathbf{E}^\star$ → $\mathbf{I}_r$, clamp to `[0, 1]`.
  2. Save `test/ours_<S>/{gt,renders,mask}/<image_name>.png` verbatim.
  3. Expand mask to `(1, 3, H, W)`, feed into `MaskedEvaluator`:

  $$\mathrm{PSNR} = -10 \log_{10}\!\frac{\sum_\mathbf{u} \Omega_\mathrm{c}(\mathbf{u})\,\lVert \mathbf{I}_r - \mathbf{I}_g \rVert^2}{\sum_\mathbf{u} \Omega_\mathrm{c}(\mathbf{u})}$$

  $$\mathrm{SSIM} = \frac{\sum_\mathbf{u} \Omega_\mathrm{c}(\mathbf{u})\,\mathrm{ssim}_\mathrm{pix}(\mathbf{I}_r \odot \Omega_\mathrm{c},\, \mathbf{I}_g \odot \Omega_\mathrm{c})}{\sum_\mathbf{u} \Omega_\mathrm{c}(\mathbf{u})}$$

  $$\mathrm{LPIPS} = \frac{\sum_\mathbf{u} \Omega_\mathrm{c}(\mathbf{u})\,\mathrm{lpips}_\mathrm{pix}(2(\mathbf{I}_r\odot\Omega_\mathrm{c})-1,\, 2(\mathbf{I}_g\odot\Omega_\mathrm{c})-1)}{\sum_\mathbf{u} \Omega_\mathrm{c}(\mathbf{u})}$$

- **Hyperparameters.** None — the metrics are fixed:

  | Metric | Library / settings |
  |--------|--------------------|
  | PSNR   | explicit masked formula (above) |
  | SSIM   | `torchmetrics.StructuralSimilarityIndexMeasure(data_range=1.0, return_full_image=True)` |
  | LPIPS  | `lpips.LPIPS(net="vgg", spatial=True)` |

- **Reference code.**

```56:77:method/gaussian_splats/evaluator.py
class MaskedEvaluator(Evaluator):
    def __init__(self, crop_border=False):
        super().__init__(crop_border)
        self.psnr = lambda pred, gt, mask: -10 * torch.log10(
            ((pred - gt)**2 * mask).sum() / mask.sum().clamp_min(1e-6)
        )

        self._ssim = StructuralSimilarityIndexMeasure(data_range=1.0, return_full_image=True)
        self._lpips = lpips.LPIPS(net="vgg", spatial=True)

        self.metrics = {
            "psnr": self.psnr,
            "ssim": self.ssim,
            "lpips": self.lpips
        }

    def ssim(self, pred, gt, mask):
        _ssim_score, _ssim_pixels = self._ssim(pred * mask, gt * mask)
        return (_ssim_pixels * mask).sum() / mask.sum()

    def lpips(self, pred, gt, mask):
        return (self._lpips(self.norm(pred * mask), self.norm(gt * mask)) * mask).sum() / mask.sum()
```

- **Porting checklist.**
  - [ ] Use the *same* `MaskedEvaluator` class (or a byte-identical reimplementation) across all methods.
  - [ ] `crop_border=False` — masking already localises the valid region.
  - [ ] Save `gt/`, `renders/`, `mask/` as 8-bit PNGs so `metrics_unifi.py` can re-score exactly the same content later — follow the [Output file standard](04_output_standard.md) (naming, format, layout).
  - [ ] Skip frames where `mask.sum() < 1` (don't log a NaN or a zero metric).
- **Pitfalls.**
  - Passing a `(1, 1, H, W)` mask to an evaluator that expects `(1, 3, H, W)` → broadcasting silently works but gives a 3× wrong denominator in some implementations. Use `mask.unsqueeze(1).expand_as(pred)`.
  - Normalizing LPIPS inputs twice (once for image scaling, once for LPIPS's `self.norm`) — `MaskedEvaluator.norm(img) = img·2 − 1` is applied exactly once; don't pre-normalize.
  - Computing SSIM / LPIPS on the unmasked image then multiplying the scalar by `mask.mean()` is **not** equivalent — use the spatial maps and mean *within* the mask.
- **Unmasked / lower-pose variant.** Swap `MaskedEvaluator(crop_border=False)` for
  `Evaluator(crop_border=True)` from the same file. Specifically:

  - **Crop.** A 5 % border on each side is cropped off both the render
    and the GT before scoring — this matches the convention used by
    most community NVS baselines (InstantSplat, MipNeRF, etc.) and
    compensates for edge artefacts that every method shares. Masked
    scoring does not need this trick because $\Omega_\mathrm{c}$ already
    localises the valid region.
  - **Metrics formulas** are the standard (un-weighted) versions:

    $$\mathrm{PSNR} = -10 \log_{10}\!\big(\mathrm{mean}_\mathbf{u}\,\lVert\mathbf{I}_r - \mathbf{I}_g\rVert^2\big)$$

    with `torchmetrics.StructuralSimilarityIndexMeasure(data_range=1.0)`
    (scalar output, no `return_full_image`) and `LearnedPerceptualImagePatchSimilarity(net_type="vgg")`.
  - **Saved PNGs** (`test/ours_<S>/{gt,renders,mask}/`) are **still**
    emitted by `train.py`; the `mask/` sidecar is written when
    precomputed masks happen to be on disk, but the `unmasked` cells do not
    consume it at eval time. The downstream
    `metrics_unifi.py --use_eval_mask` flag is what actually gates mask
    use at re-scoring time (see
    [05_aggregation_and_tooling.md](05_aggregation_and_tooling.md)).
  - **Reference code.**

    ```15:54:method/gaussian_splats/evaluator.py
    class Evaluator(nn.Module):
        def __init__(self, crop_border=True):
            ...
            self.lpips = LearnedPerceptualImagePatchSimilarity(net_type="vgg")
            self.ssim = StructuralSimilarityIndexMeasure(data_range=1.0)
            self.psnr = lambda pred, gt: -10 * torch.log10(
                torch.mean((pred - gt) ** 2, dim=[1, 2, 3])
            ).mean()
            ...
            if self.crop_border:
                margin = 0.05
                ...
    ```

---

### 3.8 Summary: the canonical pair

The two most-reported cells of the grid are `(masked, +PnP+TTO, preset)`
and `(unmasked, +TTO, preset)`. Their per-step deltas, useful as a quick
porting reference, are:

| Step | `masked, +PnP+TTO` | `unmasked, +TTO` |
|------|------------------------------|----------------------------|
| Step 1 — initial render | closest-camera seed | closest-camera seed (unchanged) |
| Step 2 — 2D-2D matching | LightGlue + $\Omega_\mathrm{c}$ filter | **not executed** — `use_pnp_refinement=False` |
| Step 3 — 2D-3D lifting | position-map rasterisation | **not executed** |
| Step 4 — PnP-RANSAC | masked PnP; $\mathbf{E}_0$ from solver | **skipped**; $\mathbf{E}_0$ = init pose |
| Step 5 — co-visible mask | loaded, used in 2 / 6 / 7 | **not loaded** (`use_covisible_mask=False`) |
| Step 6 — TTO | masked L1 over $\Omega_\mathrm{c}$ | **unmasked L1** over the whole image; same 100 iters / 5e-3 lr / cosine schedule |
| Step 7 — metrics | `MaskedEvaluator(crop_border=False)` | `Evaluator(crop_border=True)` |
| Post-hoc rescore | `metrics_unifi.py --use_eval_mask` | `metrics_unifi.py` (no flag) |

DTU submission-mask handling (drop-frame policy) and every knob inside
the TTO optimiser are unchanged across cells. The intermediate cells
`(masked, +TTO)` and `(unmasked, +PnP+TTO)` flip exactly one axis at a
time relative to this pair.
