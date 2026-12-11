# Evaluation Protocol

Porting-oriented specification of the single-image novel-view-synthesis
evaluation used in this repo. Evaluation is reported as a **four-axis
factorial** — every reportable number is one cell

```
(method, mask, pose, resolution)
```

Evaluation is **only** described in terms of these axes. Earlier work
bundled fixed mask + pose + resolution combinations into named presets;
the factorial replaces those bundles outright. Reporting the full grid
also exposes the in-between cells a fixed bundle would hide, which isolate
the *individual* contribution of the mask and of PnP rather than
confounding them.

## The four axes

| Axis | Levels | Mechanism |
|------|--------|-----------|
| **Method** | `ours (GS)`, `flash3d`, `depthsplat`, `mvsplat`, `lvsm`, `viewcrafter`, `cognvs` | one ported eval pipeline per method |
| **Mask** | `unmasked` · `masked` | the co-visible mask $\Omega_\mathrm{c}$ governs Steps 2 / 6 / 7 *together* (not just the metric) |
| **Pose** | `init` (reference only — not run) · `+TTO` · `+PnP+TTO` · `GT` (only applicable to CogNVS) | how the target test pose is obtained |
| **Resolution** | `preset` · `256²` · `native` | `preset` = re10k 640×360, dtu 640×512, re10k-viewcrafter 960×540, tnt-viewcrafter 1024×576, dl3dv10 960×540; `256²` = centre-square crop; `native` = method's checkpoint training resolution (e.g. Flash3D 256×384, ViewCrafter 576×1024) |

A method is **dropped** from any cell it cannot structurally run (no 3D
scene → no PnP; fixed-resolution architecture → no 256²). Where a drop
would empty an interesting comparison, a **best-effort substitute** is run
and **explicitly flagged** — never silently mixed into an estimated-pose row.

- **Paper write-up:** `paper/sections/3_eval_protocol.tex` (authoritative math and prose for the masked / `+PnP+TTO` cell).
- **Reference implementation:** `method/gaussian_splats/` + `evaluation/` in this repo.
- **This document:** implementation companion for someone *porting the eval pipeline to a new method* (new baseline directory, or external repo). Every pipeline step lists inputs, outputs, algorithm, hyperparameters, reference code, a porting checklist, and pitfalls, plus explicit **mask-axis** and **pose-axis** variant callouts.

> **Scope.** Everything below describes the pipeline *as implemented under `method/`*. Baselines follow the same axes — see `02_protocols.md` and each `baselines/<name>/README.md` for ported variants.

---

## Contents

1. [Preconditions](01_overview.md) — what your method must expose, and which axis cells it can therefore populate.
2. [The reporting axes](02_protocols.md) — mask / pose / resolution definitions, the feasibility grid, why pose levels need separate *runs*, shared-checkpoint workflow, flag tables, reporting convention, and the commonly-reported cells.
3. [Per-test-frame pipeline](03_pipeline.md) — the seven-step recipe, with per-step mask-axis and pose-axis variant callouts.
4. [Output file standard](04_output_standard.md) — on-disk layout every cell must emit.
5. [Aggregation and post-hoc tooling](05_aggregation_and_tooling.md) — `metrics_unifi.py` and friends; `--use_eval_mask` is the mask axis at re-scoring time.
6. [Porting checklist, configuration, and reference files](06_porting_and_config.md) — one-page compliance checklist for new methods and baselines.
7. [Canonical PnP standard](07_pnp_standard.md) — the pinned matcher / RANSAC settings every PnP-capable method must share, the per-method deviation audit, and the porting order.

---

## 0. TL;DR

Seven steps per test frame. The **mask** axis toggles whether $\Omega_\mathrm{c}$
is used in Steps 2 / 6 / 7; the **pose** axis selects how far the target
pose is refined (Steps 4 and 6):

| # | Step | `masked, +PnP+TTO` | `unmasked, +TTO` |
|---|------|--------------------|------------------|
| 1 | Best-effort initial render | closest-seen pose | closest-seen pose |
| 2 | 2D-2D correspondences | **LightGlue + SuperPoint**, filtered by $\Omega_\mathrm{c}$ | *not executed* (pose has no PnP) |
| 3 | 2D-to-3D lifting from rendered pixels | $\mathbf{X}(\mathbf{u}) = \sum_i T_i\alpha_i\mathbf{x}_i$ | *not executed* |
| 4 | Pose $\mathbf{E}_0$ via masked PnP-RANSAC | `cv2.solvePnPRansac` | **skipped**; $\mathbf{E}_0$ = init pose |
| 5 | Co-visible region $\Omega_\mathrm{c}$ | precomputed mask (`test_covisible/*_mask.png`), reused in 2 / 6 / 7 | not loaded |
| 6 | Test-time optimization in $se(3)$ | Adam on **masked L1**, 100 iters, lr 5e-3, CosineAnneal → 1e-4 | Adam on **unmasked L1**, same 100 iters / 5e-3 / cosine |
| 7 | Final render → PSNR / SSIM / LPIPS | **masked**, `MaskedEvaluator(crop_border=False)` | **unmasked**, `Evaluator(crop_border=True)` (5 % border crop) |

Post-hoc scene-balanced macro average via `metrics_unifi.py`; add
`--use_eval_mask` **iff** the cell's mask axis is `masked`.

The two columns above are the **canonical pair** of cells:
`(unmasked, +TTO, preset)` and `(masked, +PnP+TTO, preset)`. A port is
considered complete when, for every cell its method can structurally run:

1. A result tree is produced under `<repo_root>/results/<method-or-baseline>/<cell-exp>/<dataset>/<scene>/` (one experiment name per cell — see [02_protocols.md § 2.6](02_protocols.md#26-reporting-convention)).
2. All artifacts in the [Output file standard](04_output_standard.md) are present.
3. `evaluation/metrics_unifi.py --base_path ...` reproduces the reported numbers from the saved `(gt, pred, mask)` triplets, with `--use_eval_mask` set iff the cell's mask axis is `masked`.
