# 1. Preconditions — what your method must expose

Evaluation in this repository is a **four-axis factorial** over
`(method, mask, pose, resolution)`. What a method can expose determines
**which cells of the grid it can populate**; a method is dropped from any
cell it cannot structurally run.

- **Mask axis** (`unmasked` / `masked`) — whether the co-visible mask
$\Omega_\mathrm{c}$ is used in Steps 2 / 6 / 7. Requires precomputed
`test_covisible/*_mask.png` for the `masked` level.
- **Pose axis** (`init` / `+TTO` / `+PnP+TTO` / `GT`) — how far the target
test pose is refined. `+PnP` needs a per-pixel 3D position; `+TTO` needs
a differentiable render w.r.t. pose; `GT` is only for CogNVS.
**`init` is listed for reference only and is not run as an experiment**
— only `+TTO`, `+PnP+TTO`, and `GT` cells are produced and reported.
- **Resolution axis** (`preset` / `256²` / `native`) — the render/scoring
canvas. `preset` is the dataset-side default, `256²` is the centre-square
crop, and `native` is the method's checkpoint training resolution
(method-specific; aliases `preset` or `256²` when they coincide).
Fixed-resolution architectures support only their `native` level.

The full axis definitions, feasibility grid, why pose levels require
separate per-test-frame *runs*, shared-checkpoint workflow, flag tables,
and reporting convention live in [02_protocols.md](02_protocols.md).

The rest of this directory is **axis-agnostic mechanics**:

- [03_pipeline.md](03_pipeline.md) specifies the per-test-frame pipeline
as a seven-step recipe with per-step **mask-axis** and **pose-axis**
variant callouts. The `masked, +PnP+TTO` cell uses every step as
written; lower-pose cells skip the PnP branch and the `unmasked` level
drops $\Omega_\mathrm{c}$ from Steps 2, 6, 7.
- [04_output_standard.md](04_output_standard.md) is the on-disk layout
every cell must emit (identical directory tree, identical filenames).
- [05_aggregation_and_tooling.md](05_aggregation_and_tooling.md) covers
post-hoc re-scoring — same tool (`metrics_unifi.py`) for every cell,
with `--use_eval_mask` realizing the mask axis.
- [06_porting_and_config.md](06_porting_and_config.md) is the porting
checklist.

---

## 1.1 Per-method preconditions → populated cells

Before porting, verify which capabilities your method supports. Each
missing capability removes a level of an axis (and thus a slice of cells).


| Capability                                                                             | Used by                                        | If missing                                                                                                                                                            |
| -------------------------------------------------------------------------------------- | ---------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Render an image at an **arbitrary** camera pose $\mathbf{E} \in SE(3)$                 | every cell (Steps 1, 6, 7)                     | no cells can be produced.                                                                                                                                             |
| Expose a **per-pixel 3D position** $\mathbf{X}(\mathbf{u})$ consistent with the render | the `+PnP+TTO` pose level (Step 3)             | drop the `+PnP+TTO` cells; fall back to **2D-2D relative-pose** estimation (paper § 3, LVSM footnote) as a flagged best-effort, or report only `init` / `+TTO` poses. |
| **Differentiable render** w.r.t. pose (gradient of RGB w.r.t. $\mathbf{E}$)            | the `+TTO` and `+PnP+TTO` pose levels (Step 6) | drop the `+TTO` levels; report `init` (or `+PnP`-only) poses.                                                                                                         |
| Known intrinsics `K` per test view                                                     | every cell (Steps 3, 4, 7)                     | no cells can be produced.                                                                                                                                             |
| Accept an external initial pose                                                        | every cell (Step 1)                            | initialise from the dataset/closest-camera pose; note in the ablation.                                                                                                |
| Accept an external checkpoint and run eval-only                                        | every cell, via `--ckpt`                       | train once per cell (wasteful but valid); see [02_protocols.md § 2.3](02_protocols.md#23-shared-checkpoint-workflow).                                                 |
| Load a precomputed co-visible mask PNG                                                 | the `masked` mask level (Steps 2, 6, 7)        | report only `unmasked` cells; re-run data preprocessing to generate the masks before attempting `masked`.                                                             |
| Fixed-resolution architecture only                                                     | resolution axis                                | drop the unsupported resolution level (ViewCrafter → `preset` only; LVSM → `256²` only; Flash3D → `preset` only, locked to 256×384).                                      |
| **No pose-estimation step** (GT pose fed as conditioning)                              | pose axis                                      | the method only populates the `GT` column (only applicable to CogNVS).                                                                                                   |


Each baseline under `baselines/<name>/` documents, in its own
`README.md`, which capabilities it supports and which
cells it therefore populates. The paper reports the cells, not a fixed
pair; a method simply leaves its infeasible cells blank (with a footnote)
or fills them with a flagged best-effort substitute.