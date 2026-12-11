# Plan: Unify & Port Test-Time Pose Optimization (TTO)

## Context

Test-Time Pose Optimization (TTO) photometrically refines the target test
pose before metrics are computed. It is a load-bearing part of the
`(method, mask, pose, resolution)` evaluation factorial documented in
`docs/evaluation_protocol/02_protocols.md` (the `+TTO` / `+PnP+TTO` pose
levels). Today, **every method implements TTO with different settings**, so
"+TTO" does not mean the same thing across methods and the head-to-head
comparison is biased by the optimizer, not the method:

| Aspect | Ours (`train.py`, `utils.py`) | Flash3D (`model.py`) | NoPoSplat (`evaluate_unifi.py`) |
|---|---|---|---|
| Param | 6D rot + 3D trans, right-mul on c2w | se(3) exp, left-mul on w2c | se(3) exp, left-mul on w2c |
| Optimizer | Adam lr=5e-3 wd=1e-4 | AdamW betas(.9,.98) rot=trans=1e-4 | Adam rot=trans=5e-3, no wd |
| Schedule | CosineAnnealing→1e-4 | LinearLR 1.0→0.001 | none |
| Iters | 100 | 100 | 100 |
| Loss | **masked L1 + α<1e-3 cull** | MSE (+LPIPS w=0) | **unmasked MSE** |
| Best-iterate | yes | yes | **no** |
| Mask in loss | yes | optional | **no** (masks loaded but never passed to `tto_target`) |

This task defines **one canonical TTO standard**, documents it, and ports
**Ours, Flash3D, NoPoSplat, and ViewCrafter** to it. **MVSplat** keeps its
existing TTO but is flagged with an **asterisk** in the docs (its loop optimizes
a *self-consistency* loss on context views, not target-pose photometric — a
fundamentally different objective that can't be conformed without a rewrite, so
it is reported as non-conforming rather than ported). PnP is owned by a separate
agent — **do not touch PnP code**; TTO only consumes an externally-supplied init
pose `E_0`.

### Decisions (confirmed with user)
1. **Pose parameterization: keep each method's NATIVE update** (Ours stays 6D
   right-mul; Flash3D/NoPoSplat stay se(3) exp). Easiest, no rewrite of the
   working method, no Ours regression risk. We unify everything *around* the
   parameterization.
2. **Canonical loss = masked L1** (Ours' objective). **No alpha culling** —
   dropped everywhere (including Ours), so all three are identical and there is
   no alpha caveat / renderer-alpha dependency.
3. **Per-method copies** — no shared module; each method keeps its own loop,
   hand-conformed to the documented standard.

---

## The Canonical TTO Standard (v1)

Everything below is fixed across methods; only the (native) pose update and the
(native) renderer differ.

| Knob | Canonical value | Notes |
|---|---|---|
| Init pose `E_0` | **input argument** | from PnP / dataset / closest-cam; TTO never calls PnP itself |
| Delta init | zero (iter-0 render == init render) | |
| Optimizer | Adam, **single** lr = `5e-3`, weight_decay = `1e-4` | single lr; rot/trans split removed |
| Iterations | `100` | fixed (no twist-norm early stop, for comparability) |
| Schedule | `CosineAnnealingLR(T_max=100, eta_min=1e-4)` | |
| Loss | **masked L1**, weighted mean `(L1_map*mask).sum()/mask.sum().clamp_min(1)` | unmasked cell = all-ones mask |
| α-cull | **none** | dropped everywhere — no alpha dependency, identical across methods |
| Best-iterate | **required** — restore the lowest-loss delta | |
| Skip conditions | TTO disabled; PnP failed (fall back to init, skip TTO); masked cell with `mask.sum()<1` | matches `02_protocols.md` §2.7 |

The mask axis (`unmasked`/`masked`) is realized by passing an all-ones vs
covisible mask into the loss — it is **not** a separate TTO knob.

---

## Implementation

### A. Ours — `method/gaussian_splats/`
Already the reference; smallest change.
- `config.py:255-260` — keep `eval_pose_opt`, `test_time_pose_opt_iter=100`,
  `eval_tto_lr=5e-3` as the **canonical key names**. No change expected.
- `train.py:1094-1158` — already Adam(5e-3, wd=1e-4) + cosine→1e-4 + masked L1
  + best-restore. **Remove the existing α<1e-3 GT-pixel zeroing** (lines ~1133-1135)
  so Ours matches the no-α-cull standard. Ensure weighted-mean formula is exactly
  `(L1*mask).sum()/mask.sum().clamp_min(1)`.
- `utils.py:28-64` (`CameraOptModule`) — unchanged (native 6D kept).

### B. Flash3D — `baselines/flash3d/`
- `models/model.py:608-746` (`render_images`) — replace the bespoke loop:
  - Optimizer: `AdamW`+split-lr → **`Adam(lr=5e-3, weight_decay=1e-4)`**, single param group.
  - Schedule: `LinearLR` → **`CosineAnnealingLR(T_max=100, eta_min=1e-4)`**.
  - Loss: **MSE → masked L1** (weighted-mean formula); keep the existing
    `is_pose_opt_masked` mask wiring as the mask source.
  - Keep best-pose tracking (already present); keep native se(3) `update_pose`
    (`model.py:1088-1147`) and the rasterizer untouched.
  - No α-cull (standard drops it).
- `configs/config.yaml:28-72` — collapse `rot_opt_lr`/`trans_opt_lr` → single
  `tto_lr: 5e-3`; `pose_align_steps: 100`; add `weight_decay: 1e-4`.
- Init contract already satisfied (`current_transform` is the input).

### C. NoPoSplat — `baselines/noposplat/` (largest change)
- `evaluate_unifi.py:376-446` (`tto_target`):
  - **Add a `masks` argument** and wire `masks[ti]` (loaded at `:512-519`)
    through the call site (`:543-558`); today masks are loaded but dropped.
  - Loss: **unmasked MSE → masked L1** (weighted-mean formula).
  - Optimizer: keep `Adam` but **single lr=5e-3 + weight_decay=1e-4**.
  - **Add `CosineAnnealingLR(T_max=100, eta_min=1e-4)`** (none today).
  - **Add per-view best-iterate tracking** (none today).
  - Accumulate a single twist via the native `update_pose`/`SE3_exp`
    (`src/misc/cam_utils.py:103-137`); keep `decoder_splatting_cuda.py:37-68`
    untouched.
  - No α-cull (standard drops it).
- CLI `:639-641` — keep `--tto-steps 100`; collapse `--rot-lr`/`--trans-lr` →
  `--tto-lr 5e-3` (retain old flags as aliases so `gen_jobs.sh:89` keeps working).
- Init (`tgt_c2w`, `:526-540`) already passed in (PnP in P4, GT/closest in P3).

### D. ViewCrafter — `baselines/viewcrafter/`
- `viewcrafter_pnp_tto.py` (TTO block, ~`:960-1010`) — align to the standard:
  - Optimizer: split rot/trans lr → **single Adam lr=5e-3, weight_decay=1e-4**.
  - Iters: `tto_steps` 30 → **100**. Add **`CosineAnnealingLR(T_max=100, eta_min=1e-4)`**.
  - Loss: drop LPIPS, use **masked L1** (weighted-mean formula); wire the
    covisible mask into the loss (currently `use_lpips=True`).
  - Add best-iterate tracking if absent.
  - Keep the native Lie se(3) update (`_SE3_exp_cam`/`_update_pose_c2w`) and the
    pytorch3d point-cloud renderer untouched. Keep the existing twist-norm
    clamps (θ>3.0, ρ>1.0) — they are a numerical guard, not a TTO knob.
  - No α-cull.
- Init contract already satisfied (renders → PnP → TTO; init pose is the input).
- Resolution caveat unchanged: ViewCrafter is fixed 576×1024 (no 256² cell).

### E. MVSplat — NOT ported (asterisk)
- `src/scripts/eval_pnp_tto.py:187-258` (`tto_refine_poses`) optimizes a
  **self-consistency** photometric loss on the *context* views, not the target
  pose. Conforming it means replacing the objective entirely — out of scope.
- **No code change.** Document in `02_protocols.md` / `03_pipeline.md` with an
  asterisk: "MVSplat TTO is non-conforming (self-consistency objective); its
  +TTO numbers are not directly comparable to the standardized methods."

**All renderers stay untouched.**

---

## Documentation Deliverable

Edit the existing `docs/evaluation_protocol/` set (do **not** start a new doc tree):
1. `03_pipeline.md` §3.6 (Step 6 = TTO) — promote prose into a normative
   **"TTO Standard v1"** table (the knob table above) plus a **"native
   deviations"** table — the only remaining deviation is the pose
   parameterization (Ours=6D right-mul, Flash3D/NoPoSplat=se(3) left-mul); loss,
   optimizer, schedule, iters, best-iterate, and no-α-cull are identical.
2. `06_porting_and_config.md` Step 6 — expand into a full **conformance
   checklist** a future method ticks (init-as-input, Adam 5e-3 wd 1e-4, cosine,
   100 iters, masked L1, best-iterate, skip conditions).
3. `02_protocols.md` §2.5 — update the TTO-defaults table to the canonical key
   names; note the standard is shared across **Ours/Flash3D/NoPoSplat/ViewCrafter**.
   Add an **asterisk footnote for MVSplat** (non-conforming self-consistency
   objective). List CogNVS as gradient-free / "may adopt later" (out of scope).

---

## Verification (RE10k scene `000c3ab189999a83`)

1. **Masked-loss sanity (per method):** iter-0 masked-L1 equals the
   weighted-mean formula; loss is monotone-ish decreasing over 100 iters;
   unmasked == all-ones mask reproduces plain mean.
2. **Convergence parity:** feed the same known SE(3) offset as `E_0` to all
   three; assert best-loss < iter-0 loss and the recovered pose error shrinks
   vs init. Deltas need not be identical (renderer numerics differ) but should
   move in the same direction / same order of magnitude. Log per-iter loss.
3. **Ours regression guard:** confirm Ours' existing `(masked,+PnP+TTO,native)`
   number is unchanged beyond noise (only risk if §A required edits).
4. **End-to-end:** run `(masked, +PnP+TTO, native)` for each ported method with
   the PnP-agent's init (Ours flags / Flash3D `optimize_pose:true` /
   NoPoSplat `--mode p4` / ViewCrafter TTO script), save renders, score **only**
   via `metrics_unifi.py --use_eval_mask`. Confirm +TTO ≥ init/+PnP-only and that
   Flash3D/NoPoSplat/ViewCrafter numbers move toward Ours-style behavior
   post-port. (MVSplat unchanged — spot-check only that its run still produces
   renders.)

## Critical Files
- `method/gaussian_splats/train.py`, `utils.py`, `config.py`
- `baselines/flash3d/models/model.py`, `configs/config.yaml`
- `baselines/noposplat/evaluate_unifi.py`, `src/misc/cam_utils.py`
- `baselines/viewcrafter/viewcrafter_pnp_tto.py`
- `docs/evaluation_protocol/03_pipeline.md`, `06_porting_and_config.md`, `02_protocols.md`

## Out of Scope
- PnP code (separate agent).
- MVSplat (kept as-is, asterisked as non-conforming) and CogNVS (gradient-free).
- Any renderer changes.
