# 4. Aggregation — scene-balanced macro average

| Consumer | Aggregation | Source |
|----------|-------------|--------|
| Training-time console / `stats/test_step<S>.json` (optional) / TB | frame-weighted mean *within a scene* (no cross-scene mean) | `train.py::eval()` |
| `parse_result.py --mode nested` / `metrics` | scene mean (each scene's stats JSON is one row; mean across rows) — requires `stats/test_step<S>.json` to be present | `parse_result.py` |
| **`metrics_unifi.py`** | **scene-balanced macro average** — explicit two-step mean (frame → scene → overall) | `metrics_unifi.py` |
| `summarize_metrics.py` | inherits from the CSV it was fed (usually nested) | `summarize_metrics.py` |

**For anything going into the paper, rebuttal, or an A/B roll-up: use `metrics_unifi.py`.** Scene sizes differ by an order of magnitude across datasets; a flat mean silently over-weights the denser ones.

**Why macro (not micro).** DTU has ~40 test views per scene, RE10k has ~3. Under a micro average (mean over all frames), DTU scores would dominate the overall number by ~13×, obscuring RE10k failures. Under the macro average, each scene contributes equally, and each dataset contributes in proportion to its scene count.

**`--use_eval_mask` is the mask axis, not a free toggle.** The flag picks
which evaluator to use at re-scoring time:

| Flag | Evaluator | Matches |
|------|-----------|---------|
| omitted | `Evaluator(crop_border=True)` | `unmasked` cells |
| set | `MaskedEvaluator(crop_border=False)` | `masked` cells |

Each tree under `results/method/<exp>/` was produced for exactly one
`(mask, pose)` cell; the PNGs in `renders/` encode a pose that was refined
*under that cell's* Step-2 / Step-6 mask usage. Running
`metrics_unifi.py --use_eval_mask` on an `unmasked`-cell tree (or omitting
it on a `masked`-cell tree) scores the wrong image under the wrong
aggregation. See [02_protocols.md](02_protocols.md) for the axis
definitions and the shared-checkpoint workflow that produces the cells.

---

# 5. Post-hoc tooling

| Script | Purpose | Command sketch |
|--------|---------|----------------|
| `evaluation/metrics_unifi.py` | Re-score saved `(gt, pred[, mask])` with scene-balanced aggregation | `python evaluation/metrics_unifi.py --base_path ../../results/<...>/<dataset> --use_eval_mask --output_csv <...>.csv` |
| `evaluation/parse_result.py` | Parse `stats/test_step*.json` (when emitted by `train.py`) into tables / plots / CSV / cleanup | `python evaluation/parse_result.py --mode nested --result-dir ../../results/<...> --output <...>.csv` |
| `evaluation/summarize_metrics.py` | Format parsed CSV into publication table | `python evaluation/summarize_metrics.py raw_metrics.csv -o summary.csv` |
| `evaluation/compare_ab.py` | Per-image 3×3 A vs B visual comparison | `python evaluation/compare_ab.py --a <A> --b <B> --name-a A --name-b B --output <...>/comparisons/A_vs_B` |

Full recipe (train once, eval the canonical pair of cells, score each with
the matching `metrics_unifi.py` flag):

```bash
conda activate <env>   # the method's training env

cd method/gaussian_splats

# 1. Train + masked/+PnP+TTO eval (writes stats/, test/ours_<S>/, tb/, ckpts/)
python generate_all_datasets_sbatch.py \
    --preset-json ../examples/<exp>_masked_pnptto.json \
    --output-dir ../jobs/<exp>_masked_pnptto \
    --result-base-dir ../../results/method/<exp>_masked_pnptto \
    --on <partition> --time 2:00:00 --tasks-per-sbatch 1

# 2. unmasked/+TTO eval-only from the same checkpoint (ckpt reused via preset)
python generate_all_datasets_sbatch.py \
    --preset-json ../examples/<exp>_unmasked_tto.json \
    --output-dir ../jobs/<exp>_unmasked_tto \
    --result-base-dir ../../results/method/<exp>_unmasked_tto \
    --on <partition> --time 1:00:00 --tasks-per-sbatch 1

cd ..

# 3a. Fast path — parse stats JSONs for each cell separately
python evaluation/parse_result.py --mode nested \
    --result-dir ../results/method/<exp>_masked_pnptto \
    --output ../results/method/<exp>_masked_pnptto/metrics.csv
python evaluation/parse_result.py --mode nested \
    --result-dir ../results/method/<exp>_unmasked_tto \
    --output ../results/method/<exp>_unmasked_tto/metrics.csv

# 3b. Publication-grade path — re-score PNGs with the matching mask flag
# masked cell:
python evaluation/metrics_unifi.py \
    --base_path ../results/method/<exp>_masked_pnptto/<dataset> \
    --use_eval_mask \
    --output_csv ../results/method/<exp>_masked_pnptto/<dataset>/metrics_unifi.csv
# unmasked cell:
python evaluation/metrics_unifi.py \
    --base_path ../results/method/<exp>_unmasked_tto/<dataset> \
    --output_csv ../results/method/<exp>_unmasked_tto/<dataset>/metrics_unifi.csv

# 4. Plots, tables, A/B panels — operate within a single cell tree
python evaluation/parse_result.py --mode plot \
    --result-dir ../results/method/<exp>_masked_pnptto
python evaluation/summarize_metrics.py \
    ../results/method/<exp>_masked_pnptto/metrics.csv \
    -o ../results/method/<exp>_masked_pnptto/summary.csv
python evaluation/compare_ab.py \
    --a ../results/method/baseline_masked_pnptto \
    --b ../results/method/<exp>_masked_pnptto \
    --name-a baseline --name-b <exp> \
    --output ../results/method/<exp>_masked_pnptto/comparisons/baseline_vs_<exp>
```

**Never compare cells with different `(mask, pose, resolution)` coordinates
in a paper row or A/B panel** — the mask / pose-refinement differential
dwarfs the actual experimental variable. Hold the cell fixed within any
single comparison.
