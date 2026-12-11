#!/usr/bin/env python3
"""Unified Stage 1 shell-script generator: JSON splits → canonical COLMAP format.

Generates a shell script that runs each dataset parser in sequence.

Run from the repo root::

    python -m src.data.build_canonical --dataset re10k --output run_build_canonical.sh
    python -m src.data.build_canonical --dataset all --output run_build_canonical.sh
    python -m src.data.build_canonical --dataset dl3dv10 --output run_build_canonical.sh
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional

from src.data.utils.script_env import add_conda_prefix_arg, conda_activate_lines, resolve_conda_prefix

# ---------------------------------------------------------------------------
# Per-dataset configuration
# ---------------------------------------------------------------------------

_MONOREPO_ROOT = Path(__file__).resolve().parents[2]
_ASSETS_RELROOT = "assets"

# Official DTU submission (idr) foreground-object masks, laid out as
# idrmasks/<scan>/<id:03d>.png. The DTU canonical eval mask is
# `covisible AND object`, so the parser intersects each covisibility mask with
# the matching object mask from here.
_DTU_SUBMISSION_MASKS = f"{_ASSETS_RELROOT}/raw/dtu_idrmasks"

DATASET_CONFIGS: Dict[str, dict] = {
    "re10k": {
        "parser_module": "src.data.datasets.re10k.parse_json",
        "data_dir": f"{_ASSETS_RELROOT}/raw/re10k",
        "output_subdir": "re10k",
        "extra_flags": ["--compute_visibility_masks"],
        "mode": "json",
    },
    "re10k-viewcrafter": {
        "parser_module": "src.data.datasets.re10k.parse_dir",
        "data_dir": None,  # each numbered subdir IS the data_dir (from raw_root)
        "output_subdir": "re10k-viewcrafter",
        "extra_flags": ["--compute_visibility_masks"],
        "mode": "dir_numbered",
    },
    "dl3dv10": {
        "parser_module": "src.data.datasets.dl3dv.parse_json",
        "data_dir": f"{_ASSETS_RELROOT}/raw/dl3dv10",
        "output_subdir": "dl3dv10",
        "extra_flags": ["--compute_visibility_masks"],
        "mode": "json",
    },
    "dtu": {
        "parser_module": "src.data.datasets.dtu.parse_json",
        "data_dir": f"{_ASSETS_RELROOT}/raw/dtu",
        "output_subdir": "dtu",
        "extra_flags": [
            "--compute_visibility_masks",
            "--submission_masks_dir", _DTU_SUBMISSION_MASKS,
        ],
        "mode": "json",
    },
    "tnt-viewcrafter": {
        "parser_module": "src.data.datasets.tnt.parse_dir",
        "data_dir": None,  # each scene subdir IS the data_dir (from raw_root)
        "output_subdir": "tnt-viewcrafter",
        "extra_flags": ["--compute_visibility_masks"],
        "mode": "dir_scene",
    },
}

DEFAULT_JSON_ROOT = f"{_ASSETS_RELROOT}/splits"
DEFAULT_RAW_ROOT = f"{_ASSETS_RELROOT}/raw"
DEFAULT_OUTPUT_ROOT = f"{_ASSETS_RELROOT}/data/canonical/"
DEFAULT_SQUARE_OUTPUT_ROOT = f"{_ASSETS_RELROOT}/data/canonical_square/"


def build_commands_json(
    cfg: dict,
    json_root: Path,
    output_root: Path,
    extra_args: List[str],
) -> List[str]:
    """Return shell command lines for JSON-split parsers (re10k, dl3dv10, dtu)."""
    dataset_json_dir = json_root / cfg["output_subdir"]
    if not dataset_json_dir.exists():
        print(f"Warning: JSON directory does not exist: {dataset_json_dir}", file=sys.stderr)
        return []

    json_files = sorted(dataset_json_dir.glob("*.json"))
    output_dir = str(output_root / cfg["output_subdir"])
    lines = []
    for json_file in json_files:
        parts = (
            ["python", "-m", cfg["parser_module"]]
            + ["--json_file", str(json_file)]
            + ["--data_dir", cfg["data_dir"]]
            + ["--output_dir", output_dir]
            + cfg["extra_flags"]
            + extra_args
        )
        lines.append(" ".join(parts))
    return lines


def build_commands_dir_numbered(
    cfg: dict,
    json_root: Path,
    output_root: Path,
    extra_args: List[str],
    raw_root: Optional[Path] = None,
) -> List[str]:
    """Return shell command lines for numbered-dir parsers (re10k-viewcrafter)."""
    dataset_dir = (raw_root if raw_root else json_root) / cfg["output_subdir"]
    split_dir = json_root / cfg["output_subdir"]
    if not dataset_dir.exists():
        print(f"Warning: directory does not exist: {dataset_dir}", file=sys.stderr)
        return []

    subdirs = sorted(p for p in dataset_dir.iterdir() if p.is_dir())
    output_dir = str(output_root / cfg["output_subdir"])
    lines = []
    for subdir in subdirs:
        split_json = split_dir / f"{subdir.name}.json"
        if not split_json.exists():
            print(f"Warning: split file not found, skipping: {split_json}", file=sys.stderr)
            continue
        parts = (
            ["python", "-m", cfg["parser_module"]]
            + ["--data_dir", str(subdir)]
            + ["--output_dir", output_dir]
            + ["--split_json", str(split_json)]
            + cfg["extra_flags"]
            + extra_args
        )
        lines.append(" ".join(parts))
    return lines


def build_commands_dir_scene(
    cfg: dict,
    json_root: Path,
    output_root: Path,
    extra_args: List[str],
    raw_root: Optional[Path] = None,
) -> List[str]:
    """Return shell command lines for directory parsers (tnt-viewcrafter)."""
    dataset_dir = (raw_root if raw_root else json_root) / cfg["output_subdir"]
    split_dir = json_root / cfg["output_subdir"]
    if not dataset_dir.exists():
        print(f"Warning: directory does not exist: {dataset_dir}", file=sys.stderr)
        return []

    scene_dirs = sorted(p for p in dataset_dir.iterdir() if p.is_dir())
    output_dir = str(output_root / cfg["output_subdir"])
    lines = []
    for scene_dir in scene_dirs:
        split_json = split_dir / f"{scene_dir.name}.json"
        if not split_json.exists():
            print(f"Warning: split file not found, skipping: {split_json}", file=sys.stderr)
            continue
        parts = (
            ["python", "-m", cfg["parser_module"]]
            + ["--data_dir", str(scene_dir)]
            + ["--output_dir", output_dir]
            + ["--split_json", str(split_json)]
            + cfg["extra_flags"]
            + extra_args
        )
        lines.append(" ".join(parts))
    return lines


BUILDERS = {
    "json": build_commands_json,
    "dir_numbered": build_commands_dir_numbered,
    "dir_scene": build_commands_dir_scene,
}


def collect_commands(
    dataset_name: str,
    json_root: Path,
    output_root: Path,
    extra_args: Optional[List[str]] = None,
    raw_root: Optional[Path] = None,
) -> List[str]:
    """Collect all shell command lines for one dataset."""
    cfg = DATASET_CONFIGS[dataset_name]
    builder = BUILDERS[cfg["mode"]]
    if cfg["mode"] in ("dir_numbered", "dir_scene"):
        return builder(cfg, json_root, output_root, extra_args or [], raw_root=raw_root)
    return builder(cfg, json_root, output_root, extra_args or [])




def generate_script(
    datasets: List[str],
    json_root: Path,
    output_root: Path,
    extra_args: Optional[List[str]] = None,
    raw_root: Optional[Path] = None,
    *,
    conda_prefix: Optional[str] = None,
    square_finalizer: Optional[str] = None,
) -> str:
    """Build the full shell script content."""
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "",
        f"# Generated by {Path(__file__).name}",
        f"# Datasets: {', '.join(datasets)}",
        "",
        *conda_activate_lines(conda_prefix),
        # Defragment the CUDA allocator: DUSt3R global alignment on 50+-frame
        # scenes (esp. --square_crop) can OOM not from peak usage but from
        # reserved-but-unallocated fragments failing a large contiguous alloc.
        "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
        "",
    ]

    for ds in datasets:
        cmds = collect_commands(ds, json_root, output_root, extra_args, raw_root)
        if not cmds:
            lines.append(f"# [{ds}] no scenes found — skipped")
            lines.append("")
            continue
        lines.append(f"# {'='*56}")
        lines.append(f"# {ds}  ({len(cmds)} scene(s))")
        lines.append(f"# {'='*56}")
        lines.extend(cmds)
        lines.append("")

    if square_finalizer:
        lines.append(f"# {'='*56}")
        lines.append("# Finalize square intrinsics: propagate native canonical")
        lines.append("# intrinsics (centre-crop + uniform resize) into the square")
        lines.append("# tree, matching every other method. DUSt3R re-estimates a 4:3")
        lines.append("# working canvas on square inputs, so its per-axis rescale bakes")
        lines.append("# in a spurious fy/fx=4/3 (#282); this overwrites it. GPU-free.")
        lines.append(f"# {'='*56}")
        lines.append(square_finalizer)
        lines.append("")

    return "\n".join(lines)


def generate_slurm_array_script(
    datasets: List[str],
    json_root: Path,
    output_root: Path,
    extra_args: Optional[List[str]] = None,
    raw_root: Optional[Path] = None,
    *,
    partition: str = "ubcml,snubfin",
    time_limit: str = "2:00:00",
    cpus: int = 4,
    mem: str = "16G",
    job_name: str = "build-canonical",
    log_dir: str = f"{_MONOREPO_ROOT}/logs/build_canonical",
    max_concurrent: Optional[int] = None,
    conda_prefix: Optional[str] = None,
    gres: Optional[str] = "gpu:1",
    account: Optional[str] = None,
    square_finalizer: Optional[str] = None,
) -> str:
    """Build a single sbatch array script that runs each command in parallel."""
    all_cmds: List[str] = []
    per_ds_counts: List[str] = []
    for ds in datasets:
        cmds = collect_commands(ds, json_root, output_root, extra_args, raw_root)
        per_ds_counts.append(f"#   {ds}: {len(cmds)}")
        all_cmds.extend(cmds)

    n = len(all_cmds)
    if n == 0:
        raise SystemExit("No commands generated — nothing to submit.")

    array_spec = f"0-{n - 1}"
    if max_concurrent:
        array_spec += f"%{max_concurrent}"

    abs_log_dir = str(Path(log_dir).resolve())
    # SLURM does not create the --output dir; without it tasks die with no log.
    Path(abs_log_dir).mkdir(parents=True, exist_ok=True)
    abs_workdir = str(Path.cwd().resolve())

    header = [
        "#!/usr/bin/env bash",
        f"#SBATCH --job-name={job_name}",
        f"#SBATCH --partition={partition}",
        f"#SBATCH --time={time_limit}",
        f"#SBATCH --cpus-per-task={cpus}",
        f"#SBATCH --mem={mem}",
        f"#SBATCH --array={array_spec}",
        *([f"#SBATCH --gres={gres}"] if gres else []),
        *([f"#SBATCH --account={account}"] if account else []),
        f"#SBATCH --chdir={abs_workdir}",
        f"#SBATCH --output={abs_log_dir}/%x_%A_%a.log",
        "",
        f"# Generated by {Path(__file__).name}",
        f"# Datasets: {', '.join(datasets)}",
        "# Per-dataset task counts:",
        *per_ds_counts,
        f"# Total array tasks: {n}",
        "",
        "set -euo pipefail",
        f'mkdir -p "{abs_log_dir}"',
        f'cd "{abs_workdir}"',
        "",
        *conda_activate_lines(conda_prefix),
        "CMDS=(",
    ]
    body = [f'  {repr(cmd)}' for cmd in all_cmds]
    footer = [
        ")",
        "",
        'echo "[task ${SLURM_ARRAY_TASK_ID}] $(date) :: ${CMDS[$SLURM_ARRAY_TASK_ID]}"',
        'eval "${CMDS[$SLURM_ARRAY_TASK_ID]}"',
        'echo "[task ${SLURM_ARRAY_TASK_ID}] $(date) :: done"',
        "",
    ]
    if square_finalizer:
        footer += [
            "# AFTER this array fully completes, run the square-intrinsics",
            "# finalizer ONCE (it depends on all scenes being built). Submit it",
            "# as a dependent job, e.g.:",
            f"#   sbatch --dependency=afterok:$JOBID --wrap '{square_finalizer}'",
            f"# {square_finalizer}",
            "",
        ]
    return "\n".join(header + body + footer)


def main():
    parser = argparse.ArgumentParser(
        description="Generate a shell script for Stage 1 (JSON splits → canonical COLMAP format)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Datasets: re10k, re10k-viewcrafter, dl3dv10, dtu, tnt-viewcrafter, all

Examples:
  python -m src.data.build_canonical --dataset re10k --output run_build_canonical.sh
  python -m src.data.build_canonical --dataset all --output run_build_canonical.sh
  python -m src.data.build_canonical --dataset dl3dv10 --json-root /path/to/exports --output run_build_canonical.sh
""",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=list(DATASET_CONFIGS.keys()) + ["all"],
        help="Which dataset to process (or 'all')",
    )
    parser.add_argument(
        "--json-root",
        type=str,
        default=DEFAULT_JSON_ROOT,
        help=f"Root of split JSON dirs (default: {DEFAULT_JSON_ROOT})",
    )
    parser.add_argument(
        "--raw-root",
        type=str,
        default=DEFAULT_RAW_ROOT,
        help=f"Root of raw scene dirs for dir-based datasets (default: {DEFAULT_RAW_ROOT})",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default=None,
        help=(
            f"Root output dir for canonical scenes (default: {DEFAULT_OUTPUT_ROOT}, "
            f"or {DEFAULT_SQUARE_OUTPUT_ROOT} when --square is set)"
        ),
    )
    parser.add_argument(
        "--square",
        action="store_true",
        help=(
            "Build the square-cropped variant: center-crop every image to its "
            "largest contained square before DUSt3R, and default the "
            f"output root to {DEFAULT_SQUARE_OUTPUT_ROOT}. Same train/test splits."
        ),
    )
    parser.add_argument(
        "--square-size",
        type=int,
        default=256,
        help=(
            "With --square, resize each cropped square to this many pixels per "
            "side (intrinsics/masks scaled to match). Pass 0 to keep the native "
            "square crop size unchanged. Default: 256."
        ),
    )
    parser.add_argument(
        "--output",
        type=str,
        default="-",
        help="Path to write the generated shell script (default: stdout)",
    )
    parser.add_argument(
        "--slurm",
        action="store_true",
        help="Emit a single sbatch array script that runs all commands in parallel",
    )
    parser.add_argument("--partition", type=str, default="ubcml,snubfin")
    parser.add_argument("--time", dest="time_limit", type=str, default="2:00:00")
    parser.add_argument("--cpus", type=int, default=4)
    parser.add_argument("--mem", type=str, default="16G")
    parser.add_argument("--job-name", type=str, default="build-canonical")
    parser.add_argument("--log-dir", type=str, default=f"{_MONOREPO_ROOT}/logs/build_canonical")
    parser.add_argument(
        "--max-concurrent",
        type=int,
        default=None,
        help="Cap concurrent array tasks (e.g. 16 → --array=0-N%%16)",
    )
    parser.add_argument("--gres", type=str, default="gpu:1", help="e.g. gpu:1 (default; DUSt3R needs a GPU — pass empty string to disable)")
    parser.add_argument("--account", type=str, default=None, help="SLURM account, if your cluster requires one")
    add_conda_prefix_arg(parser)
    args, extra = parser.parse_known_args()
    args.conda_prefix = resolve_conda_prefix(parser, args.conda_prefix)

    json_root = Path(args.json_root)
    raw_root = Path(args.raw_root)
    output_root = Path(
        args.output_root
        if args.output_root is not None
        else (DEFAULT_SQUARE_OUTPUT_ROOT if args.square else DEFAULT_OUTPUT_ROOT)
    )

    square_finalizer = None
    if args.square:
        extra = ["--square_crop", *extra]
        if args.square_size:
            extra = [*extra, "--square_size", str(args.square_size)]
        # Native-propagation finalizer: overwrite the square sparse/0 intrinsics
        # with native-canonical intrinsics pushed through crop+resize (#282/#288).
        native_root = DEFAULT_OUTPUT_ROOT
        square_finalizer = (
            f"python -m src.data.fix_square_intrinsics --square-root {output_root} "
            f"--native-root {native_root} --square-size {args.square_size or 256}"
        )

    datasets = list(DATASET_CONFIGS.keys()) if args.dataset == "all" else [args.dataset]

    if args.slurm:
        script = generate_slurm_array_script(
            datasets,
            json_root,
            output_root,
            extra,
            raw_root,
            partition=args.partition,
            time_limit=args.time_limit,
            cpus=args.cpus,
            mem=args.mem,
            job_name=args.job_name,
            log_dir=args.log_dir,
            max_concurrent=args.max_concurrent,
            conda_prefix=args.conda_prefix,
            gres=args.gres,
            account=args.account,
            square_finalizer=square_finalizer,
        )
    else:
        script = generate_script(
            datasets, json_root, output_root, extra, raw_root,
            conda_prefix=args.conda_prefix,
            square_finalizer=square_finalizer,
        )

    if args.output == "-":
        print(script)
    else:
        out_path = Path(args.output)
        out_path.write_text(script)
        out_path.chmod(out_path.stat().st_mode | 0o755)
        if args.slurm:
            n_tasks = sum(1 for line in script.splitlines() if line.startswith("  '") or line.startswith('  "'))
            print(f"Wrote {out_path} (sbatch array, {n_tasks} tasks)")
            print(f"Submit with: sbatch {out_path}")
        else:
            n_scenes = sum(1 for line in script.splitlines() if line.startswith("python -m src.data.datasets."))
            suffix = " + square-intrinsics fix" if square_finalizer else ""
            print(f"Wrote {out_path} ({n_scenes} scenes{suffix})")


if __name__ == "__main__":
    main()
