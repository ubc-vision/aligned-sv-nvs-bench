"""Conda env handling shared by the stage 1/2 script generators."""

import argparse
import os
from pathlib import Path
from typing import List, Optional


def add_conda_prefix_arg(parser: argparse.ArgumentParser) -> None:
    """Add ``--conda-prefix``, defaulting to ``$CONDA_PREFIX`` when it is set."""
    parser.add_argument(
        "--conda-prefix",
        type=str,
        default=os.environ.get("CONDA_PREFIX"),
        help=(
            "Path of the conda env the generated script runs in (a directory with conda-meta/, "
            "e.g. /path/to/envs/aligned-bench); env names are not accepted. "
            "Default: $CONDA_PREFIX if set, otherwise no activation"
        ),
    )


def resolve_conda_prefix(parser: argparse.ArgumentParser, conda_prefix: Optional[str]) -> Optional[str]:
    """Return ``conda_prefix`` as an absolute path, or ``parser.error`` if it isn't a conda env."""
    if not conda_prefix:
        return None
    prefix = Path(conda_prefix).expanduser().resolve()
    if not (prefix / "conda-meta").is_dir():
        parser.error(
            f"--conda-prefix {conda_prefix!r} is not a conda env (no {prefix / 'conda-meta'}); "
            "pass the env's full path, not its name"
        )
    return str(prefix)


def conda_activate_lines(conda_prefix: Optional[str]) -> List[str]:
    """Return shell lines that put a conda env first on PATH, or [] if None.

    Activates by path rather than via ``conda.sh``, so it works for ``conda create -p``
    envs and on nodes that can't see the conda base install. ``python -m`` needs no more.
    """
    if not conda_prefix:
        return []
    return [
        f'export CONDA_PREFIX="{conda_prefix}"',
        'export PATH="$CONDA_PREFIX/bin:$PATH"',
        "",
    ]
