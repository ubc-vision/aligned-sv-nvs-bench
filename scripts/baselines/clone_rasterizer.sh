#!/usr/bin/env bash
# Clone one Gaussian rasterizer at the commit pinned in rasterizers.tsv into DEST (a build
# directory outside the repo), with its submodules, and apply our patch if the row names one.
# A baseline's env/setup_env.sh calls this and then pip-installs DEST into its env.
# Nothing is vendored in this repo.
# Usage: scripts/baselines/clone_rasterizer.sh NAME DEST
set -euo pipefail

NAME="${1:?usage: clone_rasterizer.sh NAME DEST}"
DEST="${2:?usage: clone_rasterizer.sh NAME DEST}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MANIFEST="$HERE/rasterizers.tsv"

while IFS=$'\t' read -r name repo sha patch license used_by provenance; do
    [ "$name" = "$NAME" ] || continue
    [ ! -e "$DEST" ] || { echo "$NAME: $DEST exists; move it aside and re-run" >&2; exit 1; }

    echo "$NAME: $repo @ $sha ($license)"
    mkdir -p "$DEST"
    git -C "$DEST" init -q
    git -C "$DEST" remote add origin "$repo"
    git -C "$DEST" fetch -q --depth 1 origin "$sha"
    git -C "$DEST" checkout -q --detach FETCH_HEAD
    [ "$(git -C "$DEST" rev-parse HEAD)" = "$sha" ] || { echo "$NAME: checkout is not $sha" >&2; exit 1; }
    git -C "$DEST" submodule update -q --init --recursive --depth 1
    if [ "$patch" != "-" ]; then
        git -C "$DEST" apply --check "$HERE/rasterizers/$patch"
        git -C "$DEST" apply "$HERE/rasterizers/$patch"
        echo "$NAME: applied $patch"
    fi
    exit 0
done < "$MANIFEST"

echo "no rasterizer named $NAME in $MANIFEST" >&2
exit 1
