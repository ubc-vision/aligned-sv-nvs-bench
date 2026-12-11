#!/usr/bin/env bash
# Clone each baseline's upstream code at the commit pinned in upstreams.tsv, into
# baselines/<name>/upstream/<dir> (gitignored), then apply baselines/<name>/patches/*.patch in
# name order, if there are any. Nothing upstream is vendored in this repo.
# Usage: scripts/baselines/clone_upstreams.sh [NAME ...]   (default: every baseline)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../.." && pwd)"
MANIFEST="$HERE/upstreams.tsv"

want=" $* "
found=0
while IFS=$'\t' read -r name repo sha dir license provenance; do
    case "$name" in ''|'#'*) continue ;; esac
    [ $# -eq 0 ] || [[ "$want" == *" $name "* ]] || continue
    found=$((found + 1))
    dest="$REPO_ROOT/baselines/$name/upstream/$dir"

    if [ -d "$dest/.git" ]; then
        have="$(git -C "$dest" rev-parse HEAD)"
        if [ "$have" = "$sha" ]; then
            echo "$name: already at $sha"
            continue
        fi
        echo "$name: $dest is at $have, expected $sha; move it aside and re-run" >&2
        exit 1
    fi

    echo "$name: $repo @ $sha ($license)"
    mkdir -p "$dest"
    git -C "$dest" init -q
    git -C "$dest" remote add origin "$repo"
    git -C "$dest" fetch -q --depth 1 origin "$sha"
    git -C "$dest" checkout -q --detach FETCH_HEAD
    [ "$(git -C "$dest" rev-parse HEAD)" = "$sha" ] || { echo "$name: checkout is not $sha" >&2; exit 1; }
    for patch in "$REPO_ROOT/baselines/$name/patches/"*.patch; do
        [ -e "$patch" ] || continue
        git -C "$dest" apply --check "$patch"
        git -C "$dest" apply "$patch"
        echo "$name: applied $(basename "$patch")"
    done
done < "$MANIFEST"

if [ "$found" -eq 0 ]; then
    echo "no baseline matched: $*" >&2
    exit 1
fi
