#!/usr/bin/env bash
# Download the raw inputs of src/data/build_canonical.py into assets/raw/.
# Sources, licenses and citations: DATA.md.
#
# Usage: scripts/download_raw.sh [DATASET ...]
#   DATASET in: re10k dtu dtu_idrmasks re10k-viewcrafter tnt-viewcrafter dl3dv10 (default: all)
#
# re10k, dtu, dtu_idrmasks and re10k-viewcrafter come from our mirror, one tar each.
# tnt-viewcrafter and dl3dv10 come from their official sources, because their terms
# don't let us re-host them:
#   tnt-viewcrafter  Stable Virtual Camera benchmark.zip (GitHub release, 709 MB)
#   dl3dv10          DL3DV/DL3DV-Benchmark on Hugging Face (gated). Accept the terms on
#                    the dataset page, then set HF_TOKEN or run `hf auth login`.
#                    Needs python3 with huggingface_hub (part of the aligned-bench env).
# Both are checked file by file against scripts/raw_manifests/*.sha256.
#
# Env:
#   RAW_ROOT      destination (default: <repo>/assets/raw)
#   RAW_BASE_URL  mirror base URL (default below)
#   HF_TOKEN      Hugging Face token for dl3dv10
#   SEVA_ZIP      path to an already downloaded benchmark.zip
#                 (default: $RAW_ROOT/_downloads/benchmark.zip, fetched if missing)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIFESTS="$REPO_ROOT/scripts/raw_manifests"
RAW_ROOT="${RAW_ROOT:-$REPO_ROOT/assets/raw}"
RAW_BASE_URL="${RAW_BASE_URL:-https://www.cs.ubc.ca/research/kmyi_data/files/2025/aligned-sv-nvs-bench/raw}"

# Stable Virtual Camera (SEVA) NVS benchmark.
SEVA_URL="https://github.com/Stability-AI/stable-virtual-camera/releases/download/benchmark/benchmark.zip"
SEVA_SHA256="f0364ed289f0dd15b86c9509a8b104f3c6b8f25411ba2842115426efbb6b0592"
SEVA_PREFIX="weka/home-jensen/reve/datasets/reconfusion_export"

# The dl3dv10 split of the SEVA benchmark: scene and its number of images_4 frames.
DL3DV_REPO="DL3DV/DL3DV-Benchmark"
DL3DV_SCENES="165f5af8bfe32f70595a1c9393a6e442acf7af019998275144f605b89a306557:335
341b4ff3dfd3d377d7167bd81f443bedafbff003bf04881b99760fc0aeb69510:337
3bb3bb4d3e871d79eb71946cbab1e3afc7a8e33a661153033f32deb3e23d2e52:316
3bb894d1933f3081134ad2d40e54de5f0636bd8b502b0a8561873bb63b0dce85:342
9e9a89ae6fed06d6e2f4749b4b0059f35ca97f848cedc4a14345999e746f7884:410
cd9c981eeb4a9091547af19181b382698e9d9eee0a838c7c9783a8a268af6aee:306
d4fbeba0168af8fddb2fc695881787aedcd62f477c7dcec9ebca7b8594bbd95b:324
e78f8cebd2bd93d960bfaeac18fac0bb2524f15c44288903cd20b73e599e8a81:309
ed16328235c610f15405ff08711eaf15d88a0503884f3a9ccb5a0ee69cb4acb5:359
f71ac346cd0fc4652a89afb37044887ec3907d37d01d1ceb0ad28e1a780d8e03:331"
DL3DV_PASSES=5

# verify <manifest> <dataset>: check every manifest line of that dataset under $RAW_ROOT.
verify() {
    (cd "$RAW_ROOT" && grep "  $2/" "$MANIFESTS/$1" | sha256sum -c --quiet --strict -)
}

# Stop instead of writing into, or replacing, a tree that isn't the expected one.
require_absent() {
    if [ -e "$RAW_ROOT/$1" ]; then
        echo "[$1] $RAW_ROOT/$1 exists but does not match scripts/raw_manifests; move it aside and rerun" >&2
        exit 1
    fi
}

get_mirror() {
    local ds="$1"
    (
        cd "$RAW_ROOT"
        curl -fsSL -o SHA256SUMS "$RAW_BASE_URL/SHA256SUMS"
        curl -fL --retry 3 -C - -o "$ds.tar" "$RAW_BASE_URL/$ds.tar"
        grep "  $ds.tar\$" SHA256SUMS | sha256sum -c -
        tar -xf "$ds.tar"
    )
    echo "[$ds] OK. $RAW_ROOT/$ds.tar can be deleted."
}

get_tnt() {
    local ds=tnt-viewcrafter dl="$RAW_ROOT/_downloads"
    local zip="${SEVA_ZIP:-$dl/benchmark.zip}"
    if verify seva.sha256 "$ds" >/dev/null 2>&1; then
        echo "[$ds] already complete"; return
    fi
    require_absent "$ds"
    mkdir -p "$dl"
    if ! { [ -f "$zip" ] && echo "$SEVA_SHA256  $zip" | sha256sum -c --status; }; then
        curl -fL --retry 3 -C - -o "$zip" "$SEVA_URL"
    fi
    echo "$SEVA_SHA256  $zip" | sha256sum -c -
    # Only this dataset's subtree; SEVA's own split file is not ours (assets/splits/).
    unzip -q -o "$zip" "$SEVA_PREFIX/$ds/*" -x '*/train_test_split_*.json' -d "$dl/seva"
    mv "$dl/seva/$SEVA_PREFIX/$ds" "$RAW_ROOT/$ds"
    verify seva.sha256 "$ds"
    echo "[$ds] OK. $zip can be deleted."
}

dl3dv_counts_ok() {  # dl3dv_counts_ok <dir holding the scene folders>; prints the short ones
    local ok=0 entry scene want have
    for entry in $DL3DV_SCENES; do
        scene="${entry%%:*}"; want="${entry##*:}"
        have=0
        if [ -d "$1/$scene/gaussian_splat/images_4" ]; then
            have="$(find "$1/$scene/gaussian_splat/images_4" -type f | wc -l)"
        fi
        if [ "$have" -ne "$want" ]; then
            echo "[dl3dv10] $scene: $have of $want images_4 files" >&2
            ok=1
        fi
    done
    return $ok
}

get_dl3dv() {
    local ds=dl3dv10 stage="$RAW_ROOT/_downloads/dl3dv10" pass entry scene
    if verify dl3dv10.sha256 "$ds" >/dev/null 2>&1; then
        echo "[$ds] already complete"; return
    fi
    require_absent "$ds"
    mkdir -p "$stage"
    # Hugging Face can skip files without an error, and a pass can die on a network
    # error. Files already fetched are kept, so repeat until every count is right.
    for pass in $(seq "$DL3DV_PASSES"); do
        echo "[$ds] download pass $pass of $DL3DV_PASSES"
        DL3DV_REPO="$DL3DV_REPO" DL3DV_SCENES="$DL3DV_SCENES" python3 - "$stage" <<'EOF' || echo "[dl3dv10] pass failed" >&2
import os
import sys
from concurrent.futures import ThreadPoolExecutor

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.hf_api import RepoFile

# List each images_4 folder on its own: a whole-repo listing of this large repo
# comes back truncated on some huggingface_hub versions.
repo, dest = os.environ["DL3DV_REPO"], sys.argv[1]
token = os.environ.get("HF_TOKEN")  # None: fall back to the `hf auth login` token
api = HfApi(token=token)
files = []
for entry in os.environ["DL3DV_SCENES"].split():
    scene = entry.split(":")[0]
    tree = api.list_repo_tree(repo, repo_type="dataset", path_in_repo=f"{scene}/gaussian_splat/images_4")
    files += [e.path for e in tree if isinstance(e, RepoFile)]
print(f"[dl3dv10] {len(files)} files listed")
with ThreadPoolExecutor(8) as pool:
    list(pool.map(lambda f: hf_hub_download(repo, f, repo_type="dataset", local_dir=dest, token=token), files))
EOF
        if dl3dv_counts_ok "$stage"; then
            break
        fi
    done
    if ! dl3dv_counts_ok "$stage" 2>/dev/null; then
        cat >&2 <<EOF
[$ds] still incomplete after $DL3DV_PASSES passes (counts above). Nothing was installed.
  - 401/403 or "gated repo": open https://huggingface.co/datasets/$DL3DV_REPO, accept
    the terms with your account, then export HF_TOKEN=<your token> or run 'hf auth login'.
  - Otherwise Hugging Face skipped files: just rerun this script. The partial download
    in $stage is reused.
EOF
        exit 1
    fi
    mkdir "$RAW_ROOT/$ds"
    for entry in $DL3DV_SCENES; do
        scene="${entry%%:*}"
        mv "$stage/$scene" "$RAW_ROOT/$ds/$scene"
    done
    verify dl3dv10.sha256 "$ds"
    echo "[$ds] OK. $stage can be deleted."
}

DATASETS=("$@")
[ ${#DATASETS[@]} -eq 0 ] && DATASETS=(re10k dtu dtu_idrmasks re10k-viewcrafter tnt-viewcrafter dl3dv10)

for ds in "${DATASETS[@]}"; do
    case "$ds" in
        re10k|dtu|dtu_idrmasks|re10k-viewcrafter|tnt-viewcrafter|dl3dv10) ;;
        *) echo "unknown dataset: $ds" >&2; exit 1 ;;
    esac
done

mkdir -p "$RAW_ROOT"
for ds in "${DATASETS[@]}"; do
    case "$ds" in
        tnt-viewcrafter) get_tnt ;;
        dl3dv10) get_dl3dv ;;
        *) get_mirror "$ds" ;;
    esac
done
echo "Done."
