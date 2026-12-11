"""Propagate native canonical intrinsics into the canonical_square tree (#282/#288).

The `canonical_square` images are correct centre-square crops, but their
`sparse/0` intrinsics are re-estimated by DUSt3R on the already-cropped square
images and rescaled per-axis to the square output, baking in a spurious
``fy/fx = W_dust3r/H_dust3r ~= 4/3`` (issue #282). Every other method derives its
256² intrinsics from the *native* canonical intrinsics via centre-crop + uniform
resize (NoPoSplat `evaluate_unifi.py:183`, Ours `colmap.py:452`), which preserves
the native ``fx:fy`` ratio. This rewrites the square `cameras.txt`/`cameras.bin`
to that same construction so LVSM (the only method reading the square COLMAP tree)
matches everyone else.

Only intrinsics are rewritten — images, depths, masks, and poses are untouched
and correct, so no GPU / DUSt3R rebuild is needed.

    native (H,W) fx,fy,cx,cy
      -> centre-crop to min(H,W):  cx -= off_x;  cy -= off_y   (focal unchanged)
      -> uniform resize to S:      *= S / crop_s               (all four)
"""
import argparse
from pathlib import Path

# COLMAP writer (writes both .txt and .bin)
from src.data.utils.sfm_utils import save_intrinsics

DATASETS = ["re10k", "re10k-viewcrafter", "tnt-viewcrafter", "dl3dv10", "dtu"]


def read_single_camera(cameras_txt: Path):
    """Return (model, w, h, fx, fy, cx, cy) for the scene's single PINHOLE camera."""
    with open(cameras_txt) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            p = line.split()
            w, h = int(p[2]), int(p[3])
            fx, fy, cx, cy = (float(x) for x in p[4:8])
            return p[1], w, h, fx, fy, cx, cy
    raise RuntimeError(f"no camera line in {cameras_txt}")


def propagate(nfx, nfy, ncx, ncy, nw, nh, square_size):
    crop_s = min(nw, nh)
    off_x = (nw - crop_s) // 2
    off_y = (nh - crop_s) // 2
    cx, cy = ncx - off_x, ncy - off_y          # crop shifts principal point only
    scale = square_size / crop_s               # uniform resize -> square
    return nfx * scale, nfy * scale, cx * scale, cy * scale


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[2] / "assets" / "data"
    ap.add_argument("--square-root", default=str(root / "canonical_square"))
    ap.add_argument("--native-root", default=str(root / "canonical"))
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    ap.add_argument("--scenes", nargs="*", default=None,
                    help="optional <dataset>/<scene> tokens to restrict to")
    ap.add_argument("--square-size", type=int, default=256)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    sq_root, nat_root = Path(args.square_root), Path(args.native_root)
    only = set(args.scenes) if args.scenes else None

    n_fixed = n_skip = 0
    for ds in args.datasets:
        ds_dir = sq_root / ds
        if not ds_dir.is_dir():
            continue
        for scene_dir in sorted(p for p in ds_dir.iterdir() if p.is_dir()):
            scene = scene_dir.name
            if only and f"{ds}/{scene}" not in only:
                continue
            sq_cam = scene_dir / "sparse" / "0" / "cameras.txt"
            if not sq_cam.is_file():
                print(f"[skip] {ds}/{scene}: missing square cameras.txt")
                n_skip += 1
                continue
            nat_cam = nat_root / ds / scene / "sparse" / "0" / "cameras.txt"
            if not nat_cam.is_file():
                print(f"[skip] {ds}/{scene}: missing native cameras.txt")
                n_skip += 1
                continue
            model, nw, nh, nfx, nfy, ncx, ncy = read_single_camera(nat_cam)
            _, ow, oh, ofx, ofy, _, _ = read_single_camera(sq_cam)
            fx, fy, cx, cy = propagate(nfx, nfy, ncx, ncy, nw, nh, args.square_size)
            print(f"{ds}/{scene}: native {nw}x{nh} fx={nfx:.2f} fy={nfy:.2f} | "
                  f"old_sq fx={ofx:.2f} fy={ofy:.2f} (fy/fx={ofy/ofx:.3f}) -> "
                  f"new fx={fx:.2f} fy={fy:.2f} (fy/fx={fy/fx:.3f})")
            if not args.dry_run:
                save_intrinsics(scene_dir / "sparse" / "0",
                                (args.square_size, args.square_size), fx, fy, cx, cy)
            n_fixed += 1
    print(f"\n{'[dry-run] would fix' if args.dry_run else 'fixed'} {n_fixed} scenes; skipped {n_skip}.")


if __name__ == "__main__":
    main()
