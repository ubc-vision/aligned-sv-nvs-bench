"""Scene-balanced PSNR / SSIM / LPIPS for saved renders.

Run from the repo root::

    python -m src.eval.metrics_unifi --base_path <results>/<dataset>
    python -m src.eval.metrics_unifi --base_path <results>/<dataset> --use_eval_mask \\
        --output_csv <results>/<dataset>/metrics_unifi.csv

Each scene dir under ``--base_path`` (or ``--base_path`` itself) holds either
``test/ours_<S>/{gt,renders,mask}/`` or the flat ``{gt,renders|pred,mask}/``
layout (docs/evaluation_protocol/04_output_standard.md). Frames are paired by
filename.

Canonical-GT mode (``--canonical_gt_dir assets/data/canonical --dataset <name>``)
ignores the scene's ``gt/`` and ``mask/``. GT and eval masks come from
``<canonical>/<dataset>/<scene>/{images,masks}/`` for the ``test_ids`` in that
scene's ``train_test_split.json``, matched by the trailing integer of each
filename. Renders are natural-sorted and paired with the test ids in order;
only the render is resized (LANCZOS) to the GT resolution.

Aggregation: mean over frames gives a scene score, then mean over scenes gives
the overall score, so every scene has equal weight.

``--use_eval_mask`` selects ``MaskedEvaluator(crop_border=False)``; without it
``Evaluator(crop_border=True)`` is used.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import re
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image

from src.eval.evaluator import Evaluator, MaskedEvaluator

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

_IMG_EXTS = {".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG"}
_PRED_DIR_NAMES = ("renders", "pred")  # ``renders`` is canonical, ``pred`` is legacy
_STEP_RE = re.compile(r"^ours_(\d+)$")


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------
def _load_image(path: Path) -> torch.Tensor:
    """[1, 3, H, W] float32 in [0, 1]."""
    return TF.to_tensor(Image.open(path).convert("RGB")).unsqueeze(0)


def _load_mask(path: Path) -> "torch.Tensor | None":
    """[1, 1, H, W] float32 binary mask, or None if the file is missing.

    Mask convention: 255 = include, 0 = exclude; threshold at >0.5.
    """
    if not path.exists():
        return None
    arr = np.array(Image.open(path).convert("L"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr > 0.5).float().unsqueeze(0).unsqueeze(0)


def _resize_to(tensor: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """Resize [1, C, H, W] float32 tensor to (h, w) using LANCZOS via PIL."""
    pil = TF.to_pil_image(tensor.squeeze(0))
    pil = pil.resize((w, h), Image.Resampling.LANCZOS)
    return TF.to_tensor(pil).unsqueeze(0)


def _resize_mask_to(tensor: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """Resize [1, 1, H, W] mask tensor to (h, w) using NEAREST."""
    return TF.resize(
        tensor.squeeze(0), [h, w], interpolation=TF.InterpolationMode.NEAREST
    ).unsqueeze(0)


def _natural_sort_key(p: Path) -> list:
    """Key for natural (numeric-aware) sort of Path objects by stem."""
    return [int(c) if c.isdigit() else c for c in re.split(r"(\d+)", p.stem)]


def _trailing_int(p: Path) -> int:
    """Frame id of a canonical file: the last integer in its stem.

    Stems vary by dataset (``000004``, ``0002``, ``frame_00004``, ``frame_4``,
    ``000004_mask``), so never format a fixed width.
    """
    return int(re.findall(r"\d+", p.stem)[-1])


def _load_canonical_split(
    canonical_gt_dir: Path, dataset: str, scene_name: str
) -> "tuple[list[Path], list[Path | None]]":
    """Return (gt_paths, mask_paths) for a scene's test frames, in test_ids order.

    Ids come from the canonical scene's own ``train_test_split.json``, whose ids
    equal the image and mask filename ids. (``assets/splits`` ids are offset by
    one on tnt-viewcrafter.) A missing mask is returned as None.
    """
    scene_dir = canonical_gt_dir / dataset / scene_name
    with open(scene_dir / "train_test_split.json") as f:
        test_ids: list = json.load(f)["test_ids"]

    images = {
        _trailing_int(p): p
        for p in (scene_dir / "images").iterdir()
        if p.suffix in _IMG_EXTS
    }
    masks = {
        _trailing_int(p): p
        for p in (scene_dir / "masks").iterdir()
        if p.suffix in _IMG_EXTS and p.stem.endswith("_mask")
    }
    missing = [tid for tid in test_ids if tid not in images]
    if missing:
        raise FileNotFoundError(f"{scene_dir}/images has no file for test ids {missing}")
    return [images[tid] for tid in test_ids], [masks.get(tid) for tid in test_ids]


def _common_frames(gt_dir: Path, pred_dir: Path) -> list[str]:
    gt = {p.name for p in gt_dir.iterdir() if p.suffix in _IMG_EXTS}
    pred = {p.name for p in pred_dir.iterdir() if p.suffix in _IMG_EXTS}
    return sorted(gt & pred)


# ---------------------------------------------------------------------------
# Layout discovery
# ---------------------------------------------------------------------------
def _pick_pred_dir(root: Path) -> "Path | None":
    """Return the first existing ``renders/`` / ``pred/`` sibling of ``gt/``."""
    for name in _PRED_DIR_NAMES:
        d = root / name
        if d.is_dir():
            return d
    return None


def _latest_step_dir(scene: Path, step: "str | int" = "latest") -> "Path | None":
    """Return ``scene/test/ours_<S>/`` matching ``step``, or ``None``.

    ``step`` is either ``"latest"`` (largest S) or an integer step value.
    """
    test_root = scene / "test"
    if not test_root.is_dir():
        return None

    candidates: list[tuple[int, Path]] = []
    for child in test_root.iterdir():
        if not child.is_dir():
            continue
        m = _STEP_RE.match(child.name)
        if m is None:
            continue
        candidates.append((int(m.group(1)), child))

    if not candidates:
        return None

    if step == "latest":
        return max(candidates, key=lambda t: t[0])[1]

    want = int(step)
    for s, d in candidates:
        if s == want:
            return d
    return None


def _resolve_scene_payload(
    scene: Path, step: "str | int"
) -> "tuple[Path, Path, Path, int | None] | None":
    """Resolve ``(gt_dir, pred_dir, mask_dir, step)`` for one scene.

    Preference order:
        1. Canonical: ``scene/test/ours_<S>/{gt,renders,mask}/`` (largest S or
           the one matching ``step``).
        2. Legacy flat: ``scene/{gt,pred|renders,mask}/``.

    ``mask_dir`` is returned even if it does not exist on disk (the caller
    handles missing masks per frame). Returns ``None`` if no usable ``gt/`` +
    ``pred/`` pair can be found.
    """
    step_dir = _latest_step_dir(scene, step)
    if step_dir is not None:
        gt = step_dir / "gt"
        pred = _pick_pred_dir(step_dir)
        if gt.is_dir() and pred is not None:
            m = _STEP_RE.match(step_dir.name)
            return gt, pred, step_dir / "mask", int(m.group(1)) if m else None

    gt = scene / "gt"
    pred = _pick_pred_dir(scene)
    if gt.is_dir() and pred is not None:
        return gt, pred, scene / "mask", None

    return None


def list_scene_dirs(base_path: Path, step: "str | int") -> list[Path]:
    """Return scene dirs under ``base_path`` that have resolvable gt/pred.

    ``base_path`` may itself be a single scene dir, in which case ``[base_path]``
    is returned when the scene resolves.
    """
    if _resolve_scene_payload(base_path, step) is not None:
        return [base_path]

    if not base_path.is_dir():
        return []

    out: list[Path] = []
    for child in sorted(base_path.iterdir()):
        if not child.is_dir():
            continue
        if _resolve_scene_payload(child, step) is not None:
            out.append(child)
    return out


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def compute_scene_metrics(
    scene_path: Path,
    evaluator,
    device: torch.device,
    use_mask: bool,
    step: "str | int" = "latest",
    canonical_gt_dir: "Path | None" = None,
    dataset: "str | None" = None,
    target_hw: "tuple[int, int] | None" = None,
) -> "dict | None":
    """Compute per-frame metrics for one scene and return scene-mean scalars.

    Returns a dict with keys: ``psnr``, ``ssim``, ``lpips``, ``num_frames``,
    and (if the ``test/ours_<S>/`` layout was used) ``step``.
    Returns ``None`` if no frames could be evaluated.

    Standard mode (default):
        GT loaded from ``gt/``, pred from ``renders/``, mask from ``mask/``.

    Canonical-GT mode (``canonical_gt_dir`` is set, requires ``dataset``):
        GT and masks are loaded from ``<canonical_gt_dir>/<dataset>/<scene>/``
        (see ``_load_canonical_split``). Renders are natural-sorted and paired
        with the test frames in order. Only the render is resized to match the
        GT; GT and masks are never resized.

    ``target_hw``: ``(h, w)`` to resize GT, pred, and mask to before scoring.
        Overrides the canonical-mode rule above.
    """
    resolved = _resolve_scene_payload(scene_path, step)
    if resolved is None:
        logger.error(f"No gt/ + renders|pred/ in {scene_path}")
        return None
    gt_dir, pred_dir, mask_dir, resolved_step = resolved

    # ---- build frame list -------------------------------------------------
    if canonical_gt_dir is not None:
        canon_gt_paths, canon_mask_paths = _load_canonical_split(
            canonical_gt_dir, dataset, scene_path.name
        )
        # Renders: natural sort — handles frame_4.png < frame_13.png and
        # 000004.png, 0000.png, 000.png conventions across baselines.
        canon_pred_files = sorted(
            [p for p in pred_dir.iterdir() if p.suffix in _IMG_EXTS],
            key=_natural_sort_key,
        )
        n_canon = min(len(canon_gt_paths), len(canon_pred_files))
        if len(canon_pred_files) != len(canon_gt_paths):
            logger.warning(
                f"  {scene_path.name}: {len(canon_pred_files)} renders vs "
                f"{len(canon_gt_paths)} GT frames — using first {n_canon}"
            )
        frame_indices = list(range(n_canon))
    else:
        plain_frames = _common_frames(gt_dir, pred_dir)
        if not plain_frames:
            logger.warning(f"No matching frames in {scene_path}")
            return None
        frame_indices = plain_frames  # type: ignore[assignment]

    accum: dict[str, list[float]] = {"psnr": [], "ssim": [], "lpips": []}
    n_kept = 0

    for frame_ref in frame_indices:
        if canonical_gt_dir is not None:
            i: int = frame_ref  # type: ignore[assignment]
            fname = canon_pred_files[i].name
            gt_t = _load_image(canon_gt_paths[i])
            pred_t = _load_image(canon_pred_files[i])
        else:
            fname: str = frame_ref  # type: ignore[assignment]
            gt_t = _load_image(gt_dir / fname)
            pred_t = _load_image(pred_dir / fname)

        # ---- resize images to the evaluation resolution -------------------
        # Canonical-GT mode treats each method as a black box: the render is
        # resized (LANCZOS) to the canonical GT's native resolution, or both are
        # resized to ``target_hw`` when given. Standard mode never resizes
        # silently: it resizes only under ``target_hw`` and otherwise requires
        # the render to match gt/.
        if target_hw is not None:
            th, tw = target_hw
            if (gt_t.shape[2], gt_t.shape[3]) != (th, tw):
                gt_t = _resize_to(gt_t, th, tw)
            if (pred_t.shape[2], pred_t.shape[3]) != (th, tw):
                pred_t = _resize_to(pred_t, th, tw)
        elif canonical_gt_dir is not None:
            gt_h, gt_w = gt_t.shape[2], gt_t.shape[3]
            if (pred_t.shape[2], pred_t.shape[3]) != (gt_h, gt_w):
                pred_t = _resize_to(pred_t, gt_h, gt_w)
        elif gt_t.shape[2:] != pred_t.shape[2:]:
            raise ValueError(
                f"Size mismatch for {scene_path.name}/{fname}: "
                f"GT={gt_t.shape[2]}x{gt_t.shape[3]}, "
                f"render={pred_t.shape[2]}x{pred_t.shape[3]}. "
                "Save renders at the same resolution as GT."
            )

        gt_t = gt_t.to(device)
        pred_t = pred_t.to(device)

        # ---- mask ---------------------------------------------------------
        mask_t = None
        if use_mask:
            if canonical_gt_dir is not None:
                canon_mask_path = canon_mask_paths[i]
                if canon_mask_path is None:
                    logger.warning(f"  skip {fname}: no canonical mask for test frame {i}")
                    del gt_t, pred_t
                    continue
                mask_t = _load_mask(canon_mask_path)
            else:
                mask_t = _load_mask(mask_dir / fname)
                if mask_t is None:
                    raise RuntimeError(
                        f"use_eval_mask=True but no mask found for frame {fname} "
                        f"in {mask_dir}; the run must save a mask/ subdir"
                    )

            # Canonical masks are stored at GT resolution, so they are only
            # resized under target_hw. In standard mode the mask follows gt/.
            if target_hw is not None:
                th, tw = target_hw
                if mask_t.shape[2] != th or mask_t.shape[3] != tw:
                    mask_t = _resize_mask_to(mask_t, th, tw)
            elif canonical_gt_dir is None:
                mh, mw = gt_t.shape[2], gt_t.shape[3]
                if mask_t.shape[2] != mh or mask_t.shape[3] != mw:
                    mask_t = _resize_mask_to(mask_t, mh, mw)
            if mask_t.sum() < 1:
                logger.debug(f"  skip {fname}: empty mask")
                del gt_t, pred_t
                continue
            mask_t = mask_t.to(device).expand_as(gt_t)

        with torch.inference_mode():
            out = (
                evaluator(pred_t, gt_t, mask=mask_t)
                if (use_mask and mask_t is not None)
                else evaluator(pred_t, gt_t)
            )

        if any(not np.isfinite(v) for v in out.values()):
            logger.debug(f"  skip {fname}: non-finite metrics {out}")
            del gt_t, pred_t
            continue

        for k, v in out.items():
            if k in accum:
                accum[k].append(float(v))
        n_kept += 1

        del gt_t, pred_t

    if n_kept == 0:
        return None

    result = {
        "psnr": float(np.mean(accum["psnr"])),
        "ssim": float(np.mean(accum["ssim"])),
        "lpips": float(np.mean(accum["lpips"])),
        "num_frames": n_kept,
    }
    if resolved_step is not None:
        result["step"] = resolved_step
    return result


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description=(
            "Scene-balanced PSNR/SSIM/LPIPS evaluation (macro average over "
            "scenes). Consumes the output layout from "
            "docs/evaluation_protocol/04_output_standard.md."
        )
    )
    parser.add_argument(
        "--base_path",
        required=True,
        help=(
            "Root dir with scene subdirs, or a single scene dir. Each scene "
            "must contain either test/ours_<S>/{gt,renders,mask}/ "
            "or {gt,pred|renders,mask}/ (flat)."
        ),
    )
    parser.add_argument(
        "--use_eval_mask",
        action="store_true",
        help=(
            "Score with eval masks (MaskedEvaluator, crop_border=False). "
            "Default: Evaluator with crop_border=True."
        ),
    )
    parser.add_argument(
        "--step",
        default="latest",
        help=(
            "Which test/ours_<S>/ to score per scene: 'latest' (default) or "
            "an integer step. Ignored for the flat layout."
        ),
    )
    parser.add_argument(
        "--output_csv",
        default=None,
        help="Write per-scene averages to this CSV path.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Torch device (default: cuda if available, else cpu).",
    )
    parser.add_argument(
        "--canonical_gt_dir",
        default=None,
        help=(
            "Canonical tree root (e.g. assets/data/canonical). When set, GT and "
            "masks come from <root>/<dataset>/<scene>/{images,masks}/ for the "
            "test_ids in that scene's train_test_split.json, and renders are "
            "paired with them in natural-sort order. Only the render is resized "
            "(LANCZOS) to the GT resolution. Requires --dataset."
        ),
    )
    parser.add_argument(
        "--dataset",
        default=None,
        help="Dataset name (e.g. re10k, dtu). Required with --canonical_gt_dir.",
    )
    parser.add_argument(
        "--target_h",
        type=int,
        default=None,
        help="Resize GT, pred and mask to this height before scoring.",
    )
    parser.add_argument(
        "--target_w",
        type=int,
        default=None,
        help="Target width (companion to --target_h).",
    )
    args = parser.parse_args()

    if args.canonical_gt_dir is not None and args.dataset is None:
        parser.error("--canonical_gt_dir requires --dataset")
    if (args.target_h is None) != (args.target_w is None):
        parser.error("--target_h and --target_w must be given together")

    canonical_gt_dir = Path(args.canonical_gt_dir) if args.canonical_gt_dir else None
    target_hw = (args.target_h, args.target_w) if args.target_h is not None else None

    step: "str | int" = args.step
    if step != "latest":
        if not step.isdigit():
            parser.error(f"--step must be 'latest' or an integer, got {args.step!r}")
        step = int(step)

    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    if args.use_eval_mask:
        evaluator = MaskedEvaluator(crop_border=False).to(device)
        logger.info("Evaluator: MaskedEvaluator (crop_border=False)")
    else:
        evaluator = Evaluator(crop_border=True).to(device)
        logger.info("Evaluator: Evaluator (crop_border=True)")
    evaluator.eval()
    if canonical_gt_dir:
        logger.info(
            f"Canonical GT: {canonical_gt_dir} (dataset={args.dataset}, target={target_hw})"
        )

    base_path = Path(args.base_path)
    scene_dirs = list_scene_dirs(base_path, step)
    if not scene_dirs:
        logger.error(f"No scenes found under {base_path}")
        return

    per_scene: list[dict] = []
    for scene_dir in scene_dirs:
        m = compute_scene_metrics(
            scene_dir, evaluator, device, use_mask=args.use_eval_mask, step=step,
            canonical_gt_dir=canonical_gt_dir,
            dataset=args.dataset,
            target_hw=target_hw,
        )
        if m is None:
            logger.warning(f"  No valid frames for {scene_dir.name}, skipping.")
            continue
        m["scene"] = scene_dir.name
        per_scene.append(m)
        step_tag = f"step={m['step']}" if "step" in m else "flat"
        print(
            f"  {scene_dir.name:40s}  "
            f"PSNR={m['psnr']:7.4f}  SSIM={m['ssim']:7.4f}  LPIPS={m['lpips']:7.4f}  "
            f"(n={m['num_frames']}, {step_tag})"
        )

    if not per_scene:
        logger.error("No scenes produced valid metrics.")
        return

    # Scene-balanced macro average: each scene has equal weight regardless of
    # frame count.
    avg_psnr = float(np.mean([m["psnr"] for m in per_scene]))
    avg_ssim = float(np.mean([m["ssim"] for m in per_scene]))
    avg_lpips = float(np.mean([m["lpips"] for m in per_scene]))

    print(f"\nOverall — scene-balanced average ({len(per_scene)} scenes):")
    print(f"  PSNR : {avg_psnr:.4f}")
    print(f"  SSIM : {avg_ssim:.4f}")
    print(f"  LPIPS: {avg_lpips:.4f}")

    if args.output_csv:
        out_csv = Path(args.output_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = ["scene", "num_frames", "step", "psnr", "ssim", "lpips"]
        with open(out_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for m in per_scene:
                writer.writerow(
                    {
                        "scene": m["scene"],
                        "num_frames": m["num_frames"],
                        "step": m.get("step", ""),
                        "psnr": m["psnr"],
                        "ssim": m["ssim"],
                        "lpips": m["lpips"],
                    }
                )
            writer.writerow(
                {
                    "scene": "OVERALL",
                    "num_frames": sum(m["num_frames"] for m in per_scene),
                    "step": "",
                    "psnr": avg_psnr,
                    "ssim": avg_ssim,
                    "lpips": avg_lpips,
                }
            )
        print(f"Per-scene CSV saved to {out_csv}")


if __name__ == "__main__":
    main()
