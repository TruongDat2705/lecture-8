"""Utilities for auditing, preprocessing, training, and inspecting die discoloration."""

from __future__ import annotations

import hashlib
import json
import math
import random
import shutil
from pathlib import Path
from typing import Any, Sequence

DEFAULT_EXCLUDE_FILES = {"IMG_20260915_152857.jpg"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# Search windows and calibrated fallback boxes inside canonical portrait FOV (W, H)
_DIE_SEARCH_FRACS: dict[str, tuple[float, float, float, float]] = {
    "TL": (0.04, 0.05, 0.48, 0.44),
    "TR": (0.52, 0.05, 0.96, 0.44),
    "BL": (0.00, 0.50, 0.44, 0.88),
    "BR": (0.56, 0.50, 1.00, 0.88),
}
_DIE_FALLBACK_FRACS: dict[str, tuple[float, float, float, float]] = {
    "TL": (0.09, 0.12, 0.42, 0.34),
    "TR": (0.57, 0.12, 0.90, 0.34),
    "BL": (0.03, 0.56, 0.36, 0.79),
    "BR": (0.63, 0.56, 0.96, 0.79),
}
DIE_ORDER = ("TL", "TR", "BL", "BR")


def sha256_file(path: str | Path) -> str:
    """Compute SHA-256 hex digest for a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _list_images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {folder}")
    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def audit_and_build_manifest(
    good_dir: str | Path,
    ng_dir: str | Path,
    exclude_files: set[str] | None = None,
    drop_conflicts: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Audit GOOD/NG image folders, remove cross-class duplicates and non-die files.

    Labels: 0 = GOOD, 1 = NG.
    """
    good_path = Path(good_dir)
    ng_path = Path(ng_dir)
    excludes = set(DEFAULT_EXCLUDE_FILES if exclude_files is None else exclude_files)

    good_files = _list_images(good_path)
    ng_files = _list_images(ng_path)

    excluded_found: list[str] = []
    good_hashes: dict[str, list[Path]] = {}
    for p in good_files:
        if p.name in excludes:
            excluded_found.append(f"GOOD/{p.name}")
            continue
        good_hashes.setdefault(sha256_file(p), []).append(p)

    ng_hashes: dict[str, list[Path]] = {}
    for p in ng_files:
        if p.name in excludes:
            excluded_found.append(f"NG/{p.name}")
            continue
        ng_hashes.setdefault(sha256_file(p), []).append(p)

    conflict_hashes = set(good_hashes.keys()) & set(ng_hashes.keys())
    conflict_names = sorted(good_hashes[h][0].name for h in conflict_hashes)

    records: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()

    for label, class_name, hash_map in (
        (0, "GOOD", good_hashes),
        (1, "NG", ng_hashes),
    ):
        for file_hash, paths in sorted(hash_map.items(), key=lambda kv: kv[1][0].name):
            if drop_conflicts and file_hash in conflict_hashes:
                continue
            if file_hash in seen_hashes:
                continue
            seen_hashes.add(file_hash)
            records.append(
                {
                    "path": str(paths[0]),
                    "filename": paths[0].name,
                    "label": label,
                    "class_name": class_name,
                    "sha256": file_hash,
                }
            )

    report = {
        "raw_good_count": len(good_files),
        "raw_ng_count": len(ng_files),
        "excluded_files": sorted(excluded_found),
        "conflict_count": len(conflict_names),
        "conflict_filenames": conflict_names,
        "clean_good_count": sum(1 for r in records if r["label"] == 0),
        "clean_ng_count": sum(1 for r in records if r["label"] == 1),
        "clean_total": len(records),
    }
    return records, report


def canonicalize_and_crop_fov(img_bgr: Any, inset_ratio: float = 0.015) -> Any:
    """Rotate landscape photos to portrait and crop stably to the circular FOV."""
    import cv2
    import numpy as np

    h, w = img_bgr.shape[:2]
    if w > h:
        img_bgr = cv2.rotate(img_bgr, cv2.ROTATE_90_CLOCKWISE)
        h, w = img_bgr.shape[:2]

    b_ch, g_ch, r_ch = cv2.split(img_bgr)
    is_red_ink = (
        (r_ch.astype(np.int16) - g_ch.astype(np.int16) > 55)
        & (r_ch.astype(np.int16) - b_ch.astype(np.int16) > 55)
    )
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    mask = ((gray > 35) & (~is_red_ink)).astype(np.uint8) * 255

    k = max(15, (min(h, w) // 60) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img_bgr

    largest = max(contours, key=cv2.contourArea)
    (cx, cy), radius = cv2.minEnclosingCircle(largest)
    if radius * 2 < min(h, w) * 0.25:
        return img_bgr

    r_crop = radius * (1.0 - inset_ratio)
    x1 = max(0, int(round(cx - r_crop)))
    y1 = max(0, int(round(cy - r_crop)))
    x2 = min(w, int(round(cx + r_crop)))
    y2 = min(h, int(round(cy + r_crop)))
    if x2 <= x1 + 10 or y2 <= y1 + 10:
        return img_bgr
    return img_bgr[y1:y2, x1:x2]


def _longest_true_span(flags: Any) -> tuple[int, int] | None:
    best_start, best_len = -1, 0
    cur_start, cur_len = -1, 0
    for idx, val in enumerate(flags):
        if val:
            if cur_len == 0:
                cur_start = idx
            cur_len += 1
            if cur_len > best_len:
                best_start, best_len = cur_start, cur_len
        else:
            cur_len = 0
    if best_len <= 0:
        return None
    return best_start, best_start + best_len


def _tighten_to_silicon_interior(
    fov_bgr: Any,
    box: tuple[int, int, int, int],
) -> tuple[int, int, int, int]:
    """Shrink a coarse die box onto the smooth silicon interior to exclude bezel/copper."""
    import cv2
    import numpy as np

    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    roi = fov_bgr[y1:y2, x1:x2]
    if roi.size == 0 or bw < 20 or bh < 20:
        return box

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    med = cv2.medianBlur(gray, 5)
    tex = cv2.GaussianBlur(cv2.absdiff(gray, med), (11, 11), 0)
    tex_thresh = max(12.0, float(np.percentile(tex, 65)))

    b_ch, _g_ch, r_ch = cv2.split(roi)
    silicon = (gray > 105) & ((r_ch.astype(np.int16) - b_ch.astype(np.int16)) < 42) & (tex <= tex_thresh)

    col_span = _longest_true_span(silicon.mean(axis=0) >= 0.45)
    row_span = _longest_true_span(silicon.mean(axis=1) >= 0.45)
    if col_span is None or row_span is None:
        return box

    cx1, cx2 = col_span
    cy1, cy2 = row_span
    sw, sh = cx2 - cx1, cy2 - cy1
    if sw < 0.55 * bw or sh < 0.55 * bh:
        return box

    ix = int(round(sw * 0.03))
    iy = int(round(sh * 0.03))
    nx1 = x1 + cx1 + ix
    ny1 = y1 + cy1 + iy
    nx2 = x1 + cx2 - ix
    ny2 = y1 + cy2 - iy
    if nx2 <= nx1 + 10 or ny2 <= ny1 + 10:
        return box
    return (nx1, ny1, nx2, ny2)


def detect_4_die_boxes(
    fov_bgr: Any,
) -> tuple[dict[str, tuple[int, int, int, int]], dict[str, bool]]:
    """Detect the 4 rectangular silicon dies (TL, TR, BL, BR) and tighten to interior."""
    import cv2
    import numpy as np

    h, w = fov_bgr.shape[:2]
    boxes: dict[str, tuple[int, int, int, int]] = {}
    used_fallback: dict[str, bool] = {}

    for name in DIE_ORDER:
        fx1, fy1, fx2, fy2 = _DIE_SEARCH_FRACS[name]
        qx1, qy1 = max(0, int(round(fx1 * w))), max(0, int(round(fy1 * h)))
        qx2, qy2 = min(w, int(round(fx2 * w))), min(h, int(round(fy2 * h)))
        roi = fov_bgr[qy1:qy2, qx1:qx2]
        quad_area = max(1, (qx2 - qx1) * (qy2 - qy1))

        detected_box: tuple[int, int, int, int] | None = None
        if roi.size > 0:
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            med = cv2.medianBlur(gray, 5)
            tex = cv2.GaussianBlur(cv2.absdiff(gray, med), (11, 11), 0)
            tex_thresh = max(10.0, float(np.percentile(tex, 55)))

            b_ch, _g_ch, r_ch = cv2.split(roi)
            non_copper = (r_ch.astype(np.int16) - b_ch.astype(np.int16)) < 45
            die_mask = ((gray > 100) & (tex <= tex_thresh) & non_copper).astype(np.uint8) * 255

            k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
            k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
            die_mask = cv2.morphologyEx(die_mask, cv2.MORPH_CLOSE, k_close)
            die_mask = cv2.morphologyEx(die_mask, cv2.MORPH_OPEN, k_open)

            contours, _ = cv2.findContours(die_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            best_score = -1.0
            for cnt in contours:
                area = cv2.contourArea(cnt)
                bx, by, bw, bh = cv2.boundingRect(cnt)
                rect_area = max(1, bw * bh)
                rectangularity = area / rect_area
                aspect = bw / max(1, bh)
                if rectangularity >= 0.62 and 1.15 <= aspect <= 2.45 and rect_area >= 0.10 * quad_area:
                    score = area * rectangularity
                    if score > best_score:
                        best_score = score
                        inset_x = int(round(bw * 0.02))
                        inset_y = int(round(bh * 0.02))
                        x1 = max(0, qx1 + bx + inset_x)
                        y1 = max(0, qy1 + by + inset_y)
                        x2 = min(w, qx1 + bx + bw - inset_x)
                        y2 = min(h, qy1 + by + bh - inset_y)
                        if x2 > x1 + 10 and y2 > y1 + 10:
                            detected_box = (x1, y1, x2, y2)

        if detected_box is not None:
            boxes[name] = detected_box
            used_fallback[name] = False
        else:
            bx1, by1, bx2, by2 = _DIE_FALLBACK_FRACS[name]
            boxes[name] = (
                max(0, int(round(bx1 * w))),
                max(0, int(round(by1 * h))),
                min(w, int(round(bx2 * w))),
                min(h, int(round(by2 * h))),
            )
            used_fallback[name] = True

    # Row-symmetry refinement: align a fallback die's vertical band & size to its detected partner
    for left_name, right_name in (("TL", "TR"), ("BL", "BR")):
        if used_fallback[left_name] == used_fallback[right_name]:
            continue
        src_name, dst_name = (
            (right_name, left_name) if used_fallback[left_name] else (left_name, right_name)
        )
        sx1, sy1, sx2, sy2 = boxes[src_name]
        sw, sh = sx2 - sx1, sy2 - sy1
        dx1, _dy1, dx2, _dy2 = boxes[dst_name]
        dcx = (dx1 + dx2) // 2
        fx1, fy1, fx2, fy2 = _DIE_SEARCH_FRACS[dst_name]
        qx1, qy1 = max(0, int(round(fx1 * w))), max(0, int(round(fy1 * h)))
        qx2, qy2 = min(w, int(round(fx2 * w))), min(h, int(round(fy2 * h)))

        nx1 = max(qx1, min(qx2 - sw, dcx - sw // 2))
        ny1 = max(qy1, min(qy2 - sh, sy1))
        nx2 = min(qx2, nx1 + sw)
        ny2 = min(qy2, ny1 + sh)
        if nx2 > nx1 + 10 and ny2 > ny1 + 10:
            boxes[dst_name] = (nx1, ny1, nx2, ny2)

    for name in DIE_ORDER:
        boxes[name] = _tighten_to_silicon_interior(fov_bgr, boxes[name])

    return boxes, used_fallback


def extract_4_dies_from_bgr(img_bgr: Any, die_size: int = 256) -> dict[str, Any]:
    """Crop and resize each of the 4 silicon dies to die_size x die_size RGB uint8."""
    import cv2

    fov_bgr = canonicalize_and_crop_fov(img_bgr)
    boxes, _ = detect_4_die_boxes(fov_bgr)
    dies: dict[str, Any] = {}
    for name in DIE_ORDER:
        x1, y1, x2, y2 = boxes[name]
        crop = fov_bgr[y1:y2, x1:x2]
        resized = cv2.resize(crop, (die_size, die_size), interpolation=cv2.INTER_AREA)
        dies[name] = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    return dies


def extract_4_dies_rgb(image_path: str | Path, die_size: int = 256) -> dict[str, Any]:
    """Read image and return 4 aligned die crops (TL, TR, BL, BR) in RGB uint8."""
    import cv2

    img_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError(f"Could not read image: {image_path}")
    return extract_4_dies_from_bgr(img_bgr, die_size=die_size)


def tile_4_dies_rgb(dies: dict[str, Any], img_size: int = 512) -> Any:
    """Tile 4 die RGB crops into a 2x2 collage [TL, TR; BL, BR]."""
    import cv2
    import numpy as np

    tile = img_size // 2
    canvas = np.zeros((tile * 2, tile * 2, 3), dtype=np.uint8)
    offsets = {"TL": (0, 0), "TR": (tile, 0), "BL": (0, tile), "BR": (tile, tile)}
    for name in DIE_ORDER:
        ox, oy = offsets[name]
        tile_rgb = cv2.resize(dies[name], (tile, tile), interpolation=cv2.INTER_AREA)
        canvas[oy : oy + tile, ox : ox + tile] = tile_rgb
    if canvas.shape[0] != img_size or canvas.shape[1] != img_size:
        canvas = cv2.resize(canvas, (img_size, img_size), interpolation=cv2.INTER_AREA)
    return canvas


def extract_4die_collage_rgb(img_bgr: Any, img_size: int = 512) -> Any:
    """Extract the 4 silicon dies and tile them into a 2x2 die-only RGB collage."""
    dies = extract_4_dies_from_bgr(img_bgr, die_size=img_size // 2)
    return tile_4_dies_rgb(dies, img_size=img_size)


def visualize_die_detection(
    image_path: str | Path,
    img_size: int = 512,
) -> tuple[Any, Any, dict[str, bool]]:
    """Return (FOV RGB with 4 green die boxes, 2x2 die collage RGB, fallback flags)."""
    import cv2

    img_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError(f"Could not read image: {image_path}")
    fov_bgr = canonicalize_and_crop_fov(img_bgr)
    boxes, used_fallback = detect_4_die_boxes(fov_bgr)

    annotated = fov_bgr.copy()
    thickness = max(3, min(annotated.shape[:2]) // 250)
    font_scale = max(0.8, min(annotated.shape[:2]) / 1200.0)
    for name in DIE_ORDER:
        x1, y1, x2, y2 = boxes[name]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), thickness)
        cv2.putText(
            annotated,
            name,
            (x1 + 8, max(28, y1 + 32)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 255, 0),
            max(2, thickness - 1),
            cv2.LINE_AA,
        )

    fov_boxed_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    collage_rgb = extract_4die_collage_rgb(img_bgr, img_size=img_size)
    return fov_boxed_rgb, collage_rgb, used_fallback


def preprocess_image_rgb(
    image_path: str | Path,
    img_size: int = 512,
    mode: str = "die_collage",
) -> Any:
    """Read, canonicalize, and preprocess an image to RGB uint8."""
    import cv2

    img_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError(f"Could not read image: {image_path}")
    if mode == "die_collage":
        return extract_4die_collage_rgb(img_bgr, img_size=img_size)
    if mode == "full_fov":
        cropped = canonicalize_and_crop_fov(img_bgr)
        resized = cv2.resize(cropped, (img_size, img_size), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    raise ValueError(f"Unknown preprocess mode: {mode}")


def _normalize_rgb(img_rgb: Any) -> Any:
    import numpy as np
    import torch

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = img_rgb.astype(np.float32) / 255.0
    arr = (arr - mean) / std
    return torch.from_numpy(arr.transpose(2, 0, 1)).contiguous()


def _augment_geometric(img_rgb: Any, rng: random.Random) -> Any:
    """Apply subtle per-die affine jitter without flipping or altering colors."""
    import cv2

    out = img_rgb.copy()
    h, w = out.shape[:2]
    half_h, half_w = h // 2, w // 2
    for qy in (0, half_h):
        for qx in (0, half_w):
            tile = out[qy : qy + half_h, qx : qx + half_w]
            th, tw = tile.shape[:2]
            angle = rng.uniform(-3.0, 3.0)
            scale = rng.uniform(0.97, 1.03)
            tx = rng.uniform(-0.025, 0.025) * tw
            ty = rng.uniform(-0.025, 0.025) * th
            mat = cv2.getRotationMatrix2D((tw / 2.0, th / 2.0), angle, scale)
            mat[0, 2] += tx
            mat[1, 2] += ty
            out[qy : qy + half_h, qx : qx + half_w] = cv2.warpAffine(
                tile, mat, (tw, th), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
            )
    return out


def _set_seed(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _calibrate_threshold(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    min_threshold: float = 0.25,
    max_threshold: float = 0.90,
    beta: float = 1.2,
) -> float:
    """Pick F-beta optimal threshold clamped to [min_threshold, max_threshold]."""
    if min_threshold > max_threshold:
        raise ValueError("min_threshold must be <= max_threshold")

    y_list = [int(v) for v in y_true]
    p_list = [float(v) for v in y_prob]
    pos_count = max(1, sum(1 for y in y_list if y == 1))

    grid = [min_threshold + i * (max_threshold - min_threshold) / 65.0 for i in range(66)]
    in_range_probs = [p for p in p_list if min_threshold <= p <= max_threshold]
    candidates = sorted({round(v, 6) for v in (grid + in_range_probs)})

    beta_sq = beta * beta
    best_score = -1.0
    tied_thresholds: list[float] = []

    for thresh in candidates:
        tp = sum(1 for y, p in zip(y_list, p_list) if y == 1 and p >= thresh)
        fp = sum(1 for y, p in zip(y_list, p_list) if y == 0 and p >= thresh)
        recall = tp / pos_count
        precision = tp / max(1, tp + fp)
        denom = beta_sq * precision + recall
        f_beta = ((1.0 + beta_sq) * precision * recall / denom) if denom > 0.0 else 0.0

        if f_beta > best_score + 1e-9:
            best_score = f_beta
            tied_thresholds = [thresh]
        elif abs(f_beta - best_score) <= 1e-9:
            tied_thresholds.append(thresh)

    chosen = sum(tied_thresholds) / max(1, len(tied_thresholds))
    return round(min(max_threshold, max(min_threshold, chosen)), 4)


def summarize_thresholds(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    thresholds: Sequence[float] = (0.25, 0.35, 0.45, 0.50, 0.60, 0.70),
) -> list[dict[str, Any]]:
    """Compute and print a tradeoff table across candidate NG thresholds."""
    y_list = [int(v) for v in y_true]
    p_list = [float(v) for v in y_prob]
    n_pos = max(1, sum(1 for y in y_list if y == 1))
    n_neg = max(1, sum(1 for y in y_list if y == 0))

    rows: list[dict[str, Any]] = []
    print("\nThreshold Tradeoff Table:")
    print("  Thresh | NG_Recall | GOOD_Spec | FP | FN |   F1")
    for thresh in thresholds:
        tp = sum(1 for y, p in zip(y_list, p_list) if y == 1 and p >= thresh)
        fp = sum(1 for y, p in zip(y_list, p_list) if y == 0 and p >= thresh)
        fn = sum(1 for y, p in zip(y_list, p_list) if y == 1 and p < thresh)
        tn = sum(1 for y, p in zip(y_list, p_list) if y == 0 and p < thresh)
        rec = tp / n_pos
        spec = tn / n_neg
        prec = tp / max(1, tp + fp)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        rows.append(
            {
                "threshold": thresh,
                "ng_recall": rec,
                "good_spec": spec,
                "fp": fp,
                "fn": fn,
                "f1": f1,
            }
        )
        print(f"  {thresh:6.2f} |   {rec:6.3f}  |   {spec:6.3f}  | {fp:2d} | {fn:2d} | {f1:.3f}")
    return rows


# ---------------------------------------------------------------------------
# v4 Hybrid AOI Engine (Interior-Masked 24x24 PatchCore + CIELAB + DINOv2)
# ---------------------------------------------------------------------------

def _load_aoi_backbones(
    patch_model_name: str,
    dino_model_name: str,
    device: Any,
) -> tuple[Any, Any]:
    import timm

    patch_backbone = timm.create_model(
        patch_model_name, pretrained=True, features_only=True, out_indices=(2, 3)
    ).to(device).eval()
    dino_backbone = timm.create_model(
        dino_model_name, pretrained=True, num_classes=0, dynamic_img_size=True
    ).to(device).eval()
    return patch_backbone, dino_backbone


def _compute_interior_valid_mask(
    dies_rgb: Sequence[Any],
    grid_size: int = 24,
    border_cells: int = 2,
) -> Any:
    """Return [N, grid_size, grid_size] float32 mask excluding border/bezel/copper cells."""
    import cv2
    import numpy as np

    base_mask = np.zeros((grid_size, grid_size), dtype=bool)
    if border_cells > 0 and 2 * border_cells < grid_size:
        base_mask[border_cells:-border_cells, border_cells:-border_cells] = True
    else:
        base_mask[:, :] = True

    masks = []
    for img in dies_rgb:
        small = cv2.resize(img, (grid_size, grid_size), interpolation=cv2.INTER_AREA)
        gray = small.mean(axis=-1)
        r_minus_b = small[..., 0].astype(np.int16) - small[..., 2].astype(np.int16)
        valid = base_mask & (gray >= 65.0) & (r_minus_b <= 38)
        if int(valid.sum()) < 20:
            valid = base_mask
        masks.append(valid.astype(np.float32))
    return np.stack(masks, axis=0)


def _extract_patch_grid(
    patch_backbone: Any,
    dies_rgb: Sequence[Any],
    device: Any,
    grid_size: int = 24,
) -> Any:
    """Return L2-normalized [N, grid_size, grid_size, 1536] patch features."""
    import torch
    import torch.nn.functional as F

    feats_list = []
    with torch.no_grad():
        for start in range(0, len(dies_rgb), 16):
            batch = torch.stack(
                [_normalize_rgb(img) for img in dies_rgb[start : start + 16]]
            ).to(device)
            f2, f3 = patch_backbone(batch)
            f3_up = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
            cat = torch.cat([f2, f3_up], dim=1)
            pooled = F.avg_pool2d(cat, kernel_size=3, stride=1, padding=1)
            grid = F.adaptive_avg_pool2d(pooled, (grid_size, grid_size)).permute(0, 2, 3, 1)
            grid = F.normalize(grid, dim=-1)
            feats_list.append(grid.float().cpu())
    return torch.cat(feats_list, dim=0)


def _extract_lab_grid(dies_rgb: Sequence[Any], grid_size: int = 24) -> Any:
    """Return [N, grid_size, grid_size, 3] float32 CIELAB grids."""
    import cv2
    import numpy as np

    labs = []
    for img in dies_rgb:
        small = cv2.resize(img, (grid_size, grid_size), interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32)
        labs.append(lab)
    return np.stack(labs, axis=0)


def _extract_dino_embeddings(dino_backbone: Any, dies_rgb: Sequence[Any], device: Any) -> Any:
    """Return L2-normalized [N, D] DINOv2 embeddings for 224x224-resized die crops."""
    import cv2
    import torch
    import torch.nn.functional as F

    embs = []
    with torch.no_grad():
        for start in range(0, len(dies_rgb), 16):
            batch = torch.stack(
                [
                    _normalize_rgb(cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA))
                    for img in dies_rgb[start : start + 16]
                ]
            ).to(device)
            feat = dino_backbone(batch)
            feat = F.normalize(feat, dim=-1)
            embs.append(feat.float().cpu())
    return torch.cat(embs, dim=0)


def _score_patch_grid(
    test_grid: Any,
    good_bank: Any,
    device: Any,
    exclude_self_indices: Sequence[int] | None = None,
    valid_mask: Any = None,
    radius: int = 2,
    top_k: int = 8,
) -> tuple[Any, Any]:
    """Compute (2*radius+1)^2 neighborhood PatchCore cosine anomaly maps & top-k scalar."""
    import torch

    t = test_grid.to(device)
    b = good_bank.to(device)
    batch_sz, gh, gw, _ = t.shape
    max_sim = torch.full((batch_sz, gh, gw), -1.0, device=device, dtype=t.dtype)

    shifts = range(-radius, radius + 1)
    for dr in shifts:
        rt = slice(max(0, -dr), gh - max(0, dr))
        rb = slice(max(0, dr), gh - max(0, -dr))
        for dc in shifts:
            ct = slice(max(0, -dc), gw - max(0, dc))
            cb = slice(max(0, dc), gw - max(0, -dc))
            sim = torch.einsum("brcd,nrcd->bnrc", t[:, rt, ct, :], b[:, rb, cb, :])
            if exclude_self_indices is not None:
                for row_idx, bank_idx in enumerate(exclude_self_indices):
                    sim[row_idx, bank_idx] = -2.0
            shift_max = sim.max(dim=1).values
            max_sim[:, rt, ct] = torch.maximum(max_sim[:, rt, ct], shift_max)

    dist_map = (1.0 - max_sim).clamp(min=0.0)
    if valid_mask is not None:
        m = torch.as_tensor(valid_mask, device=device, dtype=dist_map.dtype)
        dist_map = dist_map * m

    flat = dist_map.reshape(batch_sz, -1)
    k = min(top_k, flat.shape[1])
    scores = flat.topk(k, dim=1).values.mean(dim=1)
    return dist_map.cpu(), scores.cpu()


def _score_lab_grid(
    test_lab: Any,
    good_lab_bank: Any,
    exclude_self_indices: Sequence[int] | None = None,
    valid_mask: Any = None,
    top_k: int = 8,
) -> tuple[Any, Any]:
    """Compute standardized CIELAB deviation maps and top-k scalar."""
    import numpy as np

    n_good = good_lab_bank.shape[0]
    if exclude_self_indices is None:
        mu = good_lab_bank.mean(axis=0, keepdims=True)
        sigma = good_lab_bank.std(axis=0, keepdims=True)
        z = np.sqrt((((test_lab - mu) / (sigma + 4.0)) ** 2).mean(axis=-1))
    else:
        sum_x = good_lab_bank.sum(axis=0)
        sum_x2 = (good_lab_bank ** 2).sum(axis=0)
        z_list = []
        denom_n = max(1, n_good - 1)
        for row_idx, bank_idx in enumerate(exclude_self_indices):
            sample = good_lab_bank[bank_idx]
            mu_i = (sum_x - sample) / denom_n
            var_i = np.maximum(0.0, (sum_x2 - sample ** 2) / denom_n - mu_i ** 2)
            sigma_i = np.sqrt(var_i)
            z_i = np.sqrt((((test_lab[row_idx] - mu_i) / (sigma_i + 4.0)) ** 2).mean(axis=-1))
            z_list.append(z_i)
        z = np.stack(z_list, axis=0)

    if valid_mask is not None:
        z = z * np.asarray(valid_mask, dtype=np.float32)

    flat = z.reshape(z.shape[0], -1)
    k = min(top_k, flat.shape[1])
    idx = np.argpartition(flat, -k, axis=1)[:, -k:]
    scores = np.take_along_axis(flat, idx, axis=1).mean(axis=1)
    return z.astype(np.float32), scores.astype(np.float32)


def _z_to_prob(raw_scores: Any, good_mu: float, good_std: float) -> Any:
    import numpy as np

    z = (np.asarray(raw_scores, dtype=np.float64) - good_mu) / max(good_std, 1e-4)
    return (1.0 / (1.0 + np.exp(-0.5 * (z - 1.5)))).astype(np.float32)


def train_aoi_v3(
    records: list[dict[str, Any]],
    out_dir: str | Path,
    patch_model_name: str = "wide_resnet50_2",
    dino_model_name: str = "vit_small_patch14_dinov2.lvd142m",
    die_size: int = 256,
    grid_size: int = 24,
    border_cells: int = 2,
    patch_radius: int = 2,
    n_splits: int = 5,
    seed: int = 42,
    min_threshold: float = 0.25,
    max_threshold: float = 0.90,
    beta: float = 1.2,
) -> dict[str, Any]:
    """Train & evaluate Hybrid AOI v4 (Interior-Masked 24x24 PatchCore + CIELAB + DINOv2)."""
    import numpy as np
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler

    _set_seed(seed)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(
        f"Extracting 4-die crops ({die_size}x{die_size}, grid={grid_size}x{grid_size}) "
        f"for {len(records)} clean modules..."
    )
    dies_by_pos: dict[str, list[Any]] = {name: [] for name in DIE_ORDER}
    for rec in records:
        dies = extract_4_dies_rgb(rec["path"], die_size=die_size)
        for name in DIE_ORDER:
            dies_by_pos[name].append(dies[name])

    valid_masks = {
        name: _compute_interior_valid_mask(
            dies_by_pos[name], grid_size=grid_size, border_cells=border_cells
        )
        for name in DIE_ORDER
    }

    patch_backbone, dino_backbone = _load_aoi_backbones(patch_model_name, dino_model_name, device)

    patch_feats = {
        name: _extract_patch_grid(patch_backbone, dies_by_pos[name], device, grid_size=grid_size)
        for name in DIE_ORDER
    }
    lab_grids = {
        name: _extract_lab_grid(dies_by_pos[name], grid_size=grid_size)
        for name in DIE_ORDER
    }
    dino_per_die = [
        _extract_dino_embeddings(dino_backbone, dies_by_pos[name], device)
        for name in DIE_ORDER
    ]
    dino_feats = torch.cat(dino_per_die, dim=1).numpy()

    labels = np.array([r["label"] for r in records], dtype=np.int64)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    oof_patch = np.zeros(len(records), dtype=np.float32)
    oof_lab = np.zeros(len(records), dtype=np.float32)
    oof_dino = np.zeros(len(records), dtype=np.float32)
    fold_aurocs: list[dict[str, float]] = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(records, labels)):
        train_good_idx = [int(i) for i in train_idx if labels[i] == 0]
        val_idx_list = [int(i) for i in val_idx]
        loo_indices = list(range(len(train_good_idx)))

        # A. Interior-Masked Position-Aware PatchCore
        train_good_patch_scores = []
        val_patch_scores = []
        for name in DIE_ORDER:
            bank = patch_feats[name][train_good_idx]
            tr_mask = valid_masks[name][train_good_idx]
            va_mask = valid_masks[name][val_idx_list]
            _, tr_s = _score_patch_grid(
                bank,
                bank,
                device,
                exclude_self_indices=loo_indices,
                valid_mask=tr_mask,
                radius=patch_radius,
            )
            _, va_s = _score_patch_grid(
                patch_feats[name][val_idx_list],
                bank,
                device,
                valid_mask=va_mask,
                radius=patch_radius,
            )
            train_good_patch_scores.append(tr_s.numpy())
            val_patch_scores.append(va_s.numpy())
        tr_patch_raw = np.max(np.stack(train_good_patch_scores, axis=1), axis=1)
        va_patch_raw = np.max(np.stack(val_patch_scores, axis=1), axis=1)
        oof_patch[val_idx_list] = _z_to_prob(
            va_patch_raw, float(tr_patch_raw.mean()), float(tr_patch_raw.std())
        )

        # B. Interior-Masked Position-Aware CIELAB Discoloration
        train_good_lab_scores = []
        val_lab_scores = []
        for name in DIE_ORDER:
            lab_bank = lab_grids[name][train_good_idx]
            tr_mask = valid_masks[name][train_good_idx]
            va_mask = valid_masks[name][val_idx_list]
            _, tr_l = _score_lab_grid(
                lab_bank, lab_bank, exclude_self_indices=loo_indices, valid_mask=tr_mask
            )
            _, va_l = _score_lab_grid(
                lab_grids[name][val_idx_list], lab_bank, valid_mask=va_mask
            )
            train_good_lab_scores.append(tr_l)
            val_lab_scores.append(va_l)
        tr_lab_raw = np.max(np.stack(train_good_lab_scores, axis=1), axis=1)
        va_lab_raw = np.max(np.stack(val_lab_scores, axis=1), axis=1)
        oof_lab[val_idx_list] = _z_to_prob(
            va_lab_raw, float(tr_lab_raw.mean()), float(tr_lab_raw.std())
        )

        # C. Frozen DINOv2 + L2 Logistic Regression
        scaler = StandardScaler()
        x_tr = scaler.fit_transform(dino_feats[train_idx])
        x_va = scaler.transform(dino_feats[val_idx_list])
        clf = LogisticRegression(C=0.2, class_weight="balanced", max_iter=1000, random_state=seed)
        clf.fit(x_tr, labels[train_idx])
        oof_dino[val_idx_list] = clf.predict_proba(x_va)[:, 1].astype(np.float32)

        f_pd = 0.65 * oof_patch[val_idx_list] + 0.35 * oof_dino[val_idx_list]
        f_hyb = 0.55 * oof_patch[val_idx_list] + 0.15 * oof_lab[val_idx_list] + 0.30 * oof_dino[val_idx_list]
        fold_aurocs.append(
            {
                "fold": fold,
                "patchcore": float(roc_auc_score(labels[val_idx_list], oof_patch[val_idx_list])),
                "cielab": float(roc_auc_score(labels[val_idx_list], oof_lab[val_idx_list])),
                "dinov2": float(roc_auc_score(labels[val_idx_list], oof_dino[val_idx_list])),
                "patch_dino": float(roc_auc_score(labels[val_idx_list], f_pd)),
                "hybrid": float(roc_auc_score(labels[val_idx_list], f_hyb)),
            }
        )
        print(
            f"[Fold {fold}] AUROC -> PatchCore={fold_aurocs[-1]['patchcore']:.4f} | "
            f"CIELAB={fold_aurocs[-1]['cielab']:.4f} | DINOv2={fold_aurocs[-1]['dinov2']:.4f} | "
            f"Patch+DINO={fold_aurocs[-1]['patch_dino']:.4f} | Hybrid={fold_aurocs[-1]['hybrid']:.4f}"
        )

    oof_patch_dino = (0.65 * oof_patch + 0.35 * oof_dino).astype(np.float32)
    oof_hybrid = (0.55 * oof_patch + 0.15 * oof_lab + 0.30 * oof_dino).astype(np.float32)
    candidates_map = {
        "patchcore": oof_patch,
        "cielab": oof_lab,
        "dinov2": oof_dino,
        "patch_dino": oof_patch_dino,
        "hybrid": oof_hybrid,
    }
    component_aurocs = {
        name: float(roc_auc_score(labels, probs))
        for name, probs in candidates_map.items()
    }

    selected_mode = max(component_aurocs, key=component_aurocs.get)
    oof_final = candidates_map[selected_mode]
    selected_auroc = component_aurocs[selected_mode]

    threshold = _calibrate_threshold(
        labels.tolist(),
        oof_final.tolist(),
        min_threshold=min_threshold,
        max_threshold=max_threshold,
        beta=beta,
    )
    oof_preds = (oof_final >= threshold).astype(int)
    cm = confusion_matrix(labels, oof_preds).tolist()
    cls_report = classification_report(
        labels, oof_preds, target_names=["GOOD", "NG"], digits=4, zero_division=0
    )

    fn_errors = [
        {"filename": records[i]["filename"], "oof_prob": float(oof_final[i])}
        for i in range(len(records))
        if labels[i] == 1 and oof_preds[i] == 0
    ]
    fp_errors = [
        {"filename": records[i]["filename"], "oof_prob": float(oof_final[i])}
        for i in range(len(records))
        if labels[i] == 0 and oof_preds[i] == 1
    ]

    # Refit final production artifact on ALL clean records (saved purely as tensors)
    all_good_idx = [i for i in range(len(records)) if labels[i] == 0]
    all_loo = list(range(len(all_good_idx)))

    patch_banks = {}
    patch_good_scores = []
    lab_mu = {}
    lab_sigma = {}
    lab_good_scores = []
    for name in DIE_ORDER:
        p_bank = patch_feats[name][all_good_idx]
        g_mask = valid_masks[name][all_good_idx]
        patch_banks[name] = p_bank.half()
        _, p_s = _score_patch_grid(
            p_bank,
            p_bank,
            device,
            exclude_self_indices=all_loo,
            valid_mask=g_mask,
            radius=patch_radius,
        )
        patch_good_scores.append(p_s.numpy())

        l_bank = lab_grids[name][all_good_idx]
        lab_mu[name] = torch.from_numpy(l_bank.mean(axis=0))
        lab_sigma[name] = torch.from_numpy(l_bank.std(axis=0))
        _, l_s = _score_lab_grid(
            l_bank, l_bank, exclude_self_indices=all_loo, valid_mask=g_mask
        )
        lab_good_scores.append(l_s)

    full_patch_raw = np.max(np.stack(patch_good_scores, axis=1), axis=1)
    full_lab_raw = np.max(np.stack(lab_good_scores, axis=1), axis=1)

    full_scaler = StandardScaler()
    x_all = full_scaler.fit_transform(dino_feats)
    full_clf = LogisticRegression(C=0.2, class_weight="balanced", max_iter=1000, random_state=seed)
    full_clf.fit(x_all, labels)

    state_dict = {
        "patch_banks": patch_banks,
        "patch_good_mu": torch.tensor(float(full_patch_raw.mean()), dtype=torch.float32),
        "patch_good_std": torch.tensor(float(full_patch_raw.std()), dtype=torch.float32),
        "lab_mu": lab_mu,
        "lab_sigma": lab_sigma,
        "lab_good_mu": torch.tensor(float(full_lab_raw.mean()), dtype=torch.float32),
        "lab_good_std": torch.tensor(float(full_lab_raw.std()), dtype=torch.float32),
        "dino_scaler_mean": torch.from_numpy(full_scaler.mean_.astype(np.float32)),
        "dino_scaler_scale": torch.from_numpy(full_scaler.scale_.astype(np.float32)),
        "dino_logreg_coef": torch.from_numpy(full_clf.coef_[0].astype(np.float32)),
        "dino_logreg_intercept": torch.tensor(float(full_clf.intercept_[0]), dtype=torch.float32),
    }
    torch.save(state_dict, out_path / "aoi_v3_state.pt")

    candidate_weights = {
        "patchcore": {"patchcore": 1.0, "cielab": 0.0, "dinov2": 0.0},
        "cielab": {"patchcore": 0.0, "cielab": 1.0, "dinov2": 0.0},
        "dinov2": {"patchcore": 0.0, "cielab": 0.0, "dinov2": 1.0},
        "patch_dino": {"patchcore": 0.65, "cielab": 0.0, "dinov2": 0.35},
        "hybrid": {"patchcore": 0.55, "cielab": 0.15, "dinov2": 0.30},
    }

    metadata = {
        "version": 4,
        "patch_model_name": patch_model_name,
        "dino_model_name": dino_model_name,
        "die_size": die_size,
        "grid_size": grid_size,
        "border_cells": border_cells,
        "patch_radius": patch_radius,
        "n_splits": n_splits,
        "selected_mode": selected_mode,
        "candidate_weights": candidate_weights,
        "fusion_weights": candidate_weights["hybrid"],
        "threshold": threshold,
        "min_threshold": min_threshold,
        "max_threshold": max_threshold,
        "beta": beta,
        "component_aurocs": component_aurocs,
        "oof_auroc": selected_auroc,
        "confusion_matrix": cm,
        "fold_aurocs": fold_aurocs,
    }
    (out_path / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\nOOF AUROC Summary (v4):")
    for k, v in component_aurocs.items():
        mark = "  <-- SELECTED" if k == selected_mode else ""
        print(f"  - {k:10s}: {v:.4f}{mark}")
    print(f"Calibrated NG Threshold (F-{beta}): {threshold:.4f}")
    print("Confusion Matrix [[TN, FP], [FN, TP]]:", cm)
    print(cls_report)
    summarize_thresholds(labels.tolist(), oof_final.tolist())

    print(f"\nOOF Missed NG (FN={len(fn_errors)}):")
    for err in sorted(fn_errors, key=lambda e: e["oof_prob"]):
        print(f"  - {err['filename']}: NG_prob={err['oof_prob']:.4f}")
    print(f"OOF False-Alarm GOOD (FP={len(fp_errors)}):")
    for err in sorted(fp_errors, key=lambda e: -e["oof_prob"]):
        print(f"  - {err['filename']}: NG_prob={err['oof_prob']:.4f}")

    return {
        "metadata": metadata,
        "oof_probs": oof_final,
        "oof_component_probs": candidates_map,
        "oof_labels": labels,
        "oof_errors": {"fn": fn_errors, "fp": fp_errors},
        "records": records,
    }


train_aoi_v4 = train_aoi_v3


class DieAOIInspector:
    """Hybrid AOI v3/v4 inference, NG quarantine, and per-die PatchCore visualization."""

    def __init__(self, model_dir: str | Path) -> None:
        import torch

        self.model_dir = Path(model_dir)
        meta_path = self.model_dir / "metadata.json"
        state_path = self.model_dir / "aoi_v3_state.pt"
        if not meta_path.is_file() or not state_path.is_file():
            raise FileNotFoundError(f"AOI artifacts not found in {self.model_dir}")

        self.metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        self.die_size = int(self.metadata["die_size"])
        self.grid_size = int(self.metadata.get("grid_size", 16))
        self.border_cells = int(self.metadata.get("border_cells", 0))
        self.patch_radius = int(self.metadata.get("patch_radius", 1))
        self.selected_mode = self.metadata.get("selected_mode", "hybrid")
        self.candidate_weights = self.metadata.get(
            "candidate_weights",
            {
                "patchcore": {"patchcore": 1.0, "cielab": 0.0, "dinov2": 0.0},
                "cielab": {"patchcore": 0.0, "cielab": 1.0, "dinov2": 0.0},
                "dinov2": {"patchcore": 0.0, "cielab": 0.0, "dinov2": 1.0},
                "patch_dino": {"patchcore": 0.65, "cielab": 0.0, "dinov2": 0.35},
                "hybrid": self.metadata.get(
                    "fusion_weights", {"patchcore": 0.55, "cielab": 0.15, "dinov2": 0.30}
                ),
            },
        )
        self.default_threshold = float(self.metadata["threshold"])
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.state = torch.load(state_path, map_location="cpu", weights_only=True)
        self.patch_backbone, self.dino_backbone = _load_aoi_backbones(
            self.metadata["patch_model_name"],
            self.metadata["dino_model_name"],
            self.device,
        )

    def predict(self, image_path: str | Path, threshold: float | None = None) -> dict[str, Any]:
        import cv2
        import numpy as np
        import torch

        thresh = self.default_threshold if threshold is None else float(threshold)
        dies = extract_4_dies_rgb(image_path, die_size=self.die_size)
        collage_rgb = tile_4_dies_rgb(dies, img_size=self.die_size * 2)

        patch_scores_per_die: dict[str, float] = {}
        lab_scores_per_die: dict[str, float] = {}
        die_maps: dict[str, np.ndarray] = {}
        dino_vecs = []

        p_mu = float(self.state["patch_good_mu"].item())
        p_std = float(self.state["patch_good_std"].item())
        l_mu_g = float(self.state["lab_good_mu"].item())
        l_std_g = float(self.state["lab_good_std"].item())

        for name in DIE_ORDER:
            die_rgb = dies[name]
            v_mask = (
                _compute_interior_valid_mask(
                    [die_rgb], grid_size=self.grid_size, border_cells=self.border_cells
                )
                if self.border_cells > 0
                else None
            )

            p_feat = _extract_patch_grid(
                self.patch_backbone, [die_rgb], self.device, grid_size=self.grid_size
            )
            p_bank = self.state["patch_banks"][name].float()
            p_map, p_s = _score_patch_grid(
                p_feat,
                p_bank,
                self.device,
                valid_mask=v_mask,
                radius=self.patch_radius,
            )
            patch_scores_per_die[name] = float(p_s.item())

            lab_arr = _extract_lab_grid([die_rgb], grid_size=self.grid_size)
            mu_l = self.state["lab_mu"][name].numpy()[None, ...]
            sig_l = self.state["lab_sigma"][name].numpy()[None, ...]
            l_map = np.sqrt((((lab_arr - mu_l) / (sig_l + 4.0)) ** 2).mean(axis=-1))
            if v_mask is not None:
                l_map = l_map * v_mask
            flat_l = l_map.reshape(-1)
            top_k = min(8, flat_l.size)
            l_s = float(np.partition(flat_l, -top_k)[-top_k:].mean())
            lab_scores_per_die[name] = l_s

            pm = p_map[0].numpy()
            pm_norm = np.clip((pm - p_mu) / max(p_std * 3.0, 0.08), 0.0, 1.0)
            lm_norm = np.clip((l_map[0] - l_mu_g) / max(l_std_g * 3.0, 1.0), 0.0, 1.0)
            d_map = 0.75 * pm_norm + 0.25 * lm_norm
            if v_mask is not None:
                d_map = d_map * v_mask[0]
            die_maps[name] = d_map.astype(np.float32)

            dino_vecs.append(_extract_dino_embeddings(self.dino_backbone, [die_rgb], self.device)[0])

        patch_raw = max(patch_scores_per_die.values())
        lab_raw = max(lab_scores_per_die.values())
        p_patch = float(_z_to_prob([patch_raw], p_mu, p_std)[0])
        p_lab = float(_z_to_prob([lab_raw], l_mu_g, l_std_g)[0])

        dino_cat = torch.cat(dino_vecs, dim=0)
        x_scaled = (dino_cat - self.state["dino_scaler_mean"]) / self.state["dino_scaler_scale"]
        logit = float(
            torch.dot(x_scaled, self.state["dino_logreg_coef"]).item()
            + self.state["dino_logreg_intercept"].item()
        )
        p_dino = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit))))

        mode_probs = {
            name: float(
                w["patchcore"] * p_patch + w["cielab"] * p_lab + w["dinov2"] * p_dino
            )
            for name, w in self.candidate_weights.items()
        }
        ng_prob = float(mode_probs[self.selected_mode])
        is_ng = ng_prob >= thresh

        die_probs = {
            name: float(_z_to_prob([patch_scores_per_die[name]], p_mu, p_std)[0])
            for name in DIE_ORDER
        }
        top_suspect_die = max(die_probs, key=die_probs.get)

        tile = self.die_size
        amap_2x2 = np.zeros((tile * 2, tile * 2), dtype=np.float32)
        offsets = {"TL": (0, 0), "TR": (tile, 0), "BL": (0, tile), "BR": (tile, tile)}
        for name in DIE_ORDER:
            ox, oy = offsets[name]
            amap_2x2[oy : oy + tile, ox : ox + tile] = cv2.resize(
                die_maps[name], (tile, tile), interpolation=cv2.INTER_CUBIC
            )

        return {
            "file": str(image_path),
            "filename": Path(image_path).name,
            "status": "NG" if is_ng else "GOOD",
            "alert": is_ng,
            "ng_prob": ng_prob,
            "threshold": thresh,
            "die_scores": die_probs,
            "top_suspect_die": top_suspect_die,
            "component_scores": mode_probs,
            "collage_rgb": collage_rgb,
            "anomaly_map_2x2": amap_2x2,
        }

    def inspect_and_quarantine(
        self,
        image_paths: Sequence[str | Path],
        reject_dir: str | Path | None = None,
        threshold: float | None = None,
    ) -> list[dict[str, Any]]:
        """Inspect images, raise NG alerts with suspect die location, and quarantine NG files."""
        reject_root = Path(reject_dir).resolve() if reject_dir is not None else None
        if reject_root is not None:
            reject_root.mkdir(parents=True, exist_ok=True)

        results = []
        for idx, img_path in enumerate(image_paths):
            res = self.predict(img_path, threshold=threshold)
            if res["alert"]:
                print(
                    f"[NG ALERT] {res['filename']} | NG_prob={res['ng_prob']:.3f} >= "
                    f"{res['threshold']:.3f} | Die: {res['top_suspect_die']} -> REJECTED"
                )
                if reject_root is not None:
                    src = Path(img_path)
                    dst = (reject_root / f"{idx:04d}_{src.name}").resolve()
                    if not dst.is_relative_to(reject_root):
                        raise ValueError(f"Unsafe reject path: {dst}")
                    shutil.copy2(src, dst)
                    res["quarantined_to"] = str(dst)
            else:
                print(
                    f"[GOOD]     {res['filename']} | NG_prob={res['ng_prob']:.3f} < "
                    f"{res['threshold']:.3f} (max die: {res['top_suspect_die']})"
                )
            results.append(res)
        return results

    @staticmethod
    def render_anomaly_overlay(pred: dict[str, Any]) -> Any:
        """Blend the 2x2 PatchCore+Lab anomaly heatmap onto collage_rgb with die labels."""
        import cv2
        import numpy as np

        rgb = pred["collage_rgb"]
        amap = np.clip(pred["anomaly_map_2x2"], 0.0, 1.0)
        heatmap = cv2.applyColorMap(np.uint8(255 * amap), cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        overlay = cv2.addWeighted(rgb, 0.62, heatmap_rgb, 0.38, 0)

        h, w = overlay.shape[:2]
        half_h, half_w = h // 2, w // 2
        cv2.line(overlay, (half_w, 0), (half_w, h), (255, 255, 255), 2)
        cv2.line(overlay, (0, half_h), (w, half_h), (255, 255, 255), 2)
        label_pos = {
            "TL": (10, 26),
            "TR": (half_w + 10, 26),
            "BL": (10, half_h + 26),
            "BR": (half_w + 10, half_h + 26),
        }
        for name in DIE_ORDER:
            score = pred["die_scores"][name]
            color = (255, 80, 80) if name == pred["top_suspect_die"] and pred["alert"] else (255, 255, 255)
            cv2.putText(
                overlay,
                f"{name}:{score:.2f}",
                label_pos[name],
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                color,
                2,
                cv2.LINE_AA,
            )
        return overlay


# ---------------------------------------------------------------------------
# Legacy v2 fine-tuning classes/functions kept for compatibility
# ---------------------------------------------------------------------------

def train_kfold(
    records: list[dict[str, Any]],
    out_dir: str | Path,
    model_name: str = "convnext_tiny.fb_in22k_ft_in1k_384",
    img_size: int = 512,
    epochs: int = 25,
    batch_size: int = 8,
    lr: float = 1e-4,
    n_splits: int = 5,
    seed: int = 42,
    preprocess_mode: str = "die_collage",
    min_threshold: float = 0.25,
    max_threshold: float = 0.90,
    beta: float = 1.2,
) -> dict[str, Any]:
    """Train 5-fold stratified ConvNeXt classifier on 4-die ROI collages."""
    import numpy as np
    import timm
    import torch
    from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from torch.utils.data import DataLoader, Dataset

    class _DieDataset(Dataset):
        def __init__(self, items: list[dict[str, Any]], train: bool, fold_seed: int):
            self.items = items
            self.train = train
            self.rng = random.Random(fold_seed)
            self.cache = [
                preprocess_image_rgb(it["path"], img_size, mode=preprocess_mode)
                for it in items
            ]

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
            img = self.cache[idx]
            if self.train:
                img = _augment_geometric(img, self.rng)
            x = _normalize_rgb(img)
            y = torch.tensor(float(self.items[idx]["label"]), dtype=torch.float32)
            return x, y

    _set_seed(seed)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_amp = device.type == "cuda"

    labels = np.array([r["label"] for r in records])
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    oof_probs = np.zeros(len(records), dtype=np.float32)
    fold_histories: list[dict[str, Any]] = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(records, labels)):
        train_items = [records[i] for i in train_idx]
        val_items = [records[i] for i in val_idx]

        train_ds = _DieDataset(train_items, train=True, fold_seed=seed + fold)
        val_ds = _DieDataset(val_items, train=False, fold_seed=seed + fold)

        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=2,
            pin_memory=(device.type == "cuda"),
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=2,
            pin_memory=(device.type == "cuda"),
        )

        model = timm.create_model(model_name, pretrained=True, num_classes=1).to(device)
        n_pos = max(1, sum(it["label"] == 1 for it in train_items))
        n_neg = max(1, sum(it["label"] == 0 for it in train_items))
        pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32, device=device)

        criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and not use_bf16))

        best_score = -math.inf
        best_probs = np.zeros(len(val_items), dtype=np.float32)
        ckpt_path = out_path / f"best_fold{fold}.pt"
        train_losses, val_losses = [], []

        for _epoch in range(epochs):
            model.train()
            running_loss = 0.0
            for xb, yb in train_loader:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True).unsqueeze(1)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                    logits = model(xb)
                    loss = criterion(logits, yb)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                running_loss += float(loss.item()) * len(xb)
            scheduler.step()
            train_losses.append(running_loss / max(1, len(train_ds)))

            model.eval()
            v_loss = 0.0
            v_probs_list = []
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb = xb.to(device, non_blocking=True)
                    yb = yb.to(device, non_blocking=True).unsqueeze(1)
                    with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                        logits = model(xb)
                        loss = criterion(logits, yb)
                    v_loss += float(loss.item()) * len(xb)
                    v_probs_list.append(torch.sigmoid(logits).squeeze(1).float().cpu().numpy())

            val_losses.append(v_loss / max(1, len(val_ds)))
            v_probs = np.concatenate(v_probs_list)
            v_labels = np.array([it["label"] for it in val_items])
            try:
                auroc = float(roc_auc_score(v_labels, v_probs))
            except ValueError:
                auroc = 0.5

            score = auroc - 0.01 * val_losses[-1]
            if score > best_score:
                best_score = score
                best_probs = v_probs
                torch.save(model.state_dict(), ckpt_path)

        oof_probs[val_idx] = best_probs
        fold_auroc = float(roc_auc_score(labels[val_idx], best_probs))
        fold_histories.append(
            {
                "fold": fold,
                "auroc": fold_auroc,
                "train_losses": train_losses,
                "val_losses": val_losses,
            }
        )
        print(f"[Fold {fold}] Best Val AUROC = {fold_auroc:.4f} -> saved {ckpt_path.name}")

    oof_auroc = float(roc_auc_score(labels, oof_probs))
    threshold = _calibrate_threshold(
        labels.tolist(),
        oof_probs.tolist(),
        min_threshold=min_threshold,
        max_threshold=max_threshold,
        beta=beta,
    )
    oof_preds = (oof_probs >= threshold).astype(int)
    cm = confusion_matrix(labels, oof_preds).tolist()

    fn_errors = [
        {"filename": records[i]["filename"], "oof_prob": float(oof_probs[i])}
        for i in range(len(records))
        if labels[i] == 1 and oof_preds[i] == 0
    ]
    fp_errors = [
        {"filename": records[i]["filename"], "oof_prob": float(oof_probs[i])}
        for i in range(len(records))
        if labels[i] == 0 and oof_preds[i] == 1
    ]

    metadata = {
        "version": 2,
        "model_name": model_name,
        "preprocess_mode": preprocess_mode,
        "img_size": img_size,
        "n_splits": n_splits,
        "threshold": threshold,
        "min_threshold": min_threshold,
        "max_threshold": max_threshold,
        "beta": beta,
        "oof_auroc": oof_auroc,
        "confusion_matrix": cm,
        "fold_aurocs": [f["auroc"] for f in fold_histories],
    }
    (out_path / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return {
        "metadata": metadata,
        "oof_probs": oof_probs,
        "oof_labels": labels,
        "fold_histories": fold_histories,
        "oof_errors": {"fn": fn_errors, "fp": fp_errors},
        "records": records,
    }


class DieInspector:
    """Legacy v2 ensemble inference class."""

    def __init__(self, model_dir: str | Path) -> None:
        import timm
        import torch

        self.model_dir = Path(model_dir)
        meta_path = self.model_dir / "metadata.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"metadata.json not found in {self.model_dir}")

        self.metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        self.model_name = self.metadata["model_name"]
        self.preprocess_mode = self.metadata.get("preprocess_mode", "die_collage")
        self.img_size = int(self.metadata["img_size"])
        self.default_threshold = float(self.metadata["threshold"])
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        ckpt_paths = sorted(self.model_dir.glob("best_fold*.pt"))
        if not ckpt_paths:
            raise FileNotFoundError(f"No best_fold*.pt checkpoints found in {self.model_dir}")

        self.models = []
        for ckpt in ckpt_paths:
            m = timm.create_model(self.model_name, pretrained=False, num_classes=1)
            state = torch.load(ckpt, map_location=self.device, weights_only=True)
            m.load_state_dict(state)
            m.to(self.device).eval()
            self.models.append(m)

    def predict(self, image_path: str | Path, threshold: float | None = None) -> dict[str, Any]:
        import torch

        thresh = self.default_threshold if threshold is None else float(threshold)
        rgb = preprocess_image_rgb(image_path, self.img_size, mode=self.preprocess_mode)
        x = _normalize_rgb(rgb).unsqueeze(0).to(self.device)

        probs = []
        with torch.no_grad():
            for m in self.models:
                logit = m(x)
                probs.append(float(torch.sigmoid(logit).item()))

        ng_prob = sum(probs) / len(probs)
        is_ng = ng_prob >= thresh
        return {
            "file": str(image_path),
            "filename": Path(image_path).name,
            "status": "NG" if is_ng else "GOOD",
            "alert": is_ng,
            "ng_prob": ng_prob,
            "threshold": thresh,
            "cropped_rgb": rgb,
        }
