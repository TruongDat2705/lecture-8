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
    conflict_names = sorted(
        good_hashes[h][0].name for h in conflict_hashes
    )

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


def canonicalize_and_crop_fov(img_bgr: Any, inset_ratio: float = 0.04) -> Any:
    """Rotate landscape microscope photos to portrait and crop tightly to the FOV."""
    import cv2
    import numpy as np

    h, w = img_bgr.shape[:2]
    if w > h:
        img_bgr = cv2.rotate(img_bgr, cv2.ROTATE_90_CLOCKWISE)
        h, w = img_bgr.shape[:2]

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    # Remove thin edge markings (e.g. pen marks on black bezel) before finding FOV
    mask = (gray > 35).astype(np.uint8) * 255
    k = max(15, (min(h, w) // 60) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img_bgr

    largest = max(contours, key=cv2.contourArea)
    x, y, bw, bh = cv2.boundingRect(largest)
    if bw < w * 0.25 or bh < h * 0.25:
        return img_bgr

    inset_x = int(bw * inset_ratio)
    inset_y = int(bh * inset_ratio)
    x1 = max(0, x + inset_x)
    y1 = max(0, y + inset_y)
    x2 = min(w, x + bw - inset_x)
    y2 = min(h, y + bh - inset_y)
    if x2 <= x1 or y2 <= y1:
        return img_bgr[y : y + bh, x : x + bw]
    return img_bgr[y1:y2, x1:x2]


def preprocess_image_rgb(image_path: str | Path, img_size: int = 512) -> Any:
    """Read, canonicalize, crop FOV, and resize an image to RGB uint8."""
    import cv2

    img_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError(f"Could not read image: {image_path}")
    cropped = canonicalize_and_crop_fov(img_bgr)
    resized = cv2.resize(cropped, (img_size, img_size), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)


def _normalize_rgb(img_rgb: Any) -> Any:
    import numpy as np
    import torch

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = img_rgb.astype(np.float32) / 255.0
    arr = (arr - mean) / std
    return torch.from_numpy(arr.transpose(2, 0, 1)).contiguous()


def _augment_geometric(img_rgb: Any, rng: random.Random) -> Any:
    """Apply subtle geometric-only augmentations (never alter color/hue/contrast)."""
    import cv2

    if rng.random() < 0.5:
        img_rgb = cv2.flip(img_rgb, 1)

    h, w = img_rgb.shape[:2]
    angle = rng.uniform(-5.0, 5.0)
    scale = rng.uniform(0.96, 1.04)
    tx = rng.uniform(-0.02, 0.02) * w
    ty = rng.uniform(-0.02, 0.02) * h
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    mat[0, 2] += tx
    mat[1, 2] += ty
    return cv2.warpAffine(
        img_rgb, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
    )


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
    target_ng_recall: float = 0.95,
) -> float:
    """Pick the highest threshold achieving at least target_ng_recall (maximizes precision)."""
    import numpy as np

    y_arr = np.asarray(y_true)
    p_arr = np.asarray(y_prob)
    pos_count = max(1, int((y_arr == 1).sum()))

    best_thresh = 0.5
    best_f1 = -1.0
    found_target = False

    candidates = np.unique(np.concatenate([p_arr, np.linspace(0.05, 0.95, 91)]))
    for thresh in sorted(candidates, reverse=True):
        preds = (p_arr >= thresh).astype(int)
        tp = int(((preds == 1) & (y_arr == 1)).sum())
        fp = int(((preds == 1) & (y_arr == 0)).sum())
        fn = pos_count - tp
        recall = tp / pos_count
        precision = tp / max(1, tp + fp)
        f1 = (2 * precision * recall) / max(1e-8, precision + recall)

        if recall >= target_ng_recall:
            if not found_target or f1 > best_f1:
                found_target = True
                best_f1 = f1
                best_thresh = float(thresh)
        elif not found_target and f1 > best_f1:
            best_f1 = f1
            best_thresh = float(thresh)

    return round(best_thresh, 4)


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
    target_ng_recall: float = 0.95,
) -> dict[str, Any]:
    """Train 5-fold stratified ConvNeXt classifier with AMP and OOF threshold calibration."""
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
            self.cache = [preprocess_image_rgb(it["path"], img_size) for it in items]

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

        for epoch in range(epochs):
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

            # Prefer high AUROC, tie-break with negative validation loss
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
    threshold = _calibrate_threshold(labels.tolist(), oof_probs.tolist(), target_ng_recall)
    oof_preds = (oof_probs >= threshold).astype(int)
    cm = confusion_matrix(labels, oof_preds).tolist()
    cls_report = classification_report(
        labels, oof_preds, target_names=["GOOD", "NG"], digits=4, zero_division=0
    )

    metadata = {
        "model_name": model_name,
        "img_size": img_size,
        "n_splits": n_splits,
        "threshold": threshold,
        "target_ng_recall": target_ng_recall,
        "oof_auroc": oof_auroc,
        "confusion_matrix": cm,
        "fold_aurocs": [f["auroc"] for f in fold_histories],
    }
    (out_path / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"\nOOF AUROC: {oof_auroc:.4f} | Calibrated NG Threshold: {threshold:.4f}")
    print("Confusion Matrix [[TN, FP], [FN, TP]]:", cm)
    print(cls_report)

    return {
        "metadata": metadata,
        "oof_probs": oof_probs,
        "oof_labels": labels,
        "fold_histories": fold_histories,
        "records": records,
    }


class DieInspector:
    """Ensemble inference and auto-reject/alert inspection for die discoloration."""

    def __init__(self, model_dir: str | Path) -> None:
        import timm
        import torch

        self.model_dir = Path(model_dir)
        meta_path = self.model_dir / "metadata.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"metadata.json not found in {self.model_dir}")

        self.metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        self.model_name = self.metadata["model_name"]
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
        rgb = preprocess_image_rgb(image_path, self.img_size)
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

    def inspect_and_quarantine(
        self,
        image_paths: Sequence[str | Path],
        reject_dir: str | Path | None = None,
        threshold: float | None = None,
    ) -> list[dict[str, Any]]:
        """Inspect images, raise NG alerts, and copy rejected NG files to reject_dir."""
        reject_root = Path(reject_dir).resolve() if reject_dir is not None else None
        if reject_root is not None:
            reject_root.mkdir(parents=True, exist_ok=True)

        results = []
        for idx, img_path in enumerate(image_paths):
            res = self.predict(img_path, threshold=threshold)
            if res["alert"]:
                print(
                    f"[NG ALERT] {res['filename']} | "
                    f"NG_prob={res['ng_prob']:.3f} >= {res['threshold']:.3f} -> REJECTED"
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
                    f"[GOOD]     {res['filename']} | "
                    f"NG_prob={res['ng_prob']:.3f} < {res['threshold']:.3f}"
                )
            results.append(res)
        return results

    def compute_gradcam(self, image_path: str | Path) -> tuple[Any, dict[str, Any]]:
        """Compute Grad-CAM overlay on fold-0 model to highlight discolored die areas."""
        import cv2
        import numpy as np
        import torch

        model = self.models[0]
        target_layer = model.stages[-1] if hasattr(model, "stages") else None
        if target_layer is None:
            for mod in reversed(list(model.modules())):
                if isinstance(mod, torch.nn.Conv2d):
                    target_layer = mod
                    break
        if target_layer is None:
            raise RuntimeError("No convolutional layer found for Grad-CAM")

        activations: list[torch.Tensor] = []
        gradients: list[torch.Tensor] = []

        fwd_handle = target_layer.register_forward_hook(
            lambda _m, _inp, out: activations.append(out.detach())
        )
        bwd_handle = target_layer.register_full_backward_hook(
            lambda _m, _gin, gout: gradients.append(gout[0].detach())
        )

        try:
            rgb = preprocess_image_rgb(image_path, self.img_size)
            x = _normalize_rgb(rgb).unsqueeze(0).to(self.device).requires_grad_(True)
            model.zero_grad(set_to_none=True)
            logit = model(x)
            logit.backward()

            act = activations[0][0]  # [C, H, W]
            grad = gradients[0][0]   # [C, H, W]
            weights = grad.mean(dim=(1, 2), keepdim=True)
            cam = torch.relu((weights * act).sum(dim=0)).cpu().numpy()
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
            cam_resized = cv2.resize(cam, (self.img_size, self.img_size))

            heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
            heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
            overlay = cv2.addWeighted(rgb, 0.6, heatmap_rgb, 0.4, 0)
        finally:
            fwd_handle.remove()
            bwd_handle.remove()

        pred = self.predict(image_path)
        return overlay, pred
