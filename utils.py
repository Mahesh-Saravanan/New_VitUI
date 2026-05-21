"""
utils.py — Shared utility functions.

Covers:
  • Box format conversion (xyxy ↔ cxcywh)
  • IoU / batched NMS
  • Checkpoint save / load
  • Pretrained ViT-Base/16 weight transfer from timm
  • mAP computation (VOC-style)
  • Seed setting
  • Metric averaging
  • Logger factory
"""

import logging
import math
import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from collections import defaultdict


# ─────────────────────────────────────────────────────────────────────────────
# Reproducibility
# ─────────────────────────────────────────────────────────────────────────────

def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Deterministic algorithms (may slow down training)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


# ─────────────────────────────────────────────────────────────────────────────
# Logger
# ─────────────────────────────────────────────────────────────────────────────

def get_logger(name: str, log_dir: str = "logs") -> logging.Logger:
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    if logger.handlers:
        return logger   # already configured

    fmt = logging.Formatter("%(asctime)s  %(levelname)-8s  %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S")

    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    fh = logging.FileHandler(Path(log_dir) / f"{name}.log", mode="a")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger


# ─────────────────────────────────────────────────────────────────────────────
# Box format conversions
# ─────────────────────────────────────────────────────────────────────────────

def box_xyxy_to_cxcywh(boxes: torch.Tensor) -> torch.Tensor:
    """(x1, y1, x2, y2) → (cx, cy, w, h)"""
    x1, y1, x2, y2 = boxes.unbind(-1)
    return torch.stack([(x1 + x2) / 2, (y1 + y2) / 2,
                         x2 - x1,       y2 - y1], dim=-1)


def box_cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    """(cx, cy, w, h) → (x1, y1, x2, y2)"""
    cx, cy, w, h = boxes.unbind(-1)
    return torch.stack([cx - w / 2, cy - h / 2,
                         cx + w / 2, cy + h / 2], dim=-1)


def scale_boxes(boxes: torch.Tensor, img_w: int, img_h: int,
                inverse: bool = False) -> torch.Tensor:
    """
    Scale normalised boxes [0,1] → pixel space (or reverse).

    boxes: (N, 4) in (x1, y1, x2, y2) format
    """
    scale = torch.tensor([img_w, img_h, img_w, img_h],
                         dtype=boxes.dtype, device=boxes.device)
    if inverse:
        return boxes / scale
    return boxes * scale


# ─────────────────────────────────────────────────────────────────────────────
# IoU
# ─────────────────────────────────────────────────────────────────────────────

def box_iou_pairwise(boxes1: torch.Tensor,
                     boxes2: torch.Tensor) -> torch.Tensor:
    """
    Element-wise IoU between two (N, 4) xyxy tensors.
    Returns (N,) IoU values.
    """
    x1 = torch.max(boxes1[:, 0], boxes2[:, 0])
    y1 = torch.max(boxes1[:, 1], boxes2[:, 1])
    x2 = torch.min(boxes1[:, 2], boxes2[:, 2])
    y2 = torch.min(boxes1[:, 3], boxes2[:, 3])

    inter = (x2 - x1).clamp(0) * (y2 - y1).clamp(0)
    a1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    a2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
    return inter / (a1 + a2 - inter + 1e-6)


def box_iou_matrix(boxes1: torch.Tensor,
                   boxes2: torch.Tensor) -> torch.Tensor:
    """
    All-pairs IoU between (N, 4) and (M, 4) xyxy tensors.
    Returns (N, M) matrix.
    """
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])

    inter_x1 = torch.max(boxes1[:, None, 0], boxes2[None, :, 0])
    inter_y1 = torch.max(boxes1[:, None, 1], boxes2[None, :, 1])
    inter_x2 = torch.min(boxes1[:, None, 2], boxes2[None, :, 2])
    inter_y2 = torch.min(boxes1[:, None, 3], boxes2[None, :, 3])

    inter = ((inter_x2 - inter_x1).clamp(0) *
             (inter_y2 - inter_y1).clamp(0))
    union = area1[:, None] + area2[None, :] - inter
    return inter / (union + 1e-6)


# ─────────────────────────────────────────────────────────────────────────────
# NMS
# ─────────────────────────────────────────────────────────────────────────────

def nms(boxes: torch.Tensor, scores: torch.Tensor,
        iou_threshold: float = 0.5) -> torch.Tensor:
    """
    Greedy NMS on (N, 4) xyxy boxes with (N,) scores.
    Returns indices of boxes to keep.
    """
    if boxes.numel() == 0:
        return torch.zeros(0, dtype=torch.long)

    order = scores.argsort(descending=True)
    keep  = []

    while order.numel() > 0:
        i = order[0].item()
        keep.append(i)
        if order.numel() == 1:
            break
        rest = order[1:]
        iou  = box_iou_pairwise(boxes[rest], boxes[i:i+1].expand(rest.shape[0], -1))
        order = rest[iou < iou_threshold]

    return torch.tensor(keep, dtype=torch.long, device=boxes.device)


def batched_nms(boxes: torch.Tensor, scores: torch.Tensor,
                class_ids: torch.Tensor,
                iou_threshold: float = 0.5) -> torch.Tensor:
    """
    Per-class NMS — offsets boxes by class so different classes never suppress
    each other.  Standard torchvision trick without requiring torchvision.
    """
    if boxes.numel() == 0:
        return torch.zeros(0, dtype=torch.long)

    max_coord = boxes.max()
    offsets   = class_ids.float() * (max_coord + 1)
    boxes_off = boxes + offsets[:, None]
    return nms(boxes_off, scores, iou_threshold)


# ─────────────────────────────────────────────────────────────────────────────
# Checkpoint
# ─────────────────────────────────────────────────────────────────────────────

def save_checkpoint(state: dict, checkpoint_dir: str,
                    filename: str = "checkpoint.pth") -> str:
    os.makedirs(checkpoint_dir, exist_ok=True)
    path = os.path.join(checkpoint_dir, filename)
    torch.save(state, path)
    return path


def load_checkpoint(path: str, model: nn.Module,
                    optimizer: Optional[torch.optim.Optimizer] = None,
                    scheduler=None,
                    device: str = "cpu") -> dict:
    """Load a checkpoint; returns the state dict for extra metadata."""
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler is not None and "scheduler" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler"])
    return ckpt


# ─────────────────────────────────────────────────────────────────────────────
# Pretrained ViT-Base/16 weight transfer
# ─────────────────────────────────────────────────────────────────────────────

def load_pretrained_backbone(model: nn.Module,
                              model_name: str = "vit_base_patch16_224",
                              logger: Optional[logging.Logger] = None) -> None:
    """
    Transfer pretrained ViT-Base/16 ImageNet weights from timm into our custom
    ViTEncoder (model.backbone).

    The function uses timm **only** for weight loading — not for the forward
    pass.  Naming conventions in our TransformerEncoderBlock, MLP, and
    MultiHeadSelfAttention mirror timm so state_dict keys match directly.

    Mismatched shapes (e.g. positional embedding if resolution differs) are
    interpolated or skipped with a warning.
    """
    try:
        import timm
    except ImportError:
        msg = "timm not installed. Run: pip install timm"
        if logger:
            logger.warning(msg)
        else:
            print(f"[WARNING] {msg}")
        return

    log = logger.info if logger else print

    log(f"Downloading pretrained weights: {model_name}")
    timm_model = timm.create_model(model_name, pretrained=True)
    src_sd = timm_model.state_dict()

    # Our backbone is accessible as model.backbone
    backbone = model.backbone
    dst_sd   = backbone.state_dict()

    loaded, skipped = [], []
    new_sd = {}

    for key, dst_val in dst_sd.items():
        if key not in src_sd:
            skipped.append(f"{key}  (not in timm)")
            new_sd[key] = dst_val
            continue

        src_val = src_sd[key]

        if src_val.shape == dst_val.shape:
            new_sd[key] = src_val
            loaded.append(key)
        elif key == "pos_embed.pos_embed":
            # Interpolate positional embedding for different resolution
            new_sd[key] = _interpolate_pos_embed(src_val, dst_val)
            loaded.append(f"{key}  (interpolated {src_val.shape} → {dst_val.shape})")
        else:
            skipped.append(f"{key}  (shape mismatch {src_val.shape} vs {dst_val.shape})")
            new_sd[key] = dst_val

    backbone.load_state_dict(new_sd, strict=True)

    log(f"Pretrained weights loaded: {len(loaded)} tensors transferred")
    if skipped:
        log(f"Skipped / random-init: {len(skipped)} tensors")
        for s in skipped:
            log(f"  skip: {s}")

    del timm_model   # free memory


def _interpolate_pos_embed(src: torch.Tensor,
                            dst: torch.Tensor) -> torch.Tensor:
    """
    Bilinearly interpolate 2-D positional embeddings from src resolution to
    dst resolution.  Both are (1, N+1, D); the +1 is the CLS token.
    """
    cls_src  = src[:, :1, :]           # (1, 1, D)
    grid_src = src[:, 1:, :]           # (1, N_src, D)
    grid_dst_len = dst.shape[1] - 1    # N_dst

    side_src = int(math.sqrt(grid_src.shape[1]))
    side_dst = int(math.sqrt(grid_dst_len))

    grid_src = grid_src.reshape(1, side_src, side_src, -1).permute(0, 3, 1, 2)
    grid_src = torch.nn.functional.interpolate(
        grid_src, size=(side_dst, side_dst), mode="bilinear", align_corners=False
    )
    grid_src = grid_src.permute(0, 2, 3, 1).reshape(1, -1, dst.shape[-1])
    return torch.cat([cls_src, grid_src], dim=1)


# ─────────────────────────────────────────────────────────────────────────────
# mAP computation (VOC 11-point / area-under-PR-curve)
# ─────────────────────────────────────────────────────────────────────────────

class MAPMetric:
    """
    Accumulate per-class predictions across batches then compute mAP.

    Usage
    -----
    metric = MAPMetric(num_classes=25, iou_threshold=0.5)
    metric.update(pred_boxes, pred_scores, pred_class_ids, gt_boxes, gt_class_ids)
    result = metric.compute()   # {"mAP": float, "AP_per_class": {id: float}}
    metric.reset()
    """

    def __init__(self, num_classes: int, iou_threshold: float = 0.5) -> None:
        self.num_classes   = num_classes
        self.iou_threshold = iou_threshold
        self.reset()

    def reset(self) -> None:
        # Per-class: list of (score, is_tp) tuples; and GT count
        self.preds: Dict[int, List[Tuple[float, int]]] = defaultdict(list)
        self.gt_counts: Dict[int, int] = defaultdict(int)

    def update(
        self,
        pred_boxes:     torch.Tensor,    # (M, 4) xyxy norm
        pred_scores:    torch.Tensor,    # (M,)
        pred_class_ids: torch.Tensor,    # (M,)  int
        gt_boxes:       torch.Tensor,    # (G, 4) xyxy norm
        gt_class_ids:   torch.Tensor,    # (G,)  int
    ) -> None:
        # Accumulate GT counts
        for gid in gt_class_ids.tolist():
            self.gt_counts[int(gid)] += 1

        if pred_boxes.numel() == 0:
            return

        # Sort predictions by confidence
        order = pred_scores.argsort(descending=True)
        pred_boxes     = pred_boxes[order]
        pred_scores    = pred_scores[order]
        pred_class_ids = pred_class_ids[order]

        matched_gt = set()

        for i in range(pred_boxes.shape[0]):
            cls_id = int(pred_class_ids[i].item())
            score  = pred_scores[i].item()

            # Find GT boxes of the same class
            gt_mask = gt_class_ids == cls_id
            if gt_mask.sum() == 0:
                self.preds[cls_id].append((score, 0))
                continue

            gt_cls_boxes = gt_boxes[gt_mask]
            gt_cls_orig_idx = gt_mask.nonzero(as_tuple=False).squeeze(1)

            iou = box_iou_pairwise(
                pred_boxes[i:i+1].expand(gt_cls_boxes.shape[0], -1),
                gt_cls_boxes,
            )
            best_iou, best_j = iou.max(0) if iou.numel() > 0 else (torch.tensor(0.0), torch.tensor(0))

            best_gt_idx = gt_cls_orig_idx[best_j].item()

            if best_iou.item() >= self.iou_threshold and best_gt_idx not in matched_gt:
                self.preds[cls_id].append((score, 1))  # TP
                matched_gt.add(best_gt_idx)
            else:
                self.preds[cls_id].append((score, 0))  # FP

    def compute(self) -> Dict:
        ap_per_class = {}
        all_ap = []

        for cls_id in range(self.num_classes):
            n_gt = self.gt_counts.get(cls_id, 0)
            if n_gt == 0:
                continue

            predictions = self.preds.get(cls_id, [])
            if not predictions:
                ap_per_class[cls_id] = 0.0
                all_ap.append(0.0)
                continue

            predictions.sort(key=lambda x: -x[0])
            tp_cum = np.cumsum([p[1] for p in predictions])
            fp_cum = np.cumsum([1 - p[1] for p in predictions])

            precision = tp_cum / (tp_cum + fp_cum + 1e-9)
            recall    = tp_cum / (n_gt + 1e-9)

            ap = _compute_ap(recall, precision)
            ap_per_class[cls_id] = ap
            all_ap.append(ap)

        mAP = float(np.mean(all_ap)) if all_ap else 0.0
        return {"mAP": mAP, "AP_per_class": ap_per_class}


def _compute_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    """Area under precision-recall curve using all-point interpolation."""
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for i in range(mpre.size - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


# ─────────────────────────────────────────────────────────────────────────────
# Running average meter
# ─────────────────────────────────────────────────────────────────────────────

class AverageMeter:
    """Track a scalar's running mean."""

    def __init__(self, name: str = "") -> None:
        self.name = name
        self.reset()

    def reset(self) -> None:
        self.sum   = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1) -> None:
        self.sum   += val * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.sum / max(self.count, 1)

    def __repr__(self) -> str:
        return f"{self.name}: {self.avg:.4f}"


# ─────────────────────────────────────────────────────────────────────────────
# Early stopping
# ─────────────────────────────────────────────────────────────────────────────

class EarlyStopping:
    """Stop training when a monitored metric stops improving."""

    def __init__(self, patience: int = 15, delta: float = 1e-4,
                 mode: str = "min") -> None:
        self.patience  = patience
        self.delta     = delta
        self.mode      = mode
        self.best      = float("inf") if mode == "min" else float("-inf")
        self.counter   = 0
        self.triggered = False

    def step(self, value: float) -> bool:
        """Returns True if training should stop."""
        improved = (self.mode == "min" and value < self.best - self.delta) or \
                   (self.mode == "max" and value > self.best + self.delta)
        if improved:
            self.best    = value
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.triggered = True
        return self.triggered
