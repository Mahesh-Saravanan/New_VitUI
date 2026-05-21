"""
losses.py — DETR-style detection loss with Hungarian matching.

Loss decomposition
──────────────────
  1. Hungarian Matcher          — finds the optimal assignment between
                                  predicted queries and ground-truth objects
                                  (no gradient; uses scipy)
  2. UIDetectionLoss            — computes:
        • Classification CE      (matched pairs, α-weighted background)
        • Bounding-box L1        (matched pairs, normalised cxcywh)
        • GIoU                   (matched pairs)
        • Objectness BCE         (all queries; matched=1, unmatched=0)

Box convention inside losses.py
────────────────────────────────
  Model outputs: (cx, cy, w, h)  normalised ∈ [0, 1]   — after sigmoid
  GT labels:     (x1, y1, x2, y2) normalised ∈ [0, 1]   — from dataset
  Conversion:    xyxy ↔ cxcywh helpers defined here (and re-exported)
"""

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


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


# ─────────────────────────────────────────────────────────────────────────────
# IoU utilities
# ─────────────────────────────────────────────────────────────────────────────

def box_area(boxes: torch.Tensor) -> torch.Tensor:
    """Area of boxes given in (x1, y1, x2, y2) format."""
    return (boxes[:, 2] - boxes[:, 0]).clamp(0) * \
           (boxes[:, 3] - boxes[:, 1]).clamp(0)


def box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor
            ) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute pairwise IoU between two sets of boxes.

    Returns
    -------
    iou  : (N, M) pairwise IoU
    union: (N, M) union areas (needed for GIoU)
    """
    area1 = box_area(boxes1)    # (N,)
    area2 = box_area(boxes2)    # (M,)

    # Intersection
    inter_x1 = torch.max(boxes1[:, None, 0], boxes2[None, :, 0])   # (N, M)
    inter_y1 = torch.max(boxes1[:, None, 1], boxes2[None, :, 1])
    inter_x2 = torch.min(boxes1[:, None, 2], boxes2[None, :, 2])
    inter_y2 = torch.min(boxes1[:, None, 3], boxes2[None, :, 3])

    inter_w = (inter_x2 - inter_x1).clamp(0)
    inter_h = (inter_y2 - inter_y1).clamp(0)
    inter   = inter_w * inter_h                                     # (N, M)

    union = area1[:, None] + area2[None, :] - inter                 # (N, M)
    iou   = inter / (union + 1e-6)
    return iou, union


def generalised_box_iou(boxes1: torch.Tensor,
                         boxes2: torch.Tensor) -> torch.Tensor:
    """
    Generalised IoU (GIoU) — Rezatofighi et al. CVPR 2019.

    Both inputs are in (x1, y1, x2, y2) normalised format.
    Returns a (N, M) matrix where element (i, j) is GIoU(boxes1[i], boxes2[j]).
    GIoU ∈ [-1, 1]; higher is better.
    """
    iou, union = box_iou(boxes1, boxes2)                            # (N, M)

    # Smallest enclosing box
    enc_x1 = torch.min(boxes1[:, None, 0], boxes2[None, :, 0])
    enc_y1 = torch.min(boxes1[:, None, 1], boxes2[None, :, 1])
    enc_x2 = torch.max(boxes1[:, None, 2], boxes2[None, :, 2])
    enc_y2 = torch.max(boxes1[:, None, 3], boxes2[None, :, 3])

    enc_area = ((enc_x2 - enc_x1).clamp(0) *
                (enc_y2 - enc_y1).clamp(0))                         # (N, M)

    giou = iou - (enc_area - union) / (enc_area + 1e-6)
    return giou


# ─────────────────────────────────────────────────────────────────────────────
# Hungarian Matcher
# ─────────────────────────────────────────────────────────────────────────────

class HungarianMatcher(nn.Module):
    """
    Finds the optimal bipartite matching between predictions and ground truth.

    This runs per-image inside a batch loop and uses scipy's implementation
    of the Hungarian algorithm (Kuhn-Munkres).  No gradients flow through
    the matcher — it only produces index pairs used by UIDetectionLoss.

    Cost matrix (lower is better):
        C = λ_cls · C_cls + λ_bbox · C_bbox + λ_giou · C_giou

    C_cls  = −softmax(pred_logits)[tgt_class]    (negative log-prob proxy)
    C_bbox = L1(pred_cxcywh, gt_cxcywh)
    C_giou = −GIoU(pred_xyxy, gt_xyxy)
    """

    def __init__(self, class_cost: float = 1.0,
                 bbox_cost: float = 5.0,
                 giou_cost: float = 2.0) -> None:
        super().__init__()
        self.class_cost = class_cost
        self.bbox_cost  = bbox_cost
        self.giou_cost  = giou_cost

    @torch.no_grad()
    def forward(
        self,
        pred_logits: torch.Tensor,   # (Q, C)
        pred_boxes:  torch.Tensor,   # (Q, 4)  cxcywh
        gt_labels:   torch.Tensor,   # (M,)    int class ids
        gt_boxes:    torch.Tensor,   # (M, 4)  xyxy normalised
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns (pred_indices, gt_indices) — 1-D tensors of the same length.
        """
        Q = pred_logits.shape[0]
        M = gt_labels.shape[0]

        if M == 0:
            device = pred_logits.device
            return (torch.zeros(0, dtype=torch.long, device=device),
                    torch.zeros(0, dtype=torch.long, device=device))

        # Class cost: (Q, M)
        class_probs = pred_logits.softmax(dim=-1)           # (Q, C)
        c_cls = -class_probs[:, gt_labels]                  # (Q, M)

        # BBox L1 cost in cxcywh: (Q, M)
        gt_cxcywh = box_xyxy_to_cxcywh(gt_boxes)           # (M, 4)
        c_bbox = torch.cdist(pred_boxes, gt_cxcywh, p=1)   # (Q, M)

        # GIoU cost: (Q, M)
        pred_xyxy = box_cxcywh_to_xyxy(pred_boxes)         # (Q, 4)
        c_giou = -generalised_box_iou(pred_xyxy, gt_boxes) # (Q, M)

        # Combined cost matrix
        C = (self.class_cost * c_cls
             + self.bbox_cost  * c_bbox
             + self.giou_cost  * c_giou)                    # (Q, M)

        # Scipy Hungarian (minimise)
        C_np = C.cpu().numpy()
        row_ind, col_ind = linear_sum_assignment(C_np)

        device = pred_logits.device
        return (torch.tensor(row_ind, dtype=torch.long, device=device),
                torch.tensor(col_ind, dtype=torch.long, device=device))


# ─────────────────────────────────────────────────────────────────────────────
# Composite Detection Loss
# ─────────────────────────────────────────────────────────────────────────────

class UIDetectionLoss(nn.Module):
    """
    Full DETR-style detection loss.

    Steps per batch
    ───────────────
    1. For each image, run Hungarian matching to pair queries with GT objects.
    2. Classification CE loss on matched pairs.
    3. L1 loss on (cx, cy, w, h) for matched pairs.
    4. GIoU loss on (x1, y1, x2, y2) for matched pairs.
    5. Objectness BCE on all queries (matched → 1, unmatched → 0).
    6. Weight and sum all losses.

    Returns
    -------
    A dict:
        "loss_total"  : scalar
        "loss_cls"    : scalar
        "loss_bbox"   : scalar
        "loss_giou"   : scalar
        "loss_obj"    : scalar
    """

    def __init__(self, cfg) -> None:
        super().__init__()
        self.num_classes = cfg.num_classes
        self.matcher     = HungarianMatcher(
            class_cost=cfg.match_class_cost,
            bbox_cost=cfg.match_bbox_cost,
            giou_cost=cfg.match_giou_cost,
        )

        # Weights for summing individual losses
        self.cls_w  = cfg.class_loss_coef
        self.bbox_w = cfg.bbox_loss_coef
        self.giou_w = cfg.giou_loss_coef
        self.obj_w  = cfg.no_object_loss_coef

    def forward(
        self,
        outputs:   Dict,               # from UIElementDetector.forward()
        gt_boxes:  List[torch.Tensor], # list of (N_i, 4) xyxy tensors
        gt_labels: List[torch.Tensor], # list of (N_i,)   int tensors
    ) -> Dict[str, torch.Tensor]:

        pred_logits = outputs["pred_logits"]   # (B, Q, C)
        pred_boxes  = outputs["pred_boxes"]    # (B, Q, 4) cxcywh, sigmoid applied
        pred_obj    = outputs["pred_obj"]      # (B, Q, 1)

        B, Q, C = pred_logits.shape
        device   = pred_logits.device

        loss_cls_sum  = torch.tensor(0.0, device=device)
        loss_bbox_sum = torch.tensor(0.0, device=device)
        loss_giou_sum = torch.tensor(0.0, device=device)

        # Objectness target: 1 for matched queries, 0 for rest — built below
        obj_targets = torch.zeros(B, Q, 1, device=device)
        n_matched_total = 0

        for b in range(B):
            gboxes  = gt_boxes[b].to(device)    # (M, 4) xyxy
            glabels = gt_labels[b].to(device)   # (M,)

            if glabels.numel() == 0:
                continue

            # ── Match ────────────────────────────────────────────────────
            pred_idx, gt_idx = self.matcher(
                pred_logits[b].detach(),   # no grad through matcher
                pred_boxes[b].detach(),
                glabels,
                gboxes,
            )

            if pred_idx.numel() == 0:
                continue

            n_matched_total += pred_idx.numel()

            # ── Classification loss ──────────────────────────────────────
            matched_logits = pred_logits[b][pred_idx]    # (K, C)
            matched_labels = glabels[gt_idx]              # (K,)
            loss_cls_sum += F.cross_entropy(matched_logits, matched_labels)

            # ── BBox L1 loss (cxcywh) ────────────────────────────────────
            matched_pred_cxcywh = pred_boxes[b][pred_idx]              # (K, 4)
            matched_gt_cxcywh   = box_xyxy_to_cxcywh(gboxes[gt_idx])  # (K, 4)
            loss_bbox_sum += F.l1_loss(matched_pred_cxcywh,
                                       matched_gt_cxcywh,
                                       reduction="mean")

            # ── GIoU loss ────────────────────────────────────────────────
            matched_pred_xyxy = box_cxcywh_to_xyxy(matched_pred_cxcywh)  # (K, 4)
            matched_gt_xyxy   = gboxes[gt_idx]                            # (K, 4)
            giou_mat = generalised_box_iou(matched_pred_xyxy,
                                            matched_gt_xyxy)              # (K, K)
            # We want the diagonal (matched pair GIoU)
            giou_diag = giou_mat.diagonal()
            loss_giou_sum += (1.0 - giou_diag).mean()

            # ── Objectness targets ───────────────────────────────────────
            obj_targets[b, pred_idx, 0] = 1.0

        # Normalise by number of images with at least one match
        n_imgs = max(1, B)
        loss_cls  = loss_cls_sum  / n_imgs
        loss_bbox = loss_bbox_sum / n_imgs
        loss_giou = loss_giou_sum / n_imgs

        # ── Objectness BCE (all queries) ──────────────────────────────────
        # Down-weight the unmatched (background) queries by no_object_loss_coef
        pos_mask = (obj_targets > 0.5).squeeze(-1)    # (B, Q) bool
        neg_mask = ~pos_mask

        # Positive BCE
        if pos_mask.any():
            loss_obj_pos = F.binary_cross_entropy_with_logits(
                pred_obj[pos_mask.unsqueeze(-1)].reshape(-1, 1),
                obj_targets[pos_mask.unsqueeze(-1)].reshape(-1, 1),
                reduction="mean",
            )
        else:
            loss_obj_pos = torch.tensor(0.0, device=device)

        # Negative BCE (background; down-weighted)
        if neg_mask.any():
            loss_obj_neg = self.obj_w * F.binary_cross_entropy_with_logits(
                pred_obj[neg_mask.unsqueeze(-1)].reshape(-1, 1),
                obj_targets[neg_mask.unsqueeze(-1)].reshape(-1, 1),
                reduction="mean",
            )
        else:
            loss_obj_neg = torch.tensor(0.0, device=device)

        loss_obj = loss_obj_pos + loss_obj_neg

        # ── Weighted sum ──────────────────────────────────────────────────
        loss_total = (self.cls_w  * loss_cls
                    + self.bbox_w * loss_bbox
                    + self.giou_w * loss_giou
                    + loss_obj)

        return {
            "loss_total": loss_total,
            "loss_cls":   loss_cls,
            "loss_bbox":  loss_bbox,
            "loss_giou":  loss_giou,
            "loss_obj":   loss_obj,
        }
