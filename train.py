"""
train.py — Full training pipeline for the ViT-DETR UI Element Detector.

Features
────────
  • Mixed-precision training (torch.cuda.amp)
  • Gradient accumulation (effective_batch_size = batch_size × accum_steps)
  • Gradient clipping (max_norm = cfg.clip_grad_norm)
  • Cosine LR schedule with linear warmup
  • Two parameter groups: backbone (lower LR) and rest (full LR)
  • Checkpoint saving / resuming
  • TensorBoard logging
  • Early stopping
  • mAP evaluation

Usage
─────
    python train.py
    python train.py --resume ./checkpoints/checkpoint_epoch_10.pth
"""

import argparse
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp import GradScaler, autocast

from config import Config
from dataloader import build_dataloaders
from losses import UIDetectionLoss
from model import UIElementDetector
from utils import (
    AverageMeter, EarlyStopping, MAPMetric,
    get_logger, load_checkpoint, load_pretrained_backbone,
    save_checkpoint, set_seed, box_cxcywh_to_xyxy,
)


# ─────────────────────────────────────────────────────────────────────────────
# Learning-rate schedule helpers
# ─────────────────────────────────────────────────────────────────────────────

def build_lr_lambda(warmup_epochs: int, total_epochs: int):
    """
    Linear warmup for the first `warmup_epochs`, then cosine decay to 0.
    Returned as a multiplier function for LambdaLR.
    """
    import math

    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(max(1, warmup_epochs))
        progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return lr_lambda


def build_optimizer_and_scheduler(model: UIElementDetector, cfg: Config):
    """
    Two parameter groups:
      • backbone  → lr = cfg.learning_rate * cfg.backbone_lr_multiplier (e.g. 1e-5)
      • rest      → lr = cfg.learning_rate                               (e.g. 1e-4)
    """
    backbone_params = list(model.backbone.parameters())
    backbone_ids    = {id(p) for p in backbone_params}
    other_params    = [p for p in model.parameters() if id(p) not in backbone_ids]

    param_groups = [
        {"params": backbone_params, "lr": cfg.learning_rate * cfg.backbone_lr_multiplier},
        {"params": other_params,    "lr": cfg.learning_rate},
    ]

    optimizer = AdamW(param_groups, weight_decay=cfg.weight_decay)

    lr_lambda = build_lr_lambda(cfg.warmup_epochs, cfg.epochs)
    # Apply the same schedule to both groups
    scheduler = LambdaLR(optimizer, lr_lambda=[lr_lambda, lr_lambda])

    return optimizer, scheduler


# ─────────────────────────────────────────────────────────────────────────────
# Single training epoch
# ─────────────────────────────────────────────────────────────────────────────

def train_one_epoch(
    model:      UIElementDetector,
    loader,
    criterion:  UIDetectionLoss,
    optimizer:  torch.optim.Optimizer,
    scaler:     GradScaler,
    device:     torch.device,
    cfg:        Config,
    epoch:      int,
    writer:     SummaryWriter,
    logger,
) -> Dict[str, float]:
    model.train()

    meters = {k: AverageMeter(k) for k in
              ["loss_total", "loss_cls", "loss_bbox", "loss_giou", "loss_obj"]}

    accum_steps = cfg.gradient_accumulation_steps
    optimizer.zero_grad()
    t0 = time.time()

    for step, batch in enumerate(loader):
        images    = batch["images"].to(device, non_blocking=True)
        gt_boxes  = [b.to(device, non_blocking=True) for b in batch["boxes"]]
        gt_labels = [l.to(device, non_blocking=True) for l in batch["labels"]]

        with autocast(enabled=(device.type == "cuda")):
            outputs = model(images)
            losses  = criterion(outputs, gt_boxes, gt_labels)
            loss    = losses["loss_total"] / accum_steps

        scaler.scale(loss).backward()

        # Update weights every accum_steps mini-batches
        if (step + 1) % accum_steps == 0 or (step + 1) == len(loader):
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        # Accumulate metrics (use the unscaled loss value for display)
        B = images.shape[0]
        for k, meter in meters.items():
            meter.update(losses[k].item(), B)

    elapsed = time.time() - t0
    metrics = {k: m.avg for k, m in meters.items()}

    # TensorBoard
    global_step = epoch * len(loader)
    for k, v in metrics.items():
        writer.add_scalar(f"train/{k}", v, epoch)

    lrs = [pg["lr"] for pg in optimizer.param_groups]
    writer.add_scalar("lr/backbone", lrs[0], epoch)
    writer.add_scalar("lr/head",     lrs[1], epoch)

    logger.info(
        f"[Train] Epoch {epoch:3d} | "
        f"total={metrics['loss_total']:.4f}  "
        f"cls={metrics['loss_cls']:.4f}  "
        f"bbox={metrics['loss_bbox']:.4f}  "
        f"giou={metrics['loss_giou']:.4f}  "
        f"obj={metrics['loss_obj']:.4f}  "
        f"({elapsed:.1f}s)"
    )
    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# Validation loop
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(
    model:     UIElementDetector,
    loader,
    criterion: UIDetectionLoss,
    device:    torch.device,
    cfg:       Config,
    epoch:     int,
    writer:    SummaryWriter,
    logger,
) -> Dict[str, float]:
    model.eval()

    meters = {k: AverageMeter(k) for k in
              ["loss_total", "loss_cls", "loss_bbox", "loss_giou", "loss_obj"]}
    map_metric = MAPMetric(num_classes=cfg.num_classes, iou_threshold=0.5)

    for batch in loader:
        images    = batch["images"].to(device, non_blocking=True)
        gt_boxes  = [b.to(device, non_blocking=True) for b in batch["boxes"]]
        gt_labels = [l.to(device, non_blocking=True) for l in batch["labels"]]

        with autocast(enabled=(device.type == "cuda")):
            outputs = model(images)
            losses  = criterion(outputs, gt_boxes, gt_labels)

        B = images.shape[0]
        for k, meter in meters.items():
            meter.update(losses[k].item(), B)

        # Decode predictions for mAP
        results = model.postprocess(
            outputs,
            conf_threshold=cfg.confidence_threshold,
            nms_iou_threshold=cfg.nms_iou_threshold,
        )
        for b in range(B):
            res = results[b]
            if res["boxes"].numel() > 0:
                pred_boxes_xyxy = res["boxes"].cpu()
                pred_scores     = res["scores"].cpu()
                pred_cls        = res["class_ids"].cpu()
            else:
                pred_boxes_xyxy = torch.zeros(0, 4)
                pred_scores     = torch.zeros(0)
                pred_cls        = torch.zeros(0, dtype=torch.long)

            gt_b = gt_boxes[b].cpu()
            gl_b = gt_labels[b].cpu()

            if gl_b.numel() > 0:
                map_metric.update(pred_boxes_xyxy, pred_scores, pred_cls,
                                   gt_b, gl_b)

    metrics   = {k: m.avg for k, m in meters.items()}
    map_result = map_metric.compute()
    metrics["mAP"] = map_result["mAP"]

    for k, v in metrics.items():
        writer.add_scalar(f"val/{k}", v, epoch)

    logger.info(
        f"[Val]   Epoch {epoch:3d} | "
        f"total={metrics['loss_total']:.4f}  "
        f"cls={metrics['loss_cls']:.4f}  "
        f"bbox={metrics['loss_bbox']:.4f}  "
        f"giou={metrics['loss_giou']:.4f}  "
        f"obj={metrics['loss_obj']:.4f}  "
        f"mAP={metrics['mAP']:.4f}"
    )
    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Train ViT-DETR UI Detector")
    parser.add_argument("--resume", type=str, default="",
                        help="Path to checkpoint to resume from")
    args = parser.parse_args()

    cfg = Config()
    if args.resume:
        cfg.resume_from = args.resume

    set_seed(cfg.seed)
    logger = get_logger("train", cfg.log_dir)
    logger.info("Config:\n" + str(cfg))

    # ── Device ───────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")
    if device.type == "cuda":
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")

    # ── Data ─────────────────────────────────────────────────────────────
    train_loader, val_loader = build_dataloaders(cfg)

    # ── Model ────────────────────────────────────────────────────────────
    model = UIElementDetector(cfg).to(device)

    if cfg.use_pretrained:
        load_pretrained_backbone(model, cfg.pretrained_model_name, logger)

    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Parameters: {n_params:,}")

    # ── Loss / optimiser / scheduler ─────────────────────────────────────
    criterion = UIDetectionLoss(cfg).to(device)
    optimizer, scheduler = build_optimizer_and_scheduler(model, cfg)
    scaler = GradScaler(enabled=(device.type == "cuda"))

    # ── TensorBoard ──────────────────────────────────────────────────────
    writer = SummaryWriter(log_dir=cfg.log_dir)

    # ── Early stopping ───────────────────────────────────────────────────
    early_stop = EarlyStopping(patience=cfg.early_stopping_patience,
                                delta=cfg.early_stopping_delta,
                                mode="min")

    # ── Resume ───────────────────────────────────────────────────────────
    start_epoch = 1
    best_val_loss = float("inf")

    if cfg.resume_from and os.path.exists(cfg.resume_from):
        ckpt = load_checkpoint(cfg.resume_from, model, optimizer, scheduler,
                                str(device))
        start_epoch   = ckpt.get("epoch", 0) + 1
        best_val_loss = ckpt.get("best_val_loss", float("inf"))
        logger.info(f"Resumed from epoch {start_epoch - 1}")

    # ── Training loop ────────────────────────────────────────────────────
    logger.info(f"Starting training: epochs {start_epoch}–{cfg.epochs}")

    for epoch in range(start_epoch, cfg.epochs + 1):
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer,
            scaler, device, cfg, epoch, writer, logger,
        )
        scheduler.step()

        val_metrics = evaluate(
            model, val_loader, criterion,
            device, cfg, epoch, writer, logger,
        )

        val_loss = val_metrics["loss_total"]

        # ── Save checkpoint ───────────────────────────────────────────
        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss

        state = {
            "epoch":         epoch,
            "model":         model.state_dict(),
            "optimizer":     optimizer.state_dict(),
            "scheduler":     scheduler.state_dict(),
            "val_loss":      val_loss,
            "best_val_loss": best_val_loss,
            "mAP":           val_metrics["mAP"],
            "cfg":           cfg,
        }

        if epoch % cfg.save_every_n_epochs == 0:
            path = save_checkpoint(state, cfg.checkpoint_dir,
                                   f"checkpoint_epoch_{epoch:04d}.pth")
            logger.info(f"Checkpoint saved → {path}")

        if is_best:
            path = save_checkpoint(state, cfg.checkpoint_dir, "best_model.pth")
            logger.info(f"Best model saved (val_loss={val_loss:.4f}) → {path}")

        # ── Early stopping ─────────────────────────────────────────────
        if early_stop.step(val_loss):
            logger.info(
                f"Early stopping triggered after epoch {epoch} "
                f"(best val_loss={best_val_loss:.4f})"
            )
            break

    writer.close()
    logger.info("Training complete.")


if __name__ == "__main__":
    main()
