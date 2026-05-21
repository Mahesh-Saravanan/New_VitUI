"""
transforms.py — Box-aware image augmentation pipeline.

All transforms operate on both the image (PIL or tensor) and the
ground-truth bounding boxes simultaneously so that spatial transforms
(flip, resize) stay consistent.

Box convention throughout: (x1, y1, x2, y2) normalised to [0, 1].

Public API
──────────
    build_transforms(cfg, train=True) → Compose
"""

import random
from typing import Dict, List, Tuple, Optional

import torch
import torchvision.transforms.functional as TF
from PIL import Image, ImageFilter
import numpy as np

from config import Config


# ─────────────────────────────────────────────────────────────────────────────
# Type alias for a sample dict that flows through the pipeline
# ─────────────────────────────────────────────────────────────────────────────
# sample = {
#     "image" : PIL.Image or torch.Tensor (3, H, W)
#     "boxes" : torch.Tensor (N, 4)   normalised xyxy
#     "labels": torch.Tensor (N,)     int class indices
# }


class Compose:
    """Apply a sequence of transforms to a (image, boxes, labels) sample."""

    def __init__(self, transforms: list) -> None:
        self.transforms = transforms

    def __call__(self, sample: Dict) -> Dict:
        for t in self.transforms:
            sample = t(sample)
        return sample

    def __repr__(self) -> str:
        lines = [self.__class__.__name__ + "("]
        for t in self.transforms:
            lines.append(f"    {t},")
        lines.append(")")
        return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# Geometric transforms — modify boxes along with image
# ─────────────────────────────────────────────────────────────────────────────

class ResizeWithPad:
    """
    Resize an image to (target_size × target_size) while preserving aspect
    ratio, then pad the shorter side with a neutral grey value (128).

    Bounding boxes are scaled and shifted to match the padded image layout.
    The normalised coordinates are recomputed so (0,0)-(1,1) spans the full
    output canvas including padding.
    """

    def __init__(self, target_size: int, fill: int = 128) -> None:
        self.size = target_size
        self.fill = fill

    def __call__(self, sample: Dict) -> Dict:
        img: Image.Image = sample["image"]
        boxes: torch.Tensor = sample["boxes"]   # (N, 4) normalised xyxy

        orig_w, orig_h = img.size                # PIL is (width, height)
        scale = self.size / max(orig_w, orig_h)
        new_w = int(round(orig_w * scale))
        new_h = int(round(orig_h * scale))

        img = TF.resize(img, (new_h, new_w), interpolation=TF.InterpolationMode.BILINEAR,
                        antialias=True)

        # Pad to square
        pad_w = self.size - new_w
        pad_h = self.size - new_h
        # Distribute padding equally on both sides (left/right, top/bottom)
        pad_left   = pad_w // 2
        pad_top    = pad_h // 2
        pad_right  = pad_w - pad_left
        pad_bottom = pad_h - pad_top

        img = TF.pad(img, [pad_left, pad_top, pad_right, pad_bottom],
                     fill=self.fill)

        # Remap normalised box coordinates
        if boxes.numel() > 0:
            # Unnormalise to original pixel space
            boxes_px = boxes.clone()
            boxes_px[:, [0, 2]] *= orig_w
            boxes_px[:, [1, 3]] *= orig_h

            # Scale and shift to padded space
            boxes_px[:, [0, 2]] = boxes_px[:, [0, 2]] * scale + pad_left
            boxes_px[:, [1, 3]] = boxes_px[:, [1, 3]] * scale + pad_top

            # Renormalise to [0, 1] w.r.t. the padded canvas
            boxes_px[:, [0, 2]] /= self.size
            boxes_px[:, [1, 3]] /= self.size
            boxes = boxes_px.clamp(0.0, 1.0)

        return {**sample, "image": img, "boxes": boxes}


class RandomHorizontalFlip:
    """Horizontally flip image and bounding boxes with probability p."""

    def __init__(self, p: float = 0.5) -> None:
        self.p = p

    def __call__(self, sample: Dict) -> Dict:
        if random.random() >= self.p:
            return sample

        img    = sample["image"]
        boxes  = sample["boxes"].clone()

        img = TF.hflip(img)

        if boxes.numel() > 0:
            # x1_new = 1 - x2_old,  x2_new = 1 - x1_old
            x1 = 1.0 - boxes[:, 2]
            x2 = 1.0 - boxes[:, 0]
            boxes[:, 0] = x1
            boxes[:, 2] = x2

        return {**sample, "image": img, "boxes": boxes}


# ─────────────────────────────────────────────────────────────────────────────
# Photometric transforms — image-only (boxes unchanged)
# ─────────────────────────────────────────────────────────────────────────────

class ColorJitter:
    """Randomly jitter brightness, contrast, saturation, and hue."""

    def __init__(self, brightness: float = 0.2, contrast: float = 0.2,
                 saturation: float = 0.2, hue: float = 0.05) -> None:
        self.brightness  = brightness
        self.contrast    = contrast
        self.saturation  = saturation
        self.hue         = hue

    def __call__(self, sample: Dict) -> Dict:
        img = sample["image"]

        fn_order = list(range(4))
        random.shuffle(fn_order)

        for fn_id in fn_order:
            if fn_id == 0 and self.brightness > 0:
                factor = random.uniform(max(0, 1 - self.brightness),
                                        1 + self.brightness)
                img = TF.adjust_brightness(img, factor)
            elif fn_id == 1 and self.contrast > 0:
                factor = random.uniform(max(0, 1 - self.contrast),
                                        1 + self.contrast)
                img = TF.adjust_contrast(img, factor)
            elif fn_id == 2 and self.saturation > 0:
                factor = random.uniform(max(0, 1 - self.saturation),
                                        1 + self.saturation)
                img = TF.adjust_saturation(img, factor)
            elif fn_id == 3 and self.hue > 0:
                factor = random.uniform(-self.hue, self.hue)
                img = TF.adjust_hue(img, factor)

        return {**sample, "image": img}


class RandomGrayscale:
    """Convert to grayscale (still 3-channel) with probability p."""

    def __init__(self, p: float = 0.05) -> None:
        self.p = p

    def __call__(self, sample: Dict) -> Dict:
        if random.random() < self.p:
            img = TF.rgb_to_grayscale(sample["image"], num_output_channels=3)
            return {**sample, "image": img}
        return sample


# ─────────────────────────────────────────────────────────────────────────────
# Tensor conversion & normalisation
# ─────────────────────────────────────────────────────────────────────────────

class ToTensor:
    """Convert PIL Image to float32 tensor (3, H, W) in [0, 1]."""

    def __call__(self, sample: Dict) -> Dict:
        img = TF.to_tensor(sample["image"])    # (3, H, W) float32 in [0,1]
        return {**sample, "image": img}


class Normalize:
    """Normalise image tensor with ImageNet mean/std."""

    def __init__(self, mean: Tuple[float, float, float],
                 std:  Tuple[float, float, float]) -> None:
        self.mean = mean
        self.std  = std

    def __call__(self, sample: Dict) -> Dict:
        img = TF.normalize(sample["image"], list(self.mean), list(self.std))
        return {**sample, "image": img}


# ─────────────────────────────────────────────────────────────────────────────
# Box safety clamp (applied last)
# ─────────────────────────────────────────────────────────────────────────────

class ClampBoxes:
    """Clamp normalised boxes to [0, 1] and remove degenerate (zero-area) boxes."""

    def __init__(self, min_side: float = 1e-3) -> None:
        self.min_side = min_side

    def __call__(self, sample: Dict) -> Dict:
        boxes  = sample["boxes"]
        labels = sample["labels"]

        if boxes.numel() == 0:
            return sample

        boxes = boxes.clamp(0.0, 1.0)

        # Filter out boxes that collapsed after padding
        w = boxes[:, 2] - boxes[:, 0]
        h = boxes[:, 3] - boxes[:, 1]
        keep = (w >= self.min_side) & (h >= self.min_side)

        return {**sample, "boxes": boxes[keep], "labels": labels[keep]}


# ─────────────────────────────────────────────────────────────────────────────
# Builder
# ─────────────────────────────────────────────────────────────────────────────

def build_transforms(cfg: Config, train: bool = True) -> Compose:
    """
    Returns the full augmentation / preprocessing pipeline.

    Train pipeline
    ──────────────
    ResizeWithPad → RandomHFlip → ColorJitter → RandomGrayscale
    → ToTensor → Normalize → ClampBoxes

    Val / inference pipeline
    ────────────────────────
    ResizeWithPad → ToTensor → Normalize → ClampBoxes
    """
    transforms = [ResizeWithPad(cfg.image_size)]

    if train and cfg.use_augmentation:
        transforms += [
            RandomHorizontalFlip(p=cfg.random_flip_prob),
            ColorJitter(
                brightness=cfg.color_jitter_brightness,
                contrast=cfg.color_jitter_contrast,
                saturation=cfg.color_jitter_saturation,
                hue=cfg.color_jitter_hue,
            ),
            RandomGrayscale(p=0.05),
        ]

    transforms += [
        ToTensor(),
        Normalize(mean=cfg.pixel_mean, std=cfg.pixel_std),
        ClampBoxes(),
    ]

    return Compose(transforms)
