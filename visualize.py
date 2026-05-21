"""
visualize.py — Drawing utilities for bounding boxes and training curves.

Supports both matplotlib (for notebooks / saving) and OpenCV (for speed).
All drawing functions accept normalised (x1, y1, x2, y2) ∈ [0,1] boxes
and a PIL image; they return a PIL image with annotations drawn.
"""

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


# ─────────────────────────────────────────────────────────────────────────────
# Colour palette — one distinct colour per class (25 classes)
# ─────────────────────────────────────────────────────────────────────────────

def _generate_palette(n: int) -> List[Tuple[int, int, int]]:
    """Generate n visually distinct RGB colours using golden-ratio hue spacing."""
    palette = []
    golden = 0.618033988749895
    h = 0.0
    for _ in range(n):
        h = (h + golden) % 1.0
        r, g, b = _hsv_to_rgb(h, 0.75, 0.95)
        palette.append((int(r * 255), int(g * 255), int(b * 255)))
    return palette


def _hsv_to_rgb(h: float, s: float, v: float) -> Tuple[float, float, float]:
    if s == 0.0:
        return v, v, v
    i = int(h * 6.0)
    f = h * 6.0 - i
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    i %= 6
    return [(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)][i]


CLASS_PALETTE: List[Tuple[int, int, int]] = _generate_palette(25)


# ─────────────────────────────────────────────────────────────────────────────
# Core draw function
# ─────────────────────────────────────────────────────────────────────────────

def draw_boxes(
    image: Image.Image,
    boxes: np.ndarray,          # (N, 4) normalised xyxy
    class_ids: np.ndarray,      # (N,)  int
    scores: Optional[np.ndarray],  # (N,) float  or None
    class_names: List[str],
    thickness: int = 2,
    font_size: int = 14,
    alpha: float = 0.25,        # box fill transparency
) -> Image.Image:
    """
    Draw bounding boxes with class labels and confidence scores on a PIL image.

    Returns a new PIL image (original is not modified).
    """
    img = image.copy().convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw_ol  = ImageDraw.Draw(overlay)
    draw_img = ImageDraw.Draw(img)

    W, H = img.size

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                                   font_size)
    except Exception:
        font = ImageFont.load_default()

    for i in range(len(boxes)):
        x1n, y1n, x2n, y2n = boxes[i]
        cls_id = int(class_ids[i])
        colour = CLASS_PALETTE[cls_id % len(CLASS_PALETTE)]

        # Pixel coordinates
        x1, y1, x2, y2 = (int(x1n * W), int(y1n * H),
                           int(x2n * W), int(y2n * H))
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(W - 1, x2), min(H - 1, y2)

        # Semi-transparent fill
        draw_ol.rectangle([x1, y1, x2, y2],
                          fill=colour + (int(alpha * 255),))

        # Solid border
        for t in range(thickness):
            draw_img.rectangle([x1 + t, y1 + t, x2 - t, y2 - t],
                                outline=colour)

        # Label text
        cls_name = class_names[cls_id] if cls_id < len(class_names) else str(cls_id)
        label = cls_name
        if scores is not None:
            label += f"  {scores[i]:.2f}"

        # Background pill for the label
        bbox_txt = font.getbbox(label) if hasattr(font, "getbbox") else (0, 0, len(label) * 7, font_size + 4)
        tw, th = bbox_txt[2] - bbox_txt[0], bbox_txt[3] - bbox_txt[1]
        lx1, ly1 = x1, max(0, y1 - th - 4)
        lx2, ly2 = min(W - 1, x1 + tw + 6), y1

        draw_img.rectangle([lx1, ly1, lx2, ly2], fill=colour)
        draw_img.text((lx1 + 3, ly1 + 2), label, fill=(255, 255, 255), font=font)

    img = Image.alpha_composite(img, overlay).convert("RGB")
    return img


# ─────────────────────────────────────────────────────────────────────────────
# Prediction / ground-truth drawing helpers
# ─────────────────────────────────────────────────────────────────────────────

def draw_predictions(
    image: Image.Image,
    result: Dict,          # output of UIElementDetector.postprocess()
    class_names: List[str],
    conf_threshold: float = 0.0,
) -> Image.Image:
    """
    Overlay model predictions on image.

    result keys: "boxes", "scores", "class_ids"
    """
    boxes     = result["boxes"].cpu().numpy()
    scores    = result["scores"].cpu().numpy()
    class_ids = result["class_ids"].cpu().numpy()

    mask = scores >= conf_threshold
    return draw_boxes(image, boxes[mask], class_ids[mask], scores[mask], class_names)


def draw_ground_truth(
    image: Image.Image,
    boxes: np.ndarray,          # (N, 4) normalised xyxy
    labels: np.ndarray,         # (N,)  int
    class_names: List[str],
) -> Image.Image:
    return draw_boxes(image, boxes, labels, scores=None,
                      class_names=class_names, alpha=0.15)


def draw_comparison(
    image: Image.Image,
    pred_result: Dict,
    gt_boxes: np.ndarray,
    gt_labels: np.ndarray,
    class_names: List[str],
    conf_threshold: float = 0.0,
) -> Image.Image:
    """
    Side-by-side image: left = ground truth, right = predictions.
    Returns a single wide PIL image.
    """
    left  = draw_ground_truth(image, gt_boxes, gt_labels, class_names)
    right = draw_predictions(image, pred_result, class_names, conf_threshold)

    W, H = left.size
    combined = Image.new("RGB", (W * 2, H), (255, 255, 255))
    combined.paste(left,  (0, 0))
    combined.paste(right, (W, 0))

    # Add header text
    draw = ImageDraw.Draw(combined)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
    except Exception:
        font = ImageFont.load_default()
    draw.text((10, 10),     "Ground Truth",  fill=(0, 0, 0), font=font)
    draw.text((W + 10, 10), "Predictions",   fill=(0, 0, 0), font=font)
    return combined


# ─────────────────────────────────────────────────────────────────────────────
# Training curve plots
# ─────────────────────────────────────────────────────────────────────────────

def plot_loss_curves(
    train_losses: Dict[str, List[float]],
    val_losses:   Dict[str, List[float]],
    save_path: Optional[str] = None,
) -> None:
    """
    Plot one subplot per loss component (total, cls, bbox, giou, obj).
    """
    keys = list(train_losses.keys())
    n    = len(keys)
    cols = min(3, n)
    rows = math.ceil(n / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 4 * rows))
    axes = np.array(axes).flatten()

    for ax, key in zip(axes, keys):
        epochs = range(1, len(train_losses[key]) + 1)
        ax.plot(epochs, train_losses[key], label="Train", linewidth=1.5)
        if key in val_losses:
            ax.plot(epochs, val_losses[key],   label="Val",   linewidth=1.5)
        ax.set_title(key)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.legend()
        ax.grid(True, alpha=0.3)

    # Hide unused subplots
    for ax in axes[n:]:
        ax.axis("off")

    plt.suptitle("Training Curves", fontsize=14, y=1.02)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=120)
        print(f"Loss curves saved → {save_path}")
    plt.show()


def plot_class_ap(ap_per_class: Dict[int, float],
                  class_names: List[str],
                  save_path: Optional[str] = None) -> None:
    """Horizontal bar chart of per-class AP."""
    ids   = sorted(ap_per_class.keys())
    names = [class_names[i] for i in ids]
    aps   = [ap_per_class[i] for i in ids]

    fig, ax = plt.subplots(figsize=(8, max(4, len(ids) * 0.4)))
    colours = [tuple(c / 255 for c in CLASS_PALETTE[i % len(CLASS_PALETTE)]) for i in ids]
    bars = ax.barh(names, aps, color=colours)
    ax.set_xlim(0, 1)
    ax.set_xlabel("AP @ IoU 0.5")
    ax.set_title("Per-Class Average Precision")
    ax.grid(True, axis="x", alpha=0.3)

    for bar, ap in zip(bars, aps):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{ap:.3f}", va="center", fontsize=8)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=120)
    plt.show()
