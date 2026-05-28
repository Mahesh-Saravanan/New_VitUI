"""
infer.py — Run trained YOLOv8l on a single image and visualise detections.

Usage
─────
    python infer.py --image path/to/screenshot.jpg \
                    --checkpoint runs/detect/ui_yolov8l/weights/best.pt

    # Override thresholds
    python infer.py --image screenshot.jpg --checkpoint best.pt --conf 0.4 --iou 0.5

    # Save annotated image instead of / alongside showing it
    python infer.py --image screenshot.jpg --checkpoint best.pt --save output.jpg

    # Headless (CI / server)
    python infer.py --image screenshot.jpg --checkpoint best.pt --save out.jpg --no-show
"""

import argparse
from pathlib import Path
from typing import Optional

import matplotlib
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from ultralytics import YOLO

from config import Config


# ── Colour palette ────────────────────────────────────────────────────────────

def _hsv_to_rgb(h: float, s: float, v: float):
    if s == 0.0:
        return v, v, v
    i = int(h * 6.0)
    f = h * 6.0 - i
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    return [(v,t,p),(q,v,p),(p,v,t),(p,q,v),(t,p,v),(v,p,q)][i % 6]


def _build_palette(n: int):
    palette, h = [], 0.0
    for _ in range(n):
        h = (h + 0.618033988749895) % 1.0
        palette.append(_hsv_to_rgb(h, 0.75, 0.92))
    return palette


# ── Visualiser ────────────────────────────────────────────────────────────────

def visualise(
    image_path: str,
    result,
    cfg: Config,
    save_path: Optional[str] = None,
    show: bool = True,
) -> None:
    palette = _build_palette(cfg.num_classes)

    img   = np.array(Image.open(image_path).convert("RGB"))
    H, W  = img.shape[:2]
    ratio = H / W

    fig_w = 10
    fig, ax = plt.subplots(figsize=(fig_w, fig_w * ratio))
    ax.imshow(img)
    ax.set_axis_off()

    boxes = result.boxes
    n_det = len(boxes) if boxes is not None else 0

    if n_det:
        # xyxy gives pixel coords already mapped back to the original image
        coords  = boxes.xyxy.cpu().numpy()
        confs   = boxes.conf.cpu().numpy()
        cls_ids = boxes.cls.cpu().numpy().astype(int)

        for (x1, y1, x2, y2), conf, cls_id in zip(coords, confs, cls_ids):
            r, g, b  = palette[cls_id % len(palette)]
            edge_col = (r, g, b)
            fill_col = (r, g, b, 0.15)

            rect = mpatches.FancyBboxPatch(
                (x1, y1), x2 - x1, y2 - y1,
                linewidth=1.8,
                edgecolor=edge_col,
                facecolor=fill_col,
                boxstyle="square,pad=0",
            )
            ax.add_patch(rect)

            label     = f"{cfg.class_names[cls_id]}  {conf:.2f}"
            font_size = max(6, int(fig_w * 0.7))
            text_y    = y1 - 3 if y1 > 14 else y2 + 3
            va        = "bottom" if y1 > 14 else "top"

            ax.text(
                x1 + 2, text_y, label,
                fontsize=font_size,
                color="white",
                va=va,
                bbox=dict(
                    facecolor=edge_col, alpha=0.85,
                    boxstyle="round,pad=0.2", edgecolor="none",
                ),
            )

    title = f"{Path(image_path).name}  —  {n_det} detection(s)"
    ax.set_title(title, fontsize=10, pad=6)
    plt.tight_layout(pad=0.3)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved  →  {save_path}")

    if show:
        plt.show()

    plt.close(fig)


# ── CLI ───────────────────────────────────────────────────────────────────────

def _print_detections(boxes, cfg: Config) -> None:
    if boxes is None or len(boxes) == 0:
        print("No detections above threshold.")
        return

    coords  = boxes.xyxy.cpu().numpy()
    confs   = boxes.conf.cpu().numpy()
    cls_ids = boxes.cls.cpu().numpy().astype(int)

    print(f"\nDetected {len(boxes)} UI element(s):\n")
    print(f"  {'#':>3}  {'Class':<22}  {'Conf':>5}  "
          f"{'x1':>7} {'y1':>7} {'x2':>7} {'y2':>7}")
    print("  " + "─" * 62)
    for i, ((x1, y1, x2, y2), conf, cls_id) in enumerate(
        zip(coords, confs, cls_ids), start=1
    ):
        name = cfg.class_names[cls_id] if cls_id < cfg.num_classes else str(cls_id)
        print(f"  {i:>3}  {name:<22}  {conf:>5.3f}  "
              f"{x1:>7.1f} {y1:>7.1f} {x2:>7.1f} {y2:>7.1f}")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="YOLOv8l UI Element Detector — Inference",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--image",      required=True,        help="Input image path")
    parser.add_argument("--checkpoint", required=True,        help="Trained weights (.pt)")
    parser.add_argument("--conf",       type=float, default=None, help="Confidence threshold")
    parser.add_argument("--iou",        type=float, default=None, help="NMS IoU threshold")
    parser.add_argument("--save",       type=str,   default="",   help="Save annotated image to this path")
    parser.add_argument("--no-show",    action="store_true",   help="Skip interactive display")
    args = parser.parse_args()

    cfg  = Config()
    conf = args.conf if args.conf is not None else cfg.conf_threshold
    iou  = args.iou  if args.iou  is not None else cfg.iou_threshold

    if not Path(args.image).exists():
        raise FileNotFoundError(f"Image not found: {args.image}")
    if not Path(args.checkpoint).exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    model  = YOLO(args.checkpoint)
    result = model.predict(
        source=args.image,
        conf=conf,
        iou=iou,
        max_det=cfg.max_detections,
        verbose=False,
    )[0]

    _print_detections(result.boxes, cfg)

    if args.no_show and not args.save:
        return

    visualise(
        image_path=args.image,
        result=result,
        cfg=cfg,
        save_path=args.save or None,
        show=not args.no_show,
    )


if __name__ == "__main__":
    main()
