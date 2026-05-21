"""
infer.py — Inference script for the ViT-DETR UI Element Detector.

Usage
─────
    # Single image
    python infer.py --image path/to/screenshot.jpg \
                    --checkpoint ./checkpoints/best_model.pth \
                    --output ./output.jpg

    # Batch directory
    python infer.py --image_dir path/to/images/ \
                    --checkpoint ./checkpoints/best_model.pth \
                    --output_dir ./results/

    # Show in window instead of saving
    python infer.py --image path/to/screenshot.jpg \
                    --checkpoint ./checkpoints/best_model.pth \
                    --show
"""

import argparse
import os
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch
from PIL import Image

from config import Config
from model import UIElementDetector
from transforms import build_transforms
from visualize import draw_predictions
from utils import get_logger


# ─────────────────────────────────────────────────────────────────────────────
# Model loading
# ─────────────────────────────────────────────────────────────────────────────

def load_model(checkpoint_path: str,
               device: torch.device) -> tuple:
    """
    Load UIElementDetector from a saved checkpoint.

    Returns (model, cfg) — cfg is restored from the checkpoint so it always
    matches the architecture the model was trained with.
    """
    ckpt = torch.load(checkpoint_path, map_location=device)

    # Restore config that was saved alongside weights
    cfg = ckpt.get("cfg", Config())

    model = UIElementDetector(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, cfg


# ─────────────────────────────────────────────────────────────────────────────
# Preprocessing
# ─────────────────────────────────────────────────────────────────────────────

def preprocess(image: Image.Image, cfg: Config) -> torch.Tensor:
    """
    Apply the inference transform pipeline (resize + pad + normalise) to a
    single PIL image and return a (1, 3, H, W) float32 tensor.
    """
    transform = build_transforms(cfg, train=False)
    sample = {
        "image":    image,
        "boxes":    torch.zeros(0, 4),
        "labels":   torch.zeros(0, dtype=torch.long),
        "image_id": -1,
    }
    sample = transform(sample)
    return sample["image"].unsqueeze(0)   # (1, 3, H, W)


# ─────────────────────────────────────────────────────────────────────────────
# Single-image inference
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def run_inference(
    model:          UIElementDetector,
    image:          Image.Image,
    cfg:            Config,
    device:         torch.device,
    conf_threshold: Optional[float] = None,
    nms_threshold:  Optional[float] = None,
) -> Dict:
    """
    Run the full detection pipeline on a single PIL image.

    Returns the postprocessed detection dict (boxes, scores, class_ids, class_probs).
    """
    conf_threshold = conf_threshold or cfg.confidence_threshold
    nms_threshold  = nms_threshold  or cfg.nms_iou_threshold

    tensor = preprocess(image, cfg).to(device)

    outputs = model(tensor)
    results = model.postprocess(
        outputs,
        conf_threshold=conf_threshold,
        nms_iou_threshold=nms_threshold,
    )
    return results[0]   # single image → take first (and only) result


# ─────────────────────────────────────────────────────────────────────────────
# Result printing
# ─────────────────────────────────────────────────────────────────────────────

def print_results(result: Dict, class_names: List[str]) -> None:
    boxes     = result["boxes"].cpu().numpy()
    scores    = result["scores"].cpu().numpy()
    class_ids = result["class_ids"].cpu().numpy()

    print(f"\nDetected {len(boxes)} UI element(s):")
    print(f"{'#':>3}  {'Class':<22}  {'Conf':>6}  {'x1':>6} {'y1':>6} {'x2':>6} {'y2':>6}")
    print("─" * 60)
    for i, (box, score, cls_id) in enumerate(zip(boxes, scores, class_ids)):
        name = class_names[int(cls_id)] if int(cls_id) < len(class_names) else str(cls_id)
        x1, y1, x2, y2 = box
        print(f"{i+1:>3}  {name:<22}  {score:>6.3f}  {x1:>6.4f} {y1:>6.4f} {x2:>6.4f} {y2:>6.4f}")
    print()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="ViT-DETR UI Element Detector — Inference")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to trained checkpoint (.pth)")
    parser.add_argument("--image", type=str, default="",
                        help="Path to a single input image")
    parser.add_argument("--image_dir", type=str, default="",
                        help="Directory of images to process in batch")
    parser.add_argument("--output", type=str, default="",
                        help="Path to save the annotated image (single-image mode)")
    parser.add_argument("--output_dir", type=str, default="./inference_results",
                        help="Directory to save batch results")
    parser.add_argument("--conf", type=float, default=None,
                        help="Confidence threshold (overrides config)")
    parser.add_argument("--nms", type=float, default=None,
                        help="NMS IoU threshold (overrides config)")
    parser.add_argument("--show", action="store_true",
                        help="Display output image in a window")
    parser.add_argument("--device", type=str, default="",
                        help="Device: 'cuda' or 'cpu'  (auto-detected if empty)")
    args = parser.parse_args()

    # ── Setup ────────────────────────────────────────────────────────────
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logger = get_logger("infer")
    logger.info(f"Device: {device}")

    # ── Load model ────────────────────────────────────────────────────────
    logger.info(f"Loading checkpoint: {args.checkpoint}")
    model, cfg = load_model(args.checkpoint, device)
    logger.info(f"Model loaded. Classes: {cfg.num_classes}")

    conf_threshold = args.conf or cfg.confidence_threshold
    nms_threshold  = args.nms  or cfg.nms_iou_threshold

    # ── Single image ──────────────────────────────────────────────────────
    if args.image:
        img_path = Path(args.image)
        logger.info(f"Processing: {img_path}")

        image = Image.open(img_path).convert("RGB")
        t0    = time.time()
        result = run_inference(model, image, cfg, device,
                               conf_threshold, nms_threshold)
        elapsed = time.time() - t0

        logger.info(f"Inference time: {elapsed*1000:.1f} ms")
        print_results(result, cfg.class_names)

        annotated = draw_predictions(image, result, cfg.class_names, conf_threshold)

        if args.output:
            annotated.save(args.output)
            logger.info(f"Saved → {args.output}")

        if args.show:
            annotated.show(title=str(img_path.name))

    # ── Batch directory ───────────────────────────────────────────────────
    elif args.image_dir:
        img_dir    = Path(args.image_dir)
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        image_paths = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png"))
        logger.info(f"Batch mode: {len(image_paths)} images → {output_dir}")

        for img_path in image_paths:
            image  = Image.open(img_path).convert("RGB")
            result = run_inference(model, image, cfg, device,
                                   conf_threshold, nms_threshold)

            n_det = result["boxes"].shape[0]
            logger.info(f"  {img_path.name}: {n_det} element(s) detected")

            annotated = draw_predictions(image, result, cfg.class_names, conf_threshold)
            out_path  = output_dir / img_path.name
            annotated.save(out_path)

        logger.info(f"Batch complete. Results saved to {output_dir}")

    else:
        parser.error("Provide either --image or --image_dir")


if __name__ == "__main__":
    main()
