"""
train.py — Train YOLOv8l on the UI element detection dataset.

Usage
─────
    # Fresh run (downloads yolov8l.pt automatically if not present)
    python train.py

    # Resume an interrupted run
    python train.py --resume runs/detect/ui_yolov8l/weights/last.pt

Checkpoints are saved to:
    runs/detect/ui_yolov8l/weights/best.pt   ← use this for infer.py
    runs/detect/ui_yolov8l/weights/last.pt   ← use this to resume

Label discovery
───────────────
Ultralytics resolves label paths by replacing 'images' with 'labels' in each
image path. This script creates a symlink Data/labels → Data/label_yolo so
the convention is satisfied without duplicating files.
"""

import argparse
import random
import yaml
from pathlib import Path

from ultralytics import YOLO

from config import Config


def _ensure_labels_symlink(cfg: Config) -> None:
    src = Path(cfg.labels_dir).resolve()
    dst = Path("Data/labels")

    if dst.is_symlink() or dst.exists():
        return

    if not src.exists():
        raise FileNotFoundError(
            f"Labels directory not found: {src}\n"
            "Run label2yolo.py first."
        )

    dst.symlink_to(src)
    print(f"Symlinked  Data/labels  →  {src}")


def _build_split_files(cfg: Config) -> tuple:
    """Shuffle all paired (image, label) IDs and write train.txt / val.txt."""
    images_dir = Path(cfg.images_dir)
    labels_dir = Path("Data/labels")

    all_images = sorted(
        images_dir.glob("*.jpg"),
        key=lambda p: int(p.stem) if p.stem.isdigit() else p.stem,
    )
    # Keep only images that have a matching label file
    all_images = [p for p in all_images if (labels_dir / f"{p.stem}.txt").exists()]

    if not all_images:
        raise FileNotFoundError(
            "No matched image-label pairs found. "
            "Check images_dir and labels_dir in config.py."
        )

    rng = random.Random(cfg.seed)
    rng.shuffle(all_images)

    n_val        = max(1, int(len(all_images) * cfg.val_split))
    val_images   = all_images[:n_val]
    train_images = all_images[n_val:]

    train_txt = Path("Data/train.txt")
    val_txt   = Path("Data/val.txt")

    train_txt.write_text("\n".join(str(p.resolve()) for p in train_images))
    val_txt.write_text(  "\n".join(str(p.resolve()) for p in val_images))

    print(f"Split  →  train: {len(train_images):,}  |  val: {len(val_images):,}")
    return train_txt, val_txt


def _build_yaml(cfg: Config, train_txt: Path, val_txt: Path) -> Path:
    data = {
        "train": str(train_txt.resolve()),
        "val":   str(val_txt.resolve()),
        "nc":    cfg.num_classes,
        "names": cfg.class_names,
    }
    yaml_path = Path("ui.yaml")
    with open(yaml_path, "w") as f:
        yaml.dump(data, f, default_flow_style=False, allow_unicode=True)
    print(f"Dataset YAML  →  {yaml_path.resolve()}")
    return yaml_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLOv8l UI Element Detector")
    parser.add_argument(
        "--resume", type=str, default="",
        help="Path to last.pt to resume an interrupted run",
    )
    args = parser.parse_args()

    cfg = Config()

    # ── Resume: Ultralytics re-uses the saved hyperparameters ─────────────────
    if args.resume:
        print(f"Resuming from  {args.resume}")
        model = YOLO(args.resume)
        model.train(resume=True)
        return

    # ── Fresh run ─────────────────────────────────────────────────────────────
    _ensure_labels_symlink(cfg)
    train_txt, val_txt = _build_split_files(cfg)
    yaml_path          = _build_yaml(cfg, train_txt, val_txt)

    print(f"Loading pretrained weights: {cfg.model_weights}")
    model = YOLO(cfg.model_weights)

    model.train(
        data=str(yaml_path),
        epochs=cfg.epochs,
        imgsz=cfg.imgsz,
        batch=cfg.batch_size,
        workers=cfg.workers,

        # Optimizer
        lr0=cfg.lr0,
        lrf=cfg.lrf,
        momentum=cfg.momentum,
        weight_decay=cfg.weight_decay,
        warmup_epochs=cfg.warmup_epochs,
        warmup_momentum=cfg.warmup_momentum,

        # Augmentation
        rect=cfg.rect,
        mosaic=cfg.mosaic,
        flipud=cfg.flipud,
        fliplr=cfg.fliplr,
        degrees=cfg.degrees,
        translate=cfg.translate,
        scale=cfg.scale,
        shear=cfg.shear,
        perspective=cfg.perspective,
        hsv_h=cfg.hsv_h,
        hsv_s=cfg.hsv_s,
        hsv_v=cfg.hsv_v,
        copy_paste=cfg.copy_paste,

        # Hardware
        device=0,
        amp=True,

        # Logging / checkpointing
        project=cfg.project,
        name=cfg.name,
        save_period=cfg.save_period,
        val=True,
        plots=True,
    )


if __name__ == "__main__":
    main()
