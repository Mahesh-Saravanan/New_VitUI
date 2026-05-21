"""
dataloader.py — Dataset, collate function, and DataLoader builder.

Label JSON format (per file, named <id>.json):
    {
      "old_id": "33",
      "new_id": "34.jpg",
      "children": [
          {"label": "Icon", "bounds": [x1, y1, x2, y2]},
          ...
      ]
    }

Images are named <id>.jpg and labels <id>.json where id is the integer stem.
Bounding box `bounds` are pixel-space (x1, y1, x2, y2); we normalise to [0,1].
"""

import json
import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from PIL import ImageFile

from config import Config
from transforms import build_transforms

# Allow loading truncated images (common in large scraped datasets)
ImageFile.LOAD_TRUNCATED_IMAGES = True


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────

class UIElementDataset(Dataset):
    """
    Loads UI screenshots and their JSON bounding-box annotations.

    Parameters
    ----------
    image_ids   : list of integer ids whose files exist in both directories
    cfg         : Config instance
    transforms  : a Compose pipeline (from transforms.py)

    Each __getitem__ returns a dict:
        image  : (3, H, W) float32 tensor  — normalised
        boxes  : (N, 4)    float32 tensor  — normalised (x1, y1, x2, y2)
        labels : (N,)      int64 tensor    — class indices
        image_id: int
    """

    def __init__(self, image_ids: List[int], cfg: Config,
                 transforms=None) -> None:
        self.image_ids  = image_ids
        self.cfg        = cfg
        self.transforms = transforms
        self.class_to_idx = cfg.class_to_idx

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, idx: int) -> Dict:
        img_id = self.image_ids[idx]

        # ── Load image ────────────────────────────────────────────────────
        img_path = Path(self.cfg.images_dir) / f"{img_id}.jpg"
        img = Image.open(img_path).convert("RGB")
        orig_w, orig_h = img.size   # PIL: (width, height)

        # ── Load label ────────────────────────────────────────────────────
        lbl_path = Path(self.cfg.labels_dir) / f"{img_id}.json"
        boxes, labels = self._parse_label(lbl_path, orig_w, orig_h)

        # ── Build sample dict and apply transforms ─────────────────────────
        sample = {
            "image":    img,
            "boxes":    boxes,
            "labels":   labels,
            "image_id": img_id,
        }

        if self.transforms is not None:
            sample = self.transforms(sample)

        return sample

    def _parse_label(self, lbl_path: Path,
                     orig_w: int, orig_h: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Parse JSON annotation and return normalised boxes and label indices.

        Unknown class names are silently skipped.
        """
        if not lbl_path.exists():
            return torch.zeros(0, 4, dtype=torch.float32), torch.zeros(0, dtype=torch.long)

        with open(lbl_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        children = data.get("children", [])
        box_list:   List[List[float]] = []
        label_list: List[int]         = []

        for child in children:
            label_name = child.get("label", "")
            if label_name not in self.class_to_idx:
                continue   # skip unknown labels

            bounds = child.get("bounds", [])
            if len(bounds) != 4:
                continue

            x1, y1, x2, y2 = bounds

            # Normalise to [0, 1] — clamp to handle rare out-of-bound annotations
            x1n = max(0.0, min(1.0, x1 / orig_w))
            y1n = max(0.0, min(1.0, y1 / orig_h))
            x2n = max(0.0, min(1.0, x2 / orig_w))
            y2n = max(0.0, min(1.0, y2 / orig_h))

            # Skip zero-area boxes
            if x2n <= x1n or y2n <= y1n:
                continue

            box_list.append([x1n, y1n, x2n, y2n])
            label_list.append(self.class_to_idx[label_name])

        if not box_list:
            return torch.zeros(0, 4, dtype=torch.float32), torch.zeros(0, dtype=torch.long)

        boxes  = torch.tensor(box_list,  dtype=torch.float32)
        labels = torch.tensor(label_list, dtype=torch.long)
        return boxes, labels


# ─────────────────────────────────────────────────────────────────────────────
# Collate function
# ─────────────────────────────────────────────────────────────────────────────

def collate_fn(batch: List[Dict]) -> Dict:
    """
    Custom collate that stacks images (all same size after ResizeWithPad)
    and keeps boxes/labels as a list of tensors (variable length per image).

    Returns
    -------
    {
        "images"   : (B, 3, H, W) float32
        "boxes"    : list of (N_i, 4) tensors
        "labels"   : list of (N_i,)  tensors
        "image_ids": list of ints
    }
    """
    images    = torch.stack([s["image"] for s in batch], dim=0)
    boxes     = [s["boxes"]  for s in batch]
    labels    = [s["labels"] for s in batch]
    image_ids = [s["image_id"] for s in batch]

    return {
        "images":    images,
        "boxes":     boxes,
        "labels":    labels,
        "image_ids": image_ids,
    }


# ─────────────────────────────────────────────────────────────────────────────
# ID discovery
# ─────────────────────────────────────────────────────────────────────────────

def discover_ids(cfg: Config) -> List[int]:
    """
    Scan images_dir for *.jpg files and return integer IDs that also have
    a corresponding .json label in labels_dir.
    """
    images_dir = Path(cfg.images_dir)
    labels_dir = Path(cfg.labels_dir)

    ids = []
    for img_file in sorted(images_dir.glob("*.jpg")):
        try:
            img_id = int(img_file.stem)
        except ValueError:
            continue   # skip non-integer filenames
        if (labels_dir / f"{img_id}.json").exists():
            ids.append(img_id)

    return ids


# ─────────────────────────────────────────────────────────────────────────────
# DataLoader builder
# ─────────────────────────────────────────────────────────────────────────────

def build_dataloaders(cfg: Config) -> Tuple[DataLoader, DataLoader]:
    """
    Discover all valid (image, label) pairs, split into train/val,
    and return (train_loader, val_loader).

    Reproducible split: IDs are shuffled with cfg.seed, then split by
    cfg.val_split fraction.
    """
    all_ids = discover_ids(cfg)
    if not all_ids:
        raise FileNotFoundError(
            f"No matching image-label pairs found in:\n"
            f"  images: {cfg.images_dir}\n"
            f"  labels: {cfg.labels_dir}"
        )

    # Reproducible shuffle
    rng = random.Random(cfg.seed)
    rng.shuffle(all_ids)

    n_val   = max(1, int(len(all_ids) * cfg.val_split))
    val_ids = all_ids[:n_val]
    trn_ids = all_ids[n_val:]

    print(f"Dataset: {len(all_ids)} total samples  |  "
          f"train={len(trn_ids)}  val={len(val_ids)}")

    train_ds = UIElementDataset(
        trn_ids, cfg,
        transforms=build_transforms(cfg, train=True),
    )
    val_ds = UIElementDataset(
        val_ids, cfg,
        transforms=build_transforms(cfg, train=False),
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        prefetch_factor=cfg.prefetch_factor if cfg.num_workers > 0 else None,
        collate_fn=collate_fn,
        drop_last=True,    # stable batch norm / loss statistics
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        prefetch_factor=cfg.prefetch_factor if cfg.num_workers > 0 else None,
        collate_fn=collate_fn,
        drop_last=False,
    )

    return train_loader, val_loader
