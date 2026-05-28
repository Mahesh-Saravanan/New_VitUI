"""
label2yolo.py — Convert UI element JSON labels to YOLO format.

Input  : Data/labels/<id>.json
Output : Data/label_yolo/<id>.txt

JSON format:
    {
        "old_id": "...",
        "new_id": "<id>.jpg",
        "children": [
            {"label": "<class>", "bounds": [x1, y1, x2, y2]},
            ...
        ]
    }

YOLO format (one line per object):
    <class_id> <cx> <cy> <w> <h>    (all values normalised to [0, 1])

Empty .txt files are written for images with no valid annotations
(YOLO expects a label file for every image).
"""

import json
from pathlib import Path

from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

# ── Class list — must match config.py order exactly ──────────────────────────
CLASS_NAMES = [
    "Advertisement",
    "Background Image",
    "Bottom Navigation",
    "Button Bar",
    "Card",
    "Checkbox",
    "Date Picker",
    "Drawer",
    "Icon",
    "Image",
    "Input",
    "List Item",
    "Map View",
    "Modal",
    "Multi-Tab",
    "Number Stepper",
    "On/Off Switch",
    "Pager Indicator",
    "Radio Button",
    "Slider",
    "Text",
    "Text Button",
    "Toolbar",
    "Video",
    "Web View",
]
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}

# ── Paths ─────────────────────────────────────────────────────────────────────
IMAGES_DIR = Path("Data/images")
LABELS_DIR = Path("Data/labels")
OUTPUT_DIR = Path("Data/label_yolo")


def convert() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    json_files = sorted(LABELS_DIR.glob("*.json"), key=lambda p: int(p.stem))
    total = len(json_files)

    try:
        from tqdm import tqdm
        iterator = tqdm(json_files, desc="Converting", unit="file")
    except ImportError:
        iterator = json_files
        print(f"Converting {total} files  (install tqdm for a progress bar)...")

    processed       = 0
    skipped_img     = 0
    skipped_label   = 0
    skipped_box     = 0
    empty_files     = 0
    unknown_labels  = set()

    for json_path in iterator:
        stem     = json_path.stem                    # "1", "2", …
        img_path = IMAGES_DIR / f"{stem}.jpg"

        if not img_path.exists():
            skipped_img += 1
            # Still write an empty label so YOLO doesn't complain
            (OUTPUT_DIR / f"{stem}.txt").write_text("")
            continue

        # PIL lazy-loads the header only — fast for 67k files
        with Image.open(img_path) as img:
            orig_w, orig_h = img.size               # (width, height)

        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        lines = []

        for child in data.get("children", []):
            label_name = child.get("label", "")

            if label_name not in CLASS_TO_IDX:
                skipped_label += 1
                unknown_labels.add(label_name)
                continue

            bounds = child.get("bounds", [])
            if len(bounds) != 4:
                skipped_box += 1
                continue

            x1, y1, x2, y2 = bounds

            # Clamp to image canvas
            x1 = max(0.0, min(float(orig_w), float(x1)))
            y1 = max(0.0, min(float(orig_h), float(y1)))
            x2 = max(0.0, min(float(orig_w), float(x2)))
            y2 = max(0.0, min(float(orig_h), float(y2)))

            if x2 <= x1 or y2 <= y1:
                skipped_box += 1
                continue

            cx = (x1 + x2) / 2.0 / orig_w
            cy = (y1 + y2) / 2.0 / orig_h
            w  = (x2 - x1)       / orig_w
            h  = (y2 - y1)       / orig_h

            lines.append(f"{CLASS_TO_IDX[label_name]} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

        (OUTPUT_DIR / f"{stem}.txt").write_text("\n".join(lines))

        if not lines:
            empty_files += 1

        processed += 1

    print(f"\nDone  ({total} JSON files scanned)")
    print(f"  Written          : {processed:>8,}")
    print(f"  Missing image    : {skipped_img:>8,}")
    print(f"  Empty label files: {empty_files:>8,}")
    print(f"  Unknown labels   : {skipped_label:>8,}")
    print(f"  Invalid boxes    : {skipped_box:>8,}")

    if unknown_labels:
        print(f"\n  Unknown label names encountered:")
        for name in sorted(unknown_labels):
            print(f"    '{name}'")

    print(f"\nOutput → {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    convert()
