from dataclasses import dataclass, field
from typing import List


@dataclass
class Config:
    # ── Data ──────────────────────────────────────────────────────────────────
    images_dir: str = "./Data/images"
    labels_dir: str = "./Data/label_yolo"   # output of label2yolo.py

    class_names: List[str] = field(default_factory=lambda: [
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
    ])

    val_split: float = 0.1
    seed: int = 42

    # ── Model ─────────────────────────────────────────────────────────────────
    model_weights: str = "yolov8l.pt"
    imgsz: int = 1280               # tall portrait screenshots need high res

    # ── Training ──────────────────────────────────────────────────────────────
    epochs: int = 100
    batch_size: int = 8             # fits 16 GB VRAM at imgsz=1280 with AMP
    workers: int = 8

    lr0: float = 0.01               # initial learning rate
    lrf: float = 0.01               # final lr = lr0 * lrf (cosine decay)
    momentum: float = 0.937
    weight_decay: float = 0.0005
    warmup_epochs: float = 3.0
    warmup_momentum: float = 0.8
    save_period: int = 10           # checkpoint every N epochs

    # ── Augmentation ──────────────────────────────────────────────────────────
    rect: bool = True               # rectangular batching — eliminates portrait padding waste
    mosaic: float = 0.5             # reduced from 1.0; mosaic of UI screens looks unnatural
    flipud: float = 0.0             # UI is orientation-sensitive — no vertical flip
    fliplr: float = 0.5
    degrees: float = 0.0            # no rotation — UI elements are axis-aligned
    translate: float = 0.1
    scale: float = 0.5
    shear: float = 0.0
    perspective: float = 0.0
    hsv_h: float = 0.015
    hsv_s: float = 0.4
    hsv_v: float = 0.4
    copy_paste: float = 0.0

    # ── Inference ─────────────────────────────────────────────────────────────
    conf_threshold: float = 0.25
    iou_threshold: float = 0.45
    max_detections: int = 100

    # ── Output ────────────────────────────────────────────────────────────────
    project: str = "./runs"
    name: str = "ui_yolov8l"

    @property
    def num_classes(self) -> int:
        return len(self.class_names)
