"""
config.py — Central configuration for the ViT-DETR UI Element Detector.

All hyperparameters live here. Import Config anywhere and pass the instance
around; avoid hardcoding values in other modules.
"""

from dataclasses import dataclass, field
from typing import List, Tuple
import os


@dataclass
class Config:
    # ------------------------------------------------------------------ #
    # Dataset                                                              #
    # ------------------------------------------------------------------ #
    data_root: str = "./Data"
    images_dir: str = "./Data/images"
    labels_dir: str = "./Data/labels"

    # Ordered list — index = class id used in tensors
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

    # Validation fraction (rest = train)
    val_split: float = 0.1
    seed: int = 42

    # ------------------------------------------------------------------ #
    # Model architecture                                                   #
    # ------------------------------------------------------------------ #
    image_size: int = 512           # Input square crop/pad target (H = W)
    patch_size: int = 16            # ViT patch size → 512/16 = 32×32 = 1024 patches
    embed_dim: int = 768            # Token embedding dim (ViT-Base)
    num_heads: int = 12             # Attention heads in encoder & decoder
    encoder_depth: int = 12         # Transformer encoder layers (ViT-Base)
    decoder_depth: int = 6          # DETR-style decoder layers
    mlp_ratio: float = 4.0          # FFN hidden dim = embed_dim * mlp_ratio
    dropout: float = 0.1
    attn_dropout: float = 0.0
    max_elements: int = 50          # Number of learned object queries

    # ------------------------------------------------------------------ #
    # Training                                                             #
    # ------------------------------------------------------------------ #
    batch_size: int = 4
    gradient_accumulation_steps: int = 4   # effective batch = 16
    epochs: int = 100
    learning_rate: float = 1e-4            # LR for detection heads / decoder
    backbone_lr_multiplier: float = 0.1   # LR for ViT encoder = 1e-5
    weight_decay: float = 1e-4
    warmup_epochs: int = 10
    clip_grad_norm: float = 0.1            # DETR uses 0.1

    # ------------------------------------------------------------------ #
    # Loss coefficients                                                    #
    # ------------------------------------------------------------------ #
    class_loss_coef: float = 1.0
    bbox_loss_coef: float = 5.0
    giou_loss_coef: float = 2.0
    no_object_loss_coef: float = 0.1      # Down-weight background queries

    # Hungarian matching cost weights (used only for assignment, not gradient)
    match_class_cost: float = 1.0
    match_bbox_cost: float = 5.0
    match_giou_cost: float = 2.0

    # ------------------------------------------------------------------ #
    # Augmentation                                                         #
    # ------------------------------------------------------------------ #
    use_augmentation: bool = True
    color_jitter_brightness: float = 0.2
    color_jitter_contrast: float = 0.2
    color_jitter_saturation: float = 0.2
    color_jitter_hue: float = 0.05
    random_flip_prob: float = 0.5

    # ImageNet normalisation (used when loading pretrained ViT weights)
    pixel_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    pixel_std: Tuple[float, float, float] = (0.229, 0.224, 0.225)

    # ------------------------------------------------------------------ #
    # Pretrained weights                                                   #
    # ------------------------------------------------------------------ #
    use_pretrained: bool = True
    # timm model name for weight transfer; must be ViT-B/16 compatible
    pretrained_model_name: str = "vit_base_patch16_224"

    # ------------------------------------------------------------------ #
    # Checkpointing / logging                                              #
    # ------------------------------------------------------------------ #
    checkpoint_dir: str = "./checkpoints"
    log_dir: str = "./logs"
    save_every_n_epochs: int = 5
    resume_from: str = ""           # Set to checkpoint path to resume

    # ------------------------------------------------------------------ #
    # Early stopping                                                       #
    # ------------------------------------------------------------------ #
    early_stopping_patience: int = 15
    early_stopping_metric: str = "val_loss"   # minimise
    early_stopping_delta: float = 1e-4

    # ------------------------------------------------------------------ #
    # Inference                                                            #
    # ------------------------------------------------------------------ #
    confidence_threshold: float = 0.4
    nms_iou_threshold: float = 0.5
    top_k_before_nms: int = 100

    # ------------------------------------------------------------------ #
    # DataLoader                                                           #
    # ------------------------------------------------------------------ #
    num_workers: int = 4
    pin_memory: bool = True
    prefetch_factor: int = 2

    # ------------------------------------------------------------------ #
    # Computed (read-only helpers)                                         #
    # ------------------------------------------------------------------ #
    @property
    def num_classes(self) -> int:
        return len(self.class_names)

    @property
    def num_patches(self) -> int:
        """Number of ViT sequence tokens from the image (excluding CLS)."""
        return (self.image_size // self.patch_size) ** 2

    @property
    def mlp_dim(self) -> int:
        return int(self.embed_dim * self.mlp_ratio)

    @property
    def effective_batch_size(self) -> int:
        return self.batch_size * self.gradient_accumulation_steps

    @property
    def class_to_idx(self) -> dict:
        return {name: idx for idx, name in enumerate(self.class_names)}

    def __post_init__(self) -> None:
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)

        assert self.image_size % self.patch_size == 0, (
            f"image_size ({self.image_size}) must be divisible by patch_size ({self.patch_size})"
        )
        assert 0 < self.val_split < 1, "val_split must be in (0, 1)"
