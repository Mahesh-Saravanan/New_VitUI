"""
model.py — Fully explicit ViT-DETR architecture for UI Element Detection.

Architecture overview
─────────────────────
Image → PatchEmbedding → ViT Encoder (12 blocks, ViT-Base/16)
      → Transformer Decoder (6 blocks, DETR-style)
      → Detection Head → (B, max_elements, num_classes + 5)

Output channels per query
─────────────────────────
  [0  : C]   class logits (raw, before softmax)
  [C  : C+1] objectness logit (raw, before sigmoid)
  [C+1: C+5] bbox  (cx, cy, w, h) after sigmoid → in [0,1] normalised coords

All major layers are defined explicitly — no timm model wrapping.
Pretrained ViT-Base/16 weights can be transferred via utils.load_pretrained_backbone().
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Patch Embedding
# ─────────────────────────────────────────────────────────────────────────────

class PatchEmbedding(nn.Module):
    """
    Split image into non-overlapping patches and project each to embed_dim.

    Uses a single Conv2d with kernel_size == stride == patch_size, which is
    mathematically equivalent to cutting the image into patches then applying
    a shared linear projection.

    Input : (B, 3, H, W)
    Output: (B, num_patches, embed_dim)
    """

    def __init__(self, image_size: int, patch_size: int, in_channels: int = 3,
                 embed_dim: int = 768) -> None:
        super().__init__()
        assert image_size % patch_size == 0, "image_size must be divisible by patch_size"
        self.patch_size = patch_size
        self.num_patches = (image_size // patch_size) ** 2

        # Linear projection via stride-equal conv (timm-compatible weight layout)
        self.proj = nn.Conv2d(in_channels, embed_dim,
                              kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 3, H, W)
        x = self.proj(x)          # (B, embed_dim, H/P, W/P)
        B, C, H, W = x.shape
        x = x.flatten(2)          # (B, embed_dim, num_patches)
        x = x.transpose(1, 2)     # (B, num_patches, embed_dim)
        x = self.norm(x)
        return x


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Learnable Positional Encoding
# ─────────────────────────────────────────────────────────────────────────────

class LearnablePositionalEncoding(nn.Module):
    """
    Learnable 1-D position embedding added to the patch token sequence.

    Includes the CLS token position so the parameter shape is
    (1, num_patches + 1, embed_dim), matching standard ViT.

    Forward takes seq_len so the embedding can be interpolated if
    the image resolution changes at inference (bilinear resize of the grid).
    """

    def __init__(self, num_patches: int, embed_dim: int,
                 dropout: float = 0.0) -> None:
        super().__init__()
        # +1 for the CLS token
        self.pos_embed = nn.Parameter(
            torch.zeros(1, num_patches + 1, embed_dim)
        )
        self.dropout = nn.Dropout(p=dropout)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, seq_len, embed_dim)  — seq_len includes CLS token
        seq_len = x.shape[1]
        pos = self.pos_embed
        if seq_len != pos.shape[1]:
            # Interpolate positional embedding for different resolutions
            pos = self._interpolate(pos, seq_len)
        return self.dropout(x + pos)

    def _interpolate(self, pos: torch.Tensor, target_len: int) -> torch.Tensor:
        cls_pos  = pos[:, :1, :]          # (1, 1, D)
        grid_pos = pos[:, 1:, :]          # (1, N, D)
        N = grid_pos.shape[1]
        side = int(math.sqrt(N))
        grid_pos = grid_pos.reshape(1, side, side, -1).permute(0, 3, 1, 2)  # (1,D,s,s)
        new_side = int(math.sqrt(target_len - 1))
        grid_pos = F.interpolate(grid_pos, size=(new_side, new_side),
                                 mode="bilinear", align_corners=False)
        grid_pos = grid_pos.permute(0, 2, 3, 1).reshape(1, -1, pos.shape[-1])
        return torch.cat([cls_pos, grid_pos], dim=1)


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Multi-Head Self-Attention
# ─────────────────────────────────────────────────────────────────────────────

class MultiHeadSelfAttention(nn.Module):
    """
    Scaled dot-product multi-head self-attention.

    Fused QKV projection (single Linear → split) matches timm's weight layout
    so pretrained weights can be loaded directly.

    Input : (B, N, D)
    Output: (B, N, D)
    """

    def __init__(self, embed_dim: int, num_heads: int,
                 attn_dropout: float = 0.0,
                 proj_dropout: float = 0.0) -> None:
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim  = embed_dim // num_heads
        self.scale     = self.head_dim ** -0.5

        # Fused QKV — timm-compatible naming
        self.qkv  = nn.Linear(embed_dim, embed_dim * 3, bias=True)
        self.proj = nn.Linear(embed_dim, embed_dim, bias=True)

        self.attn_drop = nn.Dropout(attn_dropout)
        self.proj_drop = nn.Dropout(proj_dropout)

    def forward(self, x: torch.Tensor,
                attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, N, D = x.shape
        # Project to Q, K, V and reshape to (B, heads, N, head_dim)
        qkv = self.qkv(x)                                      # (B, N, 3D)
        qkv = qkv.reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)                      # (3, B, H, N, d)
        q, k, v = qkv.unbind(0)                                # each (B, H, N, d)

        # Scaled dot-product attention
        attn = (q @ k.transpose(-2, -1)) * self.scale          # (B, H, N, N)
        if attn_mask is not None:
            attn = attn + attn_mask
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, D)        # (B, N, D)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Multi-Head Cross-Attention (for the decoder)
# ─────────────────────────────────────────────────────────────────────────────

class MultiHeadCrossAttention(nn.Module):
    """
    Cross-attention where queries come from one sequence (object queries)
    and keys/values come from another (encoder memory).

    Input : query (B, Nq, D), memory (B, Nm, D)
    Output: (B, Nq, D)
    """

    def __init__(self, embed_dim: int, num_heads: int,
                 attn_dropout: float = 0.0,
                 proj_dropout: float = 0.0) -> None:
        super().__init__()
        assert embed_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim  = embed_dim // num_heads
        self.scale     = self.head_dim ** -0.5

        self.q_proj   = nn.Linear(embed_dim, embed_dim, bias=True)
        self.kv_proj  = nn.Linear(embed_dim, embed_dim * 2, bias=True)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=True)

        self.attn_drop = nn.Dropout(attn_dropout)
        self.proj_drop = nn.Dropout(proj_dropout)

    def forward(self, query: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        B, Nq, D = query.shape
        Nm = memory.shape[1]
        H, Hd = self.num_heads, self.head_dim

        q  = self.q_proj(query).reshape(B, Nq, H, Hd).permute(0, 2, 1, 3)   # (B,H,Nq,d)
        kv = self.kv_proj(memory).reshape(B, Nm, 2, H, Hd).permute(2, 0, 3, 1, 4)
        k, v = kv.unbind(0)                                                    # (B,H,Nm,d)

        attn = (q @ k.transpose(-2, -1)) * self.scale                         # (B,H,Nq,Nm)
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, Nq, D)
        x = self.out_proj(x)
        x = self.proj_drop(x)
        return x


# ─────────────────────────────────────────────────────────────────────────────
# 5.  MLP (Feed-Forward Network)
# ─────────────────────────────────────────────────────────────────────────────

class MLP(nn.Module):
    """
    Two-layer MLP with GELU activation used inside every transformer block.

    fc1 → GELU → drop → fc2 → drop

    Naming (fc1, fc2) matches timm so pretrained weights transfer directly.
    """

    def __init__(self, in_features: int, hidden_features: int,
                 out_features: Optional[int] = None,
                 dropout: float = 0.0) -> None:
        super().__init__()
        out_features = out_features or in_features
        self.fc1  = nn.Linear(in_features, hidden_features)
        self.act  = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2  = nn.Linear(hidden_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


# ─────────────────────────────────────────────────────────────────────────────
# 6.  Transformer Encoder Block
# ─────────────────────────────────────────────────────────────────────────────

class TransformerEncoderBlock(nn.Module):
    """
    Standard ViT encoder block: Pre-Norm → MHSA + residual → Pre-Norm → MLP + residual.

    Naming matches timm (norm1, norm2, attn, mlp) for direct weight transfer.
    """

    def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: float = 4.0,
                 dropout: float = 0.0, attn_dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim, eps=1e-6)
        self.attn  = MultiHeadSelfAttention(
            embed_dim, num_heads,
            attn_dropout=attn_dropout,
            proj_dropout=dropout,
        )
        self.norm2 = nn.LayerNorm(embed_dim, eps=1e-6)
        self.mlp   = MLP(
            in_features=embed_dim,
            hidden_features=int(embed_dim * mlp_ratio),
            dropout=dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


# ─────────────────────────────────────────────────────────────────────────────
# 7.  Transformer Decoder Block (DETR-style)
# ─────────────────────────────────────────────────────────────────────────────

class TransformerDecoderBlock(nn.Module):
    """
    DETR-style decoder block:
      1. Pre-Norm → Self-Attention on object queries + residual
      2. Pre-Norm → Cross-Attention (queries → encoder memory) + residual
      3. Pre-Norm → MLP + residual

    Object query positional embeddings are added to Q and K in self-attn and
    to Q in cross-attn at every layer (following DETR).
    """

    def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: float = 4.0,
                 dropout: float = 0.0, attn_dropout: float = 0.0) -> None:
        super().__init__()
        mlp_dim = int(embed_dim * mlp_ratio)

        self.norm1 = nn.LayerNorm(embed_dim, eps=1e-6)
        self.self_attn = MultiHeadSelfAttention(
            embed_dim, num_heads,
            attn_dropout=attn_dropout,
            proj_dropout=dropout,
        )

        self.norm2 = nn.LayerNorm(embed_dim, eps=1e-6)
        self.cross_attn = MultiHeadCrossAttention(
            embed_dim, num_heads,
            attn_dropout=attn_dropout,
            proj_dropout=dropout,
        )

        self.norm3 = nn.LayerNorm(embed_dim, eps=1e-6)
        self.mlp = MLP(in_features=embed_dim,
                       hidden_features=mlp_dim,
                       dropout=dropout)

        self.dropout = nn.Dropout(dropout)

    def forward(self, queries: torch.Tensor, memory: torch.Tensor,
                query_pos: torch.Tensor) -> torch.Tensor:
        """
        queries   : (B, Nq, D) — object query content vectors
        memory    : (B, Nm, D) — encoder output (spatial tokens)
        query_pos : (1, Nq, D) — sinusoidal / learnable query position encoding
        """
        # Self-attention: queries attend to each other (with position bias)
        q_in = self.norm1(queries + query_pos)
        queries = queries + self.dropout(self.self_attn(q_in))

        # Cross-attention: queries attend to encoder features
        q_in = self.norm2(queries + query_pos)
        queries = queries + self.dropout(self.cross_attn(q_in, memory))

        # Feed-forward
        queries = queries + self.mlp(self.norm3(queries))
        return queries


# ─────────────────────────────────────────────────────────────────────────────
# 8.  ViT Encoder Backbone
# ─────────────────────────────────────────────────────────────────────────────

class ViTEncoder(nn.Module):
    """
    Vision Transformer encoder (ViT-Base/16 by default).

    Input : (B, 3, H, W)   — H = W = image_size
    Output: (B, num_patches, embed_dim)  — spatial tokens only (CLS excluded)

    We return only the patch tokens to the decoder (not CLS) because the
    decoder's cross-attention treats them as a spatial feature map.
    """

    def __init__(self, image_size: int, patch_size: int, embed_dim: int,
                 num_heads: int, depth: int, mlp_ratio: float,
                 dropout: float = 0.0, attn_dropout: float = 0.0) -> None:
        super().__init__()
        num_patches = (image_size // patch_size) ** 2

        # --- Patch embedding ---
        self.patch_embed = PatchEmbedding(image_size, patch_size, 3, embed_dim)

        # --- CLS token (for pretrained weight compatibility) ---
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        # --- Learnable positional encoding (CLS + patch positions) ---
        self.pos_embed = LearnablePositionalEncoding(num_patches, embed_dim, dropout=dropout)

        # --- Encoder blocks ---
        self.blocks = nn.ModuleList([
            TransformerEncoderBlock(
                embed_dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                dropout=dropout,
                attn_dropout=attn_dropout,
            )
            for _ in range(depth)
        ])

        # --- Final layer norm ---
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        # patch_embed and pos_embed initialise themselves

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]

        # Tokenise image
        x = self.patch_embed(x)                        # (B, N, D)

        # Prepend CLS token
        cls = self.cls_token.expand(B, -1, -1)         # (B, 1, D)
        x   = torch.cat([cls, x], dim=1)               # (B, N+1, D)

        # Add positional encoding
        x = self.pos_embed(x)                          # (B, N+1, D)

        # Transformer blocks
        for block in self.blocks:
            x = block(x)

        x = self.norm(x)

        # Return spatial tokens only (drop CLS)
        return x[:, 1:, :]                             # (B, N, D)


# ─────────────────────────────────────────────────────────────────────────────
# 9.  Box Prediction MLP (3-layer)
# ─────────────────────────────────────────────────────────────────────────────

class BoxMLP(nn.Module):
    """
    3-layer MLP that maps a decoder hidden state to normalised box coords.

    Output is passed through sigmoid so values are in [0, 1].
    Predicts (cx, cy, w, h) — centre format.
    """

    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim, 4),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.layers(x))   # (B, Nq, 4)  in [0,1]


# ─────────────────────────────────────────────────────────────────────────────
# 10.  DETR-style Transformer Decoder
# ─────────────────────────────────────────────────────────────────────────────

class TransformerDecoder(nn.Module):
    """
    Stack of TransformerDecoderBlock layers.
    Returns the last layer's output (B, Nq, D).
    """

    def __init__(self, embed_dim: int, num_heads: int, depth: int,
                 mlp_ratio: float, dropout: float = 0.0,
                 attn_dropout: float = 0.0) -> None:
        super().__init__()
        self.layers = nn.ModuleList([
            TransformerDecoderBlock(
                embed_dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                dropout=dropout,
                attn_dropout=attn_dropout,
            )
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)

    def forward(self, queries: torch.Tensor, memory: torch.Tensor,
                query_pos: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            queries = layer(queries, memory, query_pos)
        return self.norm(queries)


# ─────────────────────────────────────────────────────────────────────────────
# 11.  Full UIElementDetector
# ─────────────────────────────────────────────────────────────────────────────

class UIElementDetector(nn.Module):
    """
    ViT-DETR UI Element Detector.

    Input : (B, 3, H, W)
    Output: dict with keys
        "pred_logits"    (B, Q, C)       — raw class scores, no softmax
        "pred_boxes"     (B, Q, 4)       — (cx, cy, w, h) normalised ∈ [0,1]
        "pred_obj"       (B, Q, 1)       — raw objectness, no sigmoid
        "pred_all"       (B, Q, C+5)     — concatenated (logits | obj | boxes)

    Where Q = max_elements (50), C = num_classes (25).

    During inference call UIElementDetector.postprocess() to obtain
    thresholded (x1, y1, x2, y2, class_id, confidence) tuples.
    """

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.cfg = cfg
        D  = cfg.embed_dim
        Nq = cfg.max_elements

        # ── Encoder ─────────────────────────────────────────────────────────
        self.backbone = ViTEncoder(
            image_size=cfg.image_size,
            patch_size=cfg.patch_size,
            embed_dim=D,
            num_heads=cfg.num_heads,
            depth=cfg.encoder_depth,
            mlp_ratio=cfg.mlp_ratio,
            dropout=cfg.dropout,
            attn_dropout=cfg.attn_dropout,
        )

        # Project encoder tokens to decoder dimension (D→D; kept for flexibility)
        self.input_proj = nn.Linear(D, D)

        # ── Object queries ───────────────────────────────────────────────────
        # Content vectors (initialised to zero, learned from data)
        self.query_embed = nn.Parameter(torch.zeros(Nq, D))
        # Positional encoding for queries (always added; content is separate)
        self.query_pos   = nn.Parameter(torch.zeros(Nq, D))
        nn.init.trunc_normal_(self.query_embed, std=0.02)
        nn.init.trunc_normal_(self.query_pos,   std=0.02)

        # ── Decoder ─────────────────────────────────────────────────────────
        self.decoder = TransformerDecoder(
            embed_dim=D,
            num_heads=cfg.num_heads,
            depth=cfg.decoder_depth,
            mlp_ratio=cfg.mlp_ratio,
            dropout=cfg.dropout,
            attn_dropout=cfg.attn_dropout,
        )

        # ── Detection heads ──────────────────────────────────────────────────
        self.class_head = nn.Linear(D, cfg.num_classes)
        self.obj_head   = nn.Linear(D, 1)
        self.bbox_head  = BoxMLP(D)

        self._init_detection_heads()

    def _init_detection_heads(self) -> None:
        nn.init.xavier_uniform_(self.class_head.weight)
        nn.init.constant_(self.class_head.bias, 0.0)
        nn.init.xavier_uniform_(self.obj_head.weight)
        nn.init.constant_(self.obj_head.bias, 0.0)

    def forward(self, images: torch.Tensor) -> dict:
        """
        images: (B, 3, H, W)
        Returns dict of raw (pre-activation) tensors for loss computation.
        """
        B = images.shape[0]
        D = self.cfg.embed_dim
        Nq = self.cfg.max_elements

        # ── Encode ───────────────────────────────────────────────────────────
        memory = self.backbone(images)         # (B, N, D)  — N = num_patches
        memory = self.input_proj(memory)       # (B, N, D)

        # ── Decode ───────────────────────────────────────────────────────────
        # Expand query content and position to batch dimension
        queries   = self.query_embed.unsqueeze(0).expand(B, -1, -1)   # (B, Nq, D)
        query_pos = self.query_pos.unsqueeze(0)                        # (1, Nq, D)

        decoded = self.decoder(queries, memory, query_pos)             # (B, Nq, D)

        # ── Prediction heads ─────────────────────────────────────────────────
        pred_logits = self.class_head(decoded)    # (B, Nq, C)   — raw
        pred_obj    = self.obj_head(decoded)      # (B, Nq, 1)   — raw
        pred_boxes  = self.bbox_head(decoded)     # (B, Nq, 4)   — sigmoid applied

        # Concatenated output for convenience
        pred_all = torch.cat([pred_logits, pred_obj, pred_boxes], dim=-1)  # (B, Nq, C+5)

        return {
            "pred_logits": pred_logits,   # (B, Nq, C)
            "pred_boxes":  pred_boxes,    # (B, Nq, 4)  cxcywh normalised
            "pred_obj":    pred_obj,      # (B, Nq, 1)
            "pred_all":    pred_all,      # (B, Nq, C+5)
        }

    @torch.no_grad()
    def postprocess(
        self,
        outputs: dict,
        conf_threshold: float = 0.4,
        nms_iou_threshold: float = 0.5,
    ) -> list:
        """
        Convert raw model outputs to per-image detection lists.

        Returns
        -------
        List of length B.  Each element is a dict:
            "boxes"      (M, 4)  — (x1, y1, x2, y2) normalised
            "scores"     (M,)    — combined confidence
            "class_ids"  (M,)    — predicted class index
            "class_probs"(M, C)  — class probability distribution
        """
        from utils import box_cxcywh_to_xyxy, batched_nms

        pred_logits = outputs["pred_logits"]   # (B, Q, C)
        pred_boxes  = outputs["pred_boxes"]    # (B, Q, 4) — cxcywh
        pred_obj    = outputs["pred_obj"]      # (B, Q, 1)

        class_probs  = torch.softmax(pred_logits, dim=-1)    # (B, Q, C)
        obj_scores   = torch.sigmoid(pred_obj).squeeze(-1)   # (B, Q)
        max_cls_prob, class_ids = class_probs.max(dim=-1)    # (B, Q)
        scores = max_cls_prob * obj_scores                    # (B, Q)

        results = []
        for b in range(pred_boxes.shape[0]):
            boxes_cxcywh = pred_boxes[b]           # (Q, 4)
            boxes_xyxy   = box_cxcywh_to_xyxy(boxes_cxcywh)   # (Q, 4)
            sc    = scores[b]                      # (Q,)
            clids = class_ids[b]                   # (Q,)
            cprob = class_probs[b]                 # (Q, C)

            # Confidence threshold
            mask = sc >= conf_threshold
            if mask.sum() == 0:
                results.append({"boxes": torch.zeros(0, 4), "scores": torch.zeros(0),
                                "class_ids": torch.zeros(0, dtype=torch.long),
                                "class_probs": torch.zeros(0, class_probs.shape[-1])})
                continue

            boxes_xyxy = boxes_xyxy[mask]
            sc    = sc[mask]
            clids = clids[mask]
            cprob = cprob[mask]

            # Per-class NMS
            keep = batched_nms(boxes_xyxy, sc, clids, nms_iou_threshold)

            results.append({
                "boxes":       boxes_xyxy[keep],
                "scores":      sc[keep],
                "class_ids":   clids[keep],
                "class_probs": cprob[keep],
            })
        return results


# ─────────────────────────────────────────────────────────────────────────────
# Quick sanity check (run this file directly)
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    cfg = Config()
    model = UIElementDetector(cfg)

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters  : {total:,}")
    print(f"Trainable   : {trainable:,}")

    dummy = torch.randn(2, 3, cfg.image_size, cfg.image_size)
    out = model(dummy)
    print(f"pred_logits : {out['pred_logits'].shape}")    # (2, 50, 25)
    print(f"pred_boxes  : {out['pred_boxes'].shape}")     # (2, 50, 4)
    print(f"pred_obj    : {out['pred_obj'].shape}")       # (2, 50, 1)
    print(f"pred_all    : {out['pred_all'].shape}")       # (2, 50, 30)
