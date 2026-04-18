"""Multimodal Transformer fusion strategy for CIRI."""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .strategy import FusionStrategy

LOGGER = logging.getLogger(__name__)


class CrossAttention(nn.Module):
    """Cross-attention module for multimodal fusion."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        """Initialize cross-attention module.

        Args:
            embed_dim: Embedding dimension
            num_heads: Number of attention heads
            dropout: Dropout rate
        """
        super().__init__()

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        assert self.head_dim * num_heads == embed_dim, "embed_dim must be divisible by num_heads"

        # Query, key, value projections
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)

        # Output projection
        self.out_proj = nn.Linear(embed_dim, embed_dim)

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            query: Query tensor (batch, seq_len_q, embed_dim)
            key: Key tensor (batch, seq_len_k, embed_dim)
            value: Value tensor (batch, seq_len_k, embed_dim)
            mask: Optional attention mask

        Returns:
            Attention output (batch, seq_len_q, embed_dim)
        """
        batch_size = query.shape[0]

        # Project
        q = self.q_proj(query).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention
        scale = 1.0 / (self.head_dim ** 0.5)
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * scale

        if mask is not None:
            attn_scores = attn_scores + mask

        attn_weights = torch.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        attn_output = torch.matmul(attn_weights, v)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, -1, self.embed_dim)

        return self.out_proj(attn_output)


class MultimodalTransformerFusion(nn.Module):
    """Multimodal Transformer fusion model using cross-attention.

    This architecture uses cross-attention to allow CLIP and YOLO features
    to interact and attend to each other, enabling rich multimodal reasoning.

    Architecture:
        CLIP -> Linear -> Query -> Cross-Attention -> FeedForward -> Output
        YOLO -> Linear -> Key, Value ->
    """

    def __init__(
        self,
        clip_dim: int = 512,
        yolo_dim: int = 163,
        hidden_dim: int = 256,
        num_classes: int = 43,
        num_heads: int = 8,
        num_layers: int = 2,
        dropout: float = 0.1,
        ff_multiplier: int = 4,
        places_dim: int = 0,
    ):
        """Initialize Multimodal Transformer fusion model.

        Args:
            clip_dim: Dimension of CLIP embeddings (default: 512)
            yolo_dim: Dimension of YOLO feature vectors (default: 163)
            hidden_dim: Hidden dimension for transformer (default: 256)
            num_classes: Number of output classes (default: 43)
            num_heads: Number of attention heads (default: 8)
            num_layers: Number of transformer layers (default: 2)
            dropout: Dropout rate (default: 0.1)
            ff_multiplier: Feed-forward network multiplier (default: 4)
            places_dim: Dimension of places features (0 = no places modality)
        """
        super().__init__()

        self.clip_dim = clip_dim
        self.yolo_dim = yolo_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.num_layers = num_layers
        self.places_dim = places_dim

        # Input projections to common dimension
        self.clip_proj = nn.Linear(clip_dim, hidden_dim)
        self.yolo_proj = nn.Linear(yolo_dim, hidden_dim)

        # Positional encodings (for sequence-like processing)
        self.clip_pos_embed = nn.Parameter(torch.randn(1, hidden_dim) * 0.02)
        self.yolo_pos_embed = nn.Parameter(torch.randn(1, hidden_dim) * 0.02)

        # Places modality (optional)
        num_output_modalities = 2
        if places_dim > 0:
            num_output_modalities = 3
            self.places_proj = nn.Linear(places_dim, hidden_dim)
            self.places_pos_embed = nn.Parameter(torch.randn(1, hidden_dim) * 0.02)
            self.places_norm = nn.LayerNorm(hidden_dim)

        # Cross-attention layers
        self.cross_attention_layers = nn.ModuleList([
            CrossAttention(hidden_dim, num_heads, dropout)
            for _ in range(num_layers)
        ])

        # Feed-forward networks
        self.ff_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim * ff_multiplier),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim * ff_multiplier, hidden_dim),
                nn.Dropout(dropout),
            )
            for _ in range(num_layers)
        ])

        # Layer norms
        self.clip_norm = nn.LayerNorm(hidden_dim)
        self.yolo_norm = nn.LayerNorm(hidden_dim)

        # Fusion MLP for final classification
        self.fusion_mlp = nn.Sequential(
            nn.Linear(num_output_modalities * hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Classification head
        self.classifier = nn.Linear(hidden_dim // 2, num_classes)

        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        """Initialize model weights."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        clip_features: torch.Tensor,
        yolo_features: torch.Tensor,
        places_features: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            clip_features: CLIP embeddings (batch, clip_dim)
            yolo_features: YOLO features (batch, yolo_dim)
            places_features: Optional places features (batch, places_dim)

        Returns:
            Tuple of (logits, fused_embedding) where:
                - logits: (batch, num_classes) classification scores
                - fused_embedding: (batch, hidden_dim // 2) fused representation
        """
        # Project to common dimension
        clip_proj = self.clip_proj(clip_features) + self.clip_pos_embed  # (batch, hidden_dim)
        yolo_proj = self.yolo_proj(yolo_features) + self.yolo_pos_embed  # (batch, hidden_dim)

        # Stack for cross-attention
        # clip as query, yolo (+ places) as key/value
        clip_input = clip_proj.unsqueeze(1)  # (batch, 1, hidden_dim)
        yolo_input = yolo_proj.unsqueeze(1)  # (batch, 1, hidden_dim)

        # Build key/value tokens: YOLO + optionally Places
        kv_input = yolo_input
        places_input = None
        if self.places_dim > 0:
            if places_features is not None:
                places_proj = self.places_proj(places_features) + self.places_pos_embed
                places_input = places_proj.unsqueeze(1)  # (batch, 1, hidden_dim)
            else:
                places_input = torch.zeros_like(yolo_input)  # (batch, 1, hidden_dim)
            kv_input = torch.cat([yolo_input, places_input], dim=1)  # (batch, 2, hidden_dim)

        # Transformer layers
        for ca_layer, ff_layer in zip(self.cross_attention_layers, self.ff_layers):
            # Cross-attention: clip attends to yolo (+places)
            clip_attn = ca_layer(clip_input, kv_input, kv_input)
            clip_input = clip_input + clip_attn  # Residual
            clip_input = self.clip_norm(clip_input)

            # Feed-forward
            clip_ff = ff_layer(clip_input.squeeze(1))
            clip_input = clip_input + clip_ff.unsqueeze(1)  # Residual

        # Extract final representations
        clip_final = clip_input.squeeze(1)  # (batch, hidden_dim)
        yolo_final = self.yolo_norm(yolo_input.squeeze(1))  # (batch, hidden_dim)

        # Build output parts
        parts = [clip_final, yolo_final]
        if self.places_dim > 0:
            places_final = self.places_norm(places_input.squeeze(1))  # (batch, hidden_dim)
            parts.append(places_final)

        # Concatenate and fuse
        fused = torch.cat(parts, dim=1)  # (batch, num_modalities * hidden_dim)
        fused = self.fusion_mlp(fused)  # (batch, hidden_dim // 2)

        # Classification
        logits = self.classifier(fused)  # (batch, num_classes)

        return logits, fused

    def get_num_parameters(self) -> int:
        """Return number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class MultimodalTransformerFusionStrategy(FusionStrategy):
    """Fusion strategy using Multimodal Transformer architecture."""

    def __init__(self, config: Dict[str, Any]):
        """Initialize strategy.

        Args:
            config: Fusion configuration
        """
        self.config = config

    def build_model(
        self,
        clip_dim: int,
        yolo_dim: int,
        num_classes: int,
        config: Dict[str, Any],
    ) -> nn.Module:
        """Build Multimodal Transformer fusion model.

        Args:
            clip_dim: CLIP embedding dimension
            yolo_dim: YOLO feature dimension
            num_classes: Number of output classes
            config: Fusion configuration

        Returns:
            MultimodalTransformerFusion model
        """
        fusion_config = config.get("fusion", {})

        model = MultimodalTransformerFusion(
            clip_dim=clip_dim,
            yolo_dim=yolo_dim,
            hidden_dim=fusion_config.get("hidden_dim", 256),
            num_classes=num_classes,
            num_heads=fusion_config.get("num_heads", 8),
            num_layers=fusion_config.get("num_layers", 2),
            dropout=fusion_config.get("dropout", 0.1),
            ff_multiplier=fusion_config.get("ff_multiplier", 4),
            places_dim=fusion_config.get("places_dim", 0),
        )

        LOGGER.info(
            "Built MultimodalTransformerFusion: %d parameters",
            model.get_num_parameters()
        )

        return model

    def forward(
        self,
        model: nn.Module,
        clip_features: torch.Tensor,
        yolo_features: torch.Tensor,
        places_features: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through Multimodal Transformer fusion model.

        Args:
            model: MultimodalTransformerFusion model
            clip_features: CLIP embeddings
            yolo_features: YOLO features
            places_features: Optional places features

        Returns:
            Tuple of (logits, embeddings)
        """
        return model(clip_features, yolo_features, places_features=places_features)

    def get_feature_names(self) -> Dict[str, str]:
        """Get feature name mappings."""
        names = {
            "clip": "CLIP global semantic embeddings (ViT-B/32)",
            "yolo": "YOLO local object detection features",
            "fusion": "Multimodal Transformer with cross-attention",
        }
        if self.config.get("fusion", {}).get("places_dim", 0) > 0:
            names["places"] = "Places/scene category features"
        return names