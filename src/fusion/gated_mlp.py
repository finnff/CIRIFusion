"""Gated MLP fusion strategy for CIRI."""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .strategy import FusionStrategy

LOGGER = logging.getLogger(__name__)


class GatedMLPFusion(nn.Module):
    """Gated MLP fusion model for combining CLIP and YOLO features.

    This architecture uses gating mechanisms to control information flow
    from each modality, allowing the model to learn which features to
    emphasize for different incident types.

    Architecture:
        CLIP -> Projection -> Gate ->
                                      -> Add -> MLP -> Classification Head
        YOLO -> Projection -> Gate ->
    """

    def __init__(
        self,
        clip_dim: int = 512,
        yolo_dim: int = 163,
        hidden_dim: int = 256,
        num_classes: int = 43,
        dropout: float = 0.3,
        clip_projection: Optional[int] = None,
        yolo_projection: Optional[int] = None,
        places_dim: int = 0,
    ):
        """Initialize Gated MLP fusion model.

        Args:
            clip_dim: Dimension of CLIP embeddings (default: 512)
            yolo_dim: Dimension of YOLO feature vectors (default: 163)
            hidden_dim: Hidden layer dimension (default: 256)
            num_classes: Number of output classes (default: 43)
            dropout: Dropout rate (default: 0.3)
            clip_projection: CLIP projection dimension (None = pass-through)
            yolo_projection: YOLO projection dimension (None = pass-through)
            places_dim: Dimension of places features (0 = no places modality)
        """
        super().__init__()

        self.clip_dim = clip_dim
        self.yolo_dim = yolo_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.places_dim = places_dim

        # CLIP projection
        if clip_projection is None:
            clip_projection = hidden_dim
        self.clip_projection = nn.Sequential(
            nn.Linear(clip_dim, clip_projection),
            nn.LayerNorm(clip_projection),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # YOLO projection
        if yolo_projection is None:
            yolo_projection = hidden_dim
        self.yolo_projection = nn.Sequential(
            nn.Linear(yolo_dim, yolo_projection),
            nn.LayerNorm(yolo_projection),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Gating networks
        self.clip_gate = nn.Linear(clip_projection, hidden_dim)
        self.yolo_gate = nn.Linear(yolo_projection, hidden_dim)

        # Places modality (optional)
        num_modalities = 2
        if places_dim > 0:
            num_modalities = 3
            self.places_projection = nn.Sequential(
                nn.Linear(places_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.places_gate = nn.Linear(hidden_dim, hidden_dim)

        # Fusion MLP
        self.fusion_mlp = nn.Sequential(
            nn.Linear(num_modalities * hidden_dim, hidden_dim),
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

        # Initialize gating layers to near-zero for stable training
        nn.init.zeros_(self.clip_gate.weight)
        nn.init.zeros_(self.clip_gate.bias)
        nn.init.zeros_(self.yolo_gate.weight)
        nn.init.zeros_(self.yolo_gate.bias)
        if self.places_dim > 0:
            nn.init.zeros_(self.places_gate.weight)
            nn.init.zeros_(self.places_gate.bias)

    def init_classifier_bias(self, labels: np.ndarray, masks: np.ndarray) -> None:
        """Initialize classifier bias to log-prior of each class.

        This makes the model output the correct base rates at initialization,
        so it starts from a sensible baseline rather than 50/50.
        """
        pos_counts = (labels * masks).sum(axis=0)
        total_known = masks.sum(axis=0)
        # Clamp to avoid log(0)
        pos_rate = np.clip(pos_counts / np.maximum(total_known, 1), 1e-4, 1 - 1e-4)
        log_prior = np.log(pos_rate / (1 - pos_rate))
        with torch.no_grad():
            self.classifier.bias.copy_(torch.tensor(log_prior, dtype=torch.float32))
        LOGGER.info("Initialized classifier bias to log-prior (range: %.2f to %.2f)",
                     log_prior.min(), log_prior.max())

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
        # Project features
        clip_proj = self.clip_projection(clip_features)  # (batch, clip_projection)
        yolo_proj = self.yolo_projection(yolo_features)  # (batch, yolo_projection)

        # Compute gates (sigmoid for gating between 0 and 1)
        clip_gate = torch.sigmoid(self.clip_gate(clip_proj))  # (batch, hidden_dim)
        yolo_gate = torch.sigmoid(self.yolo_gate(yolo_proj))  # (batch, hidden_dim)

        # Apply gating and expand for concatenation
        clip_gated = clip_proj * clip_gate  # (batch, hidden_dim)
        yolo_gated = yolo_proj * yolo_gate  # (batch, hidden_dim)

        # Concatenate gated features
        parts = [clip_gated, yolo_gated]

        # Add places modality if model supports it
        if self.places_dim > 0:
            if places_features is not None:
                places_proj = self.places_projection(places_features)
                places_gate = torch.sigmoid(self.places_gate(places_proj))
                places_gated = places_proj * places_gate
            else:
                places_gated = torch.zeros(clip_features.shape[0], self.hidden_dim,
                                           device=clip_features.device)
            parts.append(places_gated)

        fused = torch.cat(parts, dim=1)  # (batch, num_modalities * hidden_dim)

        # Fusion MLP
        fused = self.fusion_mlp(fused)  # (batch, hidden_dim // 2)

        # Classification
        logits = self.classifier(fused)  # (batch, num_classes)

        return logits, fused

    def get_num_parameters(self) -> int:
        """Return number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class GatedMLPFusionStrategy(FusionStrategy):
    """Fusion strategy using Gated MLP architecture."""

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
        """Build Gated MLP fusion model.

        Args:
            clip_dim: CLIP embedding dimension
            yolo_dim: YOLO feature dimension
            num_classes: Number of output classes
            config: Fusion configuration

        Returns:
            GatedMLPFusion model
        """
        fusion_config = config.get("fusion", {})

        model = GatedMLPFusion(
            clip_dim=clip_dim,
            yolo_dim=yolo_dim,
            hidden_dim=fusion_config.get("hidden_dim", 256),
            num_classes=num_classes,
            dropout=fusion_config.get("dropout", 0.3),
            clip_projection=fusion_config.get("clip_projection", None),
            yolo_projection=fusion_config.get("yolo_projection", None),
            places_dim=fusion_config.get("places_dim", 0),
        )

        LOGGER.info(
            "Built GatedMLPFusion: %d parameters",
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
        """Forward pass through Gated MLP fusion model.

        Args:
            model: GatedMLPFusion model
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
            "fusion": "Gated MLP fusion with learnable gating",
        }
        if self.config.get("fusion", {}).get("places_dim", 0) > 0:
            names["places"] = "Places/scene category features"
        return names