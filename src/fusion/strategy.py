"""Fusion strategy interfaces for CIRI multimodal classification."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn


class FusionStrategy(ABC):
    """Abstract base class for fusion strategies."""

    @abstractmethod
    def build_model(
        self,
        clip_dim: int,
        yolo_dim: int,
        num_classes: int,
        config: Dict[str, Any],
    ) -> nn.Module:
        """Create a fusion model.

        Args:
            clip_dim: Dimension of CLIP embeddings
            yolo_dim: Dimension of YOLO feature vectors
            num_classes: Number of output classes
            config: Fusion configuration

        Returns:
            PyTorch nn.Module
        """
        pass

    @abstractmethod
    def forward(
        self,
        model: nn.Module,
        clip_features: torch.Tensor,
        yolo_features: torch.Tensor,
        places_features: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through fusion model.

        Args:
            model: Fusion model
            clip_features: CLIP embeddings (batch, clip_dim)
            yolo_features: YOLO features (batch, yolo_dim)
            places_features: Optional places features (batch, places_dim)

        Returns:
            Tuple of (logits, embeddings) where:
                - logits: (batch, num_classes) classification scores
                - embeddings: fused representation (batch, hidden_dim)
        """
        pass

    @abstractmethod
    def get_feature_names(self) -> Dict[str, str]:
        """Get feature name mappings.

        Returns:
            Dictionary mapping modality names to descriptions
        """
        pass