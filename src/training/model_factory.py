"""Model factory for CIRI fusion models."""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Type

import torch.nn as nn

from ..fusion.gated_mlp import GatedMLPFusion, GatedMLPFusionStrategy
from ..fusion.multimodal_transformer import MultimodalTransformerFusion, MultimodalTransformerFusionStrategy
from ..fusion.strategy import FusionStrategy

LOGGER = logging.getLogger(__name__)

# Model registry
MODEL_REGISTRY: Dict[str, Type[nn.Module]] = {
    "gated_mlp": GatedMLPFusion,
    "multimodal_transformer": MultimodalTransformerFusion,
}

# Fusion strategy registry
STRATEGY_REGISTRY: Dict[str, Type[FusionStrategy]] = {
    "gated_mlp": GatedMLPFusionStrategy,
    "multimodal_transformer": MultimodalTransformerFusionStrategy,
}


class ModelFactory:
    """Factory for creating fusion models."""

    def __init__(self, config: Dict[str, Any]):
        """Initialize model factory.

        Args:
            config: Configuration dictionary
        """
        self.config = config

    def create_model(
        self,
        model_type: str,
        clip_dim: int,
        yolo_dim: int,
        num_classes: int,
        places_dim: int = 0,
    ) -> nn.Module:
        """Create a fusion model.

        Args:
            model_type: Type of model to create
            clip_dim: CLIP embedding dimension
            yolo_dim: YOLO feature dimension
            num_classes: Number of output classes
            places_dim: Places feature dimension (0 = no places)

        Returns:
            PyTorch nn.Module

        Raises:
            ValueError: If model_type is not recognized
        """
        if model_type not in MODEL_REGISTRY:
            raise ValueError(
                f"Unknown model type: {model_type}. "
                f"Available models: {list(MODEL_REGISTRY.keys())}"
            )

        model_class = MODEL_REGISTRY[model_type]

        # Get model-specific config: merge top-level fusion keys with model-type-specific keys
        fusion_config = self.config.get("fusion", {})
        model_config = {}

        # Common params from fusion config
        for key in ("hidden_dim", "dropout"):
            if key in fusion_config:
                model_config[key] = fusion_config[key]

        # Model-type-specific overrides (e.g. fusion.gated_mlp or fusion.multimodal_transformer)
        type_config = fusion_config.get(model_type, {})
        model_config.update({k: v for k, v in type_config.items() if v is not None})

        model = model_class(
            clip_dim=clip_dim,
            yolo_dim=yolo_dim,
            num_classes=num_classes,
            places_dim=places_dim,
            **model_config,
        )

        LOGGER.info(
            "Created %s model with %d parameters",
            model_type,
            model.get_num_parameters() if hasattr(model, "get_num_parameters") else "N/A"
        )

        return model

    def create_strategy(self, strategy_type: str) -> FusionStrategy:
        """Create a fusion strategy.

        Args:
            strategy_type: Type of strategy to create

        Returns:
            FusionStrategy instance

        Raises:
            ValueError: If strategy_type is not recognized
        """
        if strategy_type not in STRATEGY_REGISTRY:
            raise ValueError(
                f"Unknown strategy type: {strategy_type}. "
                f"Available strategies: {list(STRATEGY_REGISTRY.keys())}"
            )

        strategy_class = STRATEGY_REGISTRY[strategy_type]
        return strategy_class(self.config)


def create_model(
    model_type: str,
    clip_dim: int,
    yolo_dim: int,
    num_classes: int,
    config: Dict[str, Any],
    places_dim: int = 0,
) -> nn.Module:
    """Convenience function to create a fusion model.

    Args:
        model_type: Type of model to create
        clip_dim: CLIP embedding dimension
        yolo_dim: YOLO feature dimension
        num_classes: Number of output classes
        config: Configuration dictionary
        places_dim: Places feature dimension (0 = no places)

    Returns:
        PyTorch nn.Module
    """
    factory = ModelFactory(config)
    return factory.create_model(model_type, clip_dim, yolo_dim, num_classes, places_dim=places_dim)


def get_available_models() -> list:
    """Get list of available model types."""
    return list(MODEL_REGISTRY.keys())


def get_available_strategies() -> list:
    """Get list of available strategy types."""
    return list(STRATEGY_REGISTRY.keys())