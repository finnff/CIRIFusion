"""Evaluation and ablation study framework for CIRI."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from ..training.evaluation_service import EvaluationService
from ..fusion.strategy import FusionStrategy

LOGGER = logging.getLogger(__name__)


class AblationStudy:
    """Framework for ablation studies comparing different model configurations."""

    def __init__(
        self,
        num_classes: int,
        class_names: Optional[List[str]] = None,
    ):
        """Initialize ablation study.

        Args:
            num_classes: Number of output classes
            class_names: Optional class names
        """
        self.num_classes = num_classes
        self.class_names = class_names or [f"class_{i}" for i in range(num_classes)]
        self.results: Dict[str, Dict[str, Any]] = {}

    def run_ablation(
        self,
        models: Dict[str, Tuple[FusionStrategy, torch.nn.Module]],
        test_loader: torch.utils.data.DataLoader,
        evaluation_service: EvaluationService,
        device: torch.device,
    ) -> Dict[str, Dict[str, Any]]:
        """Run ablation study comparing multiple models.

        Args:
            models: Dict mapping model name to (strategy, model) tuple
            test_loader: Test data loader
            evaluation_service: Evaluation service
            device: Device to evaluate on

        Returns:
            Dictionary of results per model
        """
        self.results = {}

        for name, (strategy, model) in models.items():
            LOGGER.info("Evaluating %s...", name)

            # Move model to device
            model = model.to(device)
            model.eval()

            all_logits: List[torch.Tensor] = []
            all_labels: List[torch.Tensor] = []

            with torch.no_grad():
                for batch in test_loader:
                    clip_features = batch["clip"].to(device, non_blocking=True)
                    yolo_features = batch["yolo"].to(device, non_blocking=True)
                    labels = batch["labels"].to(device, non_blocking=True)
                    places_features = batch.get("places")
                    if places_features is not None:
                        places_features = places_features.to(device, non_blocking=True)

                    logits, _ = strategy.forward(model, clip_features, yolo_features, places_features=places_features)

                    all_logits.append(logits.cpu())
                    all_labels.append(labels.cpu())

            logits_np = torch.cat(all_logits, dim=0).numpy()
            labels_np = torch.cat(all_labels, dim=0).numpy()

            # Compute metrics
            metrics = evaluation_service.compute_metrics(logits_np, labels_np)
            self.results[name] = metrics

            LOGGER.info(
                "%s: F1_macro=%.4f, Recall=%.4f, Precision=%.4f",
                name,
                metrics["f1_macro"],
                metrics["recall_macro"],
                metrics["precision_macro"],
            )

        return self.results

    def get_comparison_table(self) -> Dict[str, List[float]]:
        """Get comparison table of all models."""
        if not self.results:
            return {}

        # Extract common metrics
        metrics_to_compare = ["f1_macro", "f1_weighted", "recall_macro", "precision_macro", "auprc_macro", "auroc_macro"]

        table = {}
        for metric in metrics_to_compare:
            table[metric] = []
            for result in self.results.values():
                val = result.get(metric, float("nan"))
                table[metric].append(float(val) if not np.isnan(val) else np.nan)

        return table

    def compute_improvement(
        self,
        baseline: str,
        target: str,
    ) -> Dict[str, float]:
        """Compute improvement of target over baseline.

        Args:
            baseline: Baseline model name
            target: Target model name

        Returns:
            Dictionary of relative improvements
        """
        if baseline not in self.results or target not in self.results:
            return {}

        baseline_metrics = self.results[baseline]
        target_metrics = self.results[target]

        improvements = {}
        for key in ["f1_macro", "f1_weighted", "recall_macro", "precision_macro", "auprc_macro"]:
            baseline_val = baseline_metrics.get(key, 0)
            target_val = target_metrics.get(key, 0)

            if baseline_val > 0:
                improvements[f"{key}_abs"] = target_val - baseline_val
                improvements[f"{key}_rel"] = (target_val - baseline_val) / baseline_val * 100
            else:
                improvements[f"{key}_abs"] = target_val
                improvements[f"{key}_rel"] = float("nan")

        return improvements

    def get_best_model(self, metric: str = "f1_macro") -> Optional[str]:
        """Get name of best model based on metric.

        Args:
            metric: Metric to optimize

        Returns:
            Best model name or None
        """
        if not self.results:
            return None

        best_name = None
        best_score = float("-inf")

        for name, metrics in self.results.items():
            score = metrics.get(metric, float("-inf"))
            if score > best_score:
                best_score = score
                best_name = name

        return best_name


class ModelEvaluator:
    """Evaluator for single model performance."""

    def __init__(
        self,
        strategy: FusionStrategy,
        model: torch.nn.Module,
        num_classes: int,
        class_names: Optional[List[str]] = None,
    ):
        """Initialize evaluator.

        Args:
            strategy: Fusion strategy
            model: Trained model
            num_classes: Number of classes
            class_names: Optional class names
        """
        self.strategy = strategy
        self.model = model
        self.evaluation_service = EvaluationService(num_classes, class_names)

    def evaluate(
        self,
        data_loader: torch.utils.data.DataLoader,
        device: torch.device,
        threshold: float = 0.5,
    ) -> Dict[str, Any]:
        """Evaluate model on data loader.

        Args:
            data_loader: Data loader
            device: Device to evaluate on
            threshold: Classification threshold

        Returns:
            Evaluation metrics
        """
        self.model = self.model.to(device)
        self.model.eval()

        all_logits: List[torch.Tensor] = []
        all_labels: List[torch.Tensor] = []

        with torch.no_grad():
            for batch in data_loader:
                clip_features = batch["clip"].to(device, non_blocking=True)
                yolo_features = batch["yolo"].to(device, non_blocking=True)
                labels = batch["labels"].to(device, non_blocking=True)
                places_features = batch.get("places")
                if places_features is not None:
                    places_features = places_features.to(device, non_blocking=True)

                logits, _ = self.strategy.forward(self.model, clip_features, yolo_features, places_features=places_features)

                all_logits.append(logits.cpu())
                all_labels.append(labels.cpu())

        logits_np = torch.cat(all_logits, dim=0).numpy()
        labels_np = torch.cat(all_labels, dim=0).numpy()

        return self.evaluation_service.compute_metrics(logits_np, labels_np, threshold)

    def evaluate_k_fold(
        self,
        data_loaders: List[torch.utils.data.DataLoader],
        device: torch.device,
        threshold: float = 0.5,
    ) -> Dict[str, List[float]]:
        """Evaluate model across k-fold cross-validation.

        Args:
            data_loaders: List of k test data loaders
            device: Device to evaluate on
            threshold: Classification threshold

        Returns:
            Dictionary with lists of metrics per fold
        """
        metrics_per_fold = {
            "f1_macro": [],
            "f1_weighted": [],
            "recall_macro": [],
            "precision_macro": [],
            "auprc_macro": [],
            "auroc_macro": [],
        }

        for i, loader in enumerate(data_loaders):
            LOGGER.info("Evaluating fold %d...", i + 1)
            metrics = self.evaluate(loader, device, threshold)

            for key in metrics_per_fold:
                metrics_per_fold[key].append(metrics.get(key, float("nan")))

        # Compute mean and std
        result = {}
        for key, values in metrics_per_fold.items():
            valid_values = [v for v in values if not np.isnan(v)]
            if valid_values:
                result[f"{key}_mean"] = np.mean(valid_values)
                result[f"{key}_std"] = np.std(valid_values)
            else:
                result[f"{key}_mean"] = float("nan")
                result[f"{key}_std"] = float("nan")

        return result


def run_ablation_study(
    models: Dict[str, Tuple[FusionStrategy, torch.nn.Module]],
    test_loader: torch.utils.data.DataLoader,
    num_classes: int,
    class_names: Optional[List[str]] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, Dict[str, Any]]:
    """Convenience function to run ablation study.

    Args:
        models: Dict mapping model name to (strategy, model) tuple
        test_loader: Test data loader
        num_classes: Number of classes
        class_names: Optional class names
        device: Device to use

    Returns:
        Ablation study results
    """
    device = device or torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    ablation = AblationStudy(num_classes, class_names)
    evaluation_service = EvaluationService(num_classes, class_names)

    return ablation.run_ablation(models, test_loader, evaluation_service, device)