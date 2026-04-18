"""Evaluation service for CIRI multimodal classification."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    accuracy_score,
    confusion_matrix,
    roc_auc_score,
)

LOGGER = logging.getLogger(__name__)


class EvaluationService:
    """Service for computing multi-label classification metrics."""

    def __init__(self, num_classes: int, class_names: Optional[List[str]] = None):
        """Initialize evaluation service.

        Args:
            num_classes: Number of output classes
            class_names: Optional list of class names for labeling
        """
        self.num_classes = num_classes
        self.class_names = class_names or [f"class_{i}" for i in range(num_classes)]

    def compute_metrics(
        self,
        logits: np.ndarray,
        labels: np.ndarray,
        threshold: float = 0.5,
        masks: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Compute comprehensive multi-label metrics.

        Args:
            logits: Predicted logits (N, num_classes)
            labels: Ground truth labels (N, num_classes)
            threshold: Threshold for binary predictions
            masks: Optional mask matrix (N, num_classes) — 1 for known labels

        Returns:
            Dictionary of metrics
        """
        # Convert to binary predictions
        probs = 1.0 / (1.0 + np.exp(-logits))  # Sigmoid
        predictions = (probs >= threshold).astype(np.float32)

        # Overall metrics (mask-aware)
        accuracy = self._compute_accuracy(labels, predictions, masks)
        precision = self._compute_precision(labels, predictions, average="macro", masks=masks)
        recall = self._compute_recall(labels, predictions, average="macro", masks=masks)
        f1_macro = self._compute_f1(labels, predictions, average="macro", masks=masks)
        f1_weighted = self._compute_f1(labels, predictions, average="weighted", masks=masks)

        # Per-class metrics
        per_class_metrics = self._compute_per_class_metrics(labels, predictions, probs, masks)

        # AUPRC and AUROC (per-class)
        auprc_per_class, auroc_per_class = self._compute_auprc_auroc(labels, probs, masks)

        # Macro AUPRC and AUROC
        macro_auprc = np.mean([v for v in auprc_per_class.values() if not np.isnan(v)])
        macro_auroc = np.mean([v for v in auroc_per_class.values() if not np.isnan(v)])

        # Confusion matrix (flattened for multi-label)
        flat_labels = labels.flatten()
        flat_preds = predictions.flatten()
        conf_matrix = confusion_matrix(flat_labels, flat_preds, normalize="true")

        return {
            "accuracy": accuracy,
            "precision_macro": precision,
            "recall_macro": recall,
            "f1_macro": f1_macro,
            "f1_weighted": f1_weighted,
            "auprc_macro": macro_auprc,
            "auroc_macro": macro_auroc,
            "per_class": per_class_metrics,
            "auprc_per_class": dict(auprc_per_class),
            "auroc_per_class": dict(auroc_per_class),
            "confusion_matrix": conf_matrix,
            "threshold": threshold,
        }

    def _compute_accuracy(
        self,
        labels: np.ndarray,
        predictions: np.ndarray,
        masks: Optional[np.ndarray] = None,
    ) -> float:
        """Compute overall accuracy (only on known labels if masks provided)."""
        if masks is not None:
            mask_bool = masks.astype(bool)
            correct = ((labels == predictions) & mask_bool).sum()
            total = mask_bool.sum()
        else:
            correct = (labels == predictions).sum()
            total = labels.size
        return float(correct / total) if total > 0 else float("nan")

    def _compute_precision(
        self,
        labels: np.ndarray,
        predictions: np.ndarray,
        average: str = "macro",
        masks: Optional[np.ndarray] = None,
    ) -> float:
        """Compute precision (per-class with masking if masks provided)."""
        if masks is not None:
            per_class = []
            for c in range(labels.shape[1]):
                m = masks[:, c].astype(bool)
                if m.sum() == 0:
                    continue
                per_class.append(precision_score(labels[m, c], predictions[m, c], zero_division=0))
            return float(np.mean(per_class)) if per_class else 0.0
        return float(precision_score(labels, predictions, average=average, zero_division=0))

    def _compute_recall(
        self,
        labels: np.ndarray,
        predictions: np.ndarray,
        average: str = "macro",
        masks: Optional[np.ndarray] = None,
    ) -> float:
        """Compute recall (per-class with masking if masks provided)."""
        if masks is not None:
            per_class = []
            for c in range(labels.shape[1]):
                m = masks[:, c].astype(bool)
                if m.sum() == 0:
                    continue
                per_class.append(recall_score(labels[m, c], predictions[m, c], zero_division=0))
            return float(np.mean(per_class)) if per_class else 0.0
        return float(recall_score(labels, predictions, average=average, zero_division=0))

    def _compute_f1(
        self,
        labels: np.ndarray,
        predictions: np.ndarray,
        average: str = "macro",
        masks: Optional[np.ndarray] = None,
    ) -> float:
        """Compute F1 score (per-class with masking if masks provided)."""
        if masks is not None:
            per_class = []
            for c in range(labels.shape[1]):
                m = masks[:, c].astype(bool)
                if m.sum() == 0:
                    continue
                per_class.append(f1_score(labels[m, c], predictions[m, c], zero_division=0))
            return float(np.mean(per_class)) if per_class else 0.0
        return float(f1_score(labels, predictions, average=average, zero_division=0))

    def _compute_per_class_metrics(
        self,
        labels: np.ndarray,
        predictions: np.ndarray,
        probs: np.ndarray,
        masks: Optional[np.ndarray] = None,
    ) -> Dict[str, Dict[str, float]]:
        """Compute per-class metrics (filtered by mask if provided)."""
        metrics = {}

        for i, name in enumerate(self.class_names):
            if masks is not None:
                m = masks[:, i].astype(bool)
                y_true = labels[m, i]
                y_pred = predictions[m, i]
            else:
                y_true = labels[:, i]
                y_pred = predictions[:, i]

            # Skip classes with no positive samples
            if y_true.sum() == 0:
                metrics[name] = {
                    "precision": float("nan"),
                    "recall": float("nan"),
                    "f1": float("nan"),
                    "support": int(y_true.sum()),
                }
                continue

            precision = precision_score(y_true, y_pred, zero_division=0)
            recall = recall_score(y_true, y_pred, zero_division=0)
            f1 = f1_score(y_true, y_pred, zero_division=0)

            metrics[name] = {
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "support": int(y_true.sum()),
            }

        return metrics

    def _compute_auprc_auroc(
        self,
        labels: np.ndarray,
        probs: np.ndarray,
        masks: Optional[np.ndarray] = None,
    ) -> Tuple[Dict[str, float], Dict[str, float]]:
        """Compute per-class AUPRC and AUROC."""
        auprc = {}
        auroc = {}

        for i, name in enumerate(self.class_names):
            if masks is not None:
                m = masks[:, i].astype(bool)
                y_true = labels[m, i]
                y_prob = probs[m, i]
            else:
                y_true = labels[:, i]
                y_prob = probs[:, i]

            # Check if we have both positive and negative samples
            if len(np.unique(y_true)) < 2:
                auprc[name] = float("nan")
                auroc[name] = float("nan")
                continue

            try:
                auprc[name] = float(average_precision_score(y_true, y_prob))
                auroc[name] = float(roc_auc_score(y_true, y_prob))
            except ValueError:
                auprc[name] = float("nan")
                auroc[name] = float("nan")

        return auprc, auroc

    def compute_confusion_matrix(
        self,
        labels: np.ndarray,
        predictions: np.ndarray,
    ) -> np.ndarray:
        """Compute confusion matrix."""
        return confusion_matrix(labels.flatten(), predictions.flatten())

    def compute_per_class_confusion(
        self,
        labels: np.ndarray,
        predictions: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        """Compute per-class confusion matrices."""
        matrices = {}

        for i, name in enumerate(self.class_names):
            y_true = labels[:, i].astype(int)
            y_pred = predictions[:, i].astype(int)
            matrices[name] = confusion_matrix(y_true, y_pred)

        return matrices

    def optimize_thresholds(
        self,
        logits: np.ndarray,
        labels: np.ndarray,
        masks: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """Find the optimal threshold per class that maximizes F1.

        Args:
            logits: Predicted logits (N, num_classes)
            labels: Ground truth labels (N, num_classes)
            masks: Optional mask matrix (N, num_classes)

        Returns:
            Tuple of (optimal thresholds array, per-class best F1 dict)
        """
        probs = 1.0 / (1.0 + np.exp(-logits))
        thresholds = np.arange(0.1, 0.9, 0.05)
        optimal = np.full(self.num_classes, 0.5)
        best_f1s = {}

        for i, name in enumerate(self.class_names):
            if masks is not None:
                m = masks[:, i].astype(bool)
                y_true = labels[m, i]
                y_prob = probs[m, i]
            else:
                y_true = labels[:, i]
                y_prob = probs[:, i]

            if y_true.sum() == 0:
                best_f1s[name] = 0.0
                continue

            best_f1 = 0.0
            for t in thresholds:
                y_pred = (y_prob >= t).astype(np.float32)
                f1 = f1_score(y_true, y_pred, zero_division=0)
                if f1 > best_f1:
                    best_f1 = f1
                    optimal[i] = t
            best_f1s[name] = best_f1

        return optimal, best_f1s

    def get_metric_summary(
        self,
        metrics: Dict[str, Any],
    ) -> str:
        """Generate a text summary of metrics."""
        lines = [
            "=" * 60,
            "MULTI-LABEL CLASSIFICATION METRICS",
            "=" * 60,
            f"Threshold: {metrics['threshold']:.3f}",
            "",
            "Overall Metrics:",
            f"  Accuracy:  {metrics['accuracy']:.4f}",
            f"  Precision (macro):  {metrics['precision_macro']:.4f}",
            f"  Recall (macro):  {metrics['recall_macro']:.4f}",
            f"  F1 (macro):  {metrics['f1_macro']:.4f}",
            f"  F1 (weighted):  {metrics['f1_weighted']:.4f}",
            f"  AUPRC (macro):  {metrics['auprc_macro']:.4f}",
            f"  AUROC (macro):  {metrics['auroc_macro']:.4f}",
            "",
            "Per-Class Metrics:",
        ]

        # Add per-class metrics
        for name, class_metrics in metrics["per_class"].items():
            if not np.isnan(class_metrics["f1"]):
                lines.append(
                    f"  {name:20s}: P={class_metrics['precision']:.3f} "
                    f"R={class_metrics['recall']:.3f} F1={class_metrics['f1']:.3f} "
                    f"(n={class_metrics['support']})"
                )

        lines.append("=" * 60)

        return "\n".join(lines)


def compute_metrics(
    logits: np.ndarray,
    labels: np.ndarray,
    num_classes: int,
    class_names: Optional[List[str]] = None,
    threshold: float = 0.5,
    masks: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Convenience function to compute metrics.

    Args:
        logits: Predicted logits (N, num_classes)
        labels: Ground truth labels (N, num_classes)
        num_classes: Number of classes
        class_names: Optional class names
        threshold: Classification threshold
        masks: Optional mask matrix (N, num_classes)

    Returns:
        Dictionary of metrics
    """
    service = EvaluationService(num_classes, class_names)
    return service.compute_metrics(logits, labels, threshold, masks=masks)