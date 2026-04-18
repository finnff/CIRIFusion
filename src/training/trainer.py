"""Training loop for CIRI multimodal classification."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler

from ..fusion.strategy import FusionStrategy

LOGGER = logging.getLogger(__name__)


class BCELossWithPosWeight(nn.Module):
    """Binary Cross-Entropy loss with per-class positive weights."""

    def __init__(
        self,
        pos_weight: Optional[torch.Tensor] = None,
        reduction: str = "mean",
    ):
        """Initialize loss.

        Args:
            pos_weight: Per-class positive weights (num_classes,)
            reduction: Reduction method ('mean', 'sum', 'none')
        """
        super().__init__()
        self.pos_weight = pos_weight
        self.reduction = reduction

    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            logits: Predicted logits (batch, num_classes)
            labels: Ground truth labels (batch, num_classes)
            mask: Optional binary mask (batch, num_classes) indicating known labels

        Returns:
            Loss scalar
        """
        loss = F.binary_cross_entropy_with_logits(
            logits,
            labels,
            pos_weight=self.pos_weight,
            reduction="none",
        )
        if mask is not None:
            loss = loss * mask
        if self.reduction == "mean":
            if mask is not None:
                return loss.sum() / mask.sum().clamp(min=1)
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


class FocalLossWithPosWeight(nn.Module):
    """Focal Loss for multi-label classification with extreme class imbalance.

    Focal loss downweights easy examples (confident correct predictions) and
    focuses training on hard examples. This is critical when 97.5% of labels
    are negative — standard BCE wastes most gradient on trivially correct negatives.

    Loss = -alpha * (1 - p_t)^gamma * log(p_t)
    where p_t = p if y=1, (1-p) if y=0.
    """

    def __init__(
        self,
        pos_weight: Optional[torch.Tensor] = None,
        gamma: float = 2.0,
        reduction: str = "mean",
    ):
        super().__init__()
        self.pos_weight = pos_weight
        self.gamma = gamma
        self.reduction = reduction

    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        mask: torch.Tensor = None,
    ) -> torch.Tensor:
        # Compute BCE element-wise (numerically stable via logits)
        bce = F.binary_cross_entropy_with_logits(
            logits, labels, reduction="none",
        )

        # Compute probabilities for focal modulation
        probs = torch.sigmoid(logits)
        p_t = probs * labels + (1 - probs) * (1 - labels)
        focal_weight = (1 - p_t) ** self.gamma

        # Apply per-class pos_weight (upweight positives)
        if self.pos_weight is not None:
            pw = self.pos_weight.to(logits.device)
            alpha = pw * labels + (1 - labels)
            loss = alpha * focal_weight * bce
        else:
            loss = focal_weight * bce

        if mask is not None:
            loss = loss * mask
        if self.reduction == "mean":
            if mask is not None:
                return loss.sum() / mask.sum().clamp(min=1)
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


class MultiLabelCELoss(nn.Module):
    """Multi-label Cross-Entropy loss with optional weighting."""

    def __init__(
        self,
        class_weights: Optional[torch.Tensor] = None,
        pos_weight: Optional[torch.Tensor] = None,
        reduction: str = "mean",
    ):
        """Initialize loss.

        Args:
            class_weights: Per-class weights (num_classes,)
            pos_weight: Per-class positive weights (num_classes,)
            reduction: Reduction method
        """
        super().__init__()
        self.class_weights = class_weights
        self.pos_weight = pos_weight
        self.reduction = reduction

    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            logits: Predicted logits (batch, num_classes)
            labels: Ground truth labels (batch, num_classes)
            mask: Optional binary mask (batch, num_classes) indicating known labels

        Returns:
            Loss scalar
        """
        # Binary cross entropy with logits
        loss = F.binary_cross_entropy_with_logits(
            logits,
            labels,
            pos_weight=self.pos_weight,
            reduction="none",
        )

        # Apply class weights if provided
        if self.class_weights is not None:
            loss = loss * self.class_weights.unsqueeze(0)

        # Apply mask if provided
        if mask is not None:
            loss = loss * mask

        if self.reduction == "mean":
            if mask is not None:
                return loss.sum() / mask.sum().clamp(min=1)
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


class EarlyStopping:
    """Early stopping utility."""

    def __init__(
        self,
        patience: int = 5,
        min_delta: float = 0.0,
        mode: str = "max",
    ):
        """Initialize early stopping.

        Args:
            patience: Number of epochs to wait before stopping
            min_delta: Minimum change to qualify as improvement
            mode: 'max' for maximizing metric, 'min' for minimizing
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode

        self.counter = 0
        self.best_score: Optional[float] = None
        self.should_stop = False

        if mode == "max":
            self._is_better = lambda a, b: a > b + min_delta
        else:
            self._is_better = lambda a, b: a < b - min_delta

    def __call__(self, score: float) -> bool:
        """Check if training should stop.

        Args:
            score: Current metric score

        Returns:
            True if training should stop
        """
        if self.best_score is None:
            self.best_score = score
            return False

        if self._is_better(score, self.best_score):
            self.best_score = score
            self.counter = 0
            return False

        self.counter += 1
        if self.counter >= self.patience:
            self.should_stop = True

        return self.should_stop


class Trainer:
    """Trainer for multimodal incident classification."""

    def __init__(
        self,
        model: nn.Module,
        strategy: FusionStrategy,
        optimizer: Optimizer,
        loss_fn: nn.Module,
        device: Optional[torch.device] = None,
        pos_weight: Optional[torch.Tensor] = None,
        grad_clip_norm: float = 1.0,
        use_amp: bool = True,
    ):
        """Initialize trainer.

        Args:
            model: Fusion model
            strategy: Fusion strategy
            optimizer: PyTorch optimizer
            loss_fn: Loss function
            device: Device to train on
            pos_weight: Per-class positive weights for loss
            grad_clip_norm: Gradient clipping norm (0 for no clipping)
            use_amp: Use automatic mixed precision
        """
        self.model = model
        self.strategy = strategy
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.grad_clip_norm = grad_clip_norm

        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.model.to(self.device)
        self.pos_weight = pos_weight

        # AMP scaler
        self.use_amp = use_amp and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        self.history: List[Dict[str, Any]] = []

    def train_epoch(
        self,
        train_loader: DataLoader,
        epoch: int,
    ) -> Dict[str, float]:
        """Train for one epoch.

        Args:
            train_loader: Training dataloader
            epoch: Current epoch number

        Returns:
            Dictionary of epoch statistics
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        for batch in train_loader:
            clip_features = batch["clip"].to(self.device, non_blocking=True)
            yolo_features = batch["yolo"].to(self.device, non_blocking=True)
            labels = batch["labels"].to(self.device, non_blocking=True)
            mask = batch.get("mask")
            if mask is not None:
                mask = mask.to(self.device, non_blocking=True)
            places_features = batch.get("places")
            if places_features is not None:
                places_features = places_features.to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)

            # Forward pass with AMP
            with torch.amp.autocast("cuda", enabled=self.use_amp):
                logits, _ = self.strategy.forward(self.model, clip_features, yolo_features, places_features=places_features)

                # Compute loss
                if self.pos_weight is not None:
                    self.loss_fn.pos_weight = self.pos_weight.to(self.device)
                loss = self.loss_fn(logits, labels, mask=mask)

            # Backward pass
            self.scaler.scale(loss).backward()

            # Gradient clipping
            if self.grad_clip_norm > 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.grad_clip_norm
                )

            # Optimizer step
            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_loss += loss.item()
            num_batches += 1

        avg_loss = total_loss / max(1, num_batches)

        return {
            "train_loss": avg_loss,
            "num_batches": num_batches,
        }

    def evaluate(
        self,
        data_loader: DataLoader,
        mode: str = "val",
    ) -> Dict[str, float]:
        """Evaluate model on a dataset.

        Args:
            data_loader: Data loader
            mode: Evaluation mode ('val' or 'test')

        Returns:
            Dictionary of evaluation metrics
        """
        self.model.eval()
        total_loss = 0.0
        all_logits: List[torch.Tensor] = []
        all_labels: List[torch.Tensor] = []
        all_masks: List[torch.Tensor] = []
        num_batches = 0

        with torch.no_grad():
            for batch in data_loader:
                clip_features = batch["clip"].to(self.device, non_blocking=True)
                yolo_features = batch["yolo"].to(self.device, non_blocking=True)
                labels = batch["labels"].to(self.device, non_blocking=True)
                mask = batch.get("mask")
                if mask is not None:
                    mask = mask.to(self.device, non_blocking=True)
                places_features = batch.get("places")
                if places_features is not None:
                    places_features = places_features.to(self.device, non_blocking=True)

                logits, _ = self.strategy.forward(self.model, clip_features, yolo_features, places_features=places_features)

                if self.pos_weight is not None:
                    self.loss_fn.pos_weight = self.pos_weight.to(self.device)
                loss = self.loss_fn(logits, labels, mask=mask)

                total_loss += loss.item()
                all_logits.append(logits.cpu())
                all_labels.append(labels.cpu())
                if mask is not None:
                    all_masks.append(mask.cpu())
                num_batches += 1

        avg_loss = total_loss / max(1, num_batches)

        # Concatenate all predictions
        logits_np = torch.cat(all_logits, dim=0).numpy()
        labels_np = torch.cat(all_labels, dim=0).numpy()
        masks_np = torch.cat(all_masks, dim=0).numpy() if all_masks else np.ones_like(labels_np)

        # Compute mask-aware F1 for early stopping
        probs = 1.0 / (1.0 + np.exp(-logits_np))
        preds = (probs >= 0.5).astype(np.float32)
        from sklearn.metrics import f1_score
        try:
            per_class_f1 = []
            for c in range(logits_np.shape[1]):
                col_mask = masks_np[:, c].astype(bool)
                if col_mask.sum() == 0:
                    continue
                per_class_f1.append(f1_score(
                    labels_np[col_mask, c], preds[col_mask, c], zero_division=0
                ))
            f1_macro = np.mean(per_class_f1) if per_class_f1 else 0.0
        except Exception:
            f1_macro = 0.0

        return {
            f"{mode}_loss": avg_loss,
            f"{mode}_f1_macro": f1_macro,
            "num_batches": num_batches,
            "logits": logits_np,
            "labels": labels_np,
            "masks": masks_np,
        }

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        num_epochs: int = 10,
        scheduler: Optional[_LRScheduler] = None,
        early_stopping: Optional[EarlyStopping] = None,
        checkpoints_dir: Optional[Path] = None,
        best_metric_key: str = "val_loss",
        best_metric_mode: str = "min",
    ) -> Dict[str, Any]:
        """Train the model.

        Args:
            train_loader: Training dataloader
            val_loader: Optional validation dataloader
            num_epochs: Number of epochs to train
            scheduler: Learning rate scheduler
            early_stopping: Early stopping callback
            checkpoints_dir: Directory to save checkpoints
            best_metric_key: Key to track for early stopping
            best_metric_mode: 'min' or 'max' for the metric

        Returns:
            Training history and best model state
        """
        best_score: Optional[float] = None

        for epoch in range(1, num_epochs + 1):
            # Train
            train_stats = self.train_epoch(train_loader, epoch)
            train_stats["epoch"] = epoch
            train_stats["lr"] = self.optimizer.param_groups[0]["lr"]

            # Evaluate
            if val_loader is not None:
                val_stats = self.evaluate(val_loader, mode="val")
                train_stats.update({
                    k: v for k, v in val_stats.items()
                    if k not in ["logits", "labels", "masks", "num_batches"]
                })
                score = val_stats.get(best_metric_key, float("inf"))

                if best_metric_mode == "max":
                    score = -score

                # Early stopping check
                if early_stopping is not None:
                    if early_stopping(score):
                        LOGGER.info("Early stopping at epoch %d", epoch)
                        break

                # Save best model
                if best_score is None or (best_metric_mode == "max" and score > best_score) or \
                   (best_metric_mode == "min" and score < best_score):
                    best_score = score
                    if checkpoints_dir:
                        checkpoints_dir.mkdir(parents=True, exist_ok=True)
                        torch.save({
                            "epoch": epoch,
                            "model_state_dict": self.model.state_dict(),
                            "optimizer_state_dict": self.optimizer.state_dict(),
                            "best_score": best_score,
                        }, checkpoints_dir / "best.pt")
                        LOGGER.info("Saved best checkpoint at epoch %d", epoch)
            else:
                score = train_stats["train_loss"]

            # Step LR scheduler
            if scheduler is not None:
                scheduler.step()

            self.history.append(train_stats)
            LOGGER.info(
                "Epoch %d | train_loss=%.4f | lr=%.6f",
                epoch,
                train_stats["train_loss"],
                train_stats["lr"],
            )
            if val_loader is not None:
                LOGGER.info(
                    "  | val_loss=%.4f",
                    train_stats.get("val_loss", float("nan"))
                )

        return {
            "history": self.history,
            "best_score": best_score,
        }

    def predict(
        self,
        data_loader: DataLoader,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate predictions.

        Args:
            data_loader: Data loader

        Returns:
            Tuple of (logits, probabilities)
        """
        self.model.eval()
        all_logits: List[torch.Tensor] = []

        with torch.no_grad():
            for batch in data_loader:
                clip_features = batch["clip"].to(self.device, non_blocking=True)
                yolo_features = batch["yolo"].to(self.device, non_blocking=True)
                places_features = batch.get("places")
                if places_features is not None:
                    places_features = places_features.to(self.device, non_blocking=True)

                logits, _ = self.strategy.forward(self.model, clip_features, yolo_features, places_features=places_features)
                all_logits.append(logits.cpu())

        logits_np = torch.cat(all_logits, dim=0).numpy()
        probs_np = 1.0 / (1.0 + np.exp(-logits_np))  # Sigmoid

        return logits_np, probs_np

    def predict_threshold(
        self,
        data_loader: DataLoader,
        threshold: float = 0.5,
    ) -> np.ndarray:
        """Generate binary predictions with threshold.

        Args:
            data_loader: Data loader
            threshold: Classification threshold

        Returns:
            Binary predictions (N, num_classes)
        """
        _, probs = self.predict(data_loader)
        return (probs >= threshold).astype(np.float32)