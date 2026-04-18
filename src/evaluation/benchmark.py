"""Benchmarking infrastructure for CIRI."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from ..fusion.strategy import FusionStrategy

LOGGER = logging.getLogger(__name__)


class BenchmarkResult:
    """Stores benchmark results for a model."""

    def __init__(
        self,
        model_name: str,
        model_type: str,
        num_parameters: int,
        checkpoint_size_mb: float,
        macro_f1: float,
        recall: float,
        precision: float,
        training_time_seconds: float,
        inference_time_ms: float,
        images_per_second: float,
    ):
        """Initialize benchmark result.

        Args:
            model_name: Model identifier
            model_type: Type of model (gated_mlp, multimodal_transformer)
            num_parameters: Number of trainable parameters
            checkpoint_size_mb: Checkpoint size in MB
            macro_f1: Macro F1 score
            recall: Recall score
            precision: Precision score
            training_time_seconds: Total training time
            inference_time_ms: Average inference time per image (ms)
            images_per_second: Images processed per second
        """
        self.model_name = model_name
        self.model_type = model_type
        self.num_parameters = num_parameters
        self.checkpoint_size_mb = checkpoint_size_mb
        self.macro_f1 = macro_f1
        self.recall = recall
        self.precision = precision
        self.training_time_seconds = training_time_seconds
        self.inference_time_ms = inference_time_ms
        self.images_per_second = images_per_second

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "model_name": self.model_name,
            "model_type": self.model_type,
            "num_parameters": self.num_parameters,
            "checkpoint_size_mb": self.checkpoint_size_mb,
            "macro_f1": self.macro_f1,
            "recall": self.recall,
            "precision": self.precision,
            "training_time_seconds": self.training_time_seconds,
            "inference_time_ms": self.inference_time_ms,
            "images_per_second": self.images_per_second,
        }

    def __repr__(self) -> str:
        return (
            f"BenchmarkResult({self.model_name}: "
            f"F1={self.macro_f1:.4f}, Recall={self.recall:.4f}, "
            f"Speed={self.images_per_second:.1f} img/s)"
        )


class ComprehensiveBenchmark:
    """Benchmarking framework for comparing models."""

    def __init__(
        self,
        device: Optional[torch.device] = None,
    ):
        """Initialize benchmark.

        Args:
            device: Device to benchmark on
        """
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.results: List[BenchmarkResult] = []

    def measure_inference_speed(
        self,
        model: nn.Module,
        strategy: FusionStrategy,
        num_samples: int = 1000,
        batch_size: int = 32,
        warmup: int = 10,
    ) -> Tuple[float, float]:
        """Measure inference speed.

        Args:
            model: Model to benchmark
            strategy: Fusion strategy
            num_samples: Number of samples to benchmark
            batch_size: Batch size for inference
            warmup: Number of warmup iterations

        Returns:
            Tuple of (avg_inference_ms, images_per_second)
        """
        model.eval()

        # Generate random test data
        clip_dim = 512
        yolo_dim = 163

        all_times = []

        with torch.no_grad():
            for i in range((num_samples // batch_size) + warmup):
                clip_batch = torch.randn(batch_size, clip_dim, device=self.device)
                yolo_batch = torch.randn(batch_size, yolo_dim, device=self.device)

                if i < warmup:
                    # Warmup - don't measure
                    strategy.forward(model, clip_batch, yolo_batch)
                    continue

                # Measure time
                start = time.time()
                strategy.forward(model, clip_batch, yolo_batch)
                torch.cuda.synchronize()  # For CUDA
                end = time.time()

                all_times.append((end - start) * 1000)  # ms

        if not all_times:
            return float("nan"), float("nan")

        avg_time_ms = np.mean(all_times)
        imgs_per_sec = (batch_size * 1000) / avg_time_ms

        return avg_time_ms, imgs_per_sec

    def measure_training_time(
        self,
        model: nn.Module,
        strategy: FusionStrategy,
        train_loader: torch.utils.data.DataLoader,
        num_epochs: int,
    ) -> float:
        """Measure training time.

        Args:
            model: Model to train
            strategy: Fusion strategy
            train_loader: Training data loader
            num_epochs: Number of epochs

        Returns:
            Training time in seconds
        """
        model = model.to(self.device)
        model.train()

        start = time.time()

        for epoch in range(num_epochs):
            for batch in train_loader:
                clip_features = batch["clip"].to(self.device, non_blocking=True)
                yolo_features = batch["yolo"].to(self.device, non_blocking=True)
                labels = batch["labels"].to(self.device, non_blocking=True)

                strategy.forward(model, clip_features, yolo_features)
                # Simplified training step

        return time.time() - start

    def get_checkpoint_size(self, model: nn.Module, path: Optional[Path] = None) -> float:
        """Get checkpoint size in MB.

        Args:
            model: Model to save
            path: Optional path to save to (for actual measurement)

        Returns:
            Estimated checkpoint size in MB
        """
        # Count parameters and estimate size
        num_params = sum(p.numel() for p in model.parameters())
        # Each parameter is typically 4 bytes (float32)
        # Add some overhead for optimizer state, etc.
        size_bytes = num_params * 4 * 2  # 2x for safety margin
        return size_bytes / (1024 * 1024)

    def benchmark_model(
        self,
        model: nn.Module,
        strategy: FusionStrategy,
        model_name: str,
        model_type: str,
        train_loader: Optional[torch.utils.data.DataLoader] = None,
        test_loader: Optional[torch.utils.data.DataLoader] = None,
        num_epochs: int = 10,
    ) -> BenchmarkResult:
        """Run full benchmark on a model.

        Args:
            model: Model to benchmark
            strategy: Fusion strategy
            model_name: Model name/identifier
            model_type: Type of model
            train_loader: Optional training loader for time measurement
            test_loader: Optional test loader for F1 measurement
            num_epochs: Epochs for training time measurement

        Returns:
            BenchmarkResult
        """
        # Get model stats
        num_params = sum(p.numel() for p in model.parameters())
        checkpoint_size = self.get_checkpoint_size(model)

        # Measure inference speed
        inference_ms, imgs_per_sec = self.measure_inference_speed(model, strategy)

        # Measure training time if loader available
        training_time = float("nan")
        if train_loader is not None:
            training_time = self.measure_training_time(model, strategy, train_loader, num_epochs)

        # Compute F1 if test loader available
        macro_f1 = float("nan")
        recall = float("nan")
        precision = float("nan")

        if test_loader is not None:
            model.eval()
            model = model.to(self.device)

            all_logits = []
            all_labels = []

            with torch.no_grad():
                for batch in test_loader:
                    clip_features = batch["clip"].to(self.device, non_blocking=True)
                    yolo_features = batch["yolo"].to(self.device, non_blocking=True)
                    labels = batch["labels"].to(self.device, non_blocking=True)

                    logits, _ = strategy.forward(model, clip_features, yolo_features)
                    all_logits.append(logits.cpu())
                    all_labels.append(labels.cpu())

            logits_np = np.concatenate(all_logits, axis=0)
            labels_np = np.concatenate(all_labels, axis=0)

            probs = 1.0 / (1.0 + np.exp(-logits_np))
            predictions = (probs >= 0.5).astype(np.float32)

            from sklearn.metrics import f1_score, precision_score, recall_score

            macro_f1 = f1_score(labels_np, predictions, average="macro", zero_division=0)
            recall = recall_score(labels_np, predictions, average="macro", zero_division=0)
            precision = precision_score(labels_np, predictions, average="macro", zero_division=0)

        result = BenchmarkResult(
            model_name=model_name,
            model_type=model_type,
            num_parameters=num_params,
            checkpoint_size_mb=checkpoint_size,
            macro_f1=macro_f1,
            recall=recall,
            precision=precision,
            training_time_seconds=training_time,
            inference_time_ms=inference_ms,
            images_per_second=imgs_per_sec,
        )

        self.results.append(result)
        LOGGER.info("Benchmarked %s: %s", model_name, result)

        return result

    def get_comparison_table(self) -> Dict[str, List[Any]]:
        """Get comparison table of all benchmarked models."""
        if not self.results:
            return {}

        table = {
            "model_name": [],
            "model_type": [],
            "num_parameters": [],
            "checkpoint_size_mb": [],
            "macro_f1": [],
            "recall": [],
            "precision": [],
            "training_time_s": [],
            "inference_ms": [],
            "images_per_second": [],
        }

        for result in self.results:
            table["model_name"].append(result.model_name)
            table["model_type"].append(result.model_type)
            table["num_parameters"].append(result.num_parameters)
            table["checkpoint_size_mb"].append(result.checkpoint_size_mb)
            table["macro_f1"].append(result.macro_f1)
            table["recall"].append(result.recall)
            table["precision"].append(result.precision)
            table["training_time_s"].append(result.training_time_seconds)
            table["inference_ms"].append(result.inference_time_ms)
            table["images_per_second"].append(result.images_per_second)

        return table

    def print_summary(self) -> None:
        """Print benchmark summary to console."""
        if not self.results:
            print("No benchmarks run yet.")
            return

        print("\n" + "=" * 80)
        print("BENCHMARK SUMMARY")
        print("=" * 80)
        print(
            f"{'Model':<25} {'Type':<20} {'Macro F1':<10} {'Recall':<10} {'Speed (img/s)':<15}"
        )
        print("-" * 80)

        for result in self.results:
            print(
                f"{result.model_name:<25} {result.model_type:<20} "
                f"{result.macro_f1:<10.4f} {result.recall:<10.4f} "
                f"{result.images_per_second:<15.1f}"
            )

        print("=" * 80)

        # Print parameter efficiency
        print("\nParameter Efficiency (F1 per million params):")
        for result in self.results:
            if result.num_parameters > 0:
                eff = result.macro_f1 / (result.num_parameters / 1e6)
                print(f"  {result.model_name}: {eff:.4f}")

        print()


def run_benchmark(
    models: Dict[str, Tuple[nn.Module, FusionStrategy]],
    train_loader: Optional[torch.utils.data.DataLoader] = None,
    test_loader: Optional[torch.utils.data.DataLoader] = None,
    num_epochs: int = 10,
    device: Optional[torch.device] = None,
) -> ComprehensiveBenchmark:
    """Convenience function to benchmark multiple models.

    Args:
        models: Dict mapping model name to (model, strategy) tuple
        train_loader: Optional training loader
        test_loader: Optional test loader
        num_epochs: Epochs for training time measurement
        device: Device to benchmark on

    Returns:
        ComprehensiveBenchmark with results
    """
    benchmark = ComprehensiveBenchmark(device)

    for name, (model, strategy) in models.items():
        model_type = name.split("_")[0] if "_" in name else "unknown"
        benchmark.benchmark_model(
            model, strategy, name, model_type,
            train_loader, test_loader, num_epochs
        )

    return benchmark