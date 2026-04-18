#!/usr/bin/env python3
"""CIRI CLI entry point for multimodal incident classification."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from dotenv import load_dotenv

from src.core.config import Config, load_config
from src.pipeline.data_preparation import load_dataset, get_dataset_statistics
from src.pipeline.model_training import train_model, run_full_pipeline
from src.pipeline.clip_extraction import extract_clip_embeddings
from src.evaluation.evaluator import run_ablation_study
from src.evaluation.report import ReportGenerator
from src.evaluation.benchmark import run_benchmark

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="CIRI: Classification of Incident-Related Imagery",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train a model
  python main.py --mode train --config configs/default.yaml

  # Run ablation study
  python main.py --mode ablation --config configs/ablation.yaml

  # Evaluate a trained model
  python main.py --mode evaluate --model_path runs/gated_mlp/best.pt

  # Extract CLIP embeddings from images
  python main.py --mode extract --config configs/default.yaml

  # Extract with a specific checkpoint and limit
  python main.py --mode extract --clip-model-path Xander/models/incidents_clip.pt --data-limit 10000

  # Generate report
  python main.py --mode report --model_path runs/gated_mlp/best.pt --output_dir runs/reports/
        """,
    )

    parser.add_argument(
        "--mode",
        type=str,
        default="train",
        choices=["train", "evaluate", "ablation", "report", "benchmark", "data", "extract"],
        help="Operation mode",
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to YAML configuration file",
    )

    parser.add_argument(
        "--model-path",
        type=Path,
        help="Path to trained model checkpoint",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs"),
        help="Output directory for results",
    )

    parser.add_argument(
        "--data-limit",
        type=int,
        default=None,
        help="Limit number of samples for testing",
    )

    parser.add_argument(
        "--n-folds",
        type=int,
        default=5,
        help="Number of k-fold splits",
    )

    parser.add_argument(
        "--fold",
        type=int,
        default=None,
        help="Specific fold to train/evaluate",
    )

    parser.add_argument(
        "--image-dir",
        type=Path,
        default=None,
        help="Image directory for CLIP extraction (overrides ECCV_TRAIN_IMAGES_DIR)",
    )

    parser.add_argument(
        "--clip-model-path",
        type=Path,
        default=None,
        help="Path to CLIP checkpoint (e.g. Xander/models/incidents_clip.pt)",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Batch size override (for extraction mode)",
    )

    parser.add_argument(
        "--shard-size",
        type=int,
        default=10000,
        help="Number of embeddings per shard file (extract mode)",
    )

    parser.add_argument(
        "--no-cache-clip",
        action="store_true",
        default=False,
        help="Force recompute CLIP embeddings even if cached files exist",
    )

    parser.add_argument(
        "--no-cache-yolo",
        action="store_true",
        default=False,
        help="Force recompute YOLO detections even if cached files exist",
    )

    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level",
    )

    return parser.parse_args()


def mode_train(args: argparse.Namespace) -> None:
    """Train mode: Train a fusion model."""
    LOGGER.info("Training mode")

    config = load_config(args.config)

    model_type = config.get("fusion.model_type", "gated_mlp")

    results = run_full_pipeline(
        config=config,
        model_type=model_type,
        n_folds=args.n_folds,
        ablation=False,
        data_limit=args.data_limit,
        output_dir=args.output_dir,
        cache_clip=not args.no_cache_clip,
        cache_yolo=not args.no_cache_yolo,
    )

    LOGGER.info("Training completed!")
    LOGGER.info("Mean score: %.4f (+/- %.4f)", results["mean_score"], results["std_score"])


def mode_evaluate(args: argparse.Namespace) -> None:
    """Evaluate mode: Load and evaluate a trained model."""
    LOGGER.info("Evaluation mode")

    if not args.model_path or not args.model_path.exists():
        raise FileNotFoundError(f"Model not found: {args.model_path}")

    import torch
    from src.training.model_factory import ModelFactory
    from src.pipeline.model_training import create_fusion_strategy
    from src.evaluation.evaluator import ModelEvaluator
    from src.pipeline.data_preparation import load_dataset, create_dataset
    from src.data.dataset import MultimodalCollator
    from torch.utils.data import DataLoader

    config = load_config(args.config)

    # Resolve data_limit: CLI flag takes precedence, then config num_samples
    data_limit = args.data_limit
    if data_limit is None:
        cfg_num_samples = config.get("training.num_samples", 0)
        if cfg_num_samples and cfg_num_samples > 0:
            data_limit = cfg_num_samples

    model_type = config.get("fusion.model_type", "gated_mlp")
    clip_dim = config.get("fusion.clip_dim", 512)
    yolo_dim = config.get("fusion.yolo_dim", 163)
    num_classes = config.get("fusion.num_classes", 43)
    incident_labels = config.get("fusion.incident_labels", [])

    # Load checkpoint
    LOGGER.info("Loading checkpoint from %s", args.model_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.model_path, map_location=device, weights_only=False)

    # Recreate model and load weights
    factory = ModelFactory(config.to_dict())
    model = factory.create_model(model_type, clip_dim, yolo_dim, num_classes)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    # Create strategy and evaluator
    strategy = create_fusion_strategy(model_type, config)
    evaluator = ModelEvaluator(strategy, model, num_classes, incident_labels)

    # Load evaluation data
    clip_embeddings, yolo_vectors, labels, filenames, masks = load_dataset(
        config, incident_labels, data_limit,
        cache_clip=not args.no_cache_clip, cache_yolo=not args.no_cache_yolo,
    )

    eval_dataset = create_dataset(clip_embeddings, yolo_vectors, labels, filenames)
    collate_fn = MultimodalCollator(device=device)
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=config.get("training.batch_size", 64),
        shuffle=False,
        num_workers=config.get("training.num_workers", 4),
        collate_fn=collate_fn,
        pin_memory=True,
    )

    # Run evaluation
    threshold = config.get("metrics.threshold", 0.5)
    metrics = evaluator.evaluate(eval_loader, device, threshold)

    LOGGER.info("Evaluation results:")
    for key, value in metrics.items():
        if key not in ("logits", "labels") and not isinstance(value, (list, dict)):
            LOGGER.info("  %s: %.4f", key, value)


def mode_ablation(args: argparse.Namespace) -> None:
    """Ablation mode: Run ablation study."""
    LOGGER.info("Ablation mode")

    config = load_config(args.config)

    model_type = config.get("fusion.model_type", "gated_mlp")

    results = run_full_pipeline(
        config=config,
        model_type=model_type,
        n_folds=args.n_folds,
        ablation=True,
        data_limit=args.data_limit,
        output_dir=args.output_dir,
        cache_clip=not args.no_cache_clip,
        cache_yolo=not args.no_cache_yolo,
    )

    LOGGER.info("Ablation study completed!")
    LOGGER.info("Mean score: %.4f (+/- %.4f)", results["mean_score"], results["std_score"])

    if results.get("ablation_results"):
        LOGGER.info("\nAblation Results:")
        for name, metrics in results["ablation_results"].items():
            f1 = metrics.get("f1_macro", "N/A")
            LOGGER.info("  %s: F1=%.4f", name, f1)


def mode_report(args: argparse.Namespace) -> None:
    """Report mode: Generate evaluation report from a saved checkpoint."""
    import torch
    import numpy as np
    from src.pipeline.model_training import create_fusion_strategy
    from src.training.model_factory import ModelFactory
    from src.training.trainer import Trainer, FocalLossWithPosWeight
    from src.training.evaluation_service import EvaluationService
    from src.pipeline.model_training import compute_pos_weight
    from src.data.dataset import MultimodalIncidentDataset, MultimodalCollator
    from torch.utils.data import DataLoader

    LOGGER.info("Report generation mode")

    if not args.model_path or not args.model_path.exists():
        raise FileNotFoundError(f"Model not found: {args.model_path}")

    config = load_config(args.config)
    incident_labels = config.get("fusion.incident_labels", [])
    clip_dim = config.get("fusion.clip_dim", 512)
    yolo_dim = config.get("fusion.yolo_dim", 237)
    num_classes = config.get("fusion.num_classes", 43)
    places_dim = config.get("fusion.places_dim", 0)
    model_type = config.get("fusion.model_type", "gated_mlp")

    # Load data
    clip_emb, yolo_vec, labels, filenames, masks, places_vectors = load_dataset(
        config, incident_labels, data_limit=args.data_limit,
    )

    if not incident_labels:
        incident_labels = [f"class_{i}" for i in range(labels.shape[1])]

    # Use last 20% as validation (same as training default)
    split_ratio = config.get("training.train_split", 0.8)
    n_val = int(len(labels) * (1 - split_ratio))
    val_idx = np.arange(len(labels) - n_val, len(labels))

    val_places = places_vectors[val_idx] if places_vectors is not None else None
    val_dataset = MultimodalIncidentDataset(
        clip_emb[val_idx], yolo_vec[val_idx], labels[val_idx],
        mask=masks[val_idx], places_vectors=val_places,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config.get("training.batch_size", 1024),
        shuffle=False, collate_fn=MultimodalCollator(), num_workers=0,
    )

    # Load model and checkpoint
    factory = ModelFactory(config)
    model = factory.create_model(model_type, clip_dim, yolo_dim, num_classes, places_dim=places_dim)
    checkpoint = torch.load(args.model_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    strategy = create_fusion_strategy(model_type, config)
    pos_weight = compute_pos_weight(labels, masks=masks)

    trainer = Trainer(
        model=model, strategy=strategy,
        optimizer=torch.optim.AdamW(model.parameters(), lr=1e-4),
        loss_fn=FocalLossWithPosWeight(pos_weight=pos_weight),
        device=device, pos_weight=pos_weight,
    )

    # Evaluate
    eval_results = trainer.evaluate(val_loader, mode="val")
    eval_service = EvaluationService(num_classes, incident_labels)
    metrics = eval_service.compute_metrics(
        eval_results["logits"], eval_results["labels"],
        masks=eval_results["masks"],
    )
    _, best_f1s = eval_service.optimize_thresholds(
        eval_results["logits"], eval_results["labels"],
        masks=eval_results["masks"],
    )
    valid_f1s = [v for v in best_f1s.values() if v > 0]
    metrics["f1_opt_macro"] = np.mean(valid_f1s) if valid_f1s else 0.0
    metrics["per_class_f1_opt"] = best_f1s

    # Generate report
    report_gen = ReportGenerator(args.output_dir / "reports", incident_labels)
    report_gen.generate(
        model_name=args.model_path.stem,
        metrics=metrics,
    )

    LOGGER.info("Report generated at %s", args.output_dir / "reports")


def mode_benchmark(args: argparse.Namespace) -> None:
    """Benchmark mode: Run benchmarks on models."""
    LOGGER.info("Benchmark mode")

    import torch
    from src.training.model_factory import ModelFactory
    from src.pipeline.model_training import create_fusion_strategy
    from src.evaluation.benchmark import ComprehensiveBenchmark

    config = load_config(args.config)

    clip_dim = config.get("fusion.clip_dim", 512)
    yolo_dim = config.get("fusion.yolo_dim", 163)
    num_classes = config.get("fusion.num_classes", 43)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    factory = ModelFactory(config.to_dict())

    benchmark = ComprehensiveBenchmark(device)

    # Benchmark each available model type
    for model_type in ["gated_mlp", "multimodal_transformer"]:
        LOGGER.info("Benchmarking %s ...", model_type)
        try:
            model = factory.create_model(model_type, clip_dim, yolo_dim, num_classes)
            strategy = create_fusion_strategy(model_type, config)
            model.to(device)

            benchmark.benchmark_model(
                model=model,
                strategy=strategy,
                model_name=model_type,
                model_type=model_type,
            )
        except Exception as exc:
            LOGGER.warning("Could not benchmark %s: %s", model_type, exc)

    benchmark.print_summary()


def mode_extract(args: argparse.Namespace) -> None:
    """Extract mode: Extract CLIP embeddings from images."""
    LOGGER.info("CLIP embedding extraction mode")

    config = load_config(args.config)

    # Resolve image directory
    import os
    image_dir = args.image_dir
    if image_dir is None:
        image_dir = Path(config.get("data_paths.images", os.environ.get("ECCV_TRAIN_IMAGES_DIR", "")))
    if not image_dir or not image_dir.exists():
        raise FileNotFoundError(
            f"Image directory not found: {image_dir}\n"
            "Set ECCV_TRAIN_IMAGES_DIR in .env or pass --image-dir"
        )

    # Resolve output directory for embeddings
    output_dir = Path(config.get("data_paths.clip_embeddings", "data/clip_embeddings"))
    LOGGER.info("Images: %s", image_dir)
    LOGGER.info("Output: %s", output_dir)

    # Resolve CLIP model source
    clip_model_path = args.clip_model_path
    if clip_model_path is None:
        # Try Xander's trained checkpoint
        default_path = Path("Xander/models/incidents_clip.pt")
        if default_path.exists():
            clip_model_path = default_path

    clip_model_name = config.get("clip.model_name", os.environ.get("CLIP_MODEL_NAME", "ViT-B-32"))
    clip_pretrained = config.get("clip.pretrained", os.environ.get("CLIP_PRETRAINED", "laion2b_s34b_b79k"))

    batch_size = args.batch_size or config.get("training.batch_size", 128)
    num_workers = config.get("training.num_workers", 4)

    extract_clip_embeddings(
        image_dir=image_dir,
        output_dir=output_dir,
        model_path=clip_model_path,
        clip_model_name=clip_model_name,
        clip_pretrained=clip_pretrained,
        batch_size=batch_size,
        shard_size=args.shard_size,
        num_workers=num_workers,
        data_limit=args.data_limit,
    )

    LOGGER.info("CLIP extraction complete! Embeddings saved to %s", output_dir)


def mode_data(args: argparse.Namespace) -> None:
    """Data mode: Load and inspect dataset."""
    LOGGER.info("Data inspection mode")

    config = load_config(args.config)

    # Load dataset
    incident_labels = config.get("fusion.incident_labels", [])
    clip_embeddings, yolo_vectors, labels, filenames, masks, places_vectors = load_dataset(
        config, incident_labels, args.data_limit,
        cache_clip=not args.no_cache_clip, cache_yolo=not args.no_cache_yolo,
    )

    # Get and print statistics
    stats = get_dataset_statistics(clip_embeddings, yolo_vectors, labels, filenames)
    for key, value in stats.items():
        if key == "label_distribution":
            LOGGER.info("Label distribution:")
            for cls, count in value.items():
                LOGGER.info("  %s: %d", cls, count)
        elif key == "sample_filenames":
            continue
        else:
            LOGGER.info("%s: %s", key, value)


def main() -> None:
    """Main entry point."""
    load_dotenv()

    args = parse_args()

    # Set logging level
    logging.getLogger().setLevel(getattr(logging, args.log_level))

    # Wire num_samples from config as fallback when --data-limit is not provided
    if args.data_limit is None:
        config = load_config(args.config)
        cfg_num_samples = config.get("training.num_samples", 0)
        if cfg_num_samples and cfg_num_samples > 0:
            args.data_limit = cfg_num_samples
            LOGGER.info("Using num_samples=%d from config as data limit", cfg_num_samples)

    # Run mode
    mode_map = {
        "train": mode_train,
        "evaluate": mode_evaluate,
        "ablation": mode_ablation,
        "report": mode_report,
        "benchmark": mode_benchmark,
        "data": mode_data,
        "extract": mode_extract,
    }

    mode_func = mode_map.get(args.mode)
    if mode_func:
        mode_func(args)
    else:
        LOGGER.error("Unknown mode: %s", args.mode)
        sys.exit(1)


if __name__ == "__main__":
    main()