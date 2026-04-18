"""Model training pipeline for CIRI."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..core.config import Config
from ..data.dataset import MultimodalIncidentDataset, MultimodalCollator
from ..fusion.strategy import FusionStrategy
from ..fusion.gated_mlp import GatedMLPFusionStrategy
from ..fusion.multimodal_transformer import MultimodalTransformerFusionStrategy
from ..training.model_factory import ModelFactory
from ..training.trainer import Trainer, EarlyStopping, MultiLabelCELoss, BCELossWithPosWeight, FocalLossWithPosWeight
from ..training.evaluation_service import EvaluationService
from ..evaluation.evaluator import AblationStudy, ModelEvaluator
from ..evaluation.report import ReportGenerator
from ..evaluation.benchmark import ComprehensiveBenchmark

LOGGER = logging.getLogger(__name__)


def create_fusion_strategy(
    model_type: str,
    config: Config,
) -> FusionStrategy:
    """Create fusion strategy based on model type.

    Args:
        model_type: Type of model (gated_mlp, multimodal_transformer)
        config: Configuration object

    Returns:
        FusionStrategy instance
    """
    if model_type == "gated_mlp":
        return GatedMLPFusionStrategy(config.to_dict())
    elif model_type == "multimodal_transformer":
        return MultimodalTransformerFusionStrategy(config.to_dict())
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def compute_pos_weight(
    labels: np.ndarray,
    max_weight: float = 20.0,
    masks: Optional[np.ndarray] = None,
) -> torch.Tensor:
    """Compute per-class positive weights for imbalanced labels.

    Args:
        labels: Binary label matrix (N, num_classes)
        max_weight: Maximum weight value
        masks: Optional mask matrix (N, num_classes) — only count known labels

    Returns:
        Tensor of positive weights (num_classes,)
    """
    if masks is not None:
        pos_counts = (labels * masks).sum(axis=0)
        neg_counts = masks.sum(axis=0) - pos_counts
    else:
        pos_counts = labels.sum(axis=0)
        neg_counts = len(labels) - pos_counts

    weights = np.ones(len(labels[0]), dtype=np.float32)
    for i in range(len(labels[0])):
        if pos_counts[i] <= 0:
            weights[i] = max_weight
        else:
            weights[i] = min(neg_counts[i] / pos_counts[i], max_weight)

    return torch.tensor(weights, dtype=torch.float32)


def train_model(
    config: Config,
    model_type: str = "gated_mlp",
    fold_idx: Optional[int] = None,
    n_folds: int = 5,
    data_limit: Optional[int] = None,
    output_dir: Optional[Path] = None,
    cache_clip: bool = True,
    cache_yolo: bool = True,
) -> Dict[str, Any]:
    """Train a fusion model.

    Args:
        config: Configuration object
        model_type: Type of model to train
        fold_idx: Optional specific fold to train (for k-fold)
        n_folds: Total number of folds
        data_limit: Optional data limit for testing
        output_dir: Output directory for checkpoints
        cache_clip: Use cached CLIP embeddings when available
        cache_yolo: Use cached YOLO detections when available

    Returns:
        Training results dictionary
    """
    # Set random seed for reproducibility (Gap 4)
    seed = config.get("training.seed", 42)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Create output directory
    if output_dir is None:
        output_dir = Path("runs") / model_type
    output_dir.mkdir(parents=True, exist_ok=True)

    # Get model factory
    factory = ModelFactory(config.to_dict())

    # Get dimensions from config
    clip_dim = config.get("fusion.clip_dim", 512)
    yolo_dim = config.get("fusion.yolo_dim", 163)
    num_classes = config.get("fusion.num_classes", 43)
    places_dim = config.get("fusion.places_dim", 0)

    # Load incident labels
    incident_labels = config.get("fusion.incident_labels", [])

    if not incident_labels:
        # Try to infer from data
        from ..pipeline.data_preparation import load_dataset
        clip_embeddings, yolo_vectors, labels, filenames, masks, places_vectors = load_dataset(
            config, [], data_limit,
            cache_clip=cache_clip, cache_yolo=cache_yolo,
        )
        incident_labels = [f"class_{i}" for i in range(labels.shape[1])]

    # Create strategy
    strategy = create_fusion_strategy(model_type, config)

    # Build model
    model = factory.create_model(
        model_type=model_type,
        clip_dim=clip_dim,
        yolo_dim=yolo_dim,
        num_classes=num_classes,
        places_dim=places_dim,
    )

    # Training parameters
    batch_size = config.get("training.batch_size", 64)
    num_epochs = config.get("training.epochs", 50)
    lr = config.get("training.lr", 1e-4)
    weight_decay = config.get("training.weight_decay", 1e-4)
    early_stopping_patience = config.get("training.early_stopping_patience", 10)

    # Create optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # pos_weight and loss_fn will be created after data is loaded (Bug 6 fix)

    # If k-fold training, load data for this fold
    if fold_idx is not None:
        from ..pipeline.data_preparation import prepare_data_for_fold

        train_dataset, val_dataset = prepare_data_for_fold(
            config, fold_idx, n_folds, incident_labels, data_limit,
            cache_clip=cache_clip, cache_yolo=cache_yolo,
        )

        # Compute pos_weight from actual training labels (mask-aware)
        pos_weight = compute_pos_weight(train_dataset.labels, masks=train_dataset.mask)
        loss_fn = FocalLossWithPosWeight(pos_weight=pos_weight, gamma=2.0)

        # Initialize classifier bias to class priors for faster convergence
        if hasattr(model, 'init_classifier_bias'):
            model.init_classifier_bias(train_dataset.labels, train_dataset.mask)

        # Initialize trainer
        trainer = Trainer(
            model=model,
            strategy=strategy,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=device,
            pos_weight=pos_weight,
            grad_clip_norm=config.get("training.grad_clip_norm", 1.0),
        )

        # Create LR scheduler (Gap 3)
        scheduler_type = config.get("training.scheduler", None)
        scheduler = None
        if scheduler_type == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

        collate_fn = MultimodalCollator()

        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=config.get("training.num_workers", 4),
            collate_fn=collate_fn,
            pin_memory=True,
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=config.get("training.num_workers", 4),
            collate_fn=collate_fn,
            pin_memory=True,
        )

        # Early stopping on val_loss (tracks actual learning, not threshold-dependent)
        early_stopping = EarlyStopping(
            patience=early_stopping_patience,
            mode="min",
        )

        # Train
        history = trainer.fit(
            train_loader,
            val_loader,
            num_epochs,
            scheduler=scheduler,
            early_stopping=early_stopping,
            checkpoints_dir=output_dir / "checkpoints",
            best_metric_key="val_loss",
            best_metric_mode="min",
        )

        # Final evaluation to get comprehensive metrics
        eval_results = trainer.evaluate(val_loader, mode="val")
        eval_service = EvaluationService(num_classes, incident_labels)
        full_metrics = eval_service.compute_metrics(
            eval_results["logits"], eval_results["labels"],
            masks=eval_results["masks"],
        )
        _, best_f1s = eval_service.optimize_thresholds(
            eval_results["logits"], eval_results["labels"],
            masks=eval_results["masks"],
        )
        valid_f1s = [v for v in best_f1s.values() if v > 0]
        full_metrics["f1_opt_macro"] = np.mean(valid_f1s) if valid_f1s else 0.0
        full_metrics["per_class_f1_opt"] = best_f1s

        results = {
            "history": history["history"],
            "best_score": history["best_score"],
            "fold": fold_idx,
            "eval_metrics": full_metrics,
        }

    else:
        # Full dataset training
        from ..pipeline.data_preparation import load_dataset

        clip_embeddings, yolo_vectors, labels, filenames, masks, places_vectors = load_dataset(
            config, incident_labels, data_limit,
            cache_clip=cache_clip, cache_yolo=cache_yolo,
        )

        # Split train/val
        split_ratio = config.get("training.train_split", 0.8)
        n_train = int(len(labels) * split_ratio)

        indices = np.random.permutation(len(labels))
        train_idx, val_idx = indices[:n_train], indices[n_train:]

        train_places = places_vectors[train_idx] if places_vectors is not None else None
        val_places = places_vectors[val_idx] if places_vectors is not None else None

        train_dataset = MultimodalIncidentDataset(
            clip_embeddings[train_idx],
            yolo_vectors[train_idx],
            labels[train_idx],
            mask=masks[train_idx],
            places_vectors=train_places,
        )
        val_dataset = MultimodalIncidentDataset(
            clip_embeddings[val_idx],
            yolo_vectors[val_idx],
            labels[val_idx],
            mask=masks[val_idx],
            places_vectors=val_places,
        )

        # Compute pos_weight from actual training labels (mask-aware)
        pos_weight = compute_pos_weight(labels[train_idx], masks=masks[train_idx])
        loss_fn = FocalLossWithPosWeight(pos_weight=pos_weight, gamma=2.0)

        # Initialize classifier bias to class priors
        if hasattr(model, 'init_classifier_bias'):
            model.init_classifier_bias(labels[train_idx], masks[train_idx])

        # Initialize trainer
        trainer = Trainer(
            model=model,
            strategy=strategy,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=device,
            pos_weight=pos_weight,
            grad_clip_norm=config.get("training.grad_clip_norm", 1.0),
        )

        # Create LR scheduler (Gap 3)
        scheduler_type = config.get("training.scheduler", None)
        scheduler = None
        if scheduler_type == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

        collate_fn = MultimodalCollator()

        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=config.get("training.num_workers", 4),
            collate_fn=collate_fn,
            pin_memory=True,
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=config.get("training.num_workers", 4),
            collate_fn=collate_fn,
            pin_memory=True,
        )

        early_stopping = EarlyStopping(
            patience=early_stopping_patience,
            mode="min",
        )

        history = trainer.fit(
            train_loader,
            val_loader,
            num_epochs,
            scheduler=scheduler,
            early_stopping=early_stopping,
            checkpoints_dir=output_dir / "checkpoints",
            best_metric_key="val_loss",
            best_metric_mode="min",
        )

        # Final evaluation to get comprehensive metrics
        eval_results = trainer.evaluate(val_loader, mode="val")
        eval_service = EvaluationService(num_classes, incident_labels)
        full_metrics = eval_service.compute_metrics(
            eval_results["logits"], eval_results["labels"],
            masks=eval_results["masks"],
        )
        _, best_f1s = eval_service.optimize_thresholds(
            eval_results["logits"], eval_results["labels"],
            masks=eval_results["masks"],
        )
        valid_f1s = [v for v in best_f1s.values() if v > 0]
        full_metrics["f1_opt_macro"] = np.mean(valid_f1s) if valid_f1s else 0.0
        full_metrics["per_class_f1_opt"] = best_f1s

        results = {
            "history": history["history"],
            "best_score": history["best_score"],
            "fold": None,
            "eval_metrics": full_metrics,
        }

    # Save training history
    import json
    history_path = output_dir / "history.json"
    history_dict = {
        "history": results["history"],
        "best_score": results["best_score"],
        "model_type": model_type,
        "config": config.to_dict(),
    }
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history_dict, f, indent=2)

    LOGGER.info("Training completed. Best score: %s", results["best_score"])

    return results


def run_full_pipeline(
    config: Config,
    model_type: str = "gated_mlp",
    n_folds: int = 5,
    ablation: bool = False,
    data_limit: Optional[int] = None,
    output_dir: Optional[Path] = None,
    cache_clip: bool = True,
    cache_yolo: bool = True,
) -> Dict[str, Any]:
    """Run full training and evaluation pipeline.

    Args:
        config: Configuration object
        model_type: Type of model to train
        n_folds: Number of k-fold splits
        ablation: Whether to run ablation study
        data_limit: Optional data limit
        output_dir: Output directory
        cache_clip: Use cached CLIP embeddings when available
        cache_yolo: Use cached YOLO detections when available

    Returns:
        Pipeline results dictionary
    """
    if output_dir is None:
        output_dir = Path("runs") / model_type
    output_dir.mkdir(parents=True, exist_ok=True)

    # Get dimensions from config
    clip_dim = config.get("fusion.clip_dim", 512)
    yolo_dim = config.get("fusion.yolo_dim", 163)
    num_classes = config.get("fusion.num_classes", 43)
    incident_labels = config.get("fusion.incident_labels", [])

    if not incident_labels:
        incident_labels = [f"class_{i}" for i in range(num_classes)]

    results = {
        "model_type": model_type,
        "n_folds": n_folds,
        "fold_results": [],
        "ablation_results": {},
    }

    if ablation:
        # Run ablation study
        results["ablation_results"] = run_ablation_study(
            config, model_type, n_folds, data_limit, output_dir,
            cache_clip=cache_clip, cache_yolo=cache_yolo,
        )

    # Train with k-fold CV
    fold_metrics = []
    for fold in range(n_folds):
        LOGGER.info("=== Training fold %d/%d ===", fold + 1, n_folds)

        fold_result = train_model(
            config, model_type, fold, n_folds, data_limit, output_dir,
            cache_clip=cache_clip, cache_yolo=cache_yolo,
        )
        results["fold_results"].append(fold_result)

        fold_metrics.append(fold_result["best_score"])

    # Compute mean and std of fold scores
    results["mean_score"] = np.mean(fold_metrics)
    results["std_score"] = np.std(fold_metrics)

    # Generate report
    report_gen = ReportGenerator(output_dir / "reports", incident_labels)

    # Aggregate metrics across folds from eval_metrics
    metric_keys = [
        "accuracy", "precision_macro", "recall_macro",
        "f1_macro", "f1_weighted", "auprc_macro", "auroc_macro", "f1_opt_macro",
    ]
    fold_eval_metrics = [
        fr["eval_metrics"] for fr in results["fold_results"]
        if "eval_metrics" in fr
    ]

    aggregated_metrics = {
        "mean_f1_macro": results["mean_score"],
        "std_f1_macro": results["std_score"],
    }
    if fold_eval_metrics:
        for key in metric_keys:
            values = [m[key] for m in fold_eval_metrics if key in m]
            if values:
                aggregated_metrics[key] = float(np.mean(values))

        # Aggregate per-class metrics from last fold (representative)
        last_eval = fold_eval_metrics[-1]
        if "per_class" in last_eval:
            aggregated_metrics["per_class"] = last_eval["per_class"]

    report_gen.generate(
        model_name=f"{model_type}_kfold_{n_folds}",
        metrics=aggregated_metrics,
        ablation_results=results.get("ablation_results", {}),
        training_history=results["fold_results"][0].get("history", []) if results["fold_results"] else None,
    )

    # Save per-fold metrics for visualization
    if fold_eval_metrics:
        import json as _json
        scalar_keys = ["accuracy", "f1_macro", "f1_opt_macro", "auroc_macro", "auprc_macro",
                       "precision_macro", "recall_macro", "f1_weighted"]
        per_fold_data = {
            "folds": [
                {"fold": i, **{k: float(m[k]) for k in scalar_keys if k in m}}
                for i, m in enumerate(fold_eval_metrics)
            ],
            "mean": {k: float(aggregated_metrics[k]) for k in scalar_keys if k in aggregated_metrics},
        }
        per_fold_path = output_dir / "reports" / "kfold_per_fold.json"
        per_fold_path.parent.mkdir(parents=True, exist_ok=True)
        with open(per_fold_path, "w") as f:
            _json.dump(per_fold_data, f, indent=2)
        LOGGER.info("Saved per-fold metrics to %s", per_fold_path)

    LOGGER.info("Pipeline completed. Results saved to %s", output_dir)

    return results


def run_ablation_study(
    config: Config,
    model_type: str,
    n_folds: int,
    data_limit: Optional[int],
    output_dir: Path,
    cache_clip: bool = True,
    cache_yolo: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """Run ablation study comparing different model configurations.

    Args:
        config: Configuration object
        model_type: Base model type
        n_folds: Number of folds
        data_limit: Data limit
        output_dir: Output directory
        cache_clip: Use cached CLIP embeddings when available
        cache_yolo: Use cached YOLO detections when available

    Returns:
        Ablation results dictionary
    """
    from ..pipeline.data_preparation import load_dataset, create_dataset, create_k_fold_splits

    incident_labels = config.get("fusion.incident_labels", [])
    if not incident_labels:
        incident_labels = [f"class_{i}" for i in range(config.get("fusion.num_classes", 43))]

    # Load data
    clip_embeddings, yolo_vectors, labels, filenames, masks, places_vectors = load_dataset(
        config, incident_labels, data_limit,
        cache_clip=cache_clip, cache_yolo=cache_yolo,
    )

    # Get fold indices
    folds = create_k_fold_splits(labels, n_folds)
    train_idx, val_idx = folds[0]  # Use first fold for simplicity

    # Create datasets
    train_dataset = create_dataset(clip_embeddings, yolo_vectors, labels, filenames, masks=masks,
                                   places_vectors=places_vectors, indices=train_idx)
    val_dataset = create_dataset(clip_embeddings, yolo_vectors, labels, filenames, masks=masks,
                                 places_vectors=places_vectors, indices=val_idx)

    batch_size = config.get("training.batch_size", 64)
    num_epochs = config.get("training.epochs", 50)
    lr = config.get("training.lr", 1e-4)
    weight_decay = config.get("training.weight_decay", 1e-4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    collate_fn = MultimodalCollator()

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    # Compute pos_weight from training labels (mask-aware)
    pos_weight = compute_pos_weight(labels[train_idx], masks=masks[train_idx])

    # Define models to compare
    models_to_compare: Dict[str, Tuple[FusionStrategy, nn.Module]] = {}

    # CLIP-only baseline
    clip_dim = config.get("fusion.clip_dim", 512)
    num_classes = config.get("fusion.num_classes", 43)
    places_dim = config.get("fusion.places_dim", 0)

    # Simple CLIP classifier
    clip_classifier = nn.Sequential(
        nn.Linear(clip_dim, 256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, num_classes),
    )

    class CLIPOnlyStrategy:
        def forward(self, model, clip_features, yolo_features, places_features=None):
            return model(clip_features), None

    models_to_compare["clip_only"] = (CLIPOnlyStrategy(), clip_classifier)

    # YOLO-only baseline
    yolo_dim = config.get("fusion.yolo_dim", 163)
    yolo_classifier = nn.Sequential(
        nn.Linear(yolo_dim, 256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, num_classes),
    )

    class YOLOOnlyStrategy:
        def forward(self, model, clip_features, yolo_features, places_features=None):
            return model(yolo_features), None

    models_to_compare["yolo_only"] = (YOLOOnlyStrategy(), yolo_classifier)

    # Places-only baseline (if places enabled)
    if places_dim > 0:
        places_classifier = nn.Sequential(
            nn.Linear(places_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

        class PlacesOnlyStrategy:
            def forward(self, model, clip_features, yolo_features, places_features=None):
                if places_features is None:
                    return torch.zeros(clip_features.shape[0], num_classes, device=clip_features.device), None
                return model(places_features), None

        models_to_compare["places_only"] = (PlacesOnlyStrategy(), places_classifier)

    # Fused model
    factory = ModelFactory(config.to_dict())
    fused_model = factory.create_model(model_type, clip_dim, yolo_dim, num_classes, places_dim=places_dim)
    fused_strategy = create_fusion_strategy(model_type, config)
    models_to_compare[f"fused_{model_type}"] = (fused_strategy, fused_model)

    # Train each ablation model before evaluation
    loss_fn = FocalLossWithPosWeight(pos_weight=pos_weight, gamma=2.0)
    for name, (strategy, model) in list(models_to_compare.items()):
        LOGGER.info("Training ablation model: %s", name)
        model = model.to(device)
        abl_optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        abl_trainer = Trainer(
            model=model,
            strategy=strategy,
            optimizer=abl_optimizer,
            loss_fn=loss_fn,
            device=device,
            pos_weight=pos_weight,
            grad_clip_norm=config.get("training.grad_clip_norm", 1.0),
        )
        abl_trainer.fit(
            train_loader,
            val_loader,
            num_epochs=num_epochs,
            checkpoints_dir=output_dir / "ablation" / name / "checkpoints",
            best_metric_key="val_loss",
            best_metric_mode="min",
        )
        # Update the model reference in models_to_compare after training
        models_to_compare[name] = (strategy, model)

    # Evaluate all models
    evaluation_service = EvaluationService(num_classes, incident_labels)
    ablation = AblationStudy(num_classes, incident_labels)

    return ablation.run_ablation(models_to_compare, val_loader, evaluation_service, device)