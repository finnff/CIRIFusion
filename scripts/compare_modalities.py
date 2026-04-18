#!/usr/bin/env python3
"""Compare CLIP-only, YOLO-only, and fused model performance."""

import sys
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, f1_score

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.config import load_config
from src.pipeline.data_preparation import load_dataset, create_k_fold_splits, create_dataset
from src.pipeline.model_training import compute_pos_weight
from src.training.model_factory import ModelFactory
from src.training.trainer import Trainer, FocalLossWithPosWeight, EarlyStopping
from src.training.evaluation_service import EvaluationService
from src.data.dataset import MultimodalCollator
from src.fusion.gated_mlp import GatedMLPFusionStrategy


class SingleModalityStrategy:
    """Strategy that feeds only one modality to the model."""
    def __init__(self, modality):
        self.modality = modality

    def forward(self, model, clip_features, yolo_features, places_features=None):
        if self.modality == "clip":
            x = clip_features
        elif self.modality == "yolo":
            x = yolo_features
        elif self.modality == "places":
            if places_features is None:
                return torch.zeros(clip_features.shape[0], model[-1].out_features, device=clip_features.device), None
            x = places_features
        else:
            x = clip_features
        return model(x), None


def train_and_evaluate(name, model, strategy, train_loader, val_loader,
                       pos_weight, device, num_epochs=30, labels_for_bias=None,
                       masks_for_bias=None, lr=0.0005):
    """Train a model and return evaluation results."""
    model = model.to(device)

    # Initialize bias to class priors if supported
    if hasattr(model, 'init_classifier_bias') and labels_for_bias is not None:
        model.init_classifier_bias(labels_for_bias, masks_for_bias)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0001)
    loss_fn = FocalLossWithPosWeight(pos_weight=pos_weight, gamma=2.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    early_stopping = EarlyStopping(patience=10, mode="min")

    trainer = Trainer(
        model=model, optimizer=optimizer, loss_fn=loss_fn,
        strategy=strategy, device=device, pos_weight=pos_weight,
    )

    print(f"\n  Training {name}...")
    trainer.fit(
        train_loader, val_loader, num_epochs=num_epochs,
        scheduler=scheduler, early_stopping=early_stopping,
        best_metric_key="val_loss", best_metric_mode="min",
    )

    # Evaluate
    results = trainer.evaluate(val_loader, mode="val")
    return results


def evaluate_results(name, results, incident_labels, num_classes):
    """Print evaluation metrics for a model."""
    logits = results["logits"]
    labels = results["labels"]
    masks = results["masks"]

    probs = 1.0 / (1.0 + np.exp(-logits))
    preds = (probs >= 0.5).astype(np.float32)
    mask_bool = masks.astype(bool)

    # AUROC
    aurocs = []
    for c in range(num_classes):
        m = masks[:, c].astype(bool)
        y_true = labels[m, c]
        if len(np.unique(y_true)) < 2:
            continue
        aurocs.append(roc_auc_score(y_true, probs[m, c]))
    mean_auroc = np.mean(aurocs) if aurocs else float("nan")

    # F1 at 0.5
    f1_05 = results["val_f1_macro"]

    # Optimized thresholds
    eval_service = EvaluationService(num_classes, incident_labels)
    _, best_f1s = eval_service.optimize_thresholds(logits, labels, masks=masks)
    valid_f1s = [v for v in best_f1s.values() if v > 0]
    f1_opt = np.mean(valid_f1s) if valid_f1s else 0.0

    print(f"\n  {name:25s} | AUROC={mean_auroc:.4f} | F1(t=0.5)={f1_05:.4f} | F1(opt)={f1_opt:.4f} | loss={results['val_loss']:.4f}")

    return {
        "name": name,
        "auroc": mean_auroc,
        "f1_05": f1_05,
        "f1_opt": f1_opt,
        "loss": results["val_loss"],
        "best_f1s": best_f1s,
    }


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--data-limit", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()

    config = load_config(args.config)
    incident_labels = config.get("fusion.incident_labels", [])
    clip_dim = config.get("fusion.clip_dim", 512)
    yolo_dim = config.get("fusion.yolo_dim", 237)
    num_classes = config.get("fusion.num_classes", 43)
    places_dim = config.get("fusion.places_dim", 0)
    lr = config.get("training.lr", 0.0005)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load data
    print("Loading data...")
    clip_emb, yolo_vec, labels, filenames, masks, places_vectors = load_dataset(
        config, incident_labels, data_limit=args.data_limit,
    )
    splits = create_k_fold_splits(labels, n_splits=5)
    train_idx, val_idx = splits[0]

    train_dataset = create_dataset(clip_emb, yolo_vec, labels, filenames, masks,
                                   places_vectors=places_vectors, indices=train_idx)
    val_dataset = create_dataset(clip_emb, yolo_vec, labels, filenames, masks,
                                 places_vectors=places_vectors, indices=val_idx)

    pos_weight = compute_pos_weight(labels[train_idx], masks=masks[train_idx])

    batch_size = config.get("training.batch_size", 1024)
    collator = MultimodalCollator()
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                               collate_fn=collator, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                             collate_fn=collator, num_workers=0, pin_memory=True)

    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")
    print("=" * 70)
    print("MODALITY COMPARISON")
    print("=" * 70)

    all_results = []

    # 1. CLIP-only
    clip_model = nn.Sequential(
        nn.Linear(clip_dim, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.3),
        nn.Linear(256, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.3),
        nn.Linear(128, num_classes),
    )
    clip_results = train_and_evaluate(
        "CLIP-only", clip_model, SingleModalityStrategy("clip"),
        train_loader, val_loader, pos_weight, device, args.epochs, lr=lr,
    )
    all_results.append(evaluate_results("CLIP-only", clip_results, incident_labels, num_classes))

    # 2. YOLO-only
    yolo_model = nn.Sequential(
        nn.Linear(yolo_dim, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.3),
        nn.Linear(256, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.3),
        nn.Linear(128, num_classes),
    )
    yolo_results = train_and_evaluate(
        "YOLO-only", yolo_model, SingleModalityStrategy("yolo"),
        train_loader, val_loader, pos_weight, device, args.epochs, lr=lr,
    )
    all_results.append(evaluate_results("YOLO-only", yolo_results, incident_labels, num_classes))

    # 3. Places-only (if places enabled)
    if places_dim > 0:
        places_model = nn.Sequential(
            nn.Linear(places_dim, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )
        places_results = train_and_evaluate(
            "Places-only", places_model, SingleModalityStrategy("places"),
            train_loader, val_loader, pos_weight, device, args.epochs, lr=lr,
        )
        all_results.append(evaluate_results("Places-only", places_results, incident_labels, num_classes))

    # 4. Fused (Gated MLP)
    factory = ModelFactory(config)
    fused_model = factory.create_model("gated_mlp", clip_dim, yolo_dim, num_classes, places_dim=places_dim)
    fused_strategy = GatedMLPFusionStrategy(config.to_dict())
    fused_results = train_and_evaluate(
        "Fused (Gated MLP)", fused_model, fused_strategy,
        train_loader, val_loader, pos_weight, device, args.epochs,
        labels_for_bias=labels[train_idx], masks_for_bias=masks[train_idx], lr=lr,
    )
    all_results.append(evaluate_results("Fused (Gated MLP)", fused_results, incident_labels, num_classes))

    # 5. Fused (Multimodal Transformer)
    from src.fusion.multimodal_transformer import MultimodalTransformerFusionStrategy
    transformer_model = factory.create_model("multimodal_transformer", clip_dim, yolo_dim, num_classes, places_dim=places_dim)
    transformer_strategy = MultimodalTransformerFusionStrategy(config.to_dict())
    transformer_results = train_and_evaluate(
        "Fused (Transformer)", transformer_model, transformer_strategy,
        train_loader, val_loader, pos_weight, device, args.epochs,
        labels_for_bias=labels[train_idx], masks_for_bias=masks[train_idx], lr=lr,
    )
    all_results.append(evaluate_results("Fused (Transformer)", transformer_results, incident_labels, num_classes))

    # Summary table
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"  {'Model':25s} {'AUROC':>8s} {'F1(t=0.5)':>10s} {'F1(opt)':>10s} {'Loss':>8s}")
    print("  " + "-" * 63)
    for r in all_results:
        print(f"  {r['name']:25s} {r['auroc']:8.4f} {r['f1_05']:10.4f} {r['f1_opt']:10.4f} {r['loss']:8.4f}")

    # Per-class comparison for top classes
    print(f"\n  Per-class F1 (optimized) — top 15 classes:")

    # Build per-class F1 lookup by model name
    model_f1s = {r["name"]: r["best_f1s"] for r in all_results}
    model_names = [r["name"] for r in all_results]

    # Short abbreviations for column headers
    short_names = {
        "CLIP-only": "CLIP",
        "YOLO-only": "YOLO",
        "Places-only": "Places",
        "Fused (Gated MLP)": "GatedMLP",
        "Fused (Transformer)": "Transf.",
    }
    col_w = 9  # column width

    header_abbrevs = [short_names.get(n, n[:col_w]) for n in model_names]
    print(f"  {'Class':25s} " + " ".join(f"{h:>{col_w}s}" for h in header_abbrevs) + f" {'Winner':>{col_w}s}")
    print("  " + "-" * (25 + (col_w + 1) * len(model_names) + col_w + 1))

    # Sort by best score across all models
    all_classes = set()
    for f1s in model_f1s.values():
        all_classes.update(f1s.keys())
    sorted_classes = sorted(all_classes, key=lambda k: max(f1s.get(k, 0) for f1s in model_f1s.values()), reverse=True)

    for cls in sorted_classes[:15]:
        scores = {n: model_f1s[n].get(cls, 0) for n in model_names}
        winner = max(scores, key=scores.get)
        winner_abbrev = short_names.get(winner, winner[:col_w])
        vals = " ".join(f"{scores[n]:{col_w}.3f}" for n in model_names)
        print(f"  {cls:25s} {vals} {winner_abbrev:>{col_w}s}")


if __name__ == "__main__":
    main()
