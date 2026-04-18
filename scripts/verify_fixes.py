#!/usr/bin/env python3
"""Verify that the label masking and pos_weight fixes work correctly.

Runs sanity checks on data distributions, pos_weight values, and a short
training run to confirm the model no longer predicts everything positive.
"""

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.config import load_config
from src.pipeline.data_preparation import load_dataset, create_k_fold_splits, create_dataset
from src.pipeline.model_training import compute_pos_weight, train_model


def verify_label_distributions(config, data_limit=None):
    """Check that masks are all-ones for annotated images and label ratios are correct."""
    print("=" * 60)
    print("STEP 1: Verify label/mask distributions")
    print("=" * 60)

    incident_labels = config.get("fusion.incident_labels",
                                  config.get("incident_labels", []))
    clip_emb, yolo_vec, labels, filenames, masks, _places = load_dataset(
        config, incident_labels=incident_labels, data_limit=data_limit,
    )

    n_samples, n_classes = labels.shape
    print(f"  Samples: {n_samples}, Classes: {n_classes}")

    # Check masks: every annotated image should have all-ones mask
    rows_all_ones = (masks.sum(axis=1) == n_classes).sum()
    rows_all_zeros = (masks.sum(axis=1) == 0).sum()
    rows_partial = n_samples - rows_all_ones - rows_all_zeros
    print(f"  Mask rows all-ones (annotated): {rows_all_ones}")
    print(f"  Mask rows all-zeros (no annotation): {rows_all_zeros}")
    print(f"  Mask rows partial (should be 0): {rows_partial}")
    assert rows_partial == 0, f"Found {rows_partial} partially-masked rows — fix didn't apply!"

    # Check label distribution for known (masked) entries
    known_mask = masks.astype(bool)
    total_known = known_mask.sum()
    total_pos = (labels * masks).sum()
    total_neg = total_known - total_pos
    pos_rate = total_pos / total_known if total_known > 0 else 0
    print(f"  Known label slots: {int(total_known)}")
    print(f"  Positives: {int(total_pos)} ({pos_rate:.4f})")
    print(f"  Negatives: {int(total_neg)} ({1-pos_rate:.4f})")
    assert total_neg > 0, "Still no negatives after fix!"
    assert pos_rate < 0.1, f"Positive rate {pos_rate:.4f} seems too high"

    # Per-class positive counts
    print(f"\n  Per-class positive counts (top-10 and bottom-5):")
    per_class_pos = (labels * masks).sum(axis=0)
    per_class_known = masks.sum(axis=0)
    incident_labels = config.get("fusion.incident_labels",
                                  config.get("incident_labels", []))
    if not incident_labels:
        incident_labels = [f"class_{i}" for i in range(n_classes)]

    rates = []
    for i in range(n_classes):
        rate = per_class_pos[i] / per_class_known[i] if per_class_known[i] > 0 else 0
        rates.append((incident_labels[i] if i < len(incident_labels) else f"class_{i}",
                       int(per_class_pos[i]), rate))
    rates.sort(key=lambda x: x[1], reverse=True)
    for name, count, rate in rates[:10]:
        print(f"    {name:25s}: {count:6d} positives ({rate:.4f})")
    print("    ...")
    for name, count, rate in rates[-5:]:
        print(f"    {name:25s}: {count:6d} positives ({rate:.4f})")

    print("\n  [PASS] Label distributions look correct\n")
    return labels, masks


def verify_pos_weight(labels, masks):
    """Check that pos_weight values are reasonable."""
    print("=" * 60)
    print("STEP 2: Verify pos_weight values")
    print("=" * 60)

    weights = compute_pos_weight(labels, masks=masks)
    w = weights.numpy()
    print(f"  Min weight: {w.min():.2f}")
    print(f"  Max weight: {w.max():.2f}")
    print(f"  Mean weight: {w.mean():.2f}")
    print(f"  Weights all 1.0? {np.allclose(w, 1.0)}")
    assert not np.allclose(w, 1.0), "Pos weights are all 1.0 — balancing is still disabled!"
    assert w.min() > 0, f"Min weight {w.min()} <= 0 — unexpected"
    print("\n  [PASS] Pos weights are properly computed\n")


def verify_training(config, data_limit=2000):
    """Run a short training and check predictions aren't all positive."""
    from src.pipeline.data_preparation import prepare_data_for_fold
    from src.pipeline.model_training import compute_pos_weight
    from src.training.trainer import Trainer, FocalLossWithPosWeight
    from src.training.evaluation_service import EvaluationService
    from src.training.model_factory import ModelFactory
    from src.data.dataset import MultimodalCollator
    from torch.utils.data import DataLoader

    num_epochs = 15

    print("=" * 60)
    print(f"STEP 3: Training run ({num_epochs} epochs, {data_limit} samples)")
    print("=" * 60)

    incident_labels = config.get("fusion.incident_labels",
                                  config.get("incident_labels", []))

    train_dataset, val_dataset = prepare_data_for_fold(
        config, fold_idx=0, n_folds=5,
        incident_labels=incident_labels,
        data_limit=data_limit,
    )

    pos_weight = compute_pos_weight(train_dataset.labels, masks=train_dataset.mask)
    loss_fn = FocalLossWithPosWeight(pos_weight=pos_weight, gamma=2.0)

    clip_dim = config.get("fusion.clip_dim", 512)
    yolo_dim = config.get("fusion.yolo_dim", 237)
    num_classes = config.get("fusion.num_classes", 43)
    places_dim = config.get("fusion.places_dim", 0)
    factory = ModelFactory(config)
    model = factory.create_model("gated_mlp", clip_dim, yolo_dim, num_classes, places_dim=places_dim)

    # Initialize classifier bias to class priors
    if hasattr(model, 'init_classifier_bias'):
        model.init_classifier_bias(train_dataset.labels, train_dataset.mask)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.0001)

    from src.fusion.gated_mlp import GatedMLPFusionStrategy
    strategy = GatedMLPFusionStrategy(config.to_dict())

    trainer = Trainer(
        model=model, optimizer=optimizer, loss_fn=loss_fn,
        strategy=strategy, device=device, pos_weight=pos_weight,
    )

    collator = MultimodalCollator()
    batch_size = config.get("training.batch_size", 1024)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                               collate_fn=collator, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                             collate_fn=collator, num_workers=0, pin_memory=True)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    from src.training.trainer import EarlyStopping
    early_stopping = EarlyStopping(patience=5, mode="max")

    trainer.fit(train_loader, val_loader, num_epochs=num_epochs, scheduler=scheduler,
                early_stopping=early_stopping,
                best_metric_key="val_f1_macro", best_metric_mode="max")

    # Evaluate final model
    val_results = trainer.evaluate(val_loader, mode="val")
    logits = val_results["logits"]
    labels = val_results["labels"]
    masks = val_results["masks"]

    probs = 1.0 / (1.0 + np.exp(-logits))
    preds = (probs >= 0.5).astype(np.float32)

    mask_bool = masks.astype(bool)
    pos_pred_rate = preds[mask_bool].mean()
    pos_label_rate = labels[mask_bool].mean()

    print(f"\n  --- Results with fixed threshold=0.5 ---")
    print(f"  Positive prediction rate: {pos_pred_rate:.4f}")
    print(f"  Positive label rate: {pos_label_rate:.4f}")
    print(f"  Mean probability: {probs.mean():.4f}")
    print(f"  Min probability: {probs.min():.4f}")
    print(f"  Max probability: {probs.max():.4f}")
    print(f"  Val F1 macro (threshold=0.5): {val_results['val_f1_macro']:.4f}")

    if pos_pred_rate > 0.5:
        print("  [WARN] Model still predicting >50% positive")
    else:
        print("  [PASS] Model is NOT predicting everything positive")

    # Per-class threshold optimization
    eval_service = EvaluationService(num_classes, incident_labels)
    optimal_thresholds, best_f1s = eval_service.optimize_thresholds(
        logits, labels, masks=masks
    )

    # Recompute with optimized thresholds
    opt_preds = np.zeros_like(probs)
    for c in range(num_classes):
        opt_preds[:, c] = (probs[:, c] >= optimal_thresholds[c]).astype(np.float32)

    from sklearn.metrics import f1_score as sk_f1
    per_class_f1_opt = []
    for c in range(num_classes):
        m = masks[:, c].astype(bool)
        if m.sum() == 0 or labels[m, c].sum() == 0:
            continue
        per_class_f1_opt.append(sk_f1(labels[m, c], opt_preds[m, c], zero_division=0))
    f1_macro_opt = np.mean(per_class_f1_opt) if per_class_f1_opt else 0.0

    print(f"\n  --- Results with per-class optimized thresholds ---")
    print(f"  F1 macro (optimized): {f1_macro_opt:.4f}")
    print(f"  Positive prediction rate: {opt_preds[mask_bool].mean():.4f}")

    # Show top classes
    sorted_f1s = sorted(best_f1s.items(), key=lambda x: x[1], reverse=True)
    print(f"\n  Top-10 classes by optimized F1:")
    for name, f1 in sorted_f1s[:10]:
        t = optimal_thresholds[incident_labels.index(name)] if name in incident_labels else 0.5
        print(f"    {name:25s}: F1={f1:.3f} (threshold={t:.2f})")

    # Compute AUROC
    try:
        from sklearn.metrics import roc_auc_score
        aurocs = []
        for c in range(logits.shape[1]):
            m = masks[:, c].astype(bool)
            y_true = labels[m, c]
            if len(np.unique(y_true)) < 2:
                continue
            aurocs.append(roc_auc_score(y_true, probs[m, c]))
        mean_auroc = np.mean(aurocs) if aurocs else float("nan")
        print(f"\n  Macro AUROC: {mean_auroc:.4f} ({len(aurocs)} classes with both pos+neg)")
        if mean_auroc > 0.5:
            print("  [PASS] AUROC > 0.5 (better than random)")
        else:
            print("  [WARN] AUROC <= 0.5")
    except Exception as e:
        print(f"  [WARN] Could not compute AUROC: {e}")


def main():
    parser = argparse.ArgumentParser(description="Verify label masking fixes")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--data-limit", type=int, default=2000,
                        help="Number of samples for quick verification")
    parser.add_argument("--skip-training", action="store_true",
                        help="Skip the training sanity check")
    args = parser.parse_args()

    config = load_config(args.config)

    # Step 1: Verify data distributions
    labels, masks = verify_label_distributions(config, data_limit=args.data_limit)

    # Step 2: Verify pos_weight
    verify_pos_weight(labels, masks)

    # Step 3: Short training run
    if not args.skip_training:
        verify_training(config, data_limit=args.data_limit)
    else:
        print("Skipping training verification (--skip-training)")

    print("\n" + "=" * 60)
    print("VERIFICATION COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
