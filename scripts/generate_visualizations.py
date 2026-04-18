#!/usr/bin/env python3
"""Generate publication-quality visualizations for CIRI evaluation results.

Usage:
    # Evaluate checkpoint and generate all plots
    python scripts/generate_visualizations.py --model-path runs/checkpoints/best.pt

    # Use full dataset (slow but accurate)
    python scripts/generate_visualizations.py --model-path runs/checkpoints/best.pt --no-limit

    # Only plot training curves from history (no model needed)
    python scripts/generate_visualizations.py --history-only
"""

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import seaborn as sns

from dotenv import load_dotenv
load_dotenv()

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.config import load_config

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
STYLE = {
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.3,
}
plt.rcParams.update(STYLE)
PALETTE = sns.color_palette("colorblind")


# ---------------------------------------------------------------------------
# 1. Training curves
# ---------------------------------------------------------------------------
def plot_training_curves(history_path: Path, output_dir: Path) -> Path:
    """Plot training/validation loss, F1, and learning rate."""
    with open(history_path) as f:
        data = json.load(f)
    history = data["history"]

    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    val_f1 = [h["val_f1_macro"] for h in history]
    lr = [h["lr"] for h in history]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # Loss
    ax = axes[0]
    ax.plot(epochs, train_loss, "-o", color=PALETTE[0], markersize=3, label="Train loss")
    ax.plot(epochs, val_loss, "-s", color=PALETTE[1], markersize=3, label="Val loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Focal Loss")
    ax.set_title("Training & Validation Loss")
    ax.legend()
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))

    # F1
    ax = axes[1]
    ax.plot(epochs, val_f1, "-^", color=PALETTE[2], markersize=4)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Macro F1 (t=0.5)")
    ax.set_title("Validation F1 Score")
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))

    # LR
    ax = axes[2]
    ax.plot(epochs, lr, "-", color=PALETTE[3], linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Learning Rate")
    ax.set_title("Cosine Annealing Schedule")
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    ax.ticklabel_format(axis="y", style="scientific", scilimits=(0, 0))

    fig.suptitle("Gated MLP Fusion — Training Dynamics", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    out = output_dir / "training_curves.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  Saved {out}")
    return out


# ---------------------------------------------------------------------------
# 2. Modality comparison
# ---------------------------------------------------------------------------
def plot_modality_comparison(output_dir: Path) -> Path:
    """Grouped bar chart comparing modality results from README data."""
    models = ["CLIP-only", "YOLO-only", "Places-only", "Gated MLP\n(3-way)", "Transformer\n(3-way)"]
    auroc = [0.9207, 0.7234, 0.6082, 0.9286, 0.9205]
    f1_opt = [0.5268, 0.1842, 0.1001, 0.5520, 0.5477]
    f1_05 = [0.3497, 0.1451, 0.0875, 0.3642, 0.3673]

    x = np.arange(len(models))
    w = 0.25

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - w, auroc, w, label="AUROC", color=PALETTE[0], alpha=0.85)
    ax.bar(x, f1_opt, w, label="F1 (optimized)", color=PALETTE[2], alpha=0.85)
    ax.bar(x + w, f1_05, w, label="F1 (t=0.5)", color=PALETTE[4], alpha=0.75)

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=10)
    ax.set_ylabel("Score")
    ax.set_title("Modality Comparison — AUROC & F1 Scores", fontweight="bold")
    ax.legend(loc="upper right")
    ax.set_ylim(0, 1.05)

    for i, (a, f) in enumerate(zip(auroc, f1_opt)):
        ax.text(i - w, a + 0.015, f"{a:.3f}", ha="center", fontsize=8)
        ax.text(i, f + 0.015, f"{f:.3f}", ha="center", fontsize=8)

    fig.tight_layout()
    out = output_dir / "modality_comparison.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  Saved {out}")
    return out


# ---------------------------------------------------------------------------
# 3. Architecture diagram (NEW)
# ---------------------------------------------------------------------------
def plot_architecture_diagram(output_dir: Path) -> Path:
    """Programmatic architecture diagram of the Gated MLP fusion pipeline."""
    fig, ax = plt.subplots(figsize=(16, 7))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 7)
    ax.axis("off")

    colors = {
        "clip": "#4A90D9",
        "yolo": "#5BA85B",
        "places": "#E8913A",
        "fusion": "#8B5CF6",
        "output": "#DC2626",
        "bg": "#F8F9FA",
    }

    def draw_box(x, y, w, h, text, color, fontsize=9, bold=False):
        box = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.15",
            facecolor=color, edgecolor="black", linewidth=1.2, alpha=0.85,
        )
        ax.add_patch(box)
        weight = "bold" if bold else "normal"
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fontsize, fontweight=weight, color="white" if color not in ("#F8F9FA",) else "black")

    def draw_arrow(x1, y1, x2, y2, color="black"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.5))

    # Column 1: Feature Extraction
    ax.text(1.3, 6.5, "Feature Extraction", ha="center", fontsize=12, fontweight="bold")
    draw_box(0.2, 5.2, 2.2, 0.9, "CLIP ViT-B/32\n(512-d)", colors["clip"], bold=True)
    draw_box(0.2, 3.2, 2.2, 0.9, "YOLOv8m\n(237-d)", colors["yolo"], bold=True)
    draw_box(0.2, 1.2, 2.2, 0.9, "Places365\n(49-d)", colors["places"], bold=True)

    # Column 2: Projection + Gating
    ax.text(5.0, 6.5, "Projection + Gating", ha="center", fontsize=12, fontweight="bold")
    draw_box(3.8, 5.2, 2.4, 0.9, "Linear(512)\nLayerNorm + GELU", colors["clip"])
    draw_box(3.8, 3.2, 2.4, 0.9, "Linear(512)\nLayerNorm + GELU", colors["yolo"])
    draw_box(3.8, 1.2, 2.4, 0.9, "Linear(512)\nLayerNorm + GELU", colors["places"])

    # Gate symbols
    for y_pos in [5.2, 3.2, 1.2]:
        gate_x, gate_y = 6.6, y_pos + 0.45
        circle = plt.Circle((gate_x, gate_y), 0.3, facecolor="#FFD700",
                           edgecolor="black", linewidth=1.2, zorder=5)
        ax.add_patch(circle)
        ax.text(gate_x, gate_y, "\u03c3", ha="center", va="center",
                fontsize=13, fontweight="bold", zorder=6)

    # Arrows: extraction -> projection
    for y_pos in [5.65, 3.65, 1.65]:
        draw_arrow(2.4, y_pos, 3.8, y_pos)

    # Arrows: projection -> gate
    for y_pos in [5.65, 3.65, 1.65]:
        draw_arrow(6.2, y_pos, 6.35, y_pos)

    # Column 3: Concatenation
    ax.text(8.6, 6.5, "Fusion", ha="center", fontsize=12, fontweight="bold")
    draw_box(7.5, 2.7, 2.2, 2.4, "Concatenate\n(1536-d)", colors["fusion"], fontsize=11, bold=True)

    # Arrows: gate -> concat
    draw_arrow(6.9, 5.65, 7.5, 4.5, colors["clip"])
    draw_arrow(6.9, 3.65, 7.5, 3.9, colors["yolo"])
    draw_arrow(6.9, 1.65, 7.5, 3.3, colors["places"])

    # Column 4: MLP
    ax.text(11.5, 6.5, "Classification", ha="center", fontsize=12, fontweight="bold")
    draw_box(10.3, 4.2, 2.4, 0.9, "Linear(512)\nLN + GELU + Drop", colors["fusion"])
    draw_box(10.3, 2.7, 2.4, 0.9, "Linear(256)\nLN + GELU + Drop", colors["fusion"])

    draw_arrow(9.7, 3.9, 10.3, 4.65)
    draw_arrow(11.5, 4.2, 11.5, 3.6)

    # Column 5: Output
    draw_box(13.3, 3.7, 2.2, 0.9, "Classifier\nLinear(43)", colors["output"], bold=True)
    draw_arrow(12.7, 3.15, 13.3, 4.15)

    # Loss label
    draw_box(13.3, 2.2, 2.2, 0.9, "Focal Loss\n+ pos_weight", "#6B7280")
    draw_arrow(14.4, 3.7, 14.4, 3.1)

    # Legend
    legend_items = [
        mpatches.Patch(color=colors["clip"], label="CLIP stream"),
        mpatches.Patch(color=colors["yolo"], label="YOLO stream"),
        mpatches.Patch(color=colors["places"], label="Places stream"),
        mpatches.Patch(color=colors["fusion"], label="Fusion MLP"),
    ]
    ax.legend(handles=legend_items, loc="lower left", fontsize=9, framealpha=0.9)

    ax.set_title("CIRI Gated MLP Fusion Architecture", fontsize=15, fontweight="bold", pad=15)
    fig.tight_layout()
    out = output_dir / "architecture_diagram.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  Saved {out}")
    return out


# ---------------------------------------------------------------------------
# 4. Sample images per category (NEW)
# ---------------------------------------------------------------------------
def plot_sample_images(
    labels_json: Path,
    images_dir: Path,
    incident_labels: list,
    output_dir: Path,
) -> Path:
    """Grid of sample images, one per incident category."""
    from PIL import Image

    with open(labels_json) as f:
        annotations = json.load(f)

    # Find one representative image per incident class
    # Prefer images with fewer labels (cleaner examples)
    samples = {}
    for fname, ann in annotations.items():
        incidents = ann.get("incidents", {})
        positive = [k for k, v in incidents.items() if v in (0, 1)]
        for inc in positive:
            if inc in samples:
                # Keep the one with fewer total labels (cleaner)
                if len(positive) < samples[inc][1]:
                    samples[inc] = (fname, len(positive))
            else:
                samples[inc] = (fname, len(positive))

    # Build grid — 6 rows x 8 cols = 48 cells
    ncols, nrows = 8, 6
    fig, axes = plt.subplots(nrows, ncols, figsize=(24, 18))
    axes_flat = axes.flatten()

    for i, ax in enumerate(axes_flat):
        ax.axis("off")

    plotted = 0
    for i, label in enumerate(sorted(incident_labels)):
        if i >= len(axes_flat):
            break
        ax = axes_flat[i]

        if label in samples:
            fname = samples[label][0]
            img_path = images_dir / fname
            if img_path.exists():
                try:
                    img = Image.open(img_path).convert("RGB")
                    img.thumbnail((400, 400))
                    ax.imshow(img)
                    plotted += 1
                except Exception:
                    ax.text(0.5, 0.5, "Load error", ha="center", va="center", transform=ax.transAxes)
            else:
                ax.text(0.5, 0.5, "Not found", ha="center", va="center",
                        transform=ax.transAxes, fontsize=8, color="gray")
        else:
            ax.text(0.5, 0.5, "No sample", ha="center", va="center",
                    transform=ax.transAxes, fontsize=8, color="gray")

        # Title with wrapping for long names
        title = label.replace(" ", "\n", 1) if len(label) > 16 else label
        ax.set_title(title, fontsize=9, fontweight="bold", pad=3)

    fig.suptitle(f"Sample Images — 43 Incident Categories ({plotted} shown)",
                 fontsize=16, fontweight="bold", y=1.01)
    fig.tight_layout()
    out = output_dir / "sample_images.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  Saved {out} ({plotted}/{len(incident_labels)} categories with images)")
    return out


# ---------------------------------------------------------------------------
# 5. Per-class F1 bar chart
# ---------------------------------------------------------------------------
def plot_per_class_f1(
    per_class: dict,
    per_class_f1_opt: dict,
    output_dir: Path,
) -> Path:
    """Horizontal bar chart: F1 at t=0.5 vs optimized threshold, sorted."""
    classes = []
    f1_fixed = []
    f1_opt = []
    for name, m in per_class.items():
        f1_val = m.get("f1", float("nan"))
        if np.isnan(f1_val):
            continue
        classes.append(name)
        f1_fixed.append(f1_val)
        f1_opt.append(per_class_f1_opt.get(name, 0.0))

    order = np.argsort(f1_opt)
    classes = [classes[i] for i in order]
    f1_fixed = [f1_fixed[i] for i in order]
    f1_opt = [f1_opt[i] for i in order]

    y = np.arange(len(classes))
    bar_h = 0.35

    fig, ax = plt.subplots(figsize=(9, max(6, len(classes) * 0.32)))
    ax.barh(y + bar_h / 2, f1_opt, bar_h, label="F1 (optimized threshold)", color=PALETTE[0], alpha=0.85)
    ax.barh(y - bar_h / 2, f1_fixed, bar_h, label="F1 (t=0.5)", color=PALETTE[1], alpha=0.60)

    ax.set_yticks(y)
    ax.set_yticklabels(classes, fontsize=9)
    ax.set_xlabel("F1 Score")
    ax.set_title("Per-Class F1 Scores — Fixed vs Optimized Threshold", fontweight="bold")
    ax.legend(loc="lower right")
    ax.set_xlim(0, 1.05)
    ax.invert_yaxis()

    fig.tight_layout()
    out = output_dir / "per_class_f1.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  Saved {out}")
    return out


# ---------------------------------------------------------------------------
# 6. Per-class AUROC
# ---------------------------------------------------------------------------
def plot_per_class_auroc(auroc_per_class: dict, output_dir: Path) -> Path:
    """Horizontal bar chart of per-class AUROC."""
    classes = []
    aurocs = []
    for name, val in auroc_per_class.items():
        if np.isnan(val):
            continue
        classes.append(name)
        aurocs.append(val)

    order = np.argsort(aurocs)
    classes = [classes[i] for i in order]
    aurocs = [aurocs[i] for i in order]

    fig, ax = plt.subplots(figsize=(9, max(6, len(classes) * 0.32)))
    colors = [PALETTE[0] if a >= 0.9 else PALETTE[2] if a >= 0.8 else PALETTE[4] for a in aurocs]
    ax.barh(range(len(classes)), aurocs, color=colors, alpha=0.85)
    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels(classes, fontsize=9)
    ax.set_xlabel("AUROC")
    ax.set_title("Per-Class AUROC", fontweight="bold")
    ax.axvline(x=0.9, color="gray", linestyle="--", alpha=0.5, label="0.9 threshold")
    ax.set_xlim(0.5, 1.02)
    ax.legend(loc="lower right")

    fig.tight_layout()
    out = output_dir / "per_class_auroc.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  Saved {out}")
    return out


# ---------------------------------------------------------------------------
# 7. Multi-label confusion heatmap (per-class TP/FP/FN rates)
# ---------------------------------------------------------------------------
def plot_multilabel_confusion(
    logits: np.ndarray,
    labels: np.ndarray,
    masks: np.ndarray,
    class_names: list,
    output_dir: Path,
    thresholds: np.ndarray = None,
) -> Path:
    """Per-class confusion heatmap: rows=classes, cols=[TPR, FPR, FNR, TNR]."""
    probs = 1.0 / (1.0 + np.exp(-logits))
    num_classes = logits.shape[1]

    tpr = np.zeros(num_classes)
    fpr = np.zeros(num_classes)
    fnr = np.zeros(num_classes)
    support = np.zeros(num_classes, dtype=int)

    for c in range(num_classes):
        m = masks[:, c].astype(bool)
        if m.sum() == 0:
            tpr[c] = fpr[c] = fnr[c] = np.nan
            continue
        y_true = labels[m, c]
        t = thresholds[c] if thresholds is not None else 0.5
        y_pred = (probs[m, c] >= t).astype(float)

        pos = y_true.sum()
        neg = len(y_true) - pos
        support[c] = int(pos)

        tp = ((y_pred == 1) & (y_true == 1)).sum()
        fp = ((y_pred == 1) & (y_true == 0)).sum()
        fn = ((y_pred == 0) & (y_true == 1)).sum()

        tpr[c] = tp / pos if pos > 0 else np.nan
        fpr[c] = fp / neg if neg > 0 else np.nan
        fnr[c] = fn / pos if pos > 0 else np.nan

    valid = ~np.isnan(tpr)
    idx = np.where(valid)[0]
    order = idx[np.argsort(tpr[idx])[::-1]]

    names_sorted = [class_names[i] for i in order]
    matrix = np.column_stack([tpr[order], fnr[order], fpr[order]])
    support_sorted = support[order]

    fig, ax = plt.subplots(figsize=(8, max(6, len(names_sorted) * 0.34)))
    sns.heatmap(
        matrix,
        annot=True,
        fmt=".2f",
        cmap="RdYlGn",
        xticklabels=["TPR (Recall)", "FNR (Miss)", "FPR"],
        yticklabels=[f"{n} (n={s})" for n, s in zip(names_sorted, support_sorted)],
        ax=ax,
        vmin=0,
        vmax=1,
        linewidths=0.5,
        cbar_kws={"label": "Rate"},
    )
    ax.set_title("Per-Class Confusion Rates (Optimized Thresholds)", fontweight="bold")
    ax.set_yticklabels(ax.get_yticklabels(), fontsize=8)

    fig.tight_layout()
    out = output_dir / "confusion_heatmap.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  Saved {out}")
    return out


# ---------------------------------------------------------------------------
# 8. ROC curves (NEW)
# ---------------------------------------------------------------------------
def plot_roc_curves(
    logits: np.ndarray,
    labels: np.ndarray,
    masks: np.ndarray,
    class_names: list,
    auroc_per_class: dict,
    output_dir: Path,
    top_k: int = 10,
) -> Path:
    """Per-class ROC curves for top-k classes + macro-average."""
    from sklearn.metrics import roc_curve, auc

    probs = 1.0 / (1.0 + np.exp(-logits))

    # Sort classes by AUROC descending, take top-k
    valid = {k: v for k, v in auroc_per_class.items() if not np.isnan(v)}
    top_classes = sorted(valid, key=valid.get, reverse=True)[:top_k]

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_aspect("equal")

    cmap = plt.cm.tab10
    all_fpr_grid = np.linspace(0, 1, 200)
    mean_tprs = []

    for i, name in enumerate(top_classes):
        c = class_names.index(name)
        m = masks[:, c].astype(bool)
        y_true = labels[m, c]
        y_prob = probs[m, c]

        if len(np.unique(y_true)) < 2:
            continue

        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc_val = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=cmap(i), linewidth=1.2, alpha=0.8,
                label=f"{name} ({auc_val:.3f})")

        # Interpolate for macro average
        interp_tpr = np.interp(all_fpr_grid, fpr, tpr)
        interp_tpr[0] = 0.0
        mean_tprs.append(interp_tpr)

    # Macro average
    if mean_tprs:
        mean_tpr = np.mean(mean_tprs, axis=0)
        mean_tpr[-1] = 1.0
        mean_auc = auc(all_fpr_grid, mean_tpr)
        ax.plot(all_fpr_grid, mean_tpr, color="black", linewidth=2.5, linestyle="--",
                label=f"Macro-avg ({mean_auc:.3f})")

    ax.plot([0, 1], [0, 1], "k:", alpha=0.3, linewidth=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curves — Top {top_k} Classes by AUROC", fontweight="bold")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)

    fig.tight_layout()
    out = output_dir / "roc_curves.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  Saved {out}")
    return out


# ---------------------------------------------------------------------------
# 9. Precision-Recall curves (NEW)
# ---------------------------------------------------------------------------
def plot_pr_curves(
    logits: np.ndarray,
    labels: np.ndarray,
    masks: np.ndarray,
    class_names: list,
    auprc_per_class: dict,
    output_dir: Path,
    top_k: int = 10,
) -> Path:
    """Per-class PR curves for top-k classes + macro-average."""
    from sklearn.metrics import precision_recall_curve, average_precision_score

    probs = 1.0 / (1.0 + np.exp(-logits))

    valid = {k: v for k, v in auprc_per_class.items() if not np.isnan(v)}
    top_classes = sorted(valid, key=valid.get, reverse=True)[:top_k]

    fig, ax = plt.subplots(figsize=(8, 8))
    cmap = plt.cm.tab10

    recall_grid = np.linspace(0, 1, 200)
    mean_precisions = []

    for i, name in enumerate(top_classes):
        c = class_names.index(name)
        m = masks[:, c].astype(bool)
        y_true = labels[m, c]
        y_prob = probs[m, c]

        if y_true.sum() == 0:
            continue

        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        ap = average_precision_score(y_true, y_prob)
        ax.plot(recall, precision, color=cmap(i), linewidth=1.2, alpha=0.8,
                label=f"{name} (AP={ap:.3f})")

        # Interpolate for macro average (recall is decreasing, so flip)
        interp_prec = np.interp(recall_grid, recall[::-1], precision[::-1])
        mean_precisions.append(interp_prec)

    # Macro average
    if mean_precisions:
        mean_prec = np.mean(mean_precisions, axis=0)
        mean_ap = np.trapezoid(mean_prec, recall_grid)
        ax.plot(recall_grid, mean_prec, color="black", linewidth=2.5, linestyle="--",
                label=f"Macro-avg (AP={mean_ap:.3f})")

    # Baseline: overall prevalence
    total_mask = masks.sum()
    total_pos = (labels * masks).sum()
    prevalence = total_pos / total_mask if total_mask > 0 else 0
    ax.axhline(y=prevalence, color="gray", linestyle=":", alpha=0.5,
               label=f"Prevalence ({prevalence:.3f})")

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Precision-Recall Curves — Top {top_k} Classes by AUPRC", fontweight="bold")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.05)

    fig.tight_layout()
    out = output_dir / "pr_curves.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  Saved {out}")
    return out


# ---------------------------------------------------------------------------
# 10. Threshold analysis (NEW)
# ---------------------------------------------------------------------------
def plot_threshold_analysis(
    logits: np.ndarray,
    labels: np.ndarray,
    masks: np.ndarray,
    output_dir: Path,
) -> Path:
    """Precision/Recall/F1 vs classification threshold sweep."""
    from sklearn.metrics import f1_score, precision_score, recall_score

    probs = 1.0 / (1.0 + np.exp(-logits))
    thresholds = np.arange(0.05, 0.91, 0.025)
    num_classes = logits.shape[1]

    precisions = []
    recalls = []
    f1s = []
    pos_rates = []

    for t in thresholds:
        preds = (probs >= t).astype(np.float32)

        # Mask-aware per-class metrics
        pc_p, pc_r, pc_f = [], [], []
        for c in range(num_classes):
            m = masks[:, c].astype(bool)
            if m.sum() == 0:
                continue
            pc_p.append(precision_score(labels[m, c], preds[m, c], zero_division=0))
            pc_r.append(recall_score(labels[m, c], preds[m, c], zero_division=0))
            pc_f.append(f1_score(labels[m, c], preds[m, c], zero_division=0))

        precisions.append(np.mean(pc_p) if pc_p else 0)
        recalls.append(np.mean(pc_r) if pc_r else 0)
        f1s.append(np.mean(pc_f) if pc_f else 0)
        pos_rates.append(preds.mean())

    best_idx = np.argmax(f1s)
    best_t = thresholds[best_idx]
    best_f1 = f1s[best_idx]

    fig, ax1 = plt.subplots(figsize=(10, 6))

    ax1.plot(thresholds, precisions, "-o", color=PALETTE[0], markersize=3, label="Precision (macro)")
    ax1.plot(thresholds, recalls, "-s", color=PALETTE[1], markersize=3, label="Recall (macro)")
    ax1.plot(thresholds, f1s, "-^", color=PALETTE[2], markersize=4, linewidth=2, label="F1 (macro)")

    ax1.axvline(x=best_t, color="red", linestyle="--", alpha=0.7,
                label=f"Best t={best_t:.2f} (F1={best_f1:.3f})")

    ax1.set_xlabel("Classification Threshold")
    ax1.set_ylabel("Score")
    ax1.set_title("Threshold Analysis — Precision / Recall / F1 Trade-off", fontweight="bold")
    ax1.legend(loc="center left")
    ax1.set_xlim(0.03, 0.92)
    ax1.set_ylim(0, 1.0)

    # Right axis: positive prediction rate
    ax2 = ax1.twinx()
    ax2.plot(thresholds, pos_rates, "--", color="gray", alpha=0.5, linewidth=1.5)
    ax2.set_ylabel("Positive Prediction Rate", color="gray")
    ax2.tick_params(axis="y", labelcolor="gray")
    ax2.set_ylim(0, 1.0)

    fig.tight_layout()
    out = output_dir / "threshold_analysis.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  Saved {out}")
    return out


# ---------------------------------------------------------------------------
# 11. Class distribution (support)
# ---------------------------------------------------------------------------
def plot_class_distribution(per_class: dict, output_dir: Path) -> Path:
    """Bar chart of positive sample counts per class (log scale)."""
    classes = []
    counts = []
    for name, m in per_class.items():
        s = m.get("support", 0)
        classes.append(name)
        counts.append(s)

    order = np.argsort(counts)[::-1]
    classes = [classes[i] for i in order]
    counts = [counts[i] for i in order]

    fig, ax = plt.subplots(figsize=(9, max(6, len(classes) * 0.28)))
    colors = [PALETTE[0] if c > 0 else PALETTE[4] for c in counts]
    ax.barh(range(len(classes)), counts, color=colors, alpha=0.8)
    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels(classes, fontsize=9)
    ax.set_xlabel("Positive Samples (Validation Set)")
    ax.set_title("Class Distribution — Positive Label Counts", fontweight="bold")
    ax.set_xscale("symlog", linthresh=1)
    ax.invert_yaxis()

    for i, c in enumerate(counts):
        if c > 0:
            ax.text(c + max(counts) * 0.01, i, str(c), va="center", fontsize=8)

    fig.tight_layout()
    out = output_dir / "class_distribution.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  Saved {out}")
    return out


# ---------------------------------------------------------------------------
# 12. K-fold summary (NEW)
# ---------------------------------------------------------------------------
def plot_kfold_summary(reports_dir: Path, output_dir: Path) -> Path:
    """Bar chart of k-fold CV results from saved JSON."""
    # Try per-fold data first
    per_fold_path = reports_dir / "kfold_per_fold.json"
    summary_path = reports_dir / "gated_mlp_kfold_5_summary.json"

    if per_fold_path.exists():
        with open(per_fold_path) as f:
            data = json.load(f)
        folds = data["folds"]

        metrics_to_show = ["auroc_macro", "f1_opt_macro", "f1_macro", "accuracy"]
        metric_labels = ["AUROC", "F1 (opt)", "F1 (t=0.5)", "Accuracy"]

        n_folds = len(folds)
        n_metrics = len(metrics_to_show)
        x = np.arange(n_metrics)
        w = 0.12

        fig, ax = plt.subplots(figsize=(10, 5))
        for i, fold in enumerate(folds):
            values = [fold.get(m, 0) for m in metrics_to_show]
            ax.bar(x + i * w, values, w, label=f"Fold {fold.get('fold', i)}", alpha=0.8)

        # Mean line
        for j, m in enumerate(metrics_to_show):
            vals = [f.get(m, 0) for f in folds]
            mean_val = np.mean(vals)
            ax.hlines(mean_val, j - 0.1, j + n_folds * w, colors="red",
                      linestyles="--", linewidth=1.5)

        ax.set_xticks(x + w * (n_folds - 1) / 2)
        ax.set_xticklabels(metric_labels)
        ax.set_ylabel("Score")
        ax.set_title(f"{n_folds}-Fold Cross-Validation Results", fontweight="bold")
        ax.legend()
        ax.set_ylim(0, 1.05)

    elif summary_path.exists():
        # Fallback: only mean+std available
        with open(summary_path) as f:
            data = json.load(f)

        metrics = data.get("metrics", {})
        metric_keys = [
            ("auroc_macro", "AUROC"),
            ("f1_opt_macro", "F1 (opt)"),
            ("f1_macro", "F1 (t=0.5)"),
            ("accuracy", "Accuracy"),
            ("precision_macro", "Precision"),
            ("recall_macro", "Recall"),
        ]

        names = []
        values = []
        for key, label in metric_keys:
            if key in metrics:
                names.append(label)
                values.append(metrics[key])

        if not values:
            # Very minimal data
            names = ["Val Loss (mean)"]
            values = [metrics.get("mean_f1_macro", 0)]

        fig, ax = plt.subplots(figsize=(8, 5))
        bars = ax.bar(range(len(names)), values, color=PALETTE[0], alpha=0.85)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=15)
        ax.set_ylabel("Score")
        ax.set_title("5-Fold Cross-Validation — Aggregated Metrics", fontweight="bold")
        ax.set_ylim(0, 1.05)

        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01, f"{v:.4f}",
                    ha="center", fontsize=9)

    else:
        print("  No k-fold data found, skipping")
        return None

    fig.tight_layout()
    out = output_dir / "kfold_summary.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"  Saved {out}")
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Generate CIRI visualizations")
    parser.add_argument("--model-path", type=Path, default=Path("runs/checkpoints/best.pt"))
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--history", type=Path, default=Path("runs/history.json"))
    parser.add_argument("--data-limit", type=int, default=None,
                        help="Limit samples for evaluation (default: full dataset)")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/figures"))
    parser.add_argument("--history-only", action="store_true",
                        help="Only plot items that don't need model evaluation")
    parser.add_argument("--images-dir", type=Path, default=None,
                        help="Image directory for sample images (default: ECCV_TRAIN_IMAGES_DIR from .env)")
    parser.add_argument("--labels-json", type=Path, default=None,
                        help="Labels JSON path (default: LABELS_JSON from .env)")
    parser.add_argument("--skip-sample-images", action="store_true",
                        help="Skip sample image generation")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    generated = []

    total = 12
    step = 0

    print("=" * 60)
    print("CIRI — Generating Visualizations")
    print("=" * 60)

    # --- Steps that don't need model evaluation ---

    # 1. Training curves
    step += 1
    if args.history.exists():
        print(f"\n[{step}/{total}] Training curves...")
        generated.append(plot_training_curves(args.history, args.output_dir))
    else:
        print(f"\n[{step}/{total}] Skipping training curves ({args.history} not found)")

    # 2. Modality comparison
    step += 1
    print(f"\n[{step}/{total}] Modality comparison...")
    generated.append(plot_modality_comparison(args.output_dir))

    # 3. Architecture diagram
    step += 1
    print(f"\n[{step}/{total}] Architecture diagram...")
    generated.append(plot_architecture_diagram(args.output_dir))

    # 4. Sample images
    step += 1
    if not args.skip_sample_images:
        images_dir = args.images_dir or Path(os.environ.get("ECCV_TRAIN_IMAGES_DIR", ""))
        labels_json = args.labels_json or Path(os.environ.get("LABELS_JSON", "Finn/runs/eccv_train_corrected.json"))

        if images_dir.is_dir() and labels_json.exists():
            print(f"\n[{step}/{total}] Sample images...")
            config = load_config(args.config)
            incident_labels = config.get("fusion.incident_labels", [])
            generated.append(plot_sample_images(labels_json, images_dir, incident_labels, args.output_dir))
        else:
            print(f"\n[{step}/{total}] Skipping sample images (images dir or labels not found)")
    else:
        print(f"\n[{step}/{total}] Skipping sample images (--skip-sample-images)")

    if args.history_only:
        # K-fold summary (also no model needed)
        print(f"\n[+] K-fold summary...")
        kfold_fig = plot_kfold_summary(Path("runs/reports"), args.output_dir)
        if kfold_fig:
            generated.append(kfold_fig)

        print(f"\nDone (--history-only). {len(generated)} figures saved to {args.output_dir}/")
        return

    # --- Model evaluation ---
    step += 1
    print(f"\n[{step}/{total}] Loading model and evaluating...")
    import torch
    from torch.utils.data import DataLoader
    from src.pipeline.data_preparation import load_dataset, create_k_fold_splits, create_dataset
    from src.pipeline.model_training import compute_pos_weight, create_fusion_strategy
    from src.training.model_factory import ModelFactory
    from src.training.trainer import Trainer, FocalLossWithPosWeight
    from src.training.evaluation_service import EvaluationService
    from src.data.dataset import MultimodalCollator

    config = load_config(args.config)
    incident_labels = config.get("fusion.incident_labels", [])
    clip_dim = config.get("fusion.clip_dim", 512)
    yolo_dim = config.get("fusion.yolo_dim", 237)
    num_classes = config.get("fusion.num_classes", 43)
    places_dim = config.get("fusion.places_dim", 0)
    model_type = config.get("fusion.model_type", "gated_mlp")

    clip_emb, yolo_vec, labels, filenames, masks, places_vectors = load_dataset(
        config, incident_labels, data_limit=args.data_limit,
    )

    if not incident_labels:
        incident_labels = [f"class_{i}" for i in range(labels.shape[1])]

    splits = create_k_fold_splits(labels, n_splits=5)
    train_idx, val_idx = splits[0]

    val_dataset = create_dataset(
        clip_emb, yolo_vec, labels, filenames, masks,
        places_vectors=places_vectors, indices=val_idx,
    )

    batch_size = config.get("training.batch_size", 1024)
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        collate_fn=MultimodalCollator(), num_workers=0, pin_memory=True,
    )

    factory = ModelFactory(config)
    model = factory.create_model(model_type, clip_dim, yolo_dim, num_classes, places_dim=places_dim)
    checkpoint = torch.load(args.model_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    strategy = create_fusion_strategy(model_type, config)
    pos_weight = compute_pos_weight(labels[train_idx], masks=masks[train_idx])

    trainer = Trainer(
        model=model, strategy=strategy,
        optimizer=torch.optim.AdamW(model.parameters(), lr=1e-4),
        loss_fn=FocalLossWithPosWeight(pos_weight=pos_weight),
        device=device, pos_weight=pos_weight,
    )

    eval_results = trainer.evaluate(val_loader, mode="val")
    eval_service = EvaluationService(num_classes, incident_labels)
    metrics = eval_service.compute_metrics(
        eval_results["logits"], eval_results["labels"],
        masks=eval_results["masks"],
    )
    opt_thresholds, best_f1s = eval_service.optimize_thresholds(
        eval_results["logits"], eval_results["labels"],
        masks=eval_results["masks"],
    )
    metrics["per_class_f1_opt"] = best_f1s

    print(f"  Val samples: {len(val_idx)}")
    print(f"  AUROC: {metrics['auroc_macro']:.4f}")
    print(f"  F1 (t=0.5): {metrics['f1_macro']:.4f}")
    valid_f1s = [v for v in best_f1s.values() if v > 0]
    print(f"  F1 (optimized): {np.mean(valid_f1s):.4f}")

    # --- Plots that need eval data ---

    # 6. Per-class F1
    step += 1
    print(f"\n[{step}/{total}] Per-class F1 chart...")
    generated.append(plot_per_class_f1(metrics["per_class"], best_f1s, args.output_dir))

    # 7. Per-class AUROC
    step += 1
    print(f"\n[{step}/{total}] Per-class AUROC chart...")
    generated.append(plot_per_class_auroc(metrics["auroc_per_class"], args.output_dir))

    # 8. Confusion heatmap
    step += 1
    print(f"\n[{step}/{total}] Confusion heatmap...")
    generated.append(plot_multilabel_confusion(
        eval_results["logits"], eval_results["labels"], eval_results["masks"],
        incident_labels, args.output_dir, thresholds=opt_thresholds,
    ))

    # 9. ROC curves
    step += 1
    print(f"\n[{step}/{total}] ROC curves...")
    generated.append(plot_roc_curves(
        eval_results["logits"], eval_results["labels"], eval_results["masks"],
        incident_labels, metrics["auroc_per_class"], args.output_dir,
    ))

    # 10. PR curves
    step += 1
    print(f"\n[{step}/{total}] Precision-Recall curves...")
    generated.append(plot_pr_curves(
        eval_results["logits"], eval_results["labels"], eval_results["masks"],
        incident_labels, metrics["auprc_per_class"], args.output_dir,
    ))

    # 11. Threshold analysis
    step += 1
    print(f"\n[{step}/{total}] Threshold analysis...")
    generated.append(plot_threshold_analysis(
        eval_results["logits"], eval_results["labels"], eval_results["masks"],
        args.output_dir,
    ))

    # 12. Class distribution
    step += 1
    print(f"\n[{step}/{total}] Class distribution...")
    generated.append(plot_class_distribution(metrics["per_class"], args.output_dir))

    # Bonus: K-fold summary
    print(f"\n[+] K-fold summary...")
    kfold_fig = plot_kfold_summary(Path("runs/reports"), args.output_dir)
    if kfold_fig:
        generated.append(kfold_fig)

    # Summary
    generated = [g for g in generated if g is not None]
    print(f"\n{'=' * 60}")
    print(f"Done! {len(generated)} figures saved to {args.output_dir}/")
    for p in generated:
        print(f"  {p}")
    print("=" * 60)


if __name__ == "__main__":
    main()
