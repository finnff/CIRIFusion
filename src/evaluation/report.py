"""Report generation for CIRI evaluation results."""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..fusion.strategy import FusionStrategy

LOGGER = logging.getLogger(__name__)


class ReportGenerator:
    """Generate Markdown and JSON reports for CIRI evaluation."""

    def __init__(
        self,
        output_dir: Path,
        class_names: Optional[List[str]] = None,
    ):
        """Initialize report generator.

        Args:
            output_dir: Directory to write reports
            class_names: Optional list of class names
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.class_names = class_names or []
        self.generated_files: List[Path] = []

    def generate(
        self,
        model_name: str,
        metrics: Dict[str, Any],
        ablation_results: Optional[Dict[str, Dict[str, Any]]] = None,
        training_history: Optional[List[Dict[str, Any]]] = None,
        dataset_stats: Optional[Dict[str, Any]] = None,
        framework_config: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Generate full report.

        Args:
            model_name: Model name/identifier
            metrics: Evaluation metrics
            ablation_results: Optional ablation study results
            training_history: Optional training history
            dataset_stats: Optional dataset statistics
            framework_config: Optional framework configuration

        Returns:
            Path to generated Markdown report
        """
        md_report = self._generate_markdown(
            model_name, metrics, ablation_results,
            training_history, dataset_stats, framework_config
        )

        report_path = self.output_dir / f"{model_name}_report.md"
        report_path.write_text(md_report, encoding="utf-8")
        self.generated_files.append(report_path)

        # Also generate JSON summary
        json_path = self.output_dir / f"{model_name}_summary.json"
        json_summary = self._generate_json_summary(
            model_name, metrics, ablation_results,
            training_history, dataset_stats, framework_config
        )
        json_path.write_text(json.dumps(json_summary, indent=2, default=self._json_default), encoding="utf-8")
        self.generated_files.append(json_path)

        LOGGER.info("Generated reports: %s, %s", report_path, json_path)

        return report_path

    def _generate_markdown(
        self,
        model_name: str,
        metrics: Dict[str, Any],
        ablation_results: Optional[Dict[str, Dict[str, Any]]],
        training_history: Optional[List[Dict[str, Any]]],
        dataset_stats: Optional[Dict[str, Any]],
        framework_config: Optional[Dict[str, Any]],
    ) -> str:
        """Generate Markdown report content."""
        lines = [
            "# CIRI Evaluation Report",
            "",
            f"**Model:** {model_name}",
            f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            "=" * 60,
            "## Dataset Statistics",
            "=" * 60,
            "",
        ]

        # Dataset statistics
        if dataset_stats:
            lines.extend(self._format_dict(dataset_stats, "  "))
        else:
            lines.append("*Dataset statistics not available.*")
        lines.append("")

        # Framework configuration
        if framework_config:
            lines.extend([
                "=" * 60,
                "## Framework Configuration",
                "=" * 60,
                "",
            ])
            lines.extend(self._format_dict(framework_config, "  "))
            lines.append("")

        # Overall metrics
        lines.extend([
            "=" * 60,
            "## Overall Performance Metrics",
            "=" * 60,
            "",
            "| Metric | Value |",
            "|--------|-------|",
        ])

        metric_mapping = {
            "accuracy": "Accuracy",
            "precision_macro": "Precision (Macro)",
            "recall_macro": "Recall (Macro)",
            "f1_macro": "F1 Score (Macro, t=0.5)",
            "f1_opt_macro": "F1 Score (Macro, optimized)",
            "f1_weighted": "F1 Score (Weighted)",
            "auprc_macro": "AUPRC (Macro)",
            "auroc_macro": "AUROC (Macro)",
        }

        for key, label in metric_mapping.items():
            value = metrics.get(key, "N/A")
            if isinstance(value, float):
                lines.append(f"| {label} | {value:.4f} |")
            else:
                lines.append(f"| {label} | {value} |")

        # Show k-fold summary if available
        if "mean_f1_macro" in metrics and "std_f1_macro" in metrics:
            lines.append(
                f"| K-Fold Mean Val Loss (+/- std) | "
                f"{metrics['mean_f1_macro']:.4f} (+/- {metrics['std_f1_macro']:.4f}) |"
            )

        lines.append("")

        # Per-class metrics
        lines.extend([
            "=" * 60,
            "## Per-Class Metrics",
            "=" * 60,
            "",
            "| Class | Precision | Recall | F1 | Support |",
            "|-------|-----------|--------|----|---------|",
        ])

        per_class = metrics.get("per_class", {})
        for class_name, class_metrics in per_class.items():
            if not np.isnan(class_metrics.get("f1", float("nan"))):
                lines.append(
                    f"| {class_name} | {class_metrics['precision']:.3f} | "
                    f"{class_metrics['recall']:.3f} | "
                    f"{class_metrics['f1']:.3f} | "
                    f"{class_metrics.get('support', 0)} |"
                )

        lines.append("")

        # Training history
        if training_history:
            lines.extend([
                "=" * 60,
                "## Training History",
                "=" * 60,
                "",
                "| Epoch | Train Loss | Val Loss | LR |",
                "|-------|------------|----------|-----|",
            ])

            for entry in training_history[:20]:  # Limit to first 20 epochs
                epoch = entry.get("epoch", "?")
                train_loss = entry.get("train_loss", "N/A")
                val_loss = entry.get("val_loss", "N/A")
                lr = entry.get("lr", "N/A")

                if isinstance(train_loss, float):
                    lines.append(f"| {epoch} | {train_loss:.4f} | {val_loss:.4f} | {lr:.6f} |")

            if len(training_history) > 20:
                lines.append(f"\n*... and {len(training_history) - 20} more epochs*")

            lines.append("")

        # Ablation results
        if ablation_results:
            lines.extend([
                "=" * 60,
                "## Ablation Study Results",
                "=" * 60,
                "",
                "| Model | Macro F1 | Recall | Precision | AUPRC |",
                "|-------|----------|--------|-----------|-------|",
            ])

            for model_name, model_metrics in ablation_results.items():
                f1 = model_metrics.get("f1_macro", "N/A")
                recall = model_metrics.get("recall_macro", "N/A")
                precision = model_metrics.get("precision_macro", "N/A")
                auprc = model_metrics.get("auprc_macro", "N/A")

                lines.append(
                    f"| {model_name} | {f1:.4f} | {recall:.4f} | {precision:.4f} | {auprc:.4f} |"
                )

            lines.append("")

            # Improvement analysis
            if len(ablation_results) >= 2:
                baseline_name = list(ablation_results.keys())[0]
                baseline = ablation_results[baseline_name]

                lines.extend([
                    "### Improvement Over Baseline",
                    "",
                ])

                for name, metrics in ablation_results.items():
                    if name == baseline_name:
                        continue

                    f1_diff = metrics.get("f1_macro", 0) - baseline.get("f1_macro", 0)
                    recall_diff = metrics.get("recall_macro", 0) - baseline.get("recall_macro", 0)

                    lines.append(f"**{name}** vs **{baseline_name}**:")
                    lines.append(f"  - F1: {f1_diff:+.4f}")
                    lines.append(f"  - Recall: {recall_diff:+.4f}")
                    lines.append("")

        # Confusion matrix summary
        conf_matrix = metrics.get("confusion_matrix")
        if conf_matrix is not None:
            lines.extend([
                "=" * 60,
                "## Confusion Matrix Summary",
                "=" * 60,
                "",
                f"Shape: {conf_matrix.shape}",
                "",
                "Normalized confusion matrix (rows=actual, cols=predicted):",
                "",
                "*Note: For multi-label classification, this shows aggregated per-label confusion.*",
                "",
            ])

        lines.extend([
            "",
            "=" * 60,
            "## End of Report",
            "=" * 60,
        ])

        return "\n".join(lines)

    def _generate_json_summary(
        self,
        model_name: str,
        metrics: Dict[str, Any],
        ablation_results: Optional[Dict[str, Dict[str, Any]]],
        training_history: Optional[List[Dict[str, Any]]],
        dataset_stats: Optional[Dict[str, Any]],
        framework_config: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Generate JSON summary."""
        summary = {
            "model_name": model_name,
            "generated_at": datetime.now().isoformat(),
            "metrics": metrics,
        }

        if ablation_results:
            summary["ablation_results"] = ablation_results

        if training_history:
            summary["training_history"] = training_history

        if dataset_stats:
            summary["dataset_stats"] = dataset_stats

        if framework_config:
            summary["framework_config"] = framework_config

        return summary

    def _format_dict(self, d: Dict[str, Any], indent: str = "") -> List[str]:
        """Format dictionary as indented text."""
        lines = []
        for key, value in d.items():
            if isinstance(value, dict):
                lines.append(f"{indent}{key}:")
                lines.extend(self._format_dict(value, indent + "  "))
            elif isinstance(value, (list, tuple)):
                lines.append(f"{indent}{key}:")
                for item in value:
                    lines.append(f"{indent}  - {item}")
            else:
                lines.append(f"{indent}{key}: {value}")
        return lines

    def generate_confusion_matrix_plot(
        self,
        conf_matrix: np.ndarray,
        class_names: Optional[List[str]] = None,
        filename: str = "confusion_matrix.png",
    ) -> Optional[Path]:
        """Generate confusion matrix visualization.

        Args:
            conf_matrix: Confusion matrix array
            class_names: Optional class names for labels
            filename: Output filename

        Returns:
            Path to saved image or None if matplotlib unavailable
        """
        try:
            import matplotlib
            matplotlib.use("Agg")  # Non-interactive backend
            import matplotlib.pyplot as plt
            import seaborn as sns

            fig, ax = plt.subplots(figsize=(12, 10))

            if class_names and len(class_names) == conf_matrix.shape[0]:
                sns.heatmap(
                    conf_matrix,
                    annot=True,
                    fmt=".2f",
                    cmap="Blues",
                    xticklabels=class_names,
                    yticklabels=class_names,
                    ax=ax,
                    cbar_kws={"label": "Count"}
                )
            else:
                sns.heatmap(
                    conf_matrix,
                    annot=True,
                    fmt=".2f",
                    cmap="Blues",
                    ax=ax,
                    cbar_kws={"label": "Count"}
                )

            plt.title("Confusion Matrix")
            plt.xlabel("Predicted")
            plt.ylabel("Actual")
            plt.tight_layout()

            plot_path = self.output_dir / filename
            fig.savefig(plot_path, dpi=150, bbox_inches="tight")
            plt.close(fig)

            self.generated_files.append(plot_path)
            LOGGER.info("Generated confusion matrix plot: %s", plot_path)

            return plot_path

        except ImportError as e:
            LOGGER.warning("Could not generate plot (matplotlib/seaborn required): %s", e)
            return None

    @staticmethod
    def _json_default(obj: Any) -> Any:
        """JSON serializer for numpy types."""
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.floating, np.float64, np.float32)):
            return float(obj)
        if isinstance(obj, (np.integer, np.int64, np.int32)):
            return int(obj)
        raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

    def get_generated_files(self) -> List[Path]:
        """Get list of generated files."""
        return self.generated_files.copy()