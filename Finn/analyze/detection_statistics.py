"""Compute object detection statistics from YOLO JSONL output."""
from __future__ import annotations

import argparse
import json
import logging
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

LOGGER = logging.getLogger("detection_stats")


def setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level),
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def iter_records(detections_dir: Path):
    """Yield parsed records from all shard files in a directory."""
    shards = sorted(detections_dir.glob("shard_*.jsonl"))
    if not shards:
        # Try single merged file
        merged = list(detections_dir.glob("*.jsonl"))
        shards = sorted(merged)
    for shard_path in shards:
        with open(shard_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def compute_statistics(detections_dir: Path, top_k: int) -> dict:
    class_counts: Counter = Counter()
    detection_count_hist: Counter = Counter()
    cooccurrence: Dict[str, Counter] = defaultdict(Counter)
    total_images = 0
    total_detections = 0
    confidence_sum = 0.0

    for rec in iter_records(detections_dir):
        total_images += 1
        n = rec.get("num_detections", 0)
        detection_count_hist[n] += 1
        total_detections += n

        classes_in_image = set()
        for det in rec.get("detections", []):
            name = det["class_name"]
            class_counts[name] += 1
            confidence_sum += det["confidence"]
            classes_in_image.add(name)

        # Co-occurrence: for each pair of classes in the same image
        sorted_classes = sorted(classes_in_image)
        for i, c1 in enumerate(sorted_classes):
            for c2 in sorted_classes[i + 1 :]:
                cooccurrence[c1][c2] += 1
                cooccurrence[c2][c1] += 1

    # Build top-k frequency table
    top_classes: List[Tuple[str, int]] = class_counts.most_common(top_k)

    # Build co-occurrence matrix for top classes
    top_names = [c[0] for c in top_classes]
    coocc_matrix: Dict[str, Dict[str, int]] = {}
    for name in top_names:
        coocc_matrix[name] = {n2: cooccurrence[name].get(n2, 0) for n2 in top_names}

    # Detection count histogram (bucket extremes)
    hist_sorted = sorted(detection_count_hist.items())

    stats = {
        "total_images": total_images,
        "total_detections": total_detections,
        "avg_detections_per_image": round(total_detections / total_images, 2) if total_images else 0,
        "avg_confidence": round(confidence_sum / total_detections, 4) if total_detections else 0,
        "num_unique_classes": len(class_counts),
        "top_classes": [{"class": name, "count": count} for name, count in top_classes],
        "detection_count_histogram": [{"num_detections": k, "num_images": v} for k, v in hist_sorted],
        "cooccurrence_matrix": coocc_matrix,
    }
    return stats


def run(args: argparse.Namespace) -> None:
    LOGGER.info("Computing statistics from %s ...", args.detections_dir)
    stats = compute_statistics(args.detections_dir, args.top_k)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    stats_path = args.output_dir / "detection_statistics.json"
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    LOGGER.info("Wrote statistics to %s", stats_path)

    # Print summary
    LOGGER.info("Total images: %d", stats["total_images"])
    LOGGER.info("Total detections: %d", stats["total_detections"])
    LOGGER.info("Avg detections/image: %.2f", stats["avg_detections_per_image"])
    LOGGER.info("Avg confidence: %.4f", stats["avg_confidence"])
    LOGGER.info("Unique classes: %d", stats["num_unique_classes"])
    LOGGER.info("Top-%d classes:", args.top_k)
    for entry in stats["top_classes"]:
        LOGGER.info("  %-20s %d", entry["class"], entry["count"])


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compute detection statistics from YOLO JSONL output")
    p.add_argument("--detections-dir", type=Path, required=True, help="Directory with shard_*.jsonl or merged JSONL")
    p.add_argument("--output-dir", type=Path, required=True, help="Output directory for statistics JSON")
    p.add_argument("--top-k", type=int, default=30, help="Number of top classes to report")
    p.add_argument("--log-level", type=str, default="INFO", help="Logging level")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    setup_logging(args.log_level)
    run(args)
