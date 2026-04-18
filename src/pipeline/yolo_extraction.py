"""Run YOLO inference on images and save detections as JSONL shards."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

LOGGER = logging.getLogger(__name__)

VALID_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"}


def extract_yolo_detections(
    image_dir: Path,
    output_dir: Path,
    model_path: str = "yolo11m.pt",
    batch_size: int = 32,
    shard_size: int = 10000,
    confidence_threshold: float = 0.25,
    imgsz: int = 640,
    num_workers: int = 8,
    device: Optional[str] = None,
    data_limit: Optional[int] = None,
) -> Path:
    """Run YOLO inference and save detections as JSONL shards.

    Args:
        image_dir: Directory containing images
        output_dir: Directory to save .jsonl shards
        model_path: YOLO model name or path
        batch_size: Inference batch size
        shard_size: Images per shard file
        confidence_threshold: Minimum detection confidence
        imgsz: YOLO input image size
        num_workers: CPU threads for image prefetching
        device: Device string (e.g. 'cuda:0', 'cpu')
        data_limit: Optional limit on number of images

    Returns:
        Path to output directory
    """
    import cv2
    from concurrent.futures import ThreadPoolExecutor
    from ultralytics import YOLO

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Collect image files
    LOGGER.info("Collecting image files from %s ...", image_dir)
    all_images = sorted(
        p for p in Path(image_dir).rglob("*")
        if p.is_file() and p.suffix.lower() in VALID_SUFFIXES
    )

    if data_limit and data_limit > 0:
        all_images = all_images[:data_limit]

    total = len(all_images)
    LOGGER.info("Found %d images to process", total)
    if total == 0:
        LOGGER.warning("No images found in %s", image_dir)
        return output_dir

    # Load YOLO model
    LOGGER.info("Loading YOLO model: %s", model_path)
    model = YOLO(model_path)

    num_shards = (total + shard_size - 1) // shard_size
    total_processed = 0
    total_detections = 0

    def _load_image(path: Path):
        try:
            img = cv2.imread(str(path))
            return img
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        for shard_idx in range(num_shards):
            shard_start = shard_idx * shard_size
            shard_end = min(shard_start + shard_size, total)
            shard_images = all_images[shard_start:shard_end]
            shard_path = output_dir / f"shard_{shard_idx:05d}.jsonl"

            shard_records: List[Dict[str, Any]] = []

            for batch_start in range(0, len(shard_images), batch_size):
                batch_paths = shard_images[batch_start:batch_start + batch_size]

                # Prefetch images
                futures = [(p, executor.submit(_load_image, p)) for p in batch_paths]
                loaded = [(p, f.result()) for p, f in futures]

                valid_images = []
                valid_names = []
                for path, img in loaded:
                    if img is not None:
                        valid_images.append(img)
                        valid_names.append(path.name)

                if valid_images:
                    results = model(
                        valid_images,
                        imgsz=imgsz,
                        conf=confidence_threshold,
                        verbose=False,
                        device=device or None,
                    )

                    for result, fname in zip(results, valid_names):
                        boxes = result.boxes
                        detections = []
                        for i in range(len(boxes)):
                            detections.append({
                                "class_id": int(boxes.cls[i].item()),
                                "class_name": result.names[int(boxes.cls[i].item())],
                                "confidence": round(float(boxes.conf[i].item()), 4),
                                "bbox_xyxy": [round(float(c), 1) for c in boxes.xyxy[i].tolist()],
                            })
                        shard_records.append({
                            "filename": fname,
                            "image_h": result.orig_shape[0],
                            "image_w": result.orig_shape[1],
                            "num_detections": len(detections),
                            "detections": detections,
                        })
                        total_detections += len(detections)

                total_processed += len(batch_paths)

            # Write shard atomically
            tmp_path = shard_path.with_suffix(".tmp")
            with open(tmp_path, "w", encoding="utf-8") as f:
                for rec in shard_records:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            tmp_path.rename(shard_path)

            LOGGER.info(
                "Shard %d/%d: %d records (%d total processed)",
                shard_idx + 1, num_shards, len(shard_records), total_processed,
            )

    LOGGER.info(
        "YOLO extraction complete: %d images, %d detections, %d shards -> %s",
        total_processed, total_detections, num_shards, output_dir,
    )

    return output_dir
