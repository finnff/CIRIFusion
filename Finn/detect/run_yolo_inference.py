"""Batch YOLO inference on image directories → sharded JSONL output."""
from __future__ import annotations

import argparse
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

try:
    from ultralytics import YOLO
except ImportError as exc:
    raise SystemExit(
        "ultralytics is required. Install it with: pip install ultralytics>=8.3"
    ) from exc

LOGGER = logging.getLogger("yolo_inference")

VALID_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"}


def setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level),
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def iter_image_files(image_dir: Path) -> List[Path]:
    """Collect all valid image files, sorted for deterministic sharding."""
    paths: List[Path] = []
    for path in sorted(image_dir.rglob("*")):
        if not path.is_file():
            continue
        if path.name.lower().endswith(".part"):
            continue
        if path.suffix.lower() not in VALID_SUFFIXES:
            continue
        paths.append(path)
    return paths


def completed_shards(output_dir: Path) -> set[int]:
    """Return set of shard indices that are already completed."""
    done: set[int] = set()
    for p in output_dir.glob("shard_*.jsonl"):
        try:
            idx = int(p.stem.split("_")[1])
            done.add(idx)
        except (IndexError, ValueError):
            continue
    return done


def load_image(path: Path) -> Optional[np.ndarray]:
    """Load an image from disk using OpenCV. Returns None on failure."""
    try:
        img = cv2.imread(str(path))
        if img is None:
            return None
        return img
    except Exception:
        return None


def prefetch_batch(
    paths: List[Path], executor: ThreadPoolExecutor
) -> List[tuple[Path, Optional[np.ndarray]]]:
    """Load a batch of images in parallel using the thread pool."""
    futures = [(p, executor.submit(load_image, p)) for p in paths]
    return [(p, f.result()) for p, f in futures]


def process_results(results: list, filenames: List[str]) -> List[Dict[str, Any]]:
    """Convert YOLO results to JSON-serialisable dicts."""
    records: List[Dict[str, Any]] = []
    for result, fname in zip(results, filenames):
        boxes = result.boxes
        detections = []
        for i in range(len(boxes)):
            detections.append(
                {
                    "class_id": int(boxes.cls[i].item()),
                    "class_name": result.names[int(boxes.cls[i].item())],
                    "confidence": round(float(boxes.conf[i].item()), 4),
                    "bbox_xyxy": [round(float(c), 1) for c in boxes.xyxy[i].tolist()],
                }
            )
        records.append(
            {
                "filename": fname,
                "image_h": result.orig_shape[0],
                "image_w": result.orig_shape[1],
                "num_detections": len(detections),
                "detections": detections,
            }
        )
    return records


def write_shard(records: List[Dict[str, Any]], shard_path: Path) -> None:
    """Atomically write a shard: write to .tmp then rename."""
    tmp_path = shard_path.with_suffix(".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp_path.rename(shard_path)


def run_inference(args: argparse.Namespace) -> None:
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    LOGGER.info("Collecting image files from %s ...", args.image_dir)
    all_images = iter_image_files(args.image_dir)
    total = len(all_images)
    LOGGER.info("Found %d images", total)
    if total == 0:
        LOGGER.warning("No images found – exiting.")
        return

    # Determine shards
    shard_size = args.shard_size
    num_shards = (total + shard_size - 1) // shard_size
    LOGGER.info("Will produce %d shard(s) of up to %d images each", num_shards, shard_size)

    done = completed_shards(output_dir) if args.resume else set()
    if done:
        LOGGER.info("Resuming – skipping %d completed shard(s): %s", len(done), sorted(done))

    # Load model
    LOGGER.info("Loading model %s ...", args.model)
    model = YOLO(args.model)
    LOGGER.info("Using %d prefetch workers", args.workers)

    t_start = time.time()
    total_processed = 0
    total_errors = 0

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for shard_idx in range(num_shards):
            if shard_idx in done:
                continue

            shard_start = shard_idx * shard_size
            shard_end = min(shard_start + shard_size, total)
            shard_images = all_images[shard_start:shard_end]
            shard_path = output_dir / f"shard_{shard_idx:05d}.jsonl"

            LOGGER.info(
                "Shard %d/%d  images %d–%d (%d images)",
                shard_idx + 1, num_shards, shard_start, shard_end - 1, len(shard_images),
            )

            shard_records: List[Dict[str, Any]] = []

            # Process in batches with prefetching
            batch_ranges = list(range(0, len(shard_images), args.batch_size))
            # Submit first batch prefetch
            next_prefetch = None
            for bi, batch_start in enumerate(batch_ranges):
                batch_paths = shard_images[batch_start : batch_start + args.batch_size]

                # Use prefetched data if available, otherwise prefetch now
                if next_prefetch is not None:
                    loaded = next_prefetch
                else:
                    loaded = prefetch_batch(batch_paths, executor)

                # Start prefetching the NEXT batch while GPU processes this one
                if bi + 1 < len(batch_ranges):
                    next_batch_start = batch_ranges[bi + 1]
                    next_batch_paths = shard_images[next_batch_start : next_batch_start + args.batch_size]
                    # Submit prefetch futures for next batch
                    next_futures = [(p, executor.submit(load_image, p)) for p in next_batch_paths]
                    # We'll resolve these at the start of the next iteration
                    next_prefetch_deferred = next_futures
                else:
                    next_prefetch_deferred = None

                # Separate successful loads from failures
                valid_images: List[np.ndarray] = []
                valid_names: List[str] = []
                for path, img in loaded:
                    if img is not None:
                        valid_images.append(img)
                        valid_names.append(path.name)
                    else:
                        LOGGER.warning("Failed to load: %s", path.name)
                        total_errors += 1

                # Run YOLO on pre-loaded numpy arrays
                if valid_images:
                    try:
                        results = model(
                            valid_images,
                            imgsz=args.imgsz,
                            conf=args.confidence_threshold,
                            verbose=False,
                            device=args.device or None,
                        )
                        records = process_results(results, valid_names)
                        shard_records.extend(records)
                    except Exception as exc:
                        LOGGER.warning("Batch inference error: %s – falling back to per-image", exc)
                        for img, name in zip(valid_images, valid_names):
                            try:
                                results = model(
                                    img,
                                    imgsz=args.imgsz,
                                    conf=args.confidence_threshold,
                                    verbose=False,
                                    device=args.device or None,
                                )
                                shard_records.extend(process_results(results, [name]))
                            except Exception as exc2:
                                LOGGER.warning("Error processing %s: %s", name, exc2)
                                total_errors += 1

                # Resolve next prefetch
                if next_prefetch_deferred is not None:
                    next_prefetch = [(p, f.result()) for p, f in next_prefetch_deferred]
                else:
                    next_prefetch = None

                total_processed += len(batch_paths)
                if total_processed % args.log_interval == 0 or total_processed == total:
                    elapsed = time.time() - t_start
                    rate = total_processed / elapsed if elapsed > 0 else 0
                    LOGGER.info(
                        "  Progress: %d / %d  (%.1f img/s)  errors=%d",
                        total_processed, total, rate, total_errors,
                    )

            write_shard(shard_records, shard_path)
            LOGGER.info("  Wrote %s (%d records)", shard_path.name, len(shard_records))

    elapsed = time.time() - t_start

    # Write summary
    summary = {
        "model": args.model,
        "image_dir": str(args.image_dir),
        "total_images": total,
        "total_processed": total_processed,
        "total_errors": total_errors,
        "num_shards": num_shards,
        "shard_size": shard_size,
        "confidence_threshold": args.confidence_threshold,
        "imgsz": args.imgsz,
        "workers": args.workers,
        "batch_size": args.batch_size,
        "elapsed_seconds": round(elapsed, 1),
        "images_per_second": round(total_processed / elapsed, 1) if elapsed > 0 else 0,
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    LOGGER.info("Done. %d images in %.1fs (%.1f img/s). Errors: %d", total_processed, elapsed, summary["images_per_second"], total_errors)
    LOGGER.info("Summary written to %s", summary_path)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run YOLO inference on image directory")
    p.add_argument("--image-dir", type=Path, required=True, help="Directory containing images")
    p.add_argument("--output-dir", type=Path, required=True, help="Output directory for JSONL shards")
    p.add_argument("--model", type=str, default="yolo11m.pt", help="YOLO model name or path")
    p.add_argument("--batch-size", type=int, default=32, help="Inference batch size")
    p.add_argument("--confidence-threshold", type=float, default=0.25, help="Minimum detection confidence")
    p.add_argument("--shard-size", type=int, default=10000, help="Images per shard")
    p.add_argument("--imgsz", type=int, default=640, help="YOLO input image size")
    p.add_argument("--device", type=str, default="", help="Device (e.g. 'cuda:0', 'cpu')")
    p.add_argument("--workers", type=int, default=8, help="Number of CPU threads for image prefetching")
    p.add_argument("--resume", action="store_true", help="Skip already-completed shards")
    p.add_argument("--log-interval", type=int, default=500, help="Log progress every N images")
    p.add_argument("--log-level", type=str, default="INFO", help="Logging level")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    setup_logging(args.log_level)
    if not args.image_dir.is_dir():
        raise FileNotFoundError(f"Image directory does not exist: {args.image_dir}")
    run_inference(args)
