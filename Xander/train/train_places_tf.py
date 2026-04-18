from __future__ import annotations

import argparse
import sys
import hashlib
import json
import logging
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

import numpy as np
import tensorflow as tf
from PIL import Image, ImageFile, UnidentifiedImageError


ImageFile.LOAD_TRUNCATED_IMAGES = False

# ---------------------------------------------------------------------------
# CONFIG / TYPES
# ---------------------------------------------------------------------------

# Fill this with the exact 50 labels for your dataset.
PLACE_LABELS: List[str] = []

LOGGER = logging.getLogger("places_tf")


@dataclass
class Row:
    filename: str
    url: str
    class_idx: int
    y: int
    incident_id: Optional[str]
    incident_signature: str
    split_group: str


@dataclass
class SplitRows:
    train: List[Row]
    val: List[Row]
    test: List[Row]
    split_mode: str


def parse_args() -> argparse.Namespace:
    # CLI for the four pipeline stages: parse_json -> build_tfrecords -> train -> eval/export.
    p = argparse.ArgumentParser(
        description="TensorFlow places training pipeline from JSON annotations (single labeled class per image)."
    )
    p.add_argument("--annotation-json", type=Path, required=True, help="Input JSON annotations file.")
    p.add_argument("--output-dir", type=Path, required=True, help="Output directory for artifacts.")
    p.add_argument(
        "--image-dir",
        type=Path,
        required=True,
        help="Local directory containing image files referenced by JSON keys (filenames).",
    )
    p.add_argument("--tfrecord-dir", type=Path, default=None, help="Optional TFRecord output dir.")
    p.add_argument(
        "--class-counts-json",
        type=Path,
        default=None,
        help="Optional JSON with class_positive/class_negative counts. If missing, counts are derived from annotation JSON.",
    )
    p.add_argument(
        "--place-labels-json",
        type=Path,
        default=None,
        help="Optional JSON list of 50 place labels. If omitted, PLACE_LABELS constant is used.",
    )
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Optional cap on number of valid parsed rows (for smoke tests). Applied before split/TFRecord build.",
    )
    p.add_argument("--epochs-head", type=int, default=4)
    p.add_argument("--epochs-finetune", type=int, default=12)
    p.add_argument("--lr-head", type=float, default=3e-4)
    p.add_argument("--lr-finetune", type=float, default=3e-5)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train-frac", type=float, default=0.8)
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--test-frac", type=float, default=0.1)
    p.add_argument("--num-shards-train", type=int, default=64)
    p.add_argument("--num-shards-val", type=int, default=8)
    p.add_argument("--num-shards-test", type=int, default=8)
    p.add_argument("--io-workers", type=int, default=16, help="Workers for local image read/decode + TFExample creation.")
    p.add_argument("--max-failures-log", type=int, default=1000, help="Max failed local image entries to log in stats JSON.")
    p.add_argument("--min-macro-samples-per-class", type=int, default=20)
    p.add_argument("--num-classes", type=int, default=50)
    p.add_argument("--image-quality-jpeg", type=int, default=95)
    p.add_argument("--skip-build-tfrecords", action="store_true")
    p.add_argument("--skip-train", action="store_true")
    p.add_argument("--steps-per-epoch", type=int, default=None)
    p.add_argument("--val-steps", type=int, default=None)
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p.parse_args()


def setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level),
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def load_place_labels(args: argparse.Namespace) -> List[str]:
    labels = list(PLACE_LABELS)
    if args.place_labels_json is not None:
        payload = json.loads(args.place_labels_json.read_text(encoding="utf-8"))
        if not isinstance(payload, list) or not all(isinstance(x, str) for x in payload):
            raise ValueError("--place-labels-json must contain a JSON list of strings")
        labels = payload
    elif not labels and args.class_counts_json is not None and args.class_counts_json.exists():
        payload = json.loads(args.class_counts_json.read_text(encoding="utf-8"))
        pos_map = payload.get("class_positive", {}) if isinstance(payload, dict) else {}
        neg_map = payload.get("class_negative", {}) if isinstance(payload, dict) else {}
        if isinstance(pos_map, dict) and isinstance(neg_map, dict):
            labels = sorted({str(k) for k in pos_map.keys()} | {str(k) for k in neg_map.keys()})
            LOGGER.info("Inferred %d place labels from class_counts_json", len(labels))
    labels = [x.strip() for x in labels if str(x).strip()]
    if len(labels) != args.num_classes:
        raise ValueError(
            f"Expected exactly {args.num_classes} place labels, got {len(labels)}. "
            "Provide --place-labels-json or fill PLACE_LABELS in the script."
        )
    if len(set(labels)) != len(labels):
        raise ValueError("PLACE_LABELS contains duplicates")
    return labels


def build_place_to_idx(place_labels: Sequence[str]) -> Dict[str, int]:
    return {label: idx for idx, label in enumerate(place_labels)}


def _stable_hash_float(text: str, seed: int) -> float:
    h = hashlib.sha1(f"{seed}:{text}".encode("utf-8")).hexdigest()
    return int(h[:15], 16) / float(16**15)


def parse_json_rows(annotation_json: Path, place_to_idx: Dict[str, int]) -> Tuple[List[Row], Dict[str, int]]:
    # Parse JSON entries into per-example rows (filename, url, class_idx, y), validating singleton places labels.
    payload = json.loads(annotation_json.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Annotation JSON must be a dict keyed by image filename")

    rows: List[Row] = []
    stats = defaultdict(int)

    for filename, entry in payload.items():
        stats["seen"] += 1
        if not isinstance(filename, str) or not filename:
            stats["skip_bad_filename"] += 1
            continue
        if not isinstance(entry, dict):
            stats["skip_bad_entry"] += 1
            continue

        url = entry.get("url")
        places = entry.get("places")
        incidents = entry.get("incidents")
        if not isinstance(url, str) or not url.strip():
            stats["skip_missing_url"] += 1
            continue
        if not isinstance(places, dict):
            stats["skip_missing_places"] += 1
            continue
        if incidents is not None and not isinstance(incidents, dict):
            stats["skip_bad_incidents"] += 1
            incidents = {}
        if len(places) != 1:
            stats["skip_places_not_singleton"] += 1
            continue

        place_label, y = next(iter(places.items()))
        if place_label not in place_to_idx:
            stats["skip_unknown_place_label"] += 1
            continue
        if y not in (0, 1):
            stats["skip_bad_target"] += 1
            continue

        incident_id = entry.get("incident_id")
        if incident_id is not None and not isinstance(incident_id, (str, int)):
            incident_id = None
        incident_id_s = str(incident_id) if incident_id is not None and str(incident_id).strip() else None
        incidents_dict = incidents if isinstance(incidents, dict) else {}
        incident_signature = _incident_signature(incidents_dict)

        host = urlparse(url).hostname or "unknown-host"
        group = incident_id_s if incident_id_s is not None else host.lower()
        rows.append(
            Row(
                filename=filename,
                url=url,
                class_idx=place_to_idx[place_label],
                y=int(y),
                incident_id=incident_id_s,
                incident_signature=incident_signature,
                split_group=group,
            )
        )
        stats["kept"] += 1

    return rows, dict(stats)


def split_rows_groupwise(rows: Sequence[Row], args: argparse.Namespace) -> SplitRows:
    # Split examples by group to avoid leakage: prefer incident_id.
    # If unavailable, stratify by (incident_signature, class_idx, y) to preserve incident/place linkage better.
    total = args.train_frac + args.val_frac + args.test_frac
    if not math.isclose(total, 1.0, rel_tol=0, abs_tol=1e-6):
        raise ValueError("train/val/test fractions must sum to 1.0")

    has_incident_id = any(r.incident_id for r in rows)
    split_mode = "incident_id" if has_incident_id else "incident_place_stratified"

    train: List[Row] = []
    val: List[Row] = []
    test: List[Row] = []
    t1 = args.train_frac
    t2 = args.train_frac + args.val_frac

    if has_incident_id:
        for row in rows:
            group_key = row.incident_id if row.incident_id else row.filename
            x = _stable_hash_float(group_key.lower(), args.seed)
            if x < t1:
                train.append(row)
            elif x < t2:
                val.append(row)
            else:
                test.append(row)
    else:
        strata: Dict[Tuple[str, int, int], List[Row]] = defaultdict(list)
        for row in rows:
            strata[(row.incident_signature, row.class_idx, row.y)].append(row)

        for stratum_rows in strata.values():
            stratum_rows.sort(key=lambda r: _stable_hash_float(r.filename.lower(), args.seed))
            n = len(stratum_rows)
            n_train = int(round(n * args.train_frac))
            n_val = int(round(n * args.val_frac))
            if n_train + n_val > n:
                overflow = n_train + n_val - n
                n_val = max(0, n_val - overflow)
            n_test = n - n_train - n_val

            train.extend(stratum_rows[:n_train])
            val.extend(stratum_rows[n_train : n_train + n_val])
            test.extend(stratum_rows[n_train + n_val : n_train + n_val + n_test])

    if not train or not val or not test:
        raise RuntimeError(f"Empty split produced (train={len(train)}, val={len(val)}, test={len(test)}). Adjust seed or fractions.")
    return SplitRows(train=train, val=val, test=test, split_mode=split_mode)


def _incident_signature(incidents: Dict[str, Any]) -> str:
    # Build a stable incident signature so fallback split can preserve incident/place relationships.
    if not incidents:
        return "__no_incident__"
    pos = sorted(str(k) for k, v in incidents.items() if v == 1)
    if pos:
        return "pos:" + "|".join(pos)
    # If no positive incident exists, keep the full sparse dict pattern to preserve structure.
    pairs = sorted(f"{k}={int(v)}" for k, v in incidents.items() if v in (0, 1))
    return "all:" + "|".join(pairs) if pairs else "__no_incident__"


def _example_bytes_feature(v: bytes) -> tf.train.Feature:
    return tf.train.Feature(bytes_list=tf.train.BytesList(value=[v]))


def _example_int_feature(v: int) -> tf.train.Feature:
    return tf.train.Feature(int64_list=tf.train.Int64List(value=[int(v)]))


def make_example(image_jpeg_bytes: bytes, row: Row) -> tf.train.Example:
    # Serialize one local image + label row into the TFRecord schema used by training/eval.
    feat: Dict[str, tf.train.Feature] = {
        "image/encoded": _example_bytes_feature(image_jpeg_bytes),
        "class_idx": _example_int_feature(row.class_idx),
        "y": _example_int_feature(row.y),
        "filename": _example_bytes_feature(row.filename.encode("utf-8")),
        "url": _example_bytes_feature(row.url.encode("utf-8")),
    }
    if row.incident_id is not None:
        feat["incident_id"] = _example_bytes_feature(row.incident_id.encode("utf-8"))
    return tf.train.Example(features=tf.train.Features(feature=feat))

def _decode_validate_reencode_jpeg(raw_bytes: bytes, jpeg_quality: int) -> bytes:
    # Decode/validate images with Pillow and re-encode to JPEG for a consistent TFRecord format.
    try:
        with Image.open(BytesIO(raw_bytes)) as img:
            img.load()
            if img.mode != "RGB":
                img = img.convert("RGB")
            out = BytesIO()
            img.save(out, format="JPEG", quality=jpeg_quality)
            return out.getvalue()
    except UnidentifiedImageError as exc:
        raise RuntimeError(f"unidentified image: {exc}") from exc
    except Exception as exc:
        raise RuntimeError(f"corrupt/unreadable image: {exc}") from exc


def _load_local_and_prepare_image(
    row: Row,
    image_dir: Path,
    jpeg_quality: int,
) -> Tuple[bool, Optional[bytes], Optional[str]]:
    image_path = image_dir / row.filename
    try:
        if not image_path.exists():
            return False, None, f"local image not found: {image_path}"
        raw = image_path.read_bytes()
        jpeg = _decode_validate_reencode_jpeg(raw, jpeg_quality=jpeg_quality)
        return True, jpeg, None
    except Exception as exc:
        return False, None, str(exc)


def _serialize_local_image_task(
    row: Row,
    image_dir: Path,
    jpeg_quality: int,
) -> Tuple[Optional[bytes], Optional[str]]:
    ok, jpeg_bytes, err = _load_local_and_prepare_image(
        row=row,
        image_dir=image_dir,
        jpeg_quality=jpeg_quality,
    )
    if not ok or jpeg_bytes is None:
        return None, err
    example = make_example(jpeg_bytes, row)
    return example.SerializeToString(), None


def write_sharded_tfrecords(
    rows: Sequence[Row],
    split_name: str,
    out_dir: Path,
    image_dir: Path,
    num_shards: int,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

    out_dir.mkdir(parents=True, exist_ok=True)
    num_shards = max(1, min(num_shards, max(1, len(rows))))

    shard_paths = [out_dir / f"{split_name}-{i:05d}-of-{num_shards:05d}.tfrecord" for i in range(num_shards)]
    writers = [tf.io.TFRecordWriter(str(p)) for p in shard_paths]
    stats = {
        "split": split_name,
        "input_rows": len(rows),
        "written": 0,
        "failed_local_read_or_decode": 0,
        "failure_examples": [],
        "tfrecords": [str(p) for p in shard_paths],
    }

    max_in_flight = max(32, args.io_workers * 4)
    in_flight = set()
    row_iter = iter(rows)

    with ThreadPoolExecutor(max_workers=args.io_workers) as ex:
        done_submitting = False
        shard_idx = 0
        while not done_submitting or in_flight:
            while not done_submitting and len(in_flight) < max_in_flight:
                try:
                    row = next(row_iter)
                except StopIteration:
                    done_submitting = True
                    break
                fut = ex.submit(
                    _serialize_local_image_task,
                    row,
                    image_dir,
                    args.image_quality_jpeg,
                )
                fut.row = row  # type: ignore[attr-defined]
                in_flight.add(fut)

            if not in_flight:
                continue
            done, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
            for fut in done:
                row = fut.row  # type: ignore[attr-defined]
                try:
                    serialized, err = fut.result()
                except Exception as exc:
                    serialized, err = None, f"unexpected worker error: {exc}"
                if serialized is None:
                    stats["failed_local_read_or_decode"] += 1
                    if len(stats["failure_examples"]) < args.max_failures_log:
                        stats["failure_examples"].append({"filename": row.filename, "url": row.url, "error": err or "unknown"})
                    continue
                writers[shard_idx].write(serialized)
                shard_idx = (shard_idx + 1) % num_shards
                stats["written"] += 1
                if stats["written"] % 1000 == 0:
                    LOGGER.info("[%s] written=%d failed=%d", split_name, stats["written"], stats["failed_local_read_or_decode"])

    for w in writers:
        w.close()

    meta_path = out_dir / f"{split_name}_build_stats.json"
    meta_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    LOGGER.info("Wrote %s TFRecords: %d examples (failed %d)", split_name, stats["written"], stats["failed_local_read_or_decode"])
    return stats


def build_tfrecords(splits: SplitRows, tfrecord_root: Path, image_dir: Path, args: argparse.Namespace) -> Dict[str, Dict[str, Any]]:
    # Build local-image TFRecords for train/val/test splits.
    results = {}
    for split_name, rows, num_shards in [
        ("train", splits.train, args.num_shards_train),
        ("val", splits.val, args.num_shards_val),
        ("test", splits.test, args.num_shards_test),
    ]:
        results[split_name] = write_sharded_tfrecords(
            rows=rows,
            split_name=split_name,
            out_dir=tfrecord_root / split_name,
            image_dir=image_dir,
            num_shards=num_shards,
            args=args,
        )
    (tfrecord_root / "build_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def _parse_tfrecord_example(example_proto: tf.Tensor) -> Dict[str, tf.Tensor]:
    spec = {
        "image/encoded": tf.io.FixedLenFeature([], tf.string),
        "class_idx": tf.io.FixedLenFeature([], tf.int64),
        "y": tf.io.FixedLenFeature([], tf.int64),
        "filename": tf.io.FixedLenFeature([], tf.string),
        "url": tf.io.FixedLenFeature([], tf.string),
        "incident_id": tf.io.FixedLenFeature([], tf.string, default_value=b""),
    }
    return tf.io.parse_single_example(example_proto, spec)


def _resize_shorter_side(image: tf.Tensor, target_short: int = 256) -> tf.Tensor:
    image = tf.cast(image, tf.float32)
    shape = tf.shape(image)
    h = tf.cast(shape[0], tf.float32)
    w = tf.cast(shape[1], tf.float32)
    scale = tf.cast(target_short, tf.float32) / tf.minimum(h, w)
    new_h = tf.cast(tf.round(h * scale), tf.int32)
    new_w = tf.cast(tf.round(w * scale), tf.int32)
    return tf.image.resize(image, [new_h, new_w], method=tf.image.ResizeMethod.BILINEAR)


def _center_crop(image: tf.Tensor, size: int = 224) -> tf.Tensor:
    shape = tf.shape(image)
    h = shape[0]
    w = shape[1]
    top = tf.maximum(0, (h - size) // 2)
    left = tf.maximum(0, (w - size) // 2)
    return tf.image.crop_to_bounding_box(image, top, left, size, size)


def _augment_train(image: tf.Tensor, seed: int) -> tf.Tensor:
    image = tf.image.random_flip_left_right(image, seed=seed)
    image = tf.image.random_brightness(image, max_delta=0.08, seed=seed)
    image = tf.image.random_contrast(image, lower=0.9, upper=1.1, seed=seed)
    image = tf.image.random_saturation(image, lower=0.9, upper=1.1, seed=seed)
    image = tf.clip_by_value(image, 0.0, 255.0)
    return image


def make_dataset(tfrecord_files: Sequence[str], batch_size: int, training: bool, seed: int) -> tf.data.Dataset:
    # tf.data input pipeline: decode -> resize/crop -> augment (train only) -> batch/prefetch.
    if not tfrecord_files:
        raise ValueError("No TFRecord files provided")

    ds = tf.data.Dataset.from_tensor_slices(list(tfrecord_files))
    if training:
        ds = ds.shuffle(len(tfrecord_files), seed=seed, reshuffle_each_iteration=True)
    ds = ds.interleave(
        lambda p: tf.data.TFRecordDataset(p, num_parallel_reads=1),
        cycle_length=min(16, max(1, len(tfrecord_files))),
        num_parallel_calls=tf.data.AUTOTUNE,
        deterministic=not training,
    )
    if training:
        ds = ds.shuffle(10000, seed=seed, reshuffle_each_iteration=True)

    def _map_fn(raw: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        ex = _parse_tfrecord_example(raw)
        image = tf.io.decode_jpeg(ex["image/encoded"], channels=3)
        image = _resize_shorter_side(image, 256)
        if training:
            image = tf.image.random_crop(image, [224, 224, 3], seed=seed)
            image = _augment_train(image, seed=seed)
        else:
            image = _center_crop(image, 224)
        image = tf.keras.applications.efficientnet_v2.preprocess_input(tf.cast(image, tf.float32))
        # Pack [class_idx, y] into a single label tensor so Keras can route it to the single model output.
        targets = tf.stack(
            [
                tf.cast(ex["class_idx"], tf.float32),
                tf.cast(ex["y"], tf.float32),
            ],
            axis=0,
        )
        return image, targets

    ds = ds.map(_map_fn, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size, drop_remainder=False)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds

class SelectiveWeightedBCE(tf.keras.losses.Loss):
    # Only supervise the single labeled class per example by gathering the corresponding logit.
    def __init__(self, pos_weight: Sequence[float], name: str = "selective_weighted_bce") -> None:
        super().__init__(name=name, reduction=tf.keras.losses.Reduction.SUM_OVER_BATCH_SIZE)
        self.pos_weight = tf.constant(np.asarray(pos_weight, dtype=np.float32))

    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        # y_true shape: [batch, 2] -> [:,0]=class_idx, [:,1]=binary label
        class_idx = tf.cast(tf.round(y_true[:, 0]), tf.int32)
        y = tf.cast(y_true[:, 1], tf.float32)
        # With mixed precision, model logits may be float16. Compute loss in float32 for stability and type consistency.
        logits_f32 = tf.cast(y_pred, tf.float32)
        logit_c = tf.gather(logits_f32, class_idx, axis=1, batch_dims=1)
        weight_c = tf.cast(tf.gather(self.pos_weight, class_idx), tf.float32)
        loss = tf.nn.weighted_cross_entropy_with_logits(labels=y, logits=logit_c, pos_weight=weight_c)
        return tf.reduce_mean(loss)


def build_model(num_classes: int) -> Tuple[tf.keras.Model, tf.keras.Model]:
    # Shared 50-output places model: EfficientNetV2B0 backbone + lightweight classification head.
    inputs = tf.keras.Input(shape=(224, 224, 3), name="image")
    backbone = tf.keras.applications.EfficientNetV2B0(include_top=False, weights="imagenet", input_tensor=inputs)
    x = backbone.output
    x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = tf.keras.layers.Dropout(0.2, name="dropout")(x)
    embedding = tf.keras.layers.Identity(name="embedding")(x)
    logits = tf.keras.layers.Dense(num_classes, name="logits")(embedding)
    model = tf.keras.Model(inputs=inputs, outputs=logits, name="places_efficientnetv2b0")
    return model, backbone


def freeze_backbone(backbone: tf.keras.Model, trainable: bool) -> None:
    backbone.trainable = trainable


def keep_batchnorm_frozen(layer: tf.keras.layers.Layer) -> None:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False
    if hasattr(layer, "layers"):
        for sub in layer.layers:  # type: ignore[attr-defined]
            keep_batchnorm_frozen(sub)


def derive_class_counts_from_rows(rows: Sequence[Row], place_labels: Sequence[str]) -> Dict[str, Dict[str, int]]:
    # Derive per-class positive/negative counts directly from parsed singleton places labels.
    pos_map = {label: 0 for label in place_labels}
    neg_map = {label: 0 for label in place_labels}
    for row in rows:
        label = place_labels[row.class_idx]
        if row.y == 1:
            pos_map[label] += 1
        elif row.y == 0:
            neg_map[label] += 1
    return {"class_positive": pos_map, "class_negative": neg_map}


def load_class_pos_weights(
    class_counts_json: Optional[Path],
    place_labels: Sequence[str],
    rows_for_fallback: Optional[Sequence[Row]] = None,
    clip_max: float = 20.0,
) -> np.ndarray:
    if class_counts_json is not None and class_counts_json.exists():
        payload = json.loads(class_counts_json.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("--class-counts-json must be a JSON object")
        pos_map = payload.get("class_positive")
        neg_map = payload.get("class_negative")
        if not isinstance(pos_map, dict) or not isinstance(neg_map, dict):
            raise ValueError("class_counts_json must contain dicts: class_positive and class_negative")
    else:
        if rows_for_fallback is None:
            raise ValueError("class counts file missing and no rows provided for fallback count derivation")
        payload = derive_class_counts_from_rows(rows_for_fallback, place_labels)
        pos_map = payload["class_positive"]
        neg_map = payload["class_negative"]
        LOGGER.info("Derived class counts from annotation rows (no class_counts_json file found).")

    weights = np.ones(len(place_labels), dtype=np.float32)
    for i, label in enumerate(place_labels):
        pos = float(pos_map.get(label, 0))  # type: ignore[union-attr]
        neg = float(neg_map.get(label, 0))  # type: ignore[union-attr]
        weights[i] = clip_max if pos <= 0 else float(np.clip(neg / pos, 1e-6, clip_max))
    return weights


class ValPerClassMetrics(tf.keras.callbacks.Callback):
    # Validation callback computing per-class AUROC/AUPRC on examples where class_idx == c.
    def __init__(
        self,
        val_ds: tf.data.Dataset,
        num_classes: int,
        min_samples_per_class: int = 20,
        max_steps: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.val_ds = val_ds
        self.num_classes = num_classes
        self.min_samples_per_class = min_samples_per_class
        self.max_steps = max_steps

    def on_epoch_end(self, epoch: int, logs: Optional[Dict[str, Any]] = None) -> None:
        logs = logs if logs is not None else {}
        all_class_idx: List[np.ndarray] = []
        all_y: List[np.ndarray] = []
        all_logits: List[np.ndarray] = []

        step = 0
        for images, targets in self.val_ds:
            logits = self.model(images, training=False)
            all_class_idx.append(targets[:, 0].numpy())
            all_y.append(targets[:, 1].numpy())
            all_logits.append(logits.numpy())
            step += 1
            if self.max_steps is not None and step >= self.max_steps:
                break

        if not all_logits:
            LOGGER.warning("Validation dataset produced no batches for metrics callback")
            logs["val_macro_auprc"] = float("nan")
            logs["val_macro_auroc"] = float("nan")
            logs["val_classes_with_metrics"] = 0
            return

        class_idx = np.concatenate(all_class_idx).astype(np.int32)
        y = np.concatenate(all_y).astype(np.float32)
        logits = np.concatenate(all_logits).astype(np.float32)
        probs_for_labeled_class = tf.math.sigmoid(tf.gather(logits, class_idx, axis=1, batch_dims=1)).numpy()

        per_class_auprc: Dict[int, float] = {}
        per_class_auroc: Dict[int, float] = {}
        for c in range(self.num_classes):
            mask = class_idx == c
            n = int(mask.sum())
            if n < self.min_samples_per_class:
                continue
            y_c = y[mask]
            if np.unique(y_c).size < 2:
                continue
            p_c = probs_for_labeled_class[mask]
            m_pr = tf.keras.metrics.AUC(curve="PR")
            m_roc = tf.keras.metrics.AUC(curve="ROC")
            m_pr.update_state(y_c, p_c)
            m_roc.update_state(y_c, p_c)
            per_class_auprc[c] = float(m_pr.result().numpy())
            per_class_auroc[c] = float(m_roc.result().numpy())

        logs["val_macro_auprc"] = float(np.mean(list(per_class_auprc.values()))) if per_class_auprc else float("nan")
        logs["val_macro_auroc"] = float(np.mean(list(per_class_auroc.values()))) if per_class_auroc else float("nan")
        logs["val_classes_with_metrics"] = len(per_class_auprc)
        LOGGER.info(
            "Val per-class metrics: classes=%d | macro AUPRC=%.5f | macro AUROC=%.5f",
            logs["val_classes_with_metrics"],
            logs["val_macro_auprc"],
            logs["val_macro_auroc"],
        )


def compile_model(model: tf.keras.Model, pos_weight: np.ndarray, lr: float, weight_decay: float) -> None:
    optimizer = tf.keras.optimizers.AdamW(learning_rate=lr, weight_decay=weight_decay)
    model.compile(optimizer=optimizer, loss=SelectiveWeightedBCE(pos_weight=pos_weight))


def get_tfrecord_files(tfrecord_root: Path, split_name: str) -> List[str]:
    files = sorted(str(p) for p in (tfrecord_root / split_name).glob("*.tfrecord"))
    if not files:
        raise FileNotFoundError(f"No TFRecord files found for split '{split_name}' in {tfrecord_root / split_name}")
    return files


def train(tfrecord_root: Path, output_dir: Path, pos_weight: np.ndarray, args: argparse.Namespace) -> tf.keras.Model:
    # Two-phase training schedule: head-only warmup, then fine-tune backbone with BN frozen.
    tf.keras.mixed_precision.set_global_policy("mixed_float16")
    fit_verbose = 1 if sys.stdout.isatty() else 2

    train_files = get_tfrecord_files(tfrecord_root, "train")
    val_files = get_tfrecord_files(tfrecord_root, "val")
    train_ds = make_dataset(train_files, batch_size=args.batch_size, training=True, seed=args.seed)
    val_ds = make_dataset(val_files, batch_size=args.batch_size, training=False, seed=args.seed)

    model, backbone = build_model(num_classes=args.num_classes)
    LOGGER.info("Model params: %.2fM", model.count_params() / 1e6)

    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    val_metrics_cb = ValPerClassMetrics(
        val_ds=val_ds,
        num_classes=args.num_classes,
        min_samples_per_class=args.min_macro_samples_per_class,
        max_steps=args.val_steps,
    )
    common_callbacks = [
        val_metrics_cb,
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(ckpt_dir / "best_phaseB.weights.h5"),
            monitor="val_macro_auprc",
            mode="max",
            save_best_only=True,
            save_weights_only=True,
        ),
        tf.keras.callbacks.CSVLogger(str(output_dir / "training_log.csv"), append=True),
    ]

    freeze_backbone(backbone, trainable=False)
    compile_model(model, pos_weight=pos_weight, lr=args.lr_head, weight_decay=args.weight_decay)
    LOGGER.info("Phase A: head training for %d epochs (lr=%g)", args.epochs_head, args.lr_head)
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs_head,
        callbacks=common_callbacks,
        steps_per_epoch=args.steps_per_epoch,
        validation_steps=args.val_steps,
        verbose=fit_verbose,
    )

    freeze_backbone(backbone, trainable=True)
    keep_batchnorm_frozen(model)
    compile_model(model, pos_weight=pos_weight, lr=args.lr_finetune, weight_decay=args.weight_decay)
    LOGGER.info("Phase B: fine-tune for up to %d epochs (lr=%g), BN frozen", args.epochs_finetune, args.lr_finetune)
    phase_b_callbacks = common_callbacks + [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_macro_auprc",
            mode="max",
            patience=3,
            restore_best_weights=True,
        )
    ]
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs_head + args.epochs_finetune,
        initial_epoch=args.epochs_head,
        callbacks=phase_b_callbacks,
        steps_per_epoch=args.steps_per_epoch,
        validation_steps=args.val_steps,
        verbose=fit_verbose,
    )
    return model


def evaluate(model: tf.keras.Model, tfrecord_root: Path, args: argparse.Namespace) -> Dict[str, Any]:
    # Final test evaluation using the same per-class filtered metrics logic as validation.
    test_files = get_tfrecord_files(tfrecord_root, "test")
    test_ds = make_dataset(test_files, batch_size=args.batch_size, training=False, seed=args.seed)
    cb = ValPerClassMetrics(
        val_ds=test_ds,
        num_classes=args.num_classes,
        min_samples_per_class=args.min_macro_samples_per_class,
        max_steps=None,
    )
    cb.set_model(model)
    logs: Dict[str, Any] = {}
    cb.on_epoch_end(epoch=0, logs=logs)
    return {
        "test_macro_auprc": logs.get("val_macro_auprc"),
        "test_macro_auroc": logs.get("val_macro_auroc"),
        "test_classes_with_metrics": logs.get("val_classes_with_metrics"),
    }


def export_models(model: tf.keras.Model, output_dir: Path) -> None:
    # Export inference SavedModel (50 sigmoid probs) and embedding SavedModel (penultimate features).
    export_dir = output_dir / "export"
    export_dir.mkdir(parents=True, exist_ok=True)
    probs = tf.keras.layers.Activation("sigmoid", dtype="float32", name="probs")(model.output)
    infer_model = tf.keras.Model(inputs=model.input, outputs=probs, name="places_probs_model")
    infer_model.save(export_dir / "saved_model_probs")

    embedding_tensor = model.get_layer("embedding").output
    embedding_model = tf.keras.Model(inputs=model.input, outputs=embedding_tensor, name="places_embedding_model")
    embedding_model.save(export_dir / "saved_model_embedding")
    LOGGER.info("Exported models to %s", export_dir)

def save_manifest(
    output_dir: Path,
    args: argparse.Namespace,
    place_labels: Sequence[str],
    parse_stats: Dict[str, int],
    split_rows: SplitRows,
    tfrecord_stats: Optional[Dict[str, Any]],
    eval_stats: Optional[Dict[str, Any]],
) -> None:
    manifest = {
        "annotation_json": str(args.annotation_json),
        "num_classes": args.num_classes,
        "place_labels": list(place_labels),
        "parse_stats": parse_stats,
        "split_mode": split_rows.split_mode,
        "split_counts": {
            "train": len(split_rows.train),
            "val": len(split_rows.val),
            "test": len(split_rows.test),
        },
        "tfrecord_stats": tfrecord_stats,
        "eval_stats": eval_stats,
    }
    (output_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main() -> None:
    # Orchestrates the full pipeline: parse_json -> build_tfrecords -> train -> eval -> export.
    args = parse_args()
    setup_logging(args.log_level)
    set_seed(args.seed)

    if args.batch_size < 1:
        raise ValueError("--batch-size must be >= 1")
    if not args.image_dir.exists() or not args.image_dir.is_dir():
        raise FileNotFoundError(f"--image-dir is not a valid directory: {args.image_dir}")

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    tfrecord_root = args.tfrecord_dir or (output_dir / "tfrecords")
    tfrecord_root.mkdir(parents=True, exist_ok=True)

    # 1) Build place_to_idx from PLACE_LABELS.
    place_labels = load_place_labels(args)
    place_to_idx = build_place_to_idx(place_labels)

    # 2) Parse JSON rows: filename, url, class_idx, y.
    rows, parse_stats = parse_json_rows(args.annotation_json, place_to_idx)
    LOGGER.info("Parsed rows stats: %s", parse_stats)
    if not rows:
        raise RuntimeError("No valid rows found after parsing/validation")
    if args.max_rows is not None:
        if args.max_rows < 1:
            raise ValueError("--max-rows must be >= 1")
        if len(rows) > args.max_rows:
            rows = sorted(rows, key=lambda r: _stable_hash_float(r.filename.lower(), args.seed))[: args.max_rows]
            LOGGER.info("Using deterministic subset: %d rows (from %d valid rows)", len(rows), parse_stats.get("kept", len(rows)))

    # 3) Split train/val/test groupwise (incident_id if available, else incident/place-aware fallback).
    split_rows = split_rows_groupwise(rows, args)
    LOGGER.info(
        "Split mode=%s | train=%d val=%d test=%d",
        split_rows.split_mode,
        len(split_rows.train),
        len(split_rows.val),
        len(split_rows.test),
    )

    tfrecord_stats: Optional[Dict[str, Any]] = None
    if not args.skip_build_tfrecords:
        # 4-5) Read local images, skip missing/corrupt ones, write sharded TFRecords.
        tfrecord_stats = build_tfrecords(split_rows, tfrecord_root=tfrecord_root, image_dir=args.image_dir, args=args)

    if args.skip_train:
        save_manifest(output_dir, args, place_labels, parse_stats, split_rows, tfrecord_stats, eval_stats=None)
        LOGGER.info("Done (build only mode)")
        return

    # 8) Per-class pos_weight from provided counts.
    pos_weight = load_class_pos_weights(
        args.class_counts_json,
        place_labels,
        rows_for_fallback=rows,
        clip_max=20.0,
    )
    LOGGER.info("Pos weights min=%.3f median=%.3f max=%.3f", pos_weight.min(), np.median(pos_weight), pos_weight.max())

    # 10) Two-phase training schedule.
    model = train(tfrecord_root=tfrecord_root, output_dir=output_dir, pos_weight=pos_weight, args=args)

    # 9) Test evaluation with per-class filtered AUROC/AUPRC.
    eval_stats = evaluate(model=model, tfrecord_root=tfrecord_root, args=args)
    LOGGER.info("Test eval: %s", eval_stats)

    # 11) Export SavedModels.
    export_models(model=model, output_dir=output_dir)

    save_manifest(output_dir, args, place_labels, parse_stats, split_rows, tfrecord_stats, eval_stats)


if __name__ == "__main__":
    main()
