"""Data preparation pipeline for CIRI."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.model_selection import StratifiedKFold

from ..data.clip_loader import ClipEmbeddingLoader
from ..data.yolo_loader import YOLODetectionLoader
from ..data.dataset import MultimodalIncidentDataset
from ..core.config import Config

LOGGER = logging.getLogger(__name__)


def _has_cached_clip(clip_dir: Path) -> bool:
    """Check if cached CLIP embeddings exist."""
    clip_dir = Path(clip_dir)
    return clip_dir.exists() and any(clip_dir.glob("*.npy"))


def _has_cached_yolo(yolo_dir: Path) -> bool:
    """Check if cached YOLO detections exist."""
    yolo_dir = Path(yolo_dir)
    return yolo_dir.exists() and any(yolo_dir.glob("*.jsonl"))


def _ensure_clip_embeddings(
    config: Config,
    clip_dir: Path,
    cache_clip: bool,
    data_limit: Optional[int] = None,
) -> None:
    """Ensure CLIP embeddings exist, computing them if needed.

    Args:
        config: Configuration object
        clip_dir: Directory for CLIP embeddings
        cache_clip: If True, use cache when available; if False, always recompute
        data_limit: Optional limit on images to process
    """
    if cache_clip and _has_cached_clip(clip_dir):
        LOGGER.info("Using cached CLIP embeddings from %s", clip_dir)
        return

    # Need to compute — find image directory
    image_dir = Path(
        config.get("data_paths.images", os.environ.get("ECCV_TRAIN_IMAGES_DIR", ""))
    )
    if not image_dir.exists():
        raise FileNotFoundError(
            f"No cached CLIP embeddings at {clip_dir} and image directory "
            f"not found at {image_dir}. Set ECCV_TRAIN_IMAGES_DIR in .env "
            f"or provide cached embeddings."
        )

    from .clip_extraction import extract_clip_embeddings

    # Find CLIP model
    clip_model_path = None
    default_ckpt = Path("Xander/models/incidents_clip.pt")
    if default_ckpt.exists():
        clip_model_path = default_ckpt

    clip_model_name = config.get(
        "clip.model_name", os.environ.get("CLIP_MODEL_NAME", "ViT-B-32")
    )
    clip_pretrained = config.get(
        "clip.pretrained", os.environ.get("CLIP_PRETRAINED", "laion2b_s34b_b79k")
    )

    LOGGER.info("Computing CLIP embeddings from %s ...", image_dir)
    extract_clip_embeddings(
        image_dir=image_dir,
        output_dir=clip_dir,
        model_path=clip_model_path,
        clip_model_name=clip_model_name,
        clip_pretrained=clip_pretrained,
        batch_size=config.get("training.batch_size", 128),
        num_workers=config.get("training.num_workers", 4),
        data_limit=data_limit,
    )


def _ensure_yolo_detections(
    config: Config,
    yolo_dir: Path,
    cache_yolo: bool,
    data_limit: Optional[int] = None,
) -> None:
    """Ensure YOLO detections exist, computing them if needed.

    Args:
        config: Configuration object
        yolo_dir: Directory for YOLO detections
        cache_yolo: If True, use cache when available; if False, always recompute
        data_limit: Optional limit on images to process
    """
    if cache_yolo and _has_cached_yolo(yolo_dir):
        LOGGER.info("Using cached YOLO detections from %s", yolo_dir)
        return

    # Need to compute — find image directory
    image_dir = Path(
        config.get("data_paths.images", os.environ.get("ECCV_TRAIN_IMAGES_DIR", ""))
    )
    if not image_dir.exists():
        raise FileNotFoundError(
            f"No cached YOLO detections at {yolo_dir} and image directory "
            f"not found at {image_dir}. Set ECCV_TRAIN_IMAGES_DIR in .env "
            f"or provide cached detections."
        )

    from .yolo_extraction import extract_yolo_detections

    yolo_model = config.get(
        "yolo.model_path", os.environ.get("YOLO_MODEL_PATH", "yolo11m.pt")
    )

    LOGGER.info("Computing YOLO detections from %s ...", image_dir)
    extract_yolo_detections(
        image_dir=image_dir,
        output_dir=yolo_dir,
        model_path=yolo_model,
        batch_size=32,
        confidence_threshold=config.get("training.yolo_min_confidence", 0.25),
        num_workers=config.get("training.num_workers", 4),
        data_limit=data_limit,
    )


def _infer_places_labels(labels_path: Path) -> List[str]:
    """Infer sorted list of unique place names from the labels JSON.

    Places annotations use the same format as incidents: a dict mapping
    place name to a label value (e.g. {"forest road": 0, "building outdoor": 1}).

    Args:
        labels_path: Path to labels JSON

    Returns:
        Sorted list of unique place names
    """
    import json

    if not labels_path.exists():
        return []

    with open(labels_path, "r", encoding="utf-8") as f:
        labels_data = json.load(f)

    places = set()
    for entry in labels_data.values():
        if isinstance(entry, dict):
            place_data = entry.get("places")
            if isinstance(place_data, dict):
                places.update(place_data.keys())
            elif isinstance(place_data, str) and place_data:
                places.add(place_data)

    return sorted(places)


def _extract_places_vectors(
    labels_path: Path,
    filenames: np.ndarray,
    places_labels: List[str],
) -> np.ndarray:
    """Extract places feature vectors from JSON annotations.

    Places use the same dict format as incidents: keys are place names,
    values are label values (0=primary, 1=secondary, both treated as positive).

    Args:
        labels_path: Path to labels JSON
        filenames: Array of filenames to extract for
        places_labels: Sorted list of place category names

    Returns:
        (N, num_places) float32 array of place vectors
    """
    import json

    num_places = len(places_labels)
    vectors = np.zeros((len(filenames), num_places), dtype=np.float32)

    if not labels_path.exists() or num_places == 0:
        return vectors

    with open(labels_path, "r", encoding="utf-8") as f:
        labels_data = json.load(f)

    place_to_idx = {name: i for i, name in enumerate(places_labels)}

    for i, filename in enumerate(filenames):
        entry = None
        if filename in labels_data:
            entry = labels_data[filename]
        else:
            stem = Path(filename).stem
            if stem in labels_data:
                entry = labels_data[stem]

        if entry is not None:
            place_data = entry.get("places")
            if isinstance(place_data, dict):
                for place_name in place_data.keys():
                    if place_name in place_to_idx:
                        vectors[i, place_to_idx[place_name]] = 1.0
            elif isinstance(place_data, str) and place_data in place_to_idx:
                vectors[i, place_to_idx[place_data]] = 1.0

    annotated = (vectors.sum(axis=1) > 0).sum()
    LOGGER.info("Places vectors: %d/%d images have place annotations (%d categories)",
                annotated, len(filenames), num_places)

    return vectors


def load_dataset(
    config: Config,
    incident_labels: List[str],
    data_limit: Optional[int] = None,
    cache_clip: bool = True,
    cache_yolo: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Load CLIP embeddings, YOLO vectors, labels, and places vectors.

    If cached features exist, loads them from disk. Otherwise computes
    them from raw images (requires image directory in config/env).

    Args:
        config: Configuration object
        incident_labels: List of incident label names
        data_limit: Optional limit on number of samples
        cache_clip: If True, use cached CLIP embeddings when available
        cache_yolo: If True, use cached YOLO detections when available

    Returns:
        Tuple of (clip_embeddings, yolo_vectors, labels, filenames, masks, places_vectors)
        places_vectors is None if places_dim is 0 in config.
    """
    data_paths = config.get("data_paths", {})
    clip_dir = Path(data_paths.get("clip_embeddings", "./data/clip_embeddings"))
    yolo_dir = Path(data_paths.get("yolo_detections", "./data/yolo_detections"))

    # Ensure features exist (compute if missing)
    _ensure_clip_embeddings(config, clip_dir, cache_clip, data_limit)
    _ensure_yolo_detections(config, yolo_dir, cache_yolo, data_limit)

    # Load CLIP embeddings
    clip_loader = ClipEmbeddingLoader(
        embedding_dir=clip_dir,
        incident_labels=incident_labels,
    )
    clip_embeddings, clip_filenames = clip_loader.load_all()

    # Load YOLO vectors
    yolo_loader = YOLODetectionLoader(
        detection_dir=yolo_dir,
        min_confidence=config.get("training.yolo_min_confidence", 0.25),
    )
    yolo_vectors, yolo_filenames = yolo_loader.load_all()

    # Align by filename
    clip_name_to_idx = {name: i for i, name in enumerate(clip_filenames)}
    yolo_name_to_idx = {name: i for i, name in enumerate(yolo_filenames)}

    # Intersect filenames
    common_filenames = set(clip_name_to_idx.keys()) & set(yolo_name_to_idx.keys())
    if not common_filenames:
        raise ValueError("No common filenames between CLIP and YOLO data")

    common_filenames = sorted(common_filenames)
    LOGGER.info("Found %d common filenames (CLIP=%d, YOLO=%d, dropped=%d)",
        len(common_filenames), len(clip_filenames), len(yolo_filenames),
        len(clip_filenames) + len(yolo_filenames) - 2 * len(common_filenames))

    clip_indices = [clip_name_to_idx[f] for f in common_filenames]
    yolo_indices = [yolo_name_to_idx[f] for f in common_filenames]

    clip_embeddings = clip_embeddings[clip_indices]
    yolo_vectors = yolo_vectors[yolo_indices]
    filenames = np.array(common_filenames)

    # Load labels using aligned filenames
    labels_path = Path(data_paths.get("labels", "./data/annotations.json"))
    labels, masks = _load_labels(labels_path, filenames, incident_labels)

    # Extract places vectors if places_dim > 0
    places_dim = config.get("fusion.places_dim", 0)
    places_vectors = None
    if places_dim > 0:
        places_labels = _infer_places_labels(labels_path)
        if places_labels:
            places_vectors = _extract_places_vectors(labels_path, filenames, places_labels)
            LOGGER.info("Loaded places vectors: shape=%s", places_vectors.shape)
        else:
            LOGGER.warning("places_dim=%d but no place labels found in %s", places_dim, labels_path)

    # Limit data if requested
    if data_limit:
        clip_embeddings = clip_embeddings[:data_limit]
        yolo_vectors = yolo_vectors[:data_limit]
        labels = labels[:data_limit]
        masks = masks[:data_limit]
        filenames = filenames[:data_limit]
        if places_vectors is not None:
            places_vectors = places_vectors[:data_limit]

    return (
        clip_embeddings,
        yolo_vectors,
        labels,
        filenames,
        masks,
        places_vectors,
    )


def _load_labels(
    labels_path: Path,
    filenames: np.ndarray,
    incident_labels: List[str],
) -> Tuple[np.ndarray, np.ndarray]:
    """Load incident labels from JSON.

    Args:
        labels_path: Path to labels JSON
        filenames: Array of filenames
        incident_labels: List of incident label names

    Returns:
        Tuple of (labels, masks) where:
            - labels: Binary label matrix (N, num_classes)
            - masks: Binary mask matrix (N, num_classes) — 1 if label was
              explicitly annotated, 0 if unknown/missing
    """
    import json

    num_classes = len(incident_labels)
    labels = np.zeros((len(filenames), num_classes), dtype=np.float32)
    masks = np.zeros((len(filenames), num_classes), dtype=np.float32)

    if not labels_path.exists():
        LOGGER.warning("Labels file not found: %s", labels_path)
        return labels, masks

    with open(labels_path, "r", encoding="utf-8") as f:
        labels_data = json.load(f)

    incident_to_idx = {name: i for i, name in enumerate(incident_labels)}

    for i, filename in enumerate(filenames):
        entry = None
        if filename in labels_data:
            entry = labels_data[filename]
        else:
            stem = Path(filename).stem
            if stem in labels_data:
                entry = labels_data[stem]

        if entry is not None:
            incidents = entry.get("incidents", {})
            for label_name, value in incidents.items():
                if label_name in incident_to_idx:
                    idx = incident_to_idx[label_name]
                    if value in (0, 1):
                        # Both 0 (primary) and 1 (secondary) indicate positive label
                        labels[i, idx] = 1.0
                    else:
                        # Threshold non-binary values (e.g. 0.5 for "maybe")
                        labels[i, idx] = 1.0 if value >= 0.5 else 0.0
            # If this image has ANY annotation, treat all classes as known:
            # listed classes are positive (set above), unlisted are negatives (zeros)
            masks[i, :] = 1.0

    return labels, masks


def create_k_fold_splits(
    labels: np.ndarray,
    n_splits: int = 5,
    random_state: int = 42,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Create stratified k-fold splits based on label prevalence.

    Args:
        labels: Binary label matrix (N, num_classes)
        n_splits: Number of folds
        random_state: Random seed

    Returns:
        List of (train_indices, val_indices) tuples
    """
    # Use label prevalence for stratification
    label_prevalence = labels.mean(axis=0)  # Fraction of samples with each label

    # For stratification, we use the number of positive labels per sample
    num_pos_labels = labels.sum(axis=1)

    skf = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )

    folds = []
    for train_idx, val_idx in skf.split(np.zeros(len(labels)), num_pos_labels):
        folds.append((train_idx, val_idx))

    LOGGER.info("Created %d k-fold splits", len(folds))

    return folds


def create_dataset(
    clip_embeddings: np.ndarray,
    yolo_vectors: np.ndarray,
    labels: np.ndarray,
    filenames: Optional[np.ndarray] = None,
    masks: Optional[np.ndarray] = None,
    places_vectors: Optional[np.ndarray] = None,
    indices: Optional[np.ndarray] = None,
) -> MultimodalIncidentDataset:
    """Create multimodal dataset with optional index selection.

    Args:
        clip_embeddings: CLIP embeddings (N, 512)
        yolo_vectors: YOLO vectors (N, D)
        labels: Labels (N, num_classes)
        filenames: Optional filenames (N,)
        masks: Optional label masks (N, num_classes)
        places_vectors: Optional places vectors (N, places_dim)
        indices: Optional indices to select subset

    Returns:
        MultimodalIncidentDataset
    """
    if indices is not None:
        clip_embeddings = clip_embeddings[indices]
        yolo_vectors = yolo_vectors[indices]
        labels = labels[indices]
        if filenames is not None:
            filenames = filenames[indices]
        if masks is not None:
            masks = masks[indices]
        if places_vectors is not None:
            places_vectors = places_vectors[indices]

    return MultimodalIncidentDataset(
        clip_embeddings=clip_embeddings,
        yolo_vectors=yolo_vectors,
        labels=labels,
        filenames=filenames,
        mask=masks,
        places_vectors=places_vectors,
    )


def prepare_data_for_fold(
    config: Config,
    fold_idx: int,
    n_folds: int = 5,
    incident_labels: Optional[List[str]] = None,
    data_limit: Optional[int] = None,
    cache_clip: bool = True,
    cache_yolo: bool = True,
) -> Tuple[MultimodalIncidentDataset, MultimodalIncidentDataset]:
    """Prepare train and validation datasets for a specific fold.

    Args:
        config: Configuration object
        fold_idx: Fold index (0-indexed)
        n_folds: Total number of folds
        incident_labels: Optional list of incident labels
        data_limit: Optional data limit
        cache_clip: Use cached CLIP embeddings when available
        cache_yolo: Use cached YOLO detections when available

    Returns:
        Tuple of (train_dataset, val_dataset)
    """
    # Get incident labels from config
    if incident_labels is None:
        incident_labels = config.get("fusion.incident_labels", [])

    if not incident_labels:
        # Try to load from labels file
        labels_path = Path(config.get("data_paths.labels", "./data/annotations.json"))
        if labels_path.exists():
            import json
            with open(labels_path, "r", encoding="utf-8") as f:
                labels_data = json.load(f)
            # Infer labels from data
            incident_labels = list(set(
                label
                for entry in labels_data.values()
                if isinstance(entry, dict)
                for label in entry.get("incidents", {}).keys()
            ))

    # Load all data
    clip_embeddings, yolo_vectors, labels, filenames, masks, places_vectors = load_dataset(
        config, incident_labels, data_limit,
        cache_clip=cache_clip, cache_yolo=cache_yolo,
    )

    # Create folds
    folds = create_k_fold_splits(labels, n_folds)

    train_indices, val_indices = folds[fold_idx]

    # Create datasets
    train_dataset = create_dataset(
        clip_embeddings, yolo_vectors, labels, filenames, masks,
        places_vectors=places_vectors, indices=train_indices,
    )
    val_dataset = create_dataset(
        clip_embeddings, yolo_vectors, labels, filenames, masks,
        places_vectors=places_vectors, indices=val_indices,
    )

    LOGGER.info(
        "Fold %d/%d: train=%d, val=%d",
        fold_idx + 1, n_folds,
        len(train_dataset), len(val_dataset)
    )

    return train_dataset, val_dataset


def get_dataset_statistics(
    clip_embeddings: np.ndarray,
    yolo_vectors: np.ndarray,
    labels: np.ndarray,
    filenames: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Get dataset statistics.

    Args:
        clip_embeddings: CLIP embeddings
        yolo_vectors: YOLO vectors
        labels: Labels
        filenames: Optional filenames

    Returns:
        Dictionary of statistics
    """
    num_samples = len(labels)
    clip_dim = clip_embeddings.shape[1]
    yolo_dim = yolo_vectors.shape[1]
    num_classes = labels.shape[1]

    # Label statistics
    label_counts = labels.sum(axis=0)
    label_distribution = {
        f"class_{i}": int(count)
        for i, count in enumerate(label_counts)
    }

    # YOLO detection statistics
    mean_detections = np.mean(yolo_vectors[:, -2])  # Second to last is total detections
    mean_aspect_ratio = yolo_vectors[:, -1]  # Last is aspect ratio

    stats = {
        "num_samples": num_samples,
        "clip_embedding_dim": clip_dim,
        "yolo_feature_dim": yolo_dim,
        "num_classes": num_classes,
        "label_distribution": label_distribution,
        "mean_yolo_detections": float(mean_detections),
        "mean_aspect_ratio": float(np.mean(mean_aspect_ratio)),
    }

    if filenames is not None:
        stats["sample_filenames"] = filenames[:10].tolist()  # First 10

    return stats