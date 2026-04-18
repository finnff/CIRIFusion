"""Extract CLIP embeddings from images and save as .npy shards."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from PIL import Image, ImageFile
from torch.utils.data import DataLoader, Dataset

LOGGER = logging.getLogger(__name__)

ImageFile.LOAD_TRUNCATED_IMAGES = True


class ImageFolderDataset(Dataset):
    """Simple dataset that loads images from a directory."""

    EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}

    def __init__(
        self,
        image_dir: Path,
        filenames: Optional[List[str]],
        transform,
    ):
        self.image_dir = Path(image_dir)
        self.transform = transform

        if filenames is not None:
            self.filenames = filenames
        else:
            self.filenames = sorted(
                f.name for f in self.image_dir.iterdir()
                if f.suffix.lower() in self.EXTENSIONS
            )

        LOGGER.info("ImageFolderDataset: %d images from %s", len(self.filenames), self.image_dir)

    def __len__(self) -> int:
        return len(self.filenames)

    def __getitem__(self, idx: int):
        filename = self.filenames[idx]
        image_path = self.image_dir / filename
        try:
            with Image.open(image_path) as img:
                img = img.convert("RGB")
                image = self.transform(img)
            return image, filename
        except Exception:
            # Return a black image for corrupted files
            return torch.zeros(3, 224, 224), filename


def extract_clip_embeddings(
    image_dir: Path,
    output_dir: Path,
    model_path: Optional[Path] = None,
    clip_model_name: str = "ViT-B-32",
    clip_pretrained: str = "laion2b_s34b_b79k",
    batch_size: int = 256,
    shard_size: int = 10000,
    num_workers: int = 16,
    device: Optional[torch.device] = None,
    filenames: Optional[List[str]] = None,
    data_limit: Optional[int] = None,
) -> Path:
    """Extract CLIP embeddings from images and save as .npy shards.

    Can load the CLIP encoder from either:
    - A saved checkpoint (model_path) containing a ClipIncidentClassifier state
    - A pretrained OpenCLIP model (clip_model_name + clip_pretrained)

    Args:
        image_dir: Directory containing images
        output_dir: Directory to save .npy shards + _filenames.json
        model_path: Optional path to a checkpoint with CLIP weights
        clip_model_name: OpenCLIP model name (default: ViT-B-32)
        clip_pretrained: OpenCLIP pretrained source
        batch_size: Batch size for inference
        shard_size: Number of embeddings per shard file
        num_workers: DataLoader workers
        device: Device for inference
        filenames: Optional list of specific filenames to process
        data_limit: Optional limit on number of images to process

    Returns:
        Path to output directory
    """
    import open_clip

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load CLIP model
    if model_path and model_path.exists():
        LOGGER.info("Loading CLIP encoder from checkpoint: %s", model_path)
        clip_model, _, preprocess_val = open_clip.create_model_and_transforms(
            clip_model_name,
            pretrained="",
            device="cpu",
        )
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
        state_dict = checkpoint.get("model_state", checkpoint)
        # Extract only clip_model keys
        clip_keys = {
            k.replace("clip_model.", ""): v
            for k, v in state_dict.items()
            if k.startswith("clip_model.")
        }
        if clip_keys:
            clip_model.load_state_dict(clip_keys, strict=False)
            LOGGER.info("Loaded %d CLIP weight tensors from checkpoint", len(clip_keys))
        else:
            LOGGER.warning("No clip_model keys found in checkpoint, using base pretrained weights")
    else:
        LOGGER.info("Loading pretrained CLIP: %s / %s", clip_model_name, clip_pretrained)
        clip_model, _, preprocess_val = open_clip.create_model_and_transforms(
            clip_model_name,
            pretrained=clip_pretrained,
            device="cpu",
        )

    clip_model = clip_model.to(device)
    clip_model.eval()
    use_amp = device.type == "cuda"

    # Detect embedding dimension
    with torch.no_grad():
        dummy = torch.zeros(1, 3, 224, 224, device=device)
        embed_dim = int(clip_model.encode_image(dummy).shape[-1])
    LOGGER.info("CLIP embedding dimension: %d (device: %s, AMP: %s)", embed_dim, device, use_amp)

    # Build dataset
    dataset = ImageFolderDataset(image_dir, filenames, preprocess_val)

    if data_limit and data_limit > 0 and data_limit < len(dataset):
        dataset.filenames = dataset.filenames[:data_limit]
        LOGGER.info("Limited to %d images", data_limit)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        prefetch_factor=2,
        persistent_workers=True,
    )

    # Extract embeddings
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_embeddings: List[np.ndarray] = []
    all_filenames: List[str] = []
    shard_idx = 0
    total_processed = 0

    LOGGER.info("Extracting CLIP embeddings from %d images...", len(dataset))

    with torch.no_grad():
        for batch_images, batch_filenames in loader:
            batch_images = batch_images.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                features = clip_model.encode_image(batch_images)
            if features.dtype != torch.float32:
                features = features.float()

            embeddings = features.cpu().numpy()
            all_embeddings.append(embeddings)
            all_filenames.extend(batch_filenames)
            total_processed += len(batch_filenames)

            # Write shard when buffer reaches shard_size
            while len(all_filenames) >= shard_size:
                _write_shard(
                    output_dir, shard_idx,
                    np.concatenate(all_embeddings, axis=0)[:shard_size],
                    all_filenames[:shard_size],
                )
                # Keep remainder
                remainder_emb = np.concatenate(all_embeddings, axis=0)[shard_size:]
                all_embeddings = [remainder_emb] if len(remainder_emb) > 0 else []
                all_filenames = all_filenames[shard_size:]
                shard_idx += 1

            if total_processed % (batch_size * 10) == 0:
                LOGGER.info("  Processed %d / %d images", total_processed, len(dataset))

    # Write final partial shard
    if all_filenames:
        final_emb = np.concatenate(all_embeddings, axis=0) if all_embeddings else np.empty((0, embed_dim))
        _write_shard(output_dir, shard_idx, final_emb, all_filenames)
        shard_idx += 1

    LOGGER.info(
        "Extraction complete: %d embeddings in %d shards -> %s",
        total_processed, shard_idx, output_dir,
    )

    return output_dir


def _write_shard(
    output_dir: Path,
    shard_idx: int,
    embeddings: np.ndarray,
    filenames: List[str],
) -> None:
    """Write a single shard of embeddings + filenames."""
    shard_name = f"shard_{shard_idx:05d}"

    np.save(output_dir / f"{shard_name}.npy", embeddings.astype(np.float32))

    with open(output_dir / f"{shard_name}_filenames.json", "w", encoding="utf-8") as f:
        json.dump(filenames, f)

    LOGGER.info("  Wrote shard %s: %d embeddings (%s)", shard_name, len(filenames), embeddings.shape)
