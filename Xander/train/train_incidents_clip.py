from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import random
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFile, UnidentifiedImageError
from torch.utils.data import DataLoader, Dataset

try:
    import open_clip
except ImportError as exc:  # pragma: no cover
    raise SystemExit("open_clip_torch is required. Install with: pip install open_clip_torch") from exc

try:
    from sklearn.metrics import average_precision_score, roc_auc_score
except ImportError as exc:  # pragma: no cover
    raise SystemExit("scikit-learn is required. Install with: pip install scikit-learn") from exc


ImageFile.LOAD_TRUNCATED_IMAGES = False

# -----------------------------------------------------------------------------
# TOP-LEVEL DEFAULT CONFIG (can be overridden via CLI)
# -----------------------------------------------------------------------------
DEFAULT_DATA_ROOT = Path("./data/images/eccv_train")
DEFAULT_ANNOTATION_JSON = Path("./datasets/eccv_train_corrected.json")
DEFAULT_OUTPUT_DIR = Path("./runs/incidents_clip")
DEFAULT_TRAIN_CSV = None
DEFAULT_VAL_CSV = None
DEFAULT_TEST_CSV = None
DEFAULT_NUM_CLASSES = 0  # inferred from JSON if 0
DEFAULT_BATCH_SIZE = 64
DEFAULT_LR = 1e-3
DEFAULT_EPOCHS = 12
DEFAULT_SEED = 42

LOGGER = logging.getLogger("incidents_clip")


@dataclass
class IncidentRow:
    filename: str
    url: str
    labels: Dict[str, int]  # sparse labeled incidents only (0/1)
    incident_id: Optional[str]
    incident_signature: str


@dataclass
class SplitRows:
    train: List[IncidentRow]
    val: List[IncidentRow]
    test: List[IncidentRow]
    split_mode: str


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CLIP-only baseline for incident classification from local images.")
    p.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT, help="Directory with local images (filenames match JSON keys).")
    p.add_argument("--annotation-json", type=Path, default=DEFAULT_ANNOTATION_JSON, help="JSON annotation file (eccv_train_corrected.json style).")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Run output directory.")
    p.add_argument("--train-csv", type=Path, default=DEFAULT_TRAIN_CSV, help="Optional prebuilt train CSV manifest.")
    p.add_argument("--val-csv", type=Path, default=DEFAULT_VAL_CSV, help="Optional prebuilt val CSV manifest.")
    p.add_argument("--test-csv", type=Path, default=DEFAULT_TEST_CSV, help="Optional prebuilt test CSV manifest.")
    p.add_argument("--incident-labels-json", type=Path, default=None, help="Optional JSON list of incident labels. If omitted, inferred from data.")
    p.add_argument("--num-classes", type=int, default=DEFAULT_NUM_CLASSES, help="Expected number of classes; 0 means infer.")
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    p.add_argument("--lr", type=float, default=DEFAULT_LR, help="Head learning rate.")
    p.add_argument("--lr-finetune", type=float, default=3e-5, help="Fine-tuning LR after unfreezing.")
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    p.add_argument("--freeze-epochs", type=int, default=2, help="Freeze CLIP image encoder for first N epochs.")
    p.add_argument("--unfreeze-last-block", action="store_true", help="After freeze phase, unfreeze only the last vision transformer block (if supported).")
    p.add_argument("--finetune-full-encoder", action="store_true", help="After freeze phase, unfreeze full image encoder (overrides --unfreeze-last-block).")
    p.add_argument("--grad-clip-norm", type=float, default=1.0)
    p.add_argument("--train-frac", type=float, default=0.8)
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--test-frac", type=float, default=0.1)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--max-rows", type=int, default=None, help="Optional deterministic subset size for smoke tests.")
    p.add_argument("--min-valid-metric-classes", type=int, default=1, help="Report macro over classes with at least one positive and one negative.")
    p.add_argument("--early-stop-patience", type=int, default=3)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--clip-model", default="ViT-B-32", help="open_clip model name.")
    p.add_argument("--clip-pretrained", default="laion2b_s34b_b79k", help="open_clip pretrained tag.")
    p.add_argument(
        "--clip-pretrained-path",
        type=Path,
        default=None,
        help="Optional local OpenCLIP checkpoint path (e.g., ViT.pt). If set, no download is attempted.",
    )
    p.add_argument("--build-csv-only", action="store_true", help="Parse/split and write CSV manifests only.")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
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
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_clip_pretrained_source(args: argparse.Namespace) -> str:
    # Return either a local checkpoint path or a pretrained tag for open_clip.
    if args.clip_pretrained_path is not None:
        if not args.clip_pretrained_path.exists():
            raise FileNotFoundError(f"--clip-pretrained-path not found: {args.clip_pretrained_path}")
        return str(args.clip_pretrained_path)
    return args.clip_pretrained


def _stable_hash_float(text: str, seed: int) -> float:
    h = __import__("hashlib").sha1(f"{seed}:{text}".encode("utf-8")).hexdigest()
    return int(h[:15], 16) / float(16**15)


def _incident_signature(incidents: Dict[str, Any]) -> str:
    if not incidents:
        return "__no_incident__"
    pos = sorted(str(k) for k, v in incidents.items() if v == 1)
    if pos:
        return "pos:" + "|".join(pos)
    pairs = sorted(f"{k}={int(v)}" for k, v in incidents.items() if v in (0, 1))
    return "all:" + "|".join(pairs) if pairs else "__no_incident__"


def infer_incident_labels_from_json(annotation_json: Path) -> List[str]:
    payload = json.loads(annotation_json.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Annotation JSON must be a dict keyed by filename")
    labels = set()
    for _, entry in payload.items():
        if not isinstance(entry, dict):
            continue
        incidents = entry.get("incidents")
        if isinstance(incidents, dict):
            for k, v in incidents.items():
                if v in (0, 1):
                    labels.add(str(k))
    return sorted(labels)


def load_incident_labels(args: argparse.Namespace) -> List[str]:
    if args.incident_labels_json is not None:
        payload = json.loads(args.incident_labels_json.read_text(encoding="utf-8"))
        if not isinstance(payload, list) or not all(isinstance(x, str) for x in payload):
            raise ValueError("--incident-labels-json must be a JSON list of strings")
        labels = [x.strip() for x in payload if x and str(x).strip()]
    else:
        labels = infer_incident_labels_from_json(args.annotation_json)
        LOGGER.info("Inferred %d incident labels from %s", len(labels), args.annotation_json)
    if args.num_classes > 0 and len(labels) != args.num_classes:
        raise ValueError(f"Expected {args.num_classes} classes, got {len(labels)}")
    if len(set(labels)) != len(labels):
        raise ValueError("Duplicate incident labels detected")
    return labels

def parse_incident_rows(annotation_json: Path) -> Tuple[List[IncidentRow], Dict[str, int]]:
    # Parse JSON rows and keep sparse labeled incident dicts only; missing incident labels remain unknown.
    payload = json.loads(annotation_json.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Annotation JSON must be a dict keyed by filename")

    rows: List[IncidentRow] = []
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
        incidents = entry.get("incidents")
        if not isinstance(url, str) or not url.strip():
            stats["skip_missing_url"] += 1
            continue
        if not isinstance(incidents, dict):
            stats["skip_missing_incidents"] += 1
            continue

        labeled_incidents: Dict[str, int] = {}
        for k, v in incidents.items():
            if v in (0, 1):
                labeled_incidents[str(k)] = int(v)
        if not labeled_incidents:
            stats["skip_empty_incidents"] += 1
            continue

        incident_id = entry.get("incident_id")
        if incident_id is not None and not isinstance(incident_id, (str, int)):
            incident_id = None
        incident_id_s = str(incident_id) if incident_id is not None and str(incident_id).strip() else None

        rows.append(
            IncidentRow(
                filename=filename,
                url=url,
                labels=labeled_incidents,
                incident_id=incident_id_s,
                incident_signature=_incident_signature(labeled_incidents),
            )
        )
        stats["kept"] += 1
    return rows, dict(stats)


def subset_rows(rows: Sequence[IncidentRow], max_rows: Optional[int], seed: int) -> List[IncidentRow]:
    if max_rows is None:
        return list(rows)
    if max_rows < 1:
        raise ValueError("--max-rows must be >= 1")
    if len(rows) <= max_rows:
        return list(rows)
    return sorted(rows, key=lambda r: _stable_hash_float(r.filename.lower(), seed))[:max_rows]


def split_rows_groupwise(rows: Sequence[IncidentRow], args: argparse.Namespace) -> SplitRows:
    # Split by incident_id if present; otherwise stratify by incident signature (relationship-preserving fallback).
    total = args.train_frac + args.val_frac + args.test_frac
    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError("train/val/test fractions must sum to 1.0")

    has_incident_id = any(r.incident_id for r in rows)
    if has_incident_id:
        split_mode = "incident_id"
        train: List[IncidentRow] = []
        val: List[IncidentRow] = []
        test: List[IncidentRow] = []
        t1 = args.train_frac
        t2 = args.train_frac + args.val_frac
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
        split_mode = "incident_signature_stratified"
        train = []
        val = []
        test = []
        strata: Dict[str, List[IncidentRow]] = defaultdict(list)
        for row in rows:
            strata[row.incident_signature].append(row)
        for group_rows in strata.values():
            group_rows.sort(key=lambda r: _stable_hash_float(r.filename.lower(), args.seed))
            n = len(group_rows)
            n_train = int(round(n * args.train_frac))
            n_val = int(round(n * args.val_frac))
            if n_train + n_val > n:
                n_val = max(0, n - n_train)
            train.extend(group_rows[:n_train])
            val.extend(group_rows[n_train:n_train + n_val])
            test.extend(group_rows[n_train + n_val:])

    if not train or not val or not test:
        raise RuntimeError(f"Empty split produced (train={len(train)}, val={len(val)}, test={len(test)}).")
    return SplitRows(train=train, val=val, test=test, split_mode=split_mode)


def _write_split_csv(rows: Sequence[IncidentRow], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "url", "incident_id", "incident_signature", "labels_json"])
        writer.writeheader()
        for r in rows:
            writer.writerow(
                {
                    "filename": r.filename,
                    "url": r.url,
                    "incident_id": r.incident_id or "",
                    "incident_signature": r.incident_signature,
                    "labels_json": json.dumps(r.labels, ensure_ascii=False, sort_keys=True),
                }
            )


def build_or_load_split_csvs(args: argparse.Namespace) -> Tuple[Path, Path, Path, Dict[str, Any]]:
    # Build train/val/test CSV manifests from JSON unless user provides all three CSVs explicitly.
    if args.train_csv and args.val_csv and args.test_csv:
        for p in [args.train_csv, args.val_csv, args.test_csv]:
            if not p.exists():
                raise FileNotFoundError(f"CSV split not found: {p}")
        return args.train_csv, args.val_csv, args.test_csv, {"mode": "existing_csvs"}

    rows, parse_stats = parse_incident_rows(args.annotation_json)
    if not rows:
        raise RuntimeError("No valid incident rows found")
    rows = subset_rows(rows, args.max_rows, args.seed)
    split_rows = split_rows_groupwise(rows, args)

    split_dir = args.output_dir / "splits"
    train_csv = split_dir / "train.csv"
    val_csv = split_dir / "val.csv"
    test_csv = split_dir / "test.csv"
    _write_split_csv(split_rows.train, train_csv)
    _write_split_csv(split_rows.val, val_csv)
    _write_split_csv(split_rows.test, test_csv)

    summary = {
        "mode": "built_from_json",
        "annotation_json": str(args.annotation_json),
        "parse_stats": parse_stats,
        "split_mode": split_rows.split_mode,
        "split_counts": {"train": len(split_rows.train), "val": len(split_rows.val), "test": len(split_rows.test)},
    }
    (split_dir / "split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    LOGGER.info("Built CSV splits (%s): train=%d val=%d test=%d", split_rows.split_mode, len(split_rows.train), len(split_rows.val), len(split_rows.test))
    return train_csv, val_csv, test_csv, summary


def load_csv_rows(csv_path: Path) -> List[IncidentRow]:
    rows: List[IncidentRow] = []
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for rec in reader:
            labels_raw = rec.get("labels_json", "{}")
            try:
                labels = json.loads(labels_raw)
            except json.JSONDecodeError:
                labels = {}
            if not isinstance(labels, dict):
                labels = {}
            labels = {str(k): int(v) for k, v in labels.items() if v in (0, 1)}
            rows.append(
                IncidentRow(
                    filename=rec.get("filename", ""),
                    url=rec.get("url", ""),
                    labels=labels,
                    incident_id=rec.get("incident_id") or None,
                    incident_signature=rec.get("incident_signature") or _incident_signature(labels),
                )
            )
    return rows


class IncidentsClipDataset(Dataset):
    # Reads local images + sparse incident labels and returns image tensor, y vector, and mask vector.
    def __init__(
        self,
        rows: Sequence[IncidentRow],
        data_root: Path,
        incident_to_idx: Dict[str, int],
        transform,
    ) -> None:
        self.rows = list(rows)
        self.data_root = data_root
        self.incident_to_idx = incident_to_idx
        self.transform = transform
        self.num_classes = len(incident_to_idx)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        image_path = self.data_root / row.filename
        with Image.open(image_path) as img:
            img = img.convert("RGB")
            image = self.transform(img)

        y = torch.zeros(self.num_classes, dtype=torch.float32)
        mask = torch.zeros(self.num_classes, dtype=torch.float32)
        for label, value in row.labels.items():
            class_idx = self.incident_to_idx.get(label)
            if class_idx is None:
                continue
            y[class_idx] = float(value)
            mask[class_idx] = 1.0
        return image, y, mask, row.filename

class ClipIncidentClassifier(nn.Module):
    # CLIP image encoder + linear classification head baseline.
    def __init__(self, clip_model: nn.Module, embed_dim: int, num_classes: int) -> None:
        super().__init__()
        self.clip_model = clip_model
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        image_features = self.clip_model.encode_image(images)
        if image_features.dtype != torch.float32:
            image_features = image_features.float()
        logits = self.head(image_features)
        return logits, image_features


def freeze_image_encoder(model: ClipIncidentClassifier, frozen: bool) -> None:
    for p in model.clip_model.parameters():
        p.requires_grad = not frozen


def unfreeze_last_vision_block_if_possible(model: ClipIncidentClassifier) -> bool:
    # Best-effort support for ViT-based open_clip models.
    freeze_image_encoder(model, frozen=True)
    visual = getattr(model.clip_model, "visual", None)
    if visual is None:
        return False
    candidates = []
    if hasattr(visual, "transformer") and hasattr(visual.transformer, "resblocks"):
        rb = visual.transformer.resblocks
        if len(rb) > 0:
            candidates.append(rb[-1])
    if hasattr(visual, "trunk") and hasattr(visual.trunk, "blocks"):
        blocks = visual.trunk.blocks
        if len(blocks) > 0:
            candidates.append(blocks[-1])
    if not candidates:
        return False
    for p in candidates[0].parameters():
        p.requires_grad = True
    return True


def compute_train_pos_weight(train_rows: Sequence[IncidentRow], incident_labels: Sequence[str]) -> torch.Tensor:
    # Compute pos_weight on training split using only observed labels; missing labels are unknown and ignored.
    pos = np.zeros(len(incident_labels), dtype=np.float64)
    neg = np.zeros(len(incident_labels), dtype=np.float64)
    incident_to_idx = {name: i for i, name in enumerate(incident_labels)}
    for row in train_rows:
        for label, value in row.labels.items():
            idx = incident_to_idx.get(label)
            if idx is None:
                continue
            if value == 1:
                pos[idx] += 1
            elif value == 0:
                neg[idx] += 1
    w = np.ones(len(incident_labels), dtype=np.float32)
    for i in range(len(incident_labels)):
        if pos[i] <= 0:
            w[i] = 20.0
        else:
            w[i] = float(np.clip(neg[i] / pos[i], 1e-6, 20.0))
    return torch.tensor(w, dtype=torch.float32)


def masked_bce_with_logits(logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, pos_weight: torch.Tensor) -> torch.Tensor:
    # BCE over known labels only (mask=1). Missing labels are unknown and excluded from loss.
    loss = F.binary_cross_entropy_with_logits(logits.float(), y.float(), reduction="none", pos_weight=pos_weight)
    masked = loss * mask
    denom = mask.sum().clamp_min(1.0)
    return masked.sum() / denom


@torch.no_grad()
def evaluate_model(
    model: ClipIncidentClassifier,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
) -> Dict[str, Any]:
    # Macro AUROC/AUPRC over classes; ignore classes without both positives and negatives in observed labels.
    model.eval()
    all_logits = []
    all_y = []
    all_mask = []
    all_losses = []

    for images, y, mask, _filenames in loader:
        images = images.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        logits, _ = model(images)
        all_logits.append(logits.float().cpu().numpy())
        all_y.append(y.cpu().numpy())
        all_mask.append(mask.cpu().numpy())

    if not all_logits:
        return {"loss": float("nan"), "macro_auprc": float("nan"), "macro_auroc": float("nan"), "valid_metric_classes": 0}

    logits_np = np.concatenate(all_logits, axis=0)
    y_np = np.concatenate(all_y, axis=0)
    mask_np = np.concatenate(all_mask, axis=0)
    probs_np = 1.0 / (1.0 + np.exp(-logits_np))

    auprcs = []
    aurocs = []
    for c in range(num_classes):
        m = mask_np[:, c] > 0.5
        if m.sum() == 0:
            continue
        y_c = y_np[m, c]
        p_c = probs_np[m, c]
        if len(np.unique(y_c)) < 2:
            continue
        try:
            auprcs.append(float(average_precision_score(y_c, p_c)))
            aurocs.append(float(roc_auc_score(y_c, p_c)))
        except ValueError:
            continue

    return {
        "macro_auprc": float(np.mean(auprcs)) if auprcs else float("nan"),
        "macro_auroc": float(np.mean(aurocs)) if aurocs else float("nan"),
        "valid_metric_classes": len(auprcs),
        "num_examples": int(y_np.shape[0]),
    }


def train_one_epoch(
    model: ClipIncidentClassifier,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler: torch.cuda.amp.GradScaler,
    device: torch.device,
    pos_weight: torch.Tensor,
    grad_clip_norm: float,
) -> Dict[str, float]:
    model.train()
    running_loss = 0.0
    batches = 0
    pos_weight_dev = pos_weight.to(device)

    for images, y, mask, _filenames in loader:
        images = images.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
            logits, _emb = model(images)
            loss = masked_bce_with_logits(logits, y, mask, pos_weight=pos_weight_dev)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        if grad_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        scaler.step(optimizer)
        scaler.update()
        if scheduler is not None:
            scheduler.step()

        running_loss += float(loss.detach().cpu())
        batches += 1

    return {"train_loss": running_loss / max(1, batches)}


def save_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def save_checkpoint(path: Path, model: ClipIncidentClassifier, incident_labels: Sequence[str], args: argparse.Namespace) -> None:
    payload = {
        "model_state": model.state_dict(),
        "incident_labels": list(incident_labels),
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def build_dataloaders(
    args: argparse.Namespace,
    train_rows: Sequence[IncidentRow],
    val_rows: Sequence[IncidentRow],
    test_rows: Sequence[IncidentRow],
    incident_labels: Sequence[str],
):
    # CLIP-compatible preprocessing from open_clip. Use returned train/val preprocess transforms.
    pretrained_source = get_clip_pretrained_source(args)
    _clip_model, preprocess_train, preprocess_val = open_clip.create_model_and_transforms(
        args.clip_model,
        pretrained=pretrained_source,
        device="cpu",
    )
    del _clip_model

    incident_to_idx = {name: i for i, name in enumerate(incident_labels)}
    ds_train = IncidentsClipDataset(train_rows, args.data_root, incident_to_idx, preprocess_train)
    ds_val = IncidentsClipDataset(val_rows, args.data_root, incident_to_idx, preprocess_val)
    ds_test = IncidentsClipDataset(test_rows, args.data_root, incident_to_idx, preprocess_val)

    pin = torch.cuda.is_available()
    train_loader = DataLoader(ds_train, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=pin, drop_last=False)
    val_loader = DataLoader(ds_val, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin, drop_last=False)
    test_loader = DataLoader(ds_test, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin, drop_last=False)
    return train_loader, val_loader, test_loader

def fit_clip_baseline(args: argparse.Namespace) -> None:
    # End-to-end training: build/load splits, create CLIP+head model, train with freeze/unfreeze schedule, evaluate, save.
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_csv, val_csv, test_csv, split_summary = build_or_load_split_csvs(args)
    if args.build_csv_only:
        LOGGER.info("CSV manifests created only. Exiting because --build-csv-only was set.")
        return

    incident_labels = load_incident_labels(args)
    num_classes = len(incident_labels)
    if args.num_classes == 0:
        LOGGER.info("Using inferred num_classes=%d", num_classes)

    train_rows = load_csv_rows(train_csv)
    val_rows = load_csv_rows(val_csv)
    test_rows = load_csv_rows(test_csv)

    train_loader, val_loader, test_loader = build_dataloaders(args, train_rows, val_rows, test_rows, incident_labels)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pretrained_source = get_clip_pretrained_source(args)
    clip_model, _preprocess_train, _preprocess_val = open_clip.create_model_and_transforms(
        args.clip_model,
        pretrained=pretrained_source,
        device=device,
    )
    # Detect embedding dimension from CLIP image encoder output.
    clip_model.eval()
    with torch.no_grad():
        dummy = torch.zeros(1, 3, args.image_size, args.image_size, device=device)
        embed_dim = int(clip_model.encode_image(dummy).shape[-1])
    model = ClipIncidentClassifier(clip_model=clip_model, embed_dim=embed_dim, num_classes=num_classes).to(device)
    LOGGER.info("CLIP model=%s pretrained=%s | embed_dim=%d | classes=%d", args.clip_model, pretrained_source, embed_dim, num_classes)

    pos_weight = compute_train_pos_weight(train_rows, incident_labels).to(device)
    LOGGER.info(
        "pos_weight stats: min=%.3f median=%.3f max=%.3f",
        float(pos_weight.min().cpu()),
        float(pos_weight.median().cpu()),
        float(pos_weight.max().cpu()),
    )

    # Freeze encoder initially; always train the linear head.
    freeze_image_encoder(model, frozen=True)
    for p in model.head.parameters():
        p.requires_grad = True

    def make_optimizer(lr: float) -> torch.optim.Optimizer:
        params = [p for p in model.parameters() if p.requires_grad]
        return torch.optim.AdamW(params, lr=lr, weight_decay=args.weight_decay)

    total_steps = max(1, args.epochs * max(1, len(train_loader)))
    optimizer = make_optimizer(args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")

    best_val_auprc = -float("inf")
    best_epoch = -1
    epochs_no_improve = 0
    history: List[Dict[str, Any]] = []
    ckpt_dir = args.output_dir / "checkpoints"
    best_path = ckpt_dir / "best.pt"

    for epoch in range(1, args.epochs + 1):
        # Phase transition: after freeze_epochs, optionally unfreeze encoder parts for finetuning.
        if epoch == args.freeze_epochs + 1:
            if args.finetune_full_encoder:
                freeze_image_encoder(model, frozen=False)
                LOGGER.info("Epoch %d: Unfroze full CLIP image encoder", epoch)
            elif args.unfreeze_last_block:
                ok = unfreeze_last_vision_block_if_possible(model)
                LOGGER.info("Epoch %d: Unfreeze last vision block requested -> %s", epoch, "success" if ok else "unsupported")
            else:
                LOGGER.info("Epoch %d: Keeping encoder frozen (linear probe baseline)", epoch)

            optimizer = make_optimizer(args.lr_finetune if (args.finetune_full_encoder or args.unfreeze_last_block) else args.lr)
            remaining_steps = max(1, (args.epochs - epoch + 1) * max(1, len(train_loader)))
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=remaining_steps)

        t0 = time.time()
        train_stats = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            device=device,
            pos_weight=pos_weight,
            grad_clip_norm=args.grad_clip_norm,
        )
        val_stats = evaluate_model(model, val_loader, device=device, num_classes=num_classes)
        epoch_time = time.time() - t0

        log_row = {
            "epoch": epoch,
            **train_stats,
            **{f"val_{k}": v for k, v in val_stats.items()},
            "epoch_seconds": epoch_time,
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(log_row)
        LOGGER.info(
            "Epoch %d/%d | train_loss=%.4f | val_macro_auprc=%s | val_macro_auroc=%s | val_valid_classes=%d | %.1fs",
            epoch,
            args.epochs,
            train_stats["train_loss"],
            f"{val_stats['macro_auprc']:.5f}" if not math.isnan(val_stats["macro_auprc"]) else "nan",
            f"{val_stats['macro_auroc']:.5f}" if not math.isnan(val_stats["macro_auroc"]) else "nan",
            int(val_stats["valid_metric_classes"]),
            epoch_time,
        )

        val_macro_auprc = float(val_stats["macro_auprc"])
        if not math.isnan(val_macro_auprc) and val_stats["valid_metric_classes"] >= args.min_valid_metric_classes and val_macro_auprc > best_val_auprc:
            best_val_auprc = val_macro_auprc
            best_epoch = epoch
            epochs_no_improve = 0
            save_checkpoint(best_path, model, incident_labels, args)
            LOGGER.info("Saved new best checkpoint to %s", best_path)
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= args.early_stop_patience:
            LOGGER.info("Early stopping triggered (patience=%d)", args.early_stop_patience)
            break

    history_path = args.output_dir / "history.json"
    save_json(history_path, {"history": history, "best_epoch": best_epoch, "best_val_macro_auprc": best_val_auprc})

    if best_path.exists():
        checkpoint = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state"], strict=True)
        LOGGER.info("Loaded best checkpoint from epoch %d for final evaluation", best_epoch)

    test_stats = evaluate_model(model, test_loader, device=device, num_classes=num_classes)
    LOGGER.info(
        "Test | macro AUPRC=%s | macro AUROC=%s | valid classes=%d",
        f"{test_stats['macro_auprc']:.5f}" if not math.isnan(test_stats["macro_auprc"]) else "nan",
        f"{test_stats['macro_auroc']:.5f}" if not math.isnan(test_stats["macro_auroc"]) else "nan",
        int(test_stats["valid_metric_classes"]),
    )

    run_summary = {
        "split_summary": split_summary,
        "incident_labels": incident_labels,
        "num_classes": num_classes,
        "best_epoch": best_epoch,
        "best_val_macro_auprc": best_val_auprc,
        "test": test_stats,
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
    }
    save_json(args.output_dir / "run_summary.json", run_summary)


def main() -> None:
    # Main entrypoint: parse config, validate paths, and run the CLIP baseline pipeline.
    args = parse_args()
    setup_logging(args.log_level)
    set_seed(args.seed)

    if not args.data_root.exists() or not args.data_root.is_dir():
        raise FileNotFoundError(f"--data-root is not a valid directory: {args.data_root}")
    if args.annotation_json is not None and args.annotation_json and not args.annotation_json.exists() and not (args.train_csv and args.val_csv and args.test_csv):
        raise FileNotFoundError(f"--annotation-json not found: {args.annotation_json}")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be >= 1")
    if args.epochs < 1:
        raise ValueError("--epochs must be >= 1")
    if args.freeze_epochs < 0:
        raise ValueError("--freeze-epochs must be >= 0")
    if args.finetune_full_encoder and args.unfreeze_last_block:
        LOGGER.warning("Both --finetune-full-encoder and --unfreeze-last-block set; full encoder finetuning will be used.")

    fit_clip_baseline(args)


if __name__ == "__main__":
    main()
