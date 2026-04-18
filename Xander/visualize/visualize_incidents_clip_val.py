import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import ttk

try:
    import open_clip
except ImportError as exc:  # pragma: no cover
    raise SystemExit("open_clip_torch is required. Install with: pip install open_clip_torch") from exc


DEFAULT_CHECKPOINT = Path("./runs/incidents_clip/checkpoints/best.pt")
DEFAULT_VAL_JSON = Path("./datasets/eccv_val_corrected.json")
DEFAULT_IMAGES_DIR = Path("./data/images/eccv_val")


class ClipIncidentClassifier(torch.nn.Module):
    def __init__(self, clip_model: torch.nn.Module, embed_dim: int, num_classes: int) -> None:
        super().__init__()
        self.clip_model = clip_model
        self.head = torch.nn.Linear(embed_dim, num_classes)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        image_features = self.clip_model.encode_image(images)
        if image_features.dtype != torch.float32:
            image_features = image_features.float()
        logits = self.head(image_features)
        return logits


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Visualize CLIP incident predictions on eccv_val images.")
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT, help="Path to best.pt checkpoint.")
    p.add_argument("--val-json", type=Path, default=DEFAULT_VAL_JSON, help="eccv_val JSON annotations file.")
    p.add_argument("--images-dir", type=Path, default=None, help="Directory containing images.")
    p.add_argument("--incident-labels-json", type=Path, default=None, help="Optional JSON list of incident labels.")
    p.add_argument("--top-k", type=int, default=5, help="Number of top predictions to show.")
    p.add_argument("--threshold", type=float, default=0.5, help="Show predicted positives above this threshold.")
    p.add_argument("--device", type=str, default=None, help="Device string, e.g. cuda:0 or cpu.")
    return p.parse_args()


def load_labels_from_json(path: Path) -> List[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not all(isinstance(x, str) for x in payload):
        raise ValueError("--incident-labels-json must be a JSON list of strings")
    return [x.strip() for x in payload if x.strip()]


def load_val_entries(path: Path) -> Dict[str, Dict[str, int]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("val-json must be a dict keyed by filename")
    out: Dict[str, Dict[str, int]] = {}
    for filename, entry in payload.items():
        if not isinstance(filename, str) or not isinstance(entry, dict):
            continue
        incidents = entry.get("incidents")
        if not isinstance(incidents, dict):
            continue
        out[filename] = {str(k): int(v) for k, v in incidents.items() if v in (0, 1)}
    return out


def infer_incident_labels_from_val(val_entries: Dict[str, Dict[str, int]]) -> List[str]:
    labels = set()
    for incidents in val_entries.values():
        for k in incidents.keys():
            labels.add(str(k))
    return sorted(labels)


def get_pretrained_source(config: Dict[str, str]) -> str:
    ckpt_path = config.get("clip_pretrained_path")
    if ckpt_path:
        p = Path(ckpt_path)
        if p.exists():
            return str(p)
    return config.get("clip_pretrained", "laion2b_s34b_b79k")


def build_model(
    config: Dict[str, str],
    incident_labels: Sequence[str],
    device: torch.device,
) -> Tuple[ClipIncidentClassifier, object]:
    clip_model, _preprocess_train, preprocess_val = open_clip.create_model_and_transforms(
        config.get("clip_model", "ViT-B-32"),
        pretrained=get_pretrained_source(config),
        device=device,
    )
    clip_model.eval()
    image_size = int(config.get("image_size", 224))
    with torch.no_grad():
        dummy = torch.zeros(1, 3, image_size, image_size, device=device)
        embed_dim = int(clip_model.encode_image(dummy).shape[-1])
    model = ClipIncidentClassifier(clip_model=clip_model, embed_dim=embed_dim, num_classes=len(incident_labels)).to(device)
    return model, preprocess_val


def top_k_predictions(probs: np.ndarray, labels: List[str], k: int) -> List[Tuple[str, float]]:
    k = max(1, min(k, len(labels)))
    idxs = np.argsort(-probs)[:k]
    return [(labels[i], float(probs[i])) for i in idxs]


class App:
    def __init__(self, root: tk.Tk, args: argparse.Namespace) -> None:
        self.root = root
        self.args = args

        self.device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
        checkpoint = torch.load(args.checkpoint, map_location=self.device, weights_only=False)
        self.config = checkpoint.get("config", {})

        if args.images_dir is None:
            self.images_dir = Path(self.config.get("data_root", str(DEFAULT_IMAGES_DIR)))
        else:
            self.images_dir = args.images_dir
        if not self.images_dir.exists():
            raise FileNotFoundError(f"Images dir not found: {self.images_dir}")

        if args.incident_labels_json is not None:
            self.incident_labels = load_labels_from_json(args.incident_labels_json)
        else:
            self.incident_labels = list(checkpoint.get("incident_labels", []))

        self.val_entries = load_val_entries(args.val_json)
        if not self.incident_labels:
            self.incident_labels = infer_incident_labels_from_val(self.val_entries)
        if not self.incident_labels:
            raise RuntimeError("No incident labels found; pass --incident-labels-json.")
        head_weight = checkpoint.get("model_state", {}).get("head.weight")
        if head_weight is not None and hasattr(head_weight, "shape"):
            ckpt_classes = int(head_weight.shape[0])
            if ckpt_classes != len(self.incident_labels):
                raise RuntimeError(
                    f"Checkpoint expects {ckpt_classes} classes but got {len(self.incident_labels)} labels. "
                    "Pass --incident-labels-json to match the checkpoint."
                )

        self.model, self.preprocess = build_model(self.config, self.incident_labels, self.device)
        self.model.load_state_dict(checkpoint["model_state"], strict=True)
        self.model.eval()

        self.filenames = sorted([n for n in self.val_entries.keys() if (self.images_dir / n).exists()])
        if not self.filenames:
            raise RuntimeError(f"No images found in {self.images_dir}")

        self._build_ui()
        self._populate_listbox(self.filenames)
        self._select_index(0)

    def _build_ui(self) -> None:
        self.root.title("Incidents CLIP Val Visualizer")
        self.root.geometry("1200x820")

        main = ttk.Frame(self.root, padding=8)
        main.pack(fill=tk.BOTH, expand=True)

        left = ttk.Frame(main)
        left.pack(side=tk.LEFT, fill=tk.Y)

        right = ttk.Frame(main)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(12, 0))

        filter_frame = ttk.Frame(left)
        filter_frame.pack(fill=tk.X)
        ttk.Label(filter_frame, text="Filter").pack(side=tk.LEFT)
        self.filter_var = tk.StringVar()
        filter_entry = ttk.Entry(filter_frame, textvariable=self.filter_var, width=30)
        filter_entry.pack(side=tk.LEFT, padx=(6, 0))
        filter_entry.bind("<KeyRelease>", self._on_filter)

        self.listbox = tk.Listbox(left, height=35, width=45)
        self.listbox.pack(fill=tk.Y, expand=True, pady=(8, 0))
        self.listbox.bind("<<ListboxSelect>>", self._on_select)

        btn_row = ttk.Frame(left)
        btn_row.pack(fill=tk.X, pady=(8, 0))
        ttk.Button(btn_row, text="Random", command=self._on_random).pack(side=tk.LEFT)
        ttk.Button(btn_row, text="Prev", command=self._on_prev).pack(side=tk.LEFT, padx=(6, 0))
        ttk.Button(btn_row, text="Next", command=self._on_next).pack(side=tk.LEFT, padx=(6, 0))

        self.image_label = ttk.Label(right)
        self.image_label.pack()

        self.filename_label = ttk.Label(right, text="", font=("Segoe UI", 12, "bold"))
        self.filename_label.pack(anchor=tk.W, pady=(8, 0))

        self.gt_label = ttk.Label(right, text="")
        self.gt_label.pack(anchor=tk.W, pady=(4, 0))

        self.pred_label = ttk.Label(right, text="")
        self.pred_label.pack(anchor=tk.W, pady=(4, 0))

        self.topk_text = tk.Text(right, height=10, width=70)
        self.topk_text.pack(anchor=tk.W, pady=(6, 0))
        self.topk_text.configure(state=tk.DISABLED)

        self.status = ttk.Label(right, text="")
        self.status.pack(anchor=tk.W, pady=(6, 0))

    def _populate_listbox(self, names: List[str]) -> None:
        self.listbox.delete(0, tk.END)
        for name in names:
            self.listbox.insert(tk.END, name)

    def _on_filter(self, _event: tk.Event) -> None:
        term = self.filter_var.get().strip().lower()
        if not term:
            filtered = self.filenames
        else:
            filtered = [n for n in self.filenames if term in n.lower()]
        self._populate_listbox(filtered)
        if filtered:
            self._select_index(0)

    def _select_index(self, idx: int) -> None:
        if self.listbox.size() == 0:
            return
        idx = max(0, min(idx, self.listbox.size() - 1))
        self.listbox.selection_clear(0, tk.END)
        self.listbox.selection_set(idx)
        self.listbox.activate(idx)
        self.listbox.see(idx)
        self._render_selected()

    def _on_select(self, _event: tk.Event) -> None:
        self._render_selected()

    def _on_random(self) -> None:
        if self.listbox.size() == 0:
            return
        idx = random.randint(0, self.listbox.size() - 1)
        self._select_index(idx)

    def _on_prev(self) -> None:
        if self.listbox.size() == 0:
            return
        idx = self.listbox.curselection()
        cur = idx[0] if idx else 0
        self._select_index(cur - 1)

    def _on_next(self) -> None:
        if self.listbox.size() == 0:
            return
        idx = self.listbox.curselection()
        cur = idx[0] if idx else 0
        self._select_index(cur + 1)

    def _render_selected(self) -> None:
        idx = self.listbox.curselection()
        if not idx:
            return
        filename = self.listbox.get(idx[0])
        image_path = self.images_dir / filename
        if not image_path.exists():
            self.status.configure(text=f"Missing image: {image_path}")
            return

        self.filename_label.configure(text=filename)
        incidents = self.val_entries.get(filename, {})
        gt_pos = [k for k, v in incidents.items() if v == 1]
        gt_neg = [k for k, v in incidents.items() if v == 0]
        gt_pos_text = ", ".join(sorted(gt_pos)) if gt_pos else "(none)"
        gt_neg_text = ", ".join(sorted(gt_neg)) if gt_neg else "(none)"
        gt_text = f"Ground truth: pos={gt_pos_text} | neg={gt_neg_text}"
        self.gt_label.configure(text=gt_text)

        try:
            with Image.open(image_path) as img:
                img = img.convert("RGB")
                image_tensor = self.preprocess(img).unsqueeze(0).to(self.device)
            with torch.no_grad():
                logits = self.model(image_tensor)[0]
                probs = torch.sigmoid(logits).detach().cpu().numpy()

            topk = top_k_predictions(probs, self.incident_labels, self.args.top_k)
            top1_label, top1_score = topk[0]
            pred_state = "pos" if top1_score >= self.args.threshold else "neg"
            if top1_label in incidents:
                gt_state = "pos" if incidents[top1_label] == 1 else "neg"
            else:
                gt_state = "unknown"
            self.pred_label.configure(
                text=f"Top-1: {top1_label} ({top1_score:.4f}) [pred={pred_state}] [gt={gt_state}]"
            )
            self._set_topk_text(topk, probs, incidents)
            self.status.configure(text=f"OK: {image_path}")
        except Exception as exc:
            self.status.configure(text=f"Error: {exc}")

        with Image.open(image_path) as img:
            img = img.convert("RGB")
            img.thumbnail((700, 700))
            self._photo = ImageTk.PhotoImage(img)
            self.image_label.configure(image=self._photo)

    def _set_topk_text(
        self,
        topk: List[Tuple[str, float]],
        probs: np.ndarray,
        incidents: Dict[str, int],
    ) -> None:
        self.topk_text.configure(state=tk.NORMAL)
        self.topk_text.delete("1.0", tk.END)
        lines = []
        for i, (label, score) in enumerate(topk):
            pred_state = "pos" if score >= self.args.threshold else "neg"
            if label in incidents:
                gt_state = "pos" if incidents[label] == 1 else "neg"
            else:
                gt_state = "unknown"
            lines.append(f"{i+1}. {label}  {score:.4f}  pred={pred_state}  gt={gt_state}")

        preds = []
        for i, p in enumerate(probs):
            if p >= self.args.threshold:
                preds.append((self.incident_labels[i], float(p)))
        preds.sort(key=lambda x: -x[1])
        if preds:
            lines.append("")
            lines.append(f"Predicted positives (>= {self.args.threshold:.2f}):")
            lines.extend([f"- {label}  {score:.4f}" for label, score in preds])

        self.topk_text.insert(tk.END, "\n".join(lines))
        self.topk_text.configure(state=tk.DISABLED)


def main() -> None:
    args = parse_args()
    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    if not args.val_json.exists():
        raise FileNotFoundError(f"Val JSON not found: {args.val_json}")

    root = tk.Tk()
    App(root, args)
    root.mainloop()


if __name__ == "__main__":
    main()
