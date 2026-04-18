import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import tensorflow as tf
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import ttk


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Visualize Places model predictions on eccv_val images.")
    p.add_argument(
        "--model-dir",
        type=Path,
        default=Path("./runs/places_tf_eccv_train/export/saved_model_probs"),
        help="Path to SavedModel (probabilities) directory.",
    )
    p.add_argument(
        "--labels-json",
        type=Path,
        default=Path("./datasets/place_labels.json"),
        help="JSON list of class labels.",
    )
    p.add_argument(
        "--val-json",
        type=Path,
        default=None,
        help="eccv_val JSON annotations file.",
    )
    p.add_argument(
        "--images-dir",
        type=Path,
        default=None,
        help="Directory containing eccv_val images.",
    )
    p.add_argument("--top-k", type=int, default=5, help="Number of top predictions to show.")
    return p.parse_args()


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


def preprocess_image(path: Path) -> tf.Tensor:
    with Image.open(path) as img:
        img = img.convert("RGB")
        arr = np.array(img)
    t = tf.convert_to_tensor(arr, dtype=tf.float32)
    t = _resize_shorter_side(t, 256)
    t = _center_crop(t, 224)
    t = tf.keras.applications.efficientnet_v2.preprocess_input(t)
    return tf.expand_dims(t, axis=0)


def load_labels(path: Path) -> List[str]:
    labels = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(labels, list) or not all(isinstance(x, str) for x in labels):
        raise ValueError("labels-json must be a JSON list of strings")
    return [x.strip() for x in labels if x.strip()]


def load_val_entries(path: Path) -> Dict[str, Optional[str]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("val-json must be a dict keyed by filename")
    result: Dict[str, Optional[str]] = {}
    for filename, entry in payload.items():
        if not isinstance(filename, str) or not isinstance(entry, dict):
            continue
        places = entry.get("places")
        if isinstance(places, dict) and len(places) == 1:
            place_label = next(iter(places.keys()))
        else:
            place_label = None
        result[filename] = place_label
    return result


def pick_default_val_json() -> Path:
    corrected = Path("./datasets/eccv_val_corrected.json")
    if corrected.exists():
        return corrected
    return Path("./datasets/eccv_val.json")


def pick_default_images_dir() -> Path:
    return Path("./data/images/eccv_val")


def top_k_predictions(probs: np.ndarray, labels: List[str], k: int) -> List[Tuple[str, float]]:
    k = max(1, min(k, len(labels)))
    idxs = np.argsort(-probs)[:k]
    return [(labels[i], float(probs[i])) for i in idxs]


class App:
    def __init__(self, root: tk.Tk, args: argparse.Namespace) -> None:
        self.root = root
        self.args = args
        self.labels = load_labels(args.labels_json)
        # Keras 3 no longer loads legacy SavedModel via load_model; use TFSMLayer instead.
        self.model = tf.keras.layers.TFSMLayer(str(args.model_dir), call_endpoint="serving_default")
        self.val_entries = load_val_entries(args.val_json)
        self.images_dir = args.images_dir
        self.top_k = args.top_k

        self.filenames = sorted(
            [name for name in self.val_entries.keys() if (self.images_dir / name).exists()]
        )
        if not self.filenames:
            raise RuntimeError(f"No images found in {self.images_dir}")

        self._build_ui()
        self._populate_listbox(self.filenames)
        self._select_index(0)

    def _build_ui(self) -> None:
        self.root.title("Places ECCV Val Visualizer")
        self.root.geometry("1200x800")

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

        self.topk_text = tk.Text(right, height=10, width=60)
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
        gt = self.val_entries.get(filename)
        gt_text = f"Ground truth: {gt}" if gt else "Ground truth: (missing)"
        self.gt_label.configure(text=gt_text)

        try:
            tensor = preprocess_image(image_path)
            # TFSMLayer returns a dict; get the single output tensor.
            out = self.model(tensor)
            if isinstance(out, dict):
                probs = next(iter(out.values()))[0]
            else:
                probs = out[0]
            topk = top_k_predictions(probs, self.labels, self.top_k)
            top1_label, top1_score = topk[0]
            match = "match" if gt and gt == top1_label else "no match"
            self.pred_label.configure(text=f"Top-1: {top1_label} ({top1_score:.4f}) [{match}]")
            self._set_topk_text(topk)
            self.status.configure(text=f"OK: {image_path}")
        except Exception as exc:
            self.status.configure(text=f"Error: {exc}")

        with Image.open(image_path) as img:
            img = img.convert("RGB")
            img.thumbnail((700, 700))
            self._photo = ImageTk.PhotoImage(img)
            self.image_label.configure(image=self._photo)

    def _set_topk_text(self, topk: List[Tuple[str, float]]) -> None:
        self.topk_text.configure(state=tk.NORMAL)
        self.topk_text.delete("1.0", tk.END)
        lines = [f"{i+1}. {label}  {score:.4f}" for i, (label, score) in enumerate(topk)]
        self.topk_text.insert(tk.END, "\n".join(lines))
        self.topk_text.configure(state=tk.DISABLED)


def main() -> None:
    args = parse_args()
    if args.val_json is None:
        args.val_json = pick_default_val_json()
    if args.images_dir is None:
        args.images_dir = pick_default_images_dir()

    if not args.model_dir.exists():
        raise FileNotFoundError(f"Model dir not found: {args.model_dir}")
    if not args.labels_json.exists():
        raise FileNotFoundError(f"Labels JSON not found: {args.labels_json}")
    if not args.val_json.exists():
        raise FileNotFoundError(f"Val JSON not found: {args.val_json}")
    if not args.images_dir.exists():
        raise FileNotFoundError(f"Images dir not found: {args.images_dir}")

    root = tk.Tk()
    App(root, args)
    root.mainloop()


if __name__ == "__main__":
    main()
