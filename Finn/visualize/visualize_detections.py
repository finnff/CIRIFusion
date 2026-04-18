"""Tkinter viewer for YOLO detections with bounding box overlay.

Follows the pattern from Xander's visualize_incidents_clip_val.py.
"""
from __future__ import annotations

import argparse
import json
import random
import tkinter as tk
from pathlib import Path
from tkinter import ttk
from typing import Any, Dict, List, Optional

try:
    from PIL import Image, ImageDraw, ImageFont, ImageTk
except ImportError as exc:
    raise SystemExit("Pillow is required. Install it with: pip install pillow") from exc


# Distinct colours for up to 20 classes; wraps around for more
BBOX_COLORS = [
    "#e6194b", "#3cb44b", "#ffe119", "#4363d8", "#f58231",
    "#911eb4", "#42d4f4", "#f032e6", "#bfef45", "#fabed4",
    "#469990", "#dcbeff", "#9a6324", "#fffac8", "#800000",
    "#aaffc3", "#808000", "#ffd8b1", "#000075", "#a9a9a9",
]


def load_detections_index(
    detections_path: Path, index_path: Optional[Path]
) -> Dict[str, Any]:
    """Load detections into a filename→record dict."""
    records: Dict[str, Any] = {}
    with open(detections_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                records[rec["filename"]] = rec
            except (json.JSONDecodeError, KeyError):
                continue
    return records


def load_annotations(path: Path) -> Dict[str, Dict[str, int]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    out: Dict[str, Dict[str, int]] = {}
    for filename, entry in payload.items():
        if not isinstance(entry, dict):
            continue
        incidents = entry.get("incidents")
        if not isinstance(incidents, dict):
            continue
        out[filename] = {str(k): int(v) for k, v in incidents.items() if v in (0, 1)}
    return out


class App:
    def __init__(self, root: tk.Tk, args: argparse.Namespace) -> None:
        self.root = root
        self.args = args

        # Load data
        self.det_records = load_detections_index(args.detections, None)
        self.annotations: Dict[str, Dict[str, int]] = {}
        if args.annotation_json and args.annotation_json.exists():
            self.annotations = load_annotations(args.annotation_json)

        self.image_dir = args.image_dir
        self.filenames = sorted(
            n for n in self.det_records
            if (self.image_dir / n).exists()
        )

        # Class → colour mapping (built lazily)
        self._class_colors: Dict[str, str] = {}
        self._color_idx = 0

        self._build_ui()
        self._populate_listbox(self.filenames)
        if self.filenames:
            self._select_index(0)

    def _class_color(self, class_name: str) -> str:
        if class_name not in self._class_colors:
            self._class_colors[class_name] = BBOX_COLORS[self._color_idx % len(BBOX_COLORS)]
            self._color_idx += 1
        return self._class_colors[class_name]

    def _build_ui(self) -> None:
        self.root.title("YOLO Detection Viewer")
        self.root.geometry("1300x850")

        # Left panel
        left = ttk.Frame(self.root, padding=5)
        left.pack(side=tk.LEFT, fill=tk.Y)

        ttk.Label(left, text="Filter:").pack(anchor=tk.W)
        self.filter_var = tk.StringVar()
        filter_entry = ttk.Entry(left, textvariable=self.filter_var, width=40)
        filter_entry.pack(fill=tk.X)
        filter_entry.bind("<KeyRelease>", self._on_filter)

        self.listbox = tk.Listbox(left, height=40, width=45)
        scroll = ttk.Scrollbar(left, orient=tk.VERTICAL, command=self.listbox.yview)
        self.listbox.configure(yscrollcommand=scroll.set)
        self.listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll.pack(side=tk.LEFT, fill=tk.Y)
        self.listbox.bind("<<ListboxSelect>>", self._on_select)

        # Bottom buttons
        btn_row = ttk.Frame(left)
        btn_row.pack(fill=tk.X, pady=5)
        ttk.Button(btn_row, text="Random", command=self._on_random).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_row, text="Prev", command=self._on_prev).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_row, text="Next", command=self._on_next).pack(side=tk.LEFT, padx=2)

        self.count_label = ttk.Label(left, text="")
        self.count_label.pack(anchor=tk.W)

        # Right panel
        right = ttk.Frame(self.root, padding=5)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.image_label = ttk.Label(right)
        self.image_label.pack(fill=tk.BOTH, expand=True)

        self.info_text = tk.Text(right, height=12, width=80, wrap=tk.WORD)
        self.info_text.pack(fill=tk.X, pady=5)

    def _populate_listbox(self, names: List[str]) -> None:
        self.listbox.delete(0, tk.END)
        self._current_names = names
        for name in names:
            self.listbox.insert(tk.END, name)
        self.count_label.config(text=f"{len(names)} images")

    def _select_index(self, idx: int) -> None:
        if not self._current_names:
            return
        idx = max(0, min(idx, len(self._current_names) - 1))
        self.listbox.selection_clear(0, tk.END)
        self.listbox.selection_set(idx)
        self.listbox.see(idx)
        self._render_selected()

    def _on_filter(self, _event: tk.Event) -> None:
        term = self.filter_var.get().strip().lower()
        filtered = [n for n in self.filenames if term in n.lower()] if term else self.filenames
        self._populate_listbox(filtered)

    def _on_select(self, _event: tk.Event) -> None:
        self._render_selected()

    def _on_random(self) -> None:
        if self._current_names:
            self._select_index(random.randint(0, len(self._current_names) - 1))

    def _on_prev(self) -> None:
        sel = self.listbox.curselection()
        if sel:
            self._select_index(sel[0] - 1)

    def _on_next(self) -> None:
        sel = self.listbox.curselection()
        if sel:
            self._select_index(sel[0] + 1)

    def _render_selected(self) -> None:
        sel = self.listbox.curselection()
        if not sel:
            return
        filename = self._current_names[sel[0]]
        image_path = self.image_dir / filename
        rec = self.det_records.get(filename, {})

        # Load and draw bboxes
        try:
            img = Image.open(image_path).convert("RGB")
        except Exception as exc:
            self.info_text.delete("1.0", tk.END)
            self.info_text.insert(tk.END, f"Error loading image: {exc}")
            return

        draw = ImageDraw.Draw(img)
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
        except (OSError, IOError):
            font = ImageFont.load_default()

        for det in rec.get("detections", []):
            bbox = det["bbox_xyxy"]
            color = self._class_color(det["class_name"])
            draw.rectangle(bbox, outline=color, width=2)
            label = f"{det['class_name']} {det['confidence']:.2f}"
            text_bbox = draw.textbbox((bbox[0], bbox[1]), label, font=font)
            draw.rectangle(
                [text_bbox[0] - 1, text_bbox[1] - 1, text_bbox[2] + 1, text_bbox[3] + 1],
                fill=color,
            )
            draw.text((bbox[0], bbox[1]), label, fill="white", font=font)

        # Resize for display (fit within 800x650)
        max_w, max_h = 800, 650
        ratio = min(max_w / img.width, max_h / img.height, 1.0)
        if ratio < 1.0:
            img = img.resize((int(img.width * ratio), int(img.height * ratio)), Image.LANCZOS)

        self._tk_image = ImageTk.PhotoImage(img)
        self.image_label.config(image=self._tk_image)

        # Info text
        self.info_text.delete("1.0", tk.END)
        lines = [f"File: {filename}"]
        lines.append(f"Detections: {rec.get('num_detections', 0)}")
        lines.append(f"Image size: {rec.get('image_w', '?')}×{rec.get('image_h', '?')}")

        det_summary = {}
        for det in rec.get("detections", []):
            name = det["class_name"]
            det_summary[name] = det_summary.get(name, 0) + 1
        if det_summary:
            lines.append("Objects: " + ", ".join(f"{k}({v})" for k, v in sorted(det_summary.items())))

        # Ground-truth incident labels
        if filename in self.annotations:
            inc = self.annotations[filename]
            positive = [k for k, v in inc.items() if v == 1]
            negative = [k for k, v in inc.items() if v == 0]
            if positive:
                lines.append(f"Incidents (positive): {', '.join(sorted(positive))}")
            if negative:
                lines.append(f"Incidents (negative): {', '.join(sorted(negative))}")

        self.info_text.insert(tk.END, "\n".join(lines))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Visualize YOLO detections with Tkinter")
    p.add_argument("--detections", type=Path, required=True, help="Merged JSONL detection file")
    p.add_argument("--image-dir", type=Path, required=True, help="Directory containing original images")
    p.add_argument("--annotation-json", type=Path, default=None, help="Incidents1M annotation JSON (optional)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if not args.image_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {args.image_dir}")
    if not args.detections.exists():
        raise FileNotFoundError(f"Detections file not found: {args.detections}")
    root = tk.Tk()
    App(root, args)
    root.mainloop()
