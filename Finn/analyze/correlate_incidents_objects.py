"""Cross-reference YOLO object detections with Incidents1M incident labels.

Outputs:
  - Per-incident object profiles (avg object counts per incident type)
  - Discriminative object classes via mutual information
  - Incident × object frequency matrix CSV
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

LOGGER = logging.getLogger("correlate")


def setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level),
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def load_annotations(path: Path) -> Dict[str, Dict[str, int]]:
    """Load annotation JSON → {filename: {incident: 0|1}}."""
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


def load_detections(path: Path) -> Dict[str, List[str]]:
    """Load merged JSONL → {filename: [class_name, ...]}."""
    out: Dict[str, List[str]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            classes = [d["class_name"] for d in rec.get("detections", [])]
            out[rec["filename"]] = classes
    return out


def compute_correlations(
    annotations: Dict[str, Dict[str, int]],
    detections: Dict[str, List[str]],
) -> Tuple[Dict[str, Counter], List[str], List[str]]:
    """Compute per-incident object frequency counters.

    Returns (incident_object_counts, incident_labels, object_classes).
    """
    # incident_label → Counter of object class occurrences
    incident_objects: Dict[str, Counter] = defaultdict(Counter)
    incident_image_counts: Counter = Counter()
    all_object_classes: Set[str] = set()

    common_files = set(annotations) & set(detections)
    LOGGER.info("Common files between annotations and detections: %d", len(common_files))

    for fname in common_files:
        inc = annotations[fname]
        obj_classes = detections[fname]
        obj_counter = Counter(obj_classes)
        all_object_classes.update(obj_counter.keys())

        for incident, label_val in inc.items():
            if label_val == 1:
                incident_image_counts[incident] += 1
                for obj, count in obj_counter.items():
                    incident_objects[incident][obj] += count

    incident_labels = sorted(incident_objects.keys())
    object_classes = sorted(all_object_classes)
    return incident_objects, incident_labels, object_classes


def mutual_information(
    annotations: Dict[str, Dict[str, int]],
    detections: Dict[str, List[str]],
    incident_labels: List[str],
    object_classes: List[str],
) -> List[Dict[str, object]]:
    """Compute MI(incident, object_present) for each pair."""
    common_files = list(set(annotations) & set(detections))
    n = len(common_files)
    if n == 0:
        return []

    # Pre-compute binary presence per file
    inc_present: Dict[str, List[bool]] = {inc: [] for inc in incident_labels}
    obj_present: Dict[str, List[bool]] = {obj: [] for obj in object_classes}

    for fname in common_files:
        inc = annotations[fname]
        objs = set(detections[fname])
        for label in incident_labels:
            inc_present[label].append(inc.get(label, 0) == 1)
        for obj in object_classes:
            obj_present[obj].append(obj in objs)

    results = []
    for inc in incident_labels:
        for obj in object_classes:
            # 2x2 contingency table
            a = b = c = d = 0
            for i in range(n):
                ip = inc_present[inc][i]
                op = obj_present[obj][i]
                if ip and op:
                    a += 1
                elif ip and not op:
                    b += 1
                elif not ip and op:
                    c += 1
                else:
                    d += 1
            mi = 0.0
            for count, row_total, col_total in [
                (a, a + b, a + c),
                (b, a + b, b + d),
                (c, c + d, a + c),
                (d, c + d, b + d),
            ]:
                if count > 0 and row_total > 0 and col_total > 0:
                    p_xy = count / n
                    p_x = row_total / n
                    p_y = col_total / n
                    mi += p_xy * math.log2(p_xy / (p_x * p_y))
            results.append({"incident": inc, "object": obj, "mi": round(mi, 6)})

    results.sort(key=lambda x: x["mi"], reverse=True)
    return results


def run(args: argparse.Namespace) -> None:
    LOGGER.info("Loading annotations from %s ...", args.annotation_json)
    annotations = load_annotations(args.annotation_json)
    LOGGER.info("Loaded %d annotated images", len(annotations))

    LOGGER.info("Loading detections from %s ...", args.detections)
    detections = load_detections(args.detections)
    LOGGER.info("Loaded %d detected images", len(detections))

    incident_objects, incident_labels, object_classes = compute_correlations(annotations, detections)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Per-incident object profiles
    profiles: Dict[str, Dict[str, int]] = {}
    for inc in incident_labels:
        profiles[inc] = dict(incident_objects[inc].most_common(50))
    profiles_path = args.output_dir / "incident_object_profiles.json"
    profiles_path.write_text(json.dumps(profiles, indent=2, ensure_ascii=False), encoding="utf-8")
    LOGGER.info("Wrote incident object profiles to %s", profiles_path)

    # 2. Incident × object frequency matrix CSV
    csv_path = args.output_dir / "incident_object_matrix.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["incident"] + object_classes)
        for inc in incident_labels:
            row = [inc] + [incident_objects[inc].get(obj, 0) for obj in object_classes]
            writer.writerow(row)
    LOGGER.info("Wrote incident×object matrix to %s", csv_path)

    # 3. Mutual information (top discriminative pairs)
    if args.compute_mi:
        LOGGER.info("Computing mutual information (this may take a while) ...")
        mi_results = mutual_information(annotations, detections, incident_labels, object_classes)
        mi_path = args.output_dir / "mutual_information.json"
        # Save top 500 pairs
        mi_path.write_text(
            json.dumps(mi_results[: args.mi_top_k], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        LOGGER.info("Wrote top-%d MI pairs to %s", args.mi_top_k, mi_path)

    LOGGER.info("Done.")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Correlate YOLO detections with incident labels")
    p.add_argument("--detections", type=Path, required=True, help="Merged JSONL detection file")
    p.add_argument("--annotation-json", type=Path, required=True, help="Incidents1M annotation JSON")
    p.add_argument("--output-dir", type=Path, required=True, help="Output directory for correlation results")
    p.add_argument("--compute-mi", action="store_true", help="Compute mutual information (slow)")
    p.add_argument("--mi-top-k", type=int, default=500, help="Number of top MI pairs to save")
    p.add_argument("--log-level", type=str, default="INFO", help="Logging level")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    setup_logging(args.log_level)
    run(args)
