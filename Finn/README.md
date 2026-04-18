# Finn – YOLO Object Detection Pipeline

Extracts object detection features from the Incidents1M dataset using YOLOv11m.
These features will later feed into a multimodal fusion transformer alongside CLIP embeddings.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Preprocessing

Before running YOLO, clean the raw images using Xander's scripts. The dataset
contains ~7% broken images that will cause read errors and slow down inference.

```bash
# 1. Remove broken / unreadable images
python ../Xander/misc/remove_broken_images.py \
    --image-dir /mnt/CRUCIAL4K/TEMPECCC/eccv_train_images \
    --workers 16 --progress-every 5000

# 2. (Optional) Remove decompression-bomb-sized images
python ../Xander/misc/remove_very_large_images.py \
    --image-dir /mnt/CRUCIAL4K/TEMPECCC/eccv_train_images
```

## Usage

### 1. Run YOLO inference (per split)

Uses threaded prefetching (`--workers`) to keep the GPU saturated. On a 32 GB
RTX 5090 with `--batch-size 64 --workers 16` we measured ~270 img/s (full
dataset in ~30 min). Sharded output allows `--resume` after interruptions.

```bash
python detect/run_yolo_inference.py \
    --image-dir /mnt/CRUCIAL4K/TEMPECCC/eccv_train_images \
    --output-dir ./runs/yolo_detections/eccv_train \
    --model yolo11m.pt --batch-size 64 --workers 16 \
    --confidence-threshold 0.25 --shard-size 10000 --resume
```

### 2. Merge shards

```bash
python detect/merge_detection_shards.py \
    --shards-dir ./runs/yolo_detections/eccv_train \
    --output ./runs/yolo_detections/eccv_train_all.jsonl --build-index
```

### 3. Compute detection statistics

```bash
python analyze/detection_statistics.py \
    --detections-dir ./runs/yolo_detections/eccv_train \
    --output-dir ./runs/yolo_analysis/eccv_train --top-k 30
```

### 4. Correlate objects with incident labels

```bash
python analyze/correlate_incidents_objects.py \
    --detections ./runs/yolo_detections/eccv_train_all.jsonl \
    --annotation-json ../Incidents1M_DL/eccv_train_corrected.json \
    --output-dir ./runs/yolo_analysis/correlations
```

### 5. Visualize detections

```bash
python visualize/visualize_detections.py \
    --detections ./runs/yolo_detections/eccv_train_all.jsonl \
    --image-dir /mnt/CRUCIAL4K/TEMPECCC/eccv_train_images \
    --annotation-json ../Incidents1M_DL/eccv_train_corrected.json
```
