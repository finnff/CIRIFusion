# Xander — Baseline Classifiers

Fine-tuned CLIP incident classifier and TensorFlow scene (Places) classifier, with data preprocessing utilities and validation visualizations.

Pretrained models: [Google Drive](https://drive.google.com/drive/folders/1Po17RsgB_5Wedi_1ceyAjtVcGwJo27Y5?usp=sharing)

## Directory Structure

```
Xander/
├── misc/          # Data preprocessing utilities
├── models/        # Trained model weights (download link)
├── train/         # Training scripts
└── visualize/     # Validation visualization scripts
```

## misc/ — Data Preprocessing

### `make_correct_eccv_train_json.py`
Fixes the ECCV training annotation JSON by matching keys to actual image filenames on disk (replaces `/` with `_`, drops entries without a corresponding image).

```bash
python misc/make_correct_eccv_train_json.py \
    --source-json ./eccv_train.json \
    --image-dir ./eccv_train_images \
    --output-json ./eccv_train_corrected.json
```

### `remove_broken_images.py`
Scans an image directory and deletes files that Pillow cannot open.

```bash
python misc/remove_broken_images.py --image-dir ./eccv_train_images --recursive --dry-run
```

### `remove_very_large_images.py`
Deletes images exceeding a pixel-count threshold (default ~89M pixels).

```bash
python misc/remove_very_large_images.py --image-dir ./eccv_train_images --recursive --dry-run
```

### `resize_images_224.py`
Resizes all images to 224x224 (standard ViT/CLIP input size). Supports Lanczos, bicubic, and bilinear resampling.

```bash
python misc/resize_images_224.py --image-dir ./eccv_train_images --recursive
```

## train/ — Training Scripts

### `train_incidents_clip.py`
Fine-tunes an OpenCLIP ViT-B/32 model for multi-label incident classification. Freezes the CLIP encoder for the first N epochs, then optionally unfreezes for fine-tuning.

```bash
python train/train_incidents_clip.py \
    --data-root ./eccv_train_images \
    --annotation-json ./eccv_train_corrected.json \
    --output-dir ./runs/incidents_clip \
    --clip-model ViT-B-32 \
    --epochs 12 \
    --batch-size 64 \
    --lr 1e-3
```

Key flags:
- `--freeze-epochs N` — freeze CLIP encoder for first N epochs (default: 2)
- `--finetune-full-encoder` — unfreeze full encoder after freeze phase
- `--early-stop-patience N` — early stopping patience (default: 3)
- `--build-csv-only` — only generate train/val/test CSV splits without training

### `train_places_tf.py`
Trains a TensorFlow-based scene/places classifier (50 classes) on local images. Supports TFRecord generation and two-phase training (head-only, then fine-tune).

```bash
python train/train_places_tf.py \
    --annotation-json ./eccv_train_corrected.json \
    --output-dir ./runs/places_tf \
    --image-dir ./eccv_train_images \
    --epochs-head 4 \
    --epochs-finetune 12 \
    --batch-size 64
```

Key flags:
- `--skip-build-tfrecords` — skip TFRecord generation if already built
- `--skip-train` — skip training (useful for only building TFRecords)
- `--num-classes 50` — number of place categories

## visualize/ — Validation Visualization

### `visualize_incidents_clip_val.py`
Loads a trained CLIP incident checkpoint and visualizes top-K predictions on ECCV validation images.

```bash
python visualize/visualize_incidents_clip_val.py \
    --checkpoint ./runs/incidents_clip/best.pt \
    --val-json ./eccv_val.json \
    --images-dir ./eccv_val_images \
    --top-k 5 \
    --threshold 0.5
```

### `visualize_places_eccv_val.py`
Visualizes Places model predictions on ECCV validation images.

```bash
python visualize/visualize_places_eccv_val.py \
    --saved-model ./runs/places_tf/saved_model \
    --val-json ./eccv_val.json \
    --images-dir ./eccv_val_images \
    --top-k 5
```
