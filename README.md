# CIRIFusion — Classification of Incident-Related Imagery via Multimodal Fusion

A multimodal classification framework for recognizing natural disasters and human-intervention events using the [Incidents1M](https://github.com/ethanweber/IncidentsDataset) dataset. The pipeline fuses three modalities — global semantic features (CLIP embeddings), local object evidence (YOLO detections), and scene context (Places annotations) — through gated intermediate fusion for multi-label classification across 43 incident categories.

## Results

### Modality Comparison

Trained on 517k images (80/20 split, 30 epochs, `hidden_dim=512`):

| Model                        | AUROC      | F1 (t=0.5) | F1 (optimized) | Val Loss   |
| ---------------------------- | ---------- | ---------- | -------------- | ---------- |
| CLIP-only                    | 0.9207     | 0.3497     | 0.5268         | 0.1181     |
| YOLO-only                    | 0.7234     | 0.1451     | 0.1842         | 0.1970     |
| Places-only                  | 0.6082     | 0.0875     | 0.1001         | 0.2219     |
| **Gated MLP (3-way fusion)** | **0.9286** | **0.3642** | **0.5520**     | **0.1157** |
| Transformer (3-way fusion)   | 0.9205     | 0.3673     | 0.5477         | 0.1462     |

### Per-Class Performance (top-15 by F1)

| Class               | CLIP  | YOLO  | Places | Fused     | Gain  |
| ------------------- | ----- | ----- | ------ | --------- | ----- |
| bicycle accident    | 0.774 | 0.711 | 0.142  | **0.783** | +0.9% |
| airplane accident   | 0.748 | 0.594 | 0.091  | **0.755** | +0.7% |
| volcanic eruption   | 0.691 | 0.114 | 0.570  | **0.723** | +3.2% |
| ice storm           | 0.706 | 0.170 | 0.101  | **0.722** | +1.6% |
| traffic jam         | 0.704 | 0.546 | 0.118  | **0.710** | +0.6% |
| fog                 | 0.674 | 0.099 | 0.118  | **0.710** | +3.6% |
| snowslide avalanche | 0.666 | 0.197 | 0.066  | **0.692** | +2.6% |
| flooded             | 0.649 | 0.147 | 0.109  | **0.683** | +3.4% |
| thunderstorm        | 0.665 | 0.098 | 0.068  | **0.674** | +0.9% |
| bus accident        | 0.643 | 0.522 | 0.047  | **0.661** | +1.8% |
| ship boat accident  | 0.644 | 0.494 | 0.064  | **0.660** | +1.6% |
| car accident        | 0.612 | 0.393 | 0.106  | **0.645** | +3.3% |
| earthquake          | 0.604 | 0.115 | 0.137  | **0.629** | +2.5% |
| on fire             | 0.602 | 0.120 | 0.114  | **0.621** | +1.9% |
| drought             | 0.567 | 0.093 | 0.245  | **0.615** | +4.8% |

Fusion improves every class. The largest gains are on scene-dependent incidents (drought +4.8%, fog +3.6%, flooded +3.4%) where places context provides complementary signal.

## Quick Start (cold clone → trained model)

The repository ships code, configs, the trained checkpoint (`runs/checkpoints/best.pt`), and the reports/figures from our runs. It **does not** ship the Incidents1M dataset, the annotation JSONs, the YOLO detection shards, or the CLIP embedding shards — you reproduce those locally.

```bash
# 1. Clone and enter the project
git clone https://github.com/finnff/CIRIFusion.git
cd CIRIFusion

# 2. Create virtual environment and install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 3. Configure paths
cp .env.example .env
# Edit .env with your machine-specific paths (see Environment Setup below)

# 4. Fetch the Incidents1M annotation JSONs
#    Download eccv_train.json, eccv_val.json, multi_label_train.json,
#    multi_label_val.json from the official Incidents1M release
#    (https://github.com/ethanweber/IncidentsDataset) and place them in
#    ./Incidents1M_DL/

# 5. Download the images (resumable; takes hours — ~500k images)
python Incidents1M_DL/download_datasets.py

# 6. Build the corrected label JSON (drops entries whose image failed to download)
python Xander/misc/make_correct_eccv_train_json.py \
    --source-json ./Incidents1M_DL/eccv_train.json \
    --image-dir   ./Incidents1M_DL/eccv_train_images \
    --output-json ./Finn/runs/eccv_train_corrected.json

# 7. Run YOLO inference → JSONL shards (ultralytics auto-downloads yolo11m.pt)
python Finn/detect/run_yolo_inference.py \
    --image-dir  ./Incidents1M_DL/eccv_train_images \
    --output-dir ./Finn/runs/yolo_detections/eccv_train \
    --model      yolo11m.pt --batch-size 32 --resume

# 8. Extract CLIP embeddings → .npy shards
python main.py --mode extract

# 9. Smoke test (small subset)
python main.py --mode train --data-limit 1000 --n-folds 2

# 10. Full training
python main.py --mode train
```

Places features are **not** a separate extraction step — they are one-hot encoded on the fly from the `places` field of the annotation JSON inside `src/pipeline/data_preparation.py`. ~39% of images have place annotations; the rest use zero vectors.

To skip training entirely and just evaluate our published checkpoint:

```bash
python main.py --mode evaluate --model-path runs/checkpoints/best.pt --config configs/default.yaml
```

## Project Structure

```
project/
├── Finn/                              # YOLO detection pipeline
│   ├── detect/
│   │   └── run_yolo_inference.py      # Run YOLO on image shards
│   ├── analyze/
│   │   └── detection_statistics.py    # Detection analysis
│   └── visualize/
│       └── visualize_detections.py    # Visualize YOLO outputs
│
├── Xander/                            # Baseline classifiers
│   ├── misc/                          # Image preprocessing utilities
│   ├── train/
│   │   └── train_incidents_clip.py    # CLIP-only incident classifier
│   └── visualize/
│       └── visualize_incidents_clip_val.py
│
├── src/                               # Multimodal fusion pipeline
│   ├── core/
│   │   └── config.py                  # YAML config with env var resolution
│   ├── data/
│   │   ├── clip_loader.py             # Load CLIP .npy embeddings
│   │   ├── yolo_loader.py             # Load YOLO .jsonl detection vectors
│   │   └── dataset.py                 # PyTorch Dataset + Collator
│   ├── fusion/
│   │   ├── strategy.py                # FusionStrategy ABC
│   │   ├── gated_mlp.py               # Gated MLP fusion model (3-modality)
│   │   └── multimodal_transformer.py  # Cross-attention fusion model (3-modality)
│   ├── training/
│   │   ├── model_factory.py           # Model registry + factory
│   │   ├── trainer.py                 # Training loop (Focal Loss, early stopping)
│   │   └── evaluation_service.py      # Multi-label metrics + threshold optimization
│   ├── evaluation/
│   │   ├── evaluator.py               # Ablation study framework
│   │   ├── benchmark.py               # Model comparison
│   │   └── report.py                  # Markdown + JSON reports
│   └── pipeline/
│       ├── clip_extraction.py         # Extract CLIP embeddings from images
│       ├── data_preparation.py        # Data loading, alignment, places extraction, splitting
│       └── model_training.py          # Train + evaluate + ablation
│
├── scripts/
│   ├── verify_fixes.py               # Data verification + training sanity check
│   └── compare_modalities.py         # CLIP/YOLO/Places/Fused comparison
│
├── Incidents1M_DL/                    # Dataset downloader (JSONs + images gitignored)
│   ├── download_datasets.py          # Resumable image downloader
│   └── VisualizeDataset.ipynb        # Sanity-check notebook
│
├── configs/
│   └── default.yaml                   # Base configuration
│
├── runs/                              # Published results (checkpoint, figures, reports)
│   ├── checkpoints/best.pt
│   ├── figures/
│   ├── reports/
│   └── history.json
│
├── main.py                            # CLI entry point
├── requirements.txt                   # Unified Python dependencies
├── .env.example                       # Environment variable template
└── .env                               # Your machine-specific paths (not committed)
```

## Environment Setup

### Virtual Environment

A single unified venv covers `src/`, `Finn/`, and `Xander/`:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Tested with Python 3.11+ and CUDA 12.x. For CPU-only, install the CPU PyTorch wheel before `requirements.txt`.

### Environment Variables (`.env`)

Copy `.env.example` → `.env` and edit. Minimum you need to change for a fresh machine:

```env
# Raw images (absolute paths recommended)
ECCV_TRAIN_IMAGES_DIR=/abs/path/to/Incidents1M_DL/eccv_train_images
ECCV_VAL_IMAGES_DIR=/abs/path/to/Incidents1M_DL/eccv_val_images

# Annotation JSON produced by step 6 of Quick Start
LABELS_JSON=./Finn/runs/eccv_train_corrected.json

# Feature caches (left as defaults unless you want to relocate them)
CLIP_EMBEDDINGS_DIR=./data/clip_embeddings
YOLO_DETECTIONS_DIR=./Finn/runs/yolo_detections/eccv_train
```

The config loader resolves `${ENV_VAR}` patterns inside YAML files, so changing paths in `.env` is usually enough — no YAML edits needed.

### Required Artifacts (produced by Quick Start steps 4–8)

| Artifact         | Path                                                 | Produced by                                         | Size (eccv_train, ~517k imgs) |
| ---------------- | ---------------------------------------------------- | --------------------------------------------------- | ----------------------------- |
| Annotation JSONs | `Incidents1M_DL/*.json`                              | manual download (step 4)                            | ~579MB                        |
| Images           | `Incidents1M_DL/eccv_train_images/`                  | `download_datasets.py` (step 5)                     | ~150GB                        |
| Corrected labels | `Finn/runs/eccv_train_corrected.json`                | `make_correct_eccv_train_json.py` (step 6)          | ~180MB                        |
| YOLO detections  | `Finn/runs/yolo_detections/eccv_train/shard_*.jsonl` | `run_yolo_inference.py` (step 7)                    | ~280MB                        |
| CLIP embeddings  | `data/clip_embeddings/shard_*.npy`                   | `python main.py --mode extract` (step 8)            | ~1GB                          |
| YOLO weights     | `Finn/yolo11m.pt`                                    | auto-downloaded by `ultralytics` on first inference | ~39MB                         |

None of these are committed to the repo — `.gitignore` excludes them and they are regenerated locally.

## Usage

### Training

```bash
# Train with default config (GatedMLP, 5-fold CV, 50 epochs max)
python main.py --mode train

# Quick test run
python main.py --mode train --data-limit 1000 --n-folds 2

# Train specific fold
python main.py --mode train --fold 0 --n-folds 5

# Custom output directory
python main.py --mode train --output-dir runs/experiment1
```

### Modality Comparison

Compare CLIP-only, YOLO-only, Places-only, and fused models:

```bash
python scripts/compare_modalities.py --config configs/default.yaml --epochs 30
```

### Verification

Run data distribution checks and a short training sanity check:

```bash
# Quick data-only check
python scripts/verify_fixes.py --config configs/default.yaml --data-limit 5000 --skip-training

# Full verification with training
python scripts/verify_fixes.py --config configs/default.yaml --data-limit 50000
```

### Feature Extraction

```bash
# Extract CLIP embeddings (auto-detected during training if missing)
python main.py --mode extract

# With explicit checkpoint and limit
python main.py --mode extract --clip-model-path Xander/models/incidents_clip.pt --data-limit 10000
```

### Evaluation

Evaluate a saved checkpoint:

```bash
python main.py --mode evaluate --model-path runs/checkpoints/best.pt --config configs/default.yaml
```

### CLI Reference

| Flag              | Default                | Description                                                               |
| ----------------- | ---------------------- | ------------------------------------------------------------------------- |
| `--mode`          | `train`                | `train`, `extract`, `evaluate`, `ablation`, `report`, `benchmark`, `data` |
| `--config`        | `configs/default.yaml` | Path to YAML configuration file                                           |
| `--data-limit`    | `None` (all)           | Limit number of samples (overrides `training.num_samples` in config)      |
| `--n-folds`       | `5`                    | Number of cross-validation folds                                          |
| `--fold`          | `None` (all)           | Train/evaluate a specific fold only                                       |
| `--model-path`    | ---                    | Path to checkpoint (for evaluate/report modes)                            |
| `--output-dir`    | `runs`                 | Output directory for checkpoints, reports, logs                           |
| `--no-cache-clip` | `false`                | Force recompute CLIP embeddings (ignore cache)                            |
| `--no-cache-yolo` | `false`                | Force recompute YOLO detections (ignore cache)                            |

## Configuration

### `configs/default.yaml`

```yaml
data_paths:
  clip_embeddings: "${CLIP_EMBEDDINGS_DIR}" # Resolved from .env
  yolo_detections: "${YOLO_DETECTIONS_DIR}"
  labels: "${LABELS_JSON}"

fusion:
  model_type: "gated_mlp" # or "multimodal_transformer"
  clip_dim: 512 # CLIP ViT-B/32 embedding dimension
  yolo_dim: 237 # YOLO vector dimension (78 classes x 3 + 3)
  hidden_dim: 512 # Fusion hidden layer size
  num_classes: 43 # Number of incident categories
  dropout: 0.3
  places_dim: 49 # Places/scene categories (0 = disabled)

training:
  batch_size: 1024
  epochs: 50
  lr: 0.0005
  weight_decay: 0.0001
  grad_clip_norm: 1.0
  num_workers: 0 # 0 for in-memory data (no I/O bottleneck)
  early_stopping_patience: 10
  scheduler: "cosine" # Cosine annealing LR schedule
  seed: 42 # Reproducibility seed
  k_folds: 5
```

## Fusion Architectures

### 1. Gated MLP (`gated_mlp`) -- default

Projects CLIP, YOLO, and Places features to a shared hidden dimension, then applies learnable sigmoid gates to control each modality's contribution before concatenation and classification.

```
CLIP   (512) -> Project (512) -> Gate -> |
YOLO   (237) -> Project (512) -> Gate -> |-> Concat (1536) -> MLP -> Logits (43)
Places  (49) -> Project (512) -> Gate -> |
```

### 2. Multimodal Transformer (`multimodal_transformer`)

Uses cross-attention layers where CLIP features attend to YOLO and Places tokens, allowing the model to learn which object detections and scene contexts are most relevant for each semantic context.

```
CLIP   (512) -> Project (256) ---> Cross-Attention (CLIP queries, [YOLO+Places] keys/values) -> MLP -> Logits (43)
YOLO   (237) -> Project (256) -/
Places  (49) -> Project (256) -/
```

## Training Details

- **Loss**: Focal Loss with per-class positive weights -- downweights easy negatives, focuses learning on hard examples. Critical for the 2.5% class positivity rate.
- **Label handling**: Annotated images have all 43 classes marked as known. Listed incidents are positive; unlisted classes are treated as explicit negatives.
- **Places features**: Extracted as 49-dim one-hot vectors from annotation JSON (no TensorFlow dependency). ~39% of images have place annotations.
- **Classifier initialization**: Bias initialized to log-prior of each class for faster convergence from correct base rates.
- **Per-class threshold optimization**: Each class gets its own optimal classification threshold tuned on the validation set.
- **Early stopping**: Based on validation loss with configurable patience (default: 10 epochs).
- **Optimizer**: AdamW with weight decay and cosine LR scheduling.
- **Gradient clipping**: Configurable max norm (default 1.0).
- **Reproducibility**: Deterministic seeding for PyTorch, NumPy, and CUDA.
- **Cross-validation**: Stratified k-fold splitting (iterative stratification for multi-label).
- **Performance**: Pre-tensored dataset with `batch_size=1024` and `num_workers=0` for in-memory data. ~4s/epoch on RTX 5090 for 517k samples.

## Data Format

### CLIP Embeddings

Pre-extracted CLIP embeddings as `.npy` shards with companion filename files:

```
data/clip_embeddings/
  shard_00000.npy               # Shape: (N, 512), float32
  shard_00000_filenames.json    # ["img_001.jpg", "img_002.jpg", ...]
```

### YOLO Detections

YOLO detection results as JSONL shards (one JSON object per line):

```json
{
  "filename": "example.jpg",
  "image_h": 1080,
  "image_w": 1920,
  "num_detections": 5,
  "detections": [
    {
      "class_id": 2,
      "class_name": "car",
      "confidence": 0.87,
      "bbox_xyxy": [120.5, 340.2, 256.8, 412.1]
    }
  ]
}
```

Each image is vectorized into a 237-dim feature vector:

- 78 object counts (one per COCO class)
- 78 mean confidences
- 78 mean bbox area ratios
- 3 metadata (total detections, total area ratio, aspect ratio)

### Labels

ECCV annotation format -- a JSON dict keyed by filename:

```json
{
  "example.jpg": {
    "incidents": {
      "flooded": 1,
      "on fire": 0
    },
    "places": {
      "forest road": 0
    }
  }
}
```

Values `0` (primary annotator) and `1` (secondary annotator) both indicate a positive label. Unlisted classes for annotated images are treated as explicit negatives. The `places` field provides scene context across 49 categories.

## Output

After training, results are saved to `runs/`:

```
runs/
├── checkpoints/
│   └── best.pt                          # Best model checkpoint
├── history.json                         # Training metrics per epoch per fold
└── reports/
    ├── gated_mlp_kfold_5_report.md      # Human-readable report
    └── gated_mlp_kfold_5_summary.json   # Machine-readable summary
```

## Evaluation Metrics

| Metric                   | Description                                          |
| ------------------------ | ---------------------------------------------------- |
| **Macro AUROC**          | Area under ROC curve, threshold-free ranking quality |
| **F1 Macro (optimized)** | Per-class threshold-optimized F1, averaged           |
| F1 Macro (t=0.5)         | F1 with fixed 0.5 threshold                          |
| AUPRC                    | Area under precision-recall curve                    |
| Accuracy                 | Fraction of correctly predicted labels               |

## 43 Incident Categories

airplane accident, bicycle accident, blocked, burned, bus accident, car accident, collapsed, damaged, derecho, dirty contamined, drought, dust devil, dust sand storm, earthquake, fire whirl, flooded, fog, hailstorm, heavy rainfall, ice storm, landslide, motorcycle accident, mudslide mudflow, nuclear explosion, oil spill, on fire, rockslide rockfall, ship boat accident, sinkhole, snow covered, snowslide avalanche, storm surge, thunderstorm, tornado, traffic jam, train accident, tropical cyclone, truck accident, under construction, van accident, volcanic eruption, wildfire, with smoke

## Compare modalities output:

```

python scripts/compare_modalities.py --config configs/default.yaml --epochs 30

Loading data...
/home/sga/miniconda3/lib/python3.13/site-packages/sklearn/model_selection/_split.py:811: UserWarning: The least populated class in y has only 1 members, which is less than n_splits=5.
  warnings.warn(
Train: 413352, Val: 103339
======================================================================
MODALITY COMPARISON
======================================================================

  Training CLIP-only...

  CLIP-only                 | AUROC=0.9205 | F1(t=0.5)=0.3500 | F1(opt)=0.5264 | loss=0.1181

  Training YOLO-only...

  YOLO-only                 | AUROC=0.7237 | F1(t=0.5)=0.1450 | F1(opt)=0.1845 | loss=0.1969

  Training Places-only...

  Places-only               | AUROC=0.6080 | F1(t=0.5)=0.0871 | F1(opt)=0.1000 | loss=0.2219

  Training Fused (Gated MLP)...

  Fused (Gated MLP)         | AUROC=0.9287 | F1(t=0.5)=0.3617 | F1(opt)=0.5518 | loss=0.1160

  Training Fused (Transformer)...

  Fused (Transformer)       | AUROC=0.9200 | F1(t=0.5)=0.3653 | F1(opt)=0.5467 | loss=0.1497

======================================================================
SUMMARY
======================================================================
  Model                        AUROC  F1(t=0.5)    F1(opt)     Loss
  ---------------------------------------------------------------
  CLIP-only                   0.9205     0.3500     0.5264   0.1181
  YOLO-only                   0.7237     0.1450     0.1845   0.1969
  Places-only                 0.6080     0.0871     0.1000   0.2219
  Fused (Gated MLP)           0.9287     0.3617     0.5518   0.1160
  Fused (Transformer)         0.9200     0.3653     0.5467   0.1497

  Per-class F1 (optimized) — top 15 classes:
  Class                          CLIP      YOLO    Places  GatedMLP   Transf.    Winner
  -------------------------------------------------------------------------------------
  bicycle accident              0.775     0.711     0.142     0.784     0.779  GatedMLP
  airplane accident             0.750     0.594     0.091     0.757     0.754  GatedMLP
  ice storm                     0.708     0.170     0.101     0.724     0.725   Transf.
  volcanic eruption             0.692     0.114     0.570     0.724     0.714  GatedMLP
  fog                           0.676     0.099     0.119     0.711     0.700  GatedMLP
  traffic jam                   0.704     0.547     0.119     0.709     0.706  GatedMLP
  snowslide avalanche           0.660     0.196     0.064     0.690     0.680  GatedMLP
  flooded                       0.652     0.147     0.109     0.676     0.677   Transf.
  thunderstorm                  0.666     0.099     0.069     0.676     0.665  GatedMLP
  bus accident                  0.643     0.521     0.047     0.659     0.662   Transf.
  ship boat accident            0.645     0.495     0.064     0.653     0.648  GatedMLP
  car accident                  0.615     0.395     0.106     0.646     0.634  GatedMLP
  on fire                       0.600     0.120     0.114     0.624     0.615  GatedMLP
  earthquake                    0.607     0.116     0.136     0.624     0.619  GatedMLP
  drought                       0.562     0.094     0.245     0.615     0.613  GatedMLP
```

## License

This project is part of the DataScience_25_CVIC_GIS curriculum.
