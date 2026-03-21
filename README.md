<<<<<<< HEAD
# Crop and Soil Health ML

This repository contains two computer-vision pipelines:

- Segmentation (U-Net): binary crop/soil health mask prediction.
- Regression (CNN): scalar soil-property prediction from images.

## Data Contracts

### Segmentation training data

- Images: `data/raw/images/*.png` (or `.jpg`)
- Masks: `data/raw/masks/*` with the same filenames as images
- Masks are treated as binary; `255` is converted to `1`

### Regression training data

- Images: `data/train/images/*`
- Labels CSV: `data/train/labels.csv`
- CSV schema:

```csv
filename,target
sample_001.png,6.8
sample_002.png,5.9
```

`filename` is relative to `data/train/images`.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Ensure checkpoint directory exists:

```bash
mkdir -p models/checkpoints
```

## Train

Segmentation:

```bash
python src/training/train_segmentation.py \
  --train_image_dir data/raw/images \
  --train_mask_dir data/raw/masks \
  --epochs 50 \
  --batch_size 16 \
  --learning_rate 1e-4 \
  --checkpoint_path models/checkpoints/unet_model.pth
```

Regression:

```bash
python src/training/train_regression.py \
  --train_image_dir data/train/images \
  --labels_csv data/train/labels.csv \
  --epochs 50 \
  --batch_size 16 \
  --learning_rate 1e-4 \
  --checkpoint_path models/checkpoints/regression_model.pth
```

Or run both:

```bash
bash scripts/run_training.sh
```

## Inference

Segmentation:

```bash
python src/inference/predict_segmentation.py \
  --image data/raw/images/sample.png \
  --model models/checkpoints/unet_model.pth \
  --output data/processed/sample_mask.png
```

Regression:

```bash
python src/inference/predict_regression.py \
  --image data/train/images/sample.png \
  --model models/checkpoints/regression_model.pth
```

## API

Start server:

```bash
bash scripts/run_server.sh
```

The API loads model state dictionaries from:

- `models/checkpoints/unet_model.pth`
- `models/checkpoints/regression_model.pth`

## Testing

Run tests:

```bash
python3 -m pytest -q
```
=======
# Crop-and-Soil-Health-Prediction
This project aims to develop machine learning models for predicting crop and soil health using deep learning techniques. The primary focus is on creating a U-Net model for semantic segmentation of crop health and a Convolutional Neural Network (CNN) for predicting soil properties.
>>>>>>> 01616ab17f3e921697938bfabec823062dc0aeb6
