#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."

# Activate the virtual environment
source .venv/bin/activate

EPOCHS="${EPOCHS:-50}"
BATCH_SIZE="${BATCH_SIZE:-16}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"

# Run the training for the U-Net model
python -m src.training.train_segmentation \
  --train_image_dir data/raw/images \
  --train_mask_dir data/raw/masks \
  --epochs "$EPOCHS" \
  --batch_size "$BATCH_SIZE" \
  --learning_rate "$LEARNING_RATE" \
  --checkpoint_path models/checkpoints/unet_model.pth

# Run the training for the regression CNN model
python -m src.training.train_regression \
  --train_image_dir data/train/images \
  --labels_csv data/train/labels.csv \
  --epochs "$EPOCHS" \
  --batch_size "$BATCH_SIZE" \
  --learning_rate "$LEARNING_RATE" \
  --checkpoint_path models/checkpoints/regression_model.pth