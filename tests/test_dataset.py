import csv
from pathlib import Path
import numpy as np
from PIL import Image
from src.data.dataset import SegmentationDataset, RegressionImageDataset


def _save_rgb(path: Path):
    arr = np.zeros((16, 16, 3), dtype=np.uint8)
    arr[:, :, 0] = 120
    Image.fromarray(arr).save(path)


def _save_mask(path: Path):
    arr = np.zeros((16, 16), dtype=np.uint8)
    arr[2:10, 2:10] = 255
    Image.fromarray(arr).save(path)


def test_segmentation_dataset_basic(tmp_path):
    image_dir = tmp_path / "images"
    mask_dir = tmp_path / "masks"
    image_dir.mkdir()
    mask_dir.mkdir()

    _save_rgb(image_dir / "a.png")
    _save_mask(mask_dir / "a.png")

    dataset = SegmentationDataset(str(image_dir), str(mask_dir))
    assert len(dataset) == 1
    image, mask = dataset[0]
    assert tuple(image.shape) == (3, 16, 16)
    assert tuple(mask.shape) == (1, 16, 16)


def test_regression_dataset_basic(tmp_path):
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    _save_rgb(image_dir / "b.png")

    labels_csv = tmp_path / "labels.csv"
    with labels_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "target"])
        writer.writeheader()
        writer.writerow({"filename": "b.png", "target": "6.5"})

    dataset = RegressionImageDataset(str(image_dir), str(labels_csv))
    assert len(dataset) == 1
    image, target = dataset[0]
    assert tuple(image.shape) == (3, 16, 16)
    assert tuple(target.shape) == (1,)