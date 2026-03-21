import argparse
import csv
import os
from typing import List

import numpy as np
from PIL import Image


def _safe_float(value: str, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _clip_to_uint8(x: np.ndarray) -> np.ndarray:
    return np.clip(x, 0, 255).astype(np.uint8)


def _make_rgb_from_features(row: dict, image_size: int) -> np.ndarray:
    # Build a deterministic 3-channel image from tabular values.
    h = image_size
    w = image_size
    x = np.linspace(0, 1, w, dtype=np.float32)
    y = np.linspace(0, 1, h, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)

    ndvi = _safe_float(row.get("NDVI"), 0.5)
    savi = _safe_float(row.get("SAVI"), 0.5)
    canopy = _safe_float(row.get("Canopy_Coverage"), 50.0) / 300.0
    temp = _safe_float(row.get("Temperature"), 25.0) / 50.0
    moisture = _safe_float(row.get("Soil_Moisture"), 20.0) / 100.0
    humidity = _safe_float(row.get("Humidity"), 50.0) / 100.0

    r = (0.55 * ndvi + 0.25 * xx + 0.20 * temp) * 255.0
    g = (0.45 * savi + 0.35 * yy + 0.20 * canopy) * 255.0
    b = (0.50 * moisture + 0.30 * (1.0 - xx) + 0.20 * humidity) * 255.0

    rgb = np.stack([r, g, b], axis=-1)
    return _clip_to_uint8(rgb)


def _make_mask(row: dict, image_size: int) -> np.ndarray:
    label = int(_safe_float(row.get("Crop_Health_Label"), 0.0))
    ndvi = _safe_float(row.get("NDVI"), 0.5)
    h = image_size
    w = image_size
    xx, yy = np.meshgrid(
        np.linspace(-1, 1, w, dtype=np.float32),
        np.linspace(-1, 1, h, dtype=np.float32),
    )
    radius = 0.25 + min(max(ndvi, 0.0), 1.0) * 0.35
    circle = (xx * xx + yy * yy) <= (radius * radius)
    if label == 1:
        mask = np.where(circle, 255, 0).astype(np.uint8)
    else:
        mask = np.where(circle, 0, 255).astype(np.uint8)
    return mask


def _ensure_dirs(paths: List[str]) -> None:
    for p in paths:
        os.makedirs(p, exist_ok=True)


def prepare_dataset(
    csv_path: str,
    output_data_dir: str,
    image_size: int,
    max_samples: int,
    regression_target_column: str,
) -> None:
    raw_images_dir = os.path.join(output_data_dir, "raw", "images")
    raw_masks_dir = os.path.join(output_data_dir, "raw", "masks")
    train_images_dir = os.path.join(output_data_dir, "train", "images")
    train_labels_csv = os.path.join(output_data_dir, "train", "labels.csv")
    processed_dir = os.path.join(output_data_dir, "processed")
    external_dir = os.path.join(output_data_dir, "external")

    _ensure_dirs(
        [
            raw_images_dir,
            raw_masks_dir,
            train_images_dir,
            processed_dir,
            external_dir,
            os.path.join(output_data_dir, "train"),
        ]
    )

    count = 0
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        with open(train_labels_csv, "w", encoding="utf-8", newline="") as out_f:
            writer = csv.DictWriter(out_f, fieldnames=["filename", "target"])
            writer.writeheader()

            for idx, row in enumerate(reader):
                if max_samples > 0 and count >= max_samples:
                    break

                filename = f"sample_{idx:06d}.png"
                image = _make_rgb_from_features(row, image_size=image_size)
                mask = _make_mask(row, image_size=image_size)
                target = _safe_float(row.get(regression_target_column), 0.0)

                Image.fromarray(image).save(os.path.join(raw_images_dir, filename))
                Image.fromarray(mask).save(os.path.join(raw_masks_dir, filename))
                Image.fromarray(image).save(os.path.join(train_images_dir, filename))
                writer.writerow({"filename": filename, "target": target})
                count += 1

    print(f"Prepared {count} samples")
    print(f"Segmentation images: {raw_images_dir}")
    print(f"Segmentation masks:  {raw_masks_dir}")
    print(f"Regression images:   {train_images_dir}")
    print(f"Regression labels:   {train_labels_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare segmentation/regression training data from agriculture CSV."
    )
    parser.add_argument(
        "--csv_path",
        default="data/agriculture_dataset.csv",
        help="Path to source CSV.",
    )
    parser.add_argument(
        "--output_data_dir",
        default="data",
        help="Output base data directory.",
    )
    parser.add_argument(
        "--image_size",
        type=int,
        default=160,
        help="Square image size to generate.",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=2000,
        help="Limit number of generated samples (0 means all rows).",
    )
    parser.add_argument(
        "--regression_target_column",
        default="Soil_pH",
        help="CSV column used as regression target.",
    )
    args = parser.parse_args()

    prepare_dataset(
        csv_path=args.csv_path,
        output_data_dir=args.output_data_dir,
        image_size=args.image_size,
        max_samples=args.max_samples,
        regression_target_column=args.regression_target_column,
    )


if __name__ == "__main__":
    main()
