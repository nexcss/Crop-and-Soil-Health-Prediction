import os
import csv
from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset

class SegmentationDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform=None):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.images = os.listdir(image_dir)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = os.path.join(self.image_dir, self.images[idx])
        mask_path = os.path.join(self.mask_dir, self.images[idx])
        image = np.array(Image.open(img_path).convert("RGB"))
        mask = np.array(Image.open(mask_path).convert("L"), dtype=np.float32)
        mask[mask == 255.0] = 1.0  # Binarize the mask

        if self.transform is not None:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']

        # Normalize and convert to tensor
        if not torch.is_tensor(image):
            image = torch.tensor(image, dtype=torch.float32).permute(2, 0, 1)  # Change to CxHxW
        else:
            image = image.float()
        if not torch.is_tensor(mask):
            mask = torch.tensor(mask, dtype=torch.float32).unsqueeze(0)  # Add channel dimension
        else:
            mask = mask.float().unsqueeze(0) if mask.ndim == 2 else mask.float()

        return image, mask


class RegressionImageDataset(Dataset):
    """
    Expects a CSV with columns: filename,target
    - filename: image file name relative to image_dir
    - target: float label value
    """

    def __init__(self, image_dir, labels_csv, transform=None):
        self.image_dir = image_dir
        self.labels_csv = labels_csv
        self.transform = transform
        self.samples = []

        with open(labels_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.samples.append(
                    {
                        "filename": row["filename"],
                        "target": float(row["target"]),
                    }
                )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        img_path = os.path.join(self.image_dir, sample["filename"])
        image = np.array(Image.open(img_path).convert("RGB"))
        target = np.float32(sample["target"])

        if self.transform is not None:
            augmented = self.transform(image=image)
            image = augmented["image"]

        if not torch.is_tensor(image):
            image = torch.tensor(image, dtype=torch.float32).permute(2, 0, 1)
        else:
            image = image.float()

        target_tensor = torch.tensor([target], dtype=torch.float32)
        return image, target_tensor