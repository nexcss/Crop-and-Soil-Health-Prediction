import numpy as np
import albumentations as A
import cv2
import os

def normalize_image(image):
    return image / 255.0

def augment_image(image, mask):
    transform = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.1),
        A.Rotate(limit=35, p=1.0),
        A.Normalize(mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0)),
    ])
    augmented = transform(image=image, mask=mask)
    return augmented['image'], augmented['mask']

def preprocess_data(image_path, mask_path):
    image = cv2.imread(image_path)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    
    image = normalize_image(image)
    image, mask = augment_image(image, mask)
    
    return image, mask

def save_processed_data(image, mask, save_dir, filename):
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    cv2.imwrite(os.path.join(save_dir, filename), image * 255)  # Convert back to uint8
    cv2.imwrite(os.path.join(save_dir, filename.replace('.png', '_mask.png')), mask * 255)  # Convert back to uint8