import torch
from src.models.unet import create_unet_model
from src.models.regression_cnn import RegressionCNN

def test_unet_model():
    model = create_unet_model(num_classes=3)
    x = torch.randn(1, 3, 256, 256)  # Batch size of 1, 3 channels, 256x256 image
    preds = model(x)
    assert preds.shape == (1, 3, 256, 256), "U-Net output shape is incorrect"

def test_regression_cnn_model():
    model = RegressionCNN()
    x = torch.randn(1, 3, 160, 240)
    preds = model(x)
    assert preds.shape == (1, 1), "Regression CNN output shape is incorrect"