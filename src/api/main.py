from fastapi import FastAPI
from contextlib import asynccontextmanager
import torch
import segmentation_models_pytorch as smp
from src.models.regression_cnn import RegressionCNN

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the ML models
    app.state.segmentation_model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=3,
        classes=1,
    )
    app.state.segmentation_model.load_state_dict(
        torch.load("models/checkpoints/unet_model.pth", map_location="cpu")
    )
    app.state.segmentation_model.eval()
    app.state.regression_model = RegressionCNN()
    app.state.regression_model.load_state_dict(
        torch.load("models/checkpoints/regression_model.pth", map_location="cpu")
    )
    app.state.regression_model.eval()
    yield
    # Clean up the models
    del app.state.segmentation_model
    del app.state.regression_model

app = FastAPI(lifespan=lifespan)

@app.post("/predict/segmentation")
async def predict_segmentation(image: bytes):
    # 1. Preprocess the input image
    # 2. Run inference with app.state.segmentation_model
    # 3. Return segmentation mask
    return {"mask": "segmentation_mask_placeholder"}

@app.post("/predict/regression")
async def predict_regression(image: bytes):
    # 1. Preprocess the input image
    # 2. Run inference with app.state.regression_model
    # 3. Return predicted soil properties
    return {"soil_ph": 6.8, "organic_matter": 3.5}