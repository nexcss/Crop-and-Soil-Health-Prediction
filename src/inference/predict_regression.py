import torch
import torchvision.transforms as transforms
from src.models.regression_cnn import RegressionCNN
import numpy as np
from PIL import Image
import argparse

def load_model(model_path):
    model = RegressionCNN()
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()
    return model

def preprocess_image(image_path):
    image = Image.open(image_path).convert("RGB")
    transform = transforms.Compose([
        transforms.Resize((160, 240)),
        transforms.ToTensor(),
    ])
    image = transform(image).unsqueeze(0)  # Add batch dimension
    return image

def predict(model, image):
    with torch.no_grad():
        prediction = model(image)
    return prediction.item()

def main(model_path, image_path):
    model = load_model(model_path)
    image = preprocess_image(image_path)
    prediction = predict(model, image)
    print(f"Predicted Soil Property Value: {prediction}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict soil properties from an image.")
    parser.add_argument("-m", "--model", required=True, help="Path to the trained model file.")
    parser.add_argument("-i", "--image", required=True, help="Path to the input image.")
    args = parser.parse_args()
    
    main(args.model, args.image)