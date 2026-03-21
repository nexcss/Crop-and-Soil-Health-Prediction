import torch
from torchvision import transforms
from PIL import Image
import numpy as np
import segmentation_models_pytorch as smp

def load_model(model_path):
    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=3,
        classes=1,
    )
    state_dict = torch.load(model_path, map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()
    return model

def preprocess_image(image_path):
    image = Image.open(image_path).convert("RGB")
    transform = transforms.Compose([
        transforms.Resize((160, 240)),
        transforms.ToTensor(),
    ])
    image = transform(image)
    return image.unsqueeze(0)  # Add batch dimension

def predict_segmentation(model, image_tensor):
    with torch.no_grad():
        prediction = model(image_tensor)
    return prediction

def postprocess_prediction(prediction):
    prediction = torch.sigmoid(prediction).squeeze().cpu().numpy()
    prediction = (prediction > 0.5).astype(np.uint8)
    return prediction

def save_prediction_mask(mask, output_path):
    mask_image = Image.fromarray(mask.astype(np.uint8))
    mask_image.save(output_path)

def main(image_path, model_path, output_path):
    model = load_model(model_path)
    image_tensor = preprocess_image(image_path)
    prediction = predict_segmentation(model, image_tensor)
    mask = postprocess_prediction(prediction)
    save_prediction_mask(mask, output_path)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Predict segmentation mask for an image.")
    parser.add_argument("-i", "--image", required=True, help="Path to the input image.")
    parser.add_argument("-m", "--model", required=True, help="Path to the trained model.")
    parser.add_argument("-o", "--output", required=True, help="Path to save the output mask.")
    args = parser.parse_args()

    main(args.image, args.model, args.output)