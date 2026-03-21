def load_model(model_path):
    import torch
    model = torch.load(model_path)
    model.eval()
    return model

def preprocess_input(image, transform=None):
    if transform:
        image = transform(image)
    return image

def save_predictions(predictions, output_path):
    import numpy as np
    np.save(output_path, predictions)