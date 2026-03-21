import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from src.data.dataset import RegressionImageDataset
from src.models.regression_cnn import RegressionCNN
from src.utils.metrics import calculate_rmse
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm
import argparse
import os

# Hyperparameters
LEARNING_RATE = 1e-4
BATCH_SIZE = 16
NUM_EPOCHS = 50
IMAGE_HEIGHT = 160
IMAGE_WIDTH = 240

def train(loader, model, optimizer, loss_fn, device):
    model.train()
    loop = tqdm(loader)
    last_predictions = None
    last_targets = None
    for batch_idx, (data, targets) in enumerate(loop):
        data = data.to(device=device)
        targets = targets.to(device=device)

        # Forward pass
        predictions = model(data)
        loss = loss_fn(predictions, targets)
        last_predictions = predictions.detach().cpu().numpy()
        last_targets = targets.detach().cpu().numpy()

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Update progress bar
        loop.set_postfix(loss=loss.item())
    if last_predictions is not None and last_targets is not None:
        epoch_rmse = calculate_rmse(last_predictions, last_targets)
        print(f"Epoch RMSE: {epoch_rmse:.4f}")

def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = RegressionCNN().to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)
    loss_fn = nn.MSELoss()

    # Data augmentation and loading
    train_transform = A.Compose([
        A.Resize(height=IMAGE_HEIGHT, width=IMAGE_WIDTH),
        A.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
        ToTensorV2(),
    ])

    train_dataset = RegressionImageDataset(
        image_dir=args.train_image_dir,
        labels_csv=args.labels_csv,
        transform=train_transform,
    )
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)

    for epoch in range(args.epochs):
        print(f"Epoch {epoch+1}/{args.epochs}")
        train(train_loader, model, optimizer, loss_fn, device)

    # Save the model
    checkpoint_dir = os.path.dirname(args.checkpoint_path)
    if checkpoint_dir:
        os.makedirs(checkpoint_dir, exist_ok=True)
    torch.save(model.state_dict(), args.checkpoint_path)
    print(f"Saved regression checkpoint to {args.checkpoint_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train regression CNN model.")
    parser.add_argument("--train_image_dir", default="data/train/images", help="Path to training images.")
    parser.add_argument("--labels_csv", default="data/train/labels.csv", help="CSV with filename,target columns.")
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS, help="Number of epochs.")
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE, help="Batch size.")
    parser.add_argument("--learning_rate", type=float, default=LEARNING_RATE, help="Learning rate.")
    parser.add_argument(
        "--checkpoint_path",
        default="models/checkpoints/regression_model.pth",
        help="Path to save trained checkpoint (state_dict).",
    )
    cli_args = parser.parse_args()
    main(cli_args)