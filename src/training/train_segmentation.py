import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import segmentation_models_pytorch as smp
from src.data.dataset import SegmentationDataset
from src.utils.metrics import mean_iou
from tqdm import tqdm
import argparse
import os

# Hyperparameters
LEARNING_RATE = 1e-4
BATCH_SIZE = 16
NUM_EPOCHS = 50
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def train_segmentation_model(train_image_dir, train_mask_dir, epochs, batch_size, learning_rate, checkpoint_path):
    # Create dataset and dataloader
    dataset = SegmentationDataset(image_dir=train_image_dir, mask_dir=train_mask_dir)
    train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # Initialize U-Net model
    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights="imagenet",
        in_channels=3,
        classes=1,
    ).to(DEVICE)

    # Define loss function and optimizer
    loss_fn = smp.losses.DiceLoss(mode="binary", from_logits=True)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Training loop
    for epoch in range(epochs):
        model.train()
        loop = tqdm(train_loader, leave=True)
        last_predictions = None
        last_targets = None
        for batch_idx, (data, targets) in enumerate(loop):
            data = data.to(DEVICE)
            targets = targets.to(DEVICE)

            # Forward pass
            predictions = model(data)
            loss = loss_fn(predictions, targets)
            last_predictions = predictions.detach()
            last_targets = targets.detach()

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Update progress bar
            loop.set_postfix(loss=loss.item())

        # Calculate and print mIoU for the epoch
        if last_predictions is not None and last_targets is not None:
            bin_preds = torch.cat(
                [(-last_predictions), last_predictions], dim=1
            )  # Convert logits to 2-class logits for metric helper
            target_labels = last_targets.squeeze(1).long()
            miou = mean_iou(bin_preds, target_labels, num_classes=2)
            print(f"Epoch [{epoch + 1}/{epochs}], mIoU: {miou:.4f}")

    checkpoint_dir = os.path.dirname(checkpoint_path)
    if checkpoint_dir:
        os.makedirs(checkpoint_dir, exist_ok=True)
    torch.save(model.state_dict(), checkpoint_path)
    print(f"Saved segmentation checkpoint to {checkpoint_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train segmentation model (U-Net).")
    parser.add_argument("--train_image_dir", default="data/raw/images", help="Path to training images.")
    parser.add_argument("--train_mask_dir", default="data/raw/masks", help="Path to training masks.")
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS, help="Number of epochs.")
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE, help="Batch size.")
    parser.add_argument("--learning_rate", type=float, default=LEARNING_RATE, help="Learning rate.")
    parser.add_argument(
        "--checkpoint_path",
        default="models/checkpoints/unet_model.pth",
        help="Path to save trained checkpoint (state_dict).",
    )
    args = parser.parse_args()

    train_segmentation_model(
        train_image_dir=args.train_image_dir,
        train_mask_dir=args.train_mask_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        checkpoint_path=args.checkpoint_path,
    )