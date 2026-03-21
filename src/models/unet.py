import segmentation_models_pytorch as smp

def create_unet_model(num_classes):
    # U-Net with a pre-trained ResNet-34 encoder
    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights="imagenet",
        in_channels=3,  # Adjust for number of input bands
        classes=num_classes,
    )
    return model