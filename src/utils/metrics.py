import numpy as np

def mean_iou(preds, targets, num_classes):
    preds = preds.argmax(dim=1)  # Get the predicted class
    iou_list = []
    
    for cls in range(num_classes):
        intersection = ((preds == cls) & (targets == cls)).sum().item()
        union = ((preds == cls) | (targets == cls)).sum().item()
        
        if union == 0:
            iou = float('nan')  # Avoid division by zero
        else:
            iou = intersection / union
        
        iou_list.append(iou)
    
    return np.nanmean(iou_list)  # Return the mean IoU, ignoring NaNs

def rmse(preds, targets):
    return np.sqrt(((preds - targets) ** 2).mean())


def calculate_miou(preds, targets, num_classes=2):
    """Backward-compatible alias used by training scripts."""
    return mean_iou(preds, targets, num_classes=num_classes)


def calculate_rmse(preds, targets):
    """Backward-compatible alias used by training scripts."""
    return rmse(preds, targets)