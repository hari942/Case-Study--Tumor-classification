# model_utils.py
import os
import numpy as np
from PIL import Image
from pathlib import Path
from typing import Tuple, List
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import segmentation_models_pytorch as smp

# -----------------------
# Dataset
# -----------------------
class UltrasoundSegDataset(Dataset):
    """
    Expects:
     - images_dir: contains image files (jpg/png)
     - masks_dir: contains single-channel masks (0 background, 255 foreground or 0/1)
    Supports Albumentations transforms.
    """
    def __init__(self, images_dir: str, masks_dir: str, image_size=(256,256), transforms=None):
        self.images = sorted([str(p) for p in Path(images_dir).glob('*') if p.suffix.lower() in {'.jpg','.jpeg','.png'}])
        self.masks  = sorted([str(p) for p in Path(masks_dir).glob('*') if p.suffix.lower() in {'.jpg','.jpeg','.png','.png'}])
        self.image_size = image_size
        self.transforms = transforms or A.Compose([
            A.Resize(image_size[0], image_size[1]),
            A.Normalize(mean=0.485, std=0.229),
            ToTensorV2()
        ])
        assert len(self.images)>0, f"No images found in {images_dir}"

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        # try to match mask by filename; fallback to same index if counts equal
        if idx < len(self.masks):
            mask_path = self.masks[idx]
        else:
            mask_path = None

        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if mask_path:
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            # convert mask to 0/1
            mask = (mask > 127).astype('uint8')
        else:
            # empty mask (if none)
            mask = np.zeros((img.shape[0], img.shape[1]), dtype=np.uint8)

        augmented = self.transforms(image=img, mask=mask)
        image = augmented['image']
        mask  = augmented['mask'].unsqueeze(0).float()  # 1xHxW, float
        return image, mask

# -----------------------
# Losses and Metrics
# -----------------------
import torch.nn as nn
def dice_coeff(pred, target, eps=1e-7):
    pred = pred.contiguous().view(pred.shape[0], -1)
    target = target.contiguous().view(target.shape[0], -1)
    inter = (pred * target).sum(dim=1)
    union = pred.sum(dim=1) + target.sum(dim=1)
    dice = (2.0 * inter + eps) / (union + eps)
    return dice.mean()

class DiceLoss(nn.Module):
    def __init__(self, eps=1e-7):
        super().__init__()
        self.eps = eps
    def forward(self, y_pred, y_true):
        y_pred = torch.sigmoid(y_pred)
        y_pred = y_pred.contiguous().view(y_pred.shape[0], -1)
        y_true = y_true.contiguous().view(y_true.shape[0], -1)
        inter = (y_pred * y_true).sum(dim=1)
        union = y_pred.sum(dim=1) + y_true.sum(dim=1)
        loss = 1 - ((2*inter + self.eps) / (union + self.eps))
        return loss.mean()

class DiceBCELoss(nn.Module):
    def __init__(self, alpha=0.5):
        super().__init__()
        self.alpha = alpha
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()
    def forward(self, y_pred, y_true):
        return self.alpha * self.bce(y_pred, y_true) + (1 - self.alpha) * self.dice(y_pred, y_true)

# -----------------------
# Model loader
# -----------------------
def get_smp_unet(encoder_name='efficientnet-b0', encoder_weights='imagenet', in_channels=3, classes=1):
    """
    Returns a UNet model from segmentation_models_pytorch with chosen encoder.
    EfficientNet encoders are a strong default for medical imaging.
    """
    model = smp.Unet(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=classes,
        activation=None,  # produce logits
    )
    return model

# -----------------------
# Utility helpers
# -----------------------
def load_checkpoint(model, checkpoint_path, device='cpu'):
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model

def preprocess_for_model(image: np.ndarray, size=(256,256)):
    """
    image: RGB uint8
    returns torch tensor 1x3xHxW normalized
    """
    aug = A.Compose([A.Resize(size[0], size[1]), A.Normalize(mean=0.485, std=0.229), ToTensorV2()])
    out = aug(image=image)
    return out['image'].unsqueeze(0)  # 1x3xHxW

def postprocess_mask(mask_tensor, threshold=0.5):
    mask = torch.sigmoid(mask_tensor)
    mask = (mask > threshold).float()
    return mask.cpu().numpy()[0,0,:,:]  # HxW numpy

