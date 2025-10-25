# train_segmentation.py
import os
import argparse
from pathlib import Path
from tqdm import tqdm
import torch
from torch.utils.data import DataLoader, random_split
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
import numpy as np
import random

from model_utils import UltrasoundSegDataset, get_smp_unet, DiceBCELoss, dice_coeff

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def train_one_epoch(model, loader, optimizer, device, scaler, criterion):
    model.train()
    running_loss = 0.0
    running_dice = 0.0
    for imgs, masks in tqdm(loader, desc='train'):
        imgs, masks = imgs.to(device), masks.to(device)
        optimizer.zero_grad()
        with autocast():
            outputs = model(imgs)
            loss = criterion(outputs, masks)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        running_loss += loss.item() * imgs.size(0)
        preds = (torch.sigmoid(outputs) > 0.5).float()
        running_dice += dice_coeff(preds, masks).item() * imgs.size(0)
    n = len(loader.dataset)
    return running_loss / n, running_dice / n

def validate_one_epoch(model, loader, device, criterion):
    model.eval()
    running_loss = 0.0
    running_dice = 0.0
    with torch.no_grad():
        for imgs, masks in tqdm(loader, desc='val'):
            imgs, masks = imgs.to(device), masks.to(device)
            outputs = model(imgs)
            loss = criterion(outputs, masks)
            running_loss += loss.item() * imgs.size(0)
            preds = (torch.sigmoid(outputs) > 0.5).float()
            running_dice += dice_coeff(preds, masks).item() * imgs.size(0)
    n = len(loader.dataset)
    return running_loss / n, running_dice / n

def main(args):
    set_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("Using device:", device)

    # Dataset
    transforms_train = None
    transforms_val = None
    # Use albumentations heavy augmentations for training
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    transforms_train = A.Compose([
        A.Resize(args.img_size, args.img_size),
        A.RandomRotate90(),
        A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=15, p=0.5),
        A.RandomBrightnessContrast(p=0.3),
        A.GaussNoise(p=0.2),
        A.Normalize(mean=0.485, std=0.229),
        ToTensorV2(),
    ])
    transforms_val = A.Compose([
        A.Resize(args.img_size, args.img_size),
        A.Normalize(mean=0.485, std=0.229),
        ToTensorV2(),
    ])

    ds = UltrasoundSegDataset(args.images_dir, args.masks_dir, image_size=(args.img_size, args.img_size), transforms=transforms_train)
    n = len(ds)
    val_count = int(n * args.val_split)
    train_count = n - val_count
    train_ds, val_ds = random_split(ds, [train_count, val_count], generator=torch.Generator().manual_seed(42))

    # Replace val transforms on val_ds
    val_ds.dataset.transforms = transforms_val

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    model = get_smp_unet(encoder_name=args.encoder, encoder_weights='imagenet', classes=1)
    model.to(device)

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3, verbose=True)
    criterion = DiceBCELoss(alpha=0.5)
    scaler = GradScaler()

    best_val_loss = 1e9
    patience = args.patience
    wait = 0

    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        train_loss, train_dice = train_one_epoch(model, train_loader, optimizer, device, scaler, criterion)
        val_loss, val_dice = validate_one_epoch(model, val_loader, device, criterion)
        print(f"Train loss: {train_loss:.4f} | Train dice: {train_dice:.4f}")
        print(f"Val   loss: {val_loss:.4f} | Val   dice: {val_dice:.4f}")

        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            wait = 0
            save_path = os.path.join(args.checkpoint_dir, f'best_model_epoch{epoch+1}.pth')
            torch.save(model.state_dict(), save_path)
            print(f"Saved best model: {save_path}")
        else:
            wait += 1
            if wait >= patience:
                print("Early stopping")
                break

    print("Training finished. Best val loss:", best_val_loss)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--images_dir', type=str, required=True)
    parser.add_argument('--masks_dir', type=str, required=True)
    parser.add_argument('--checkpoint_dir', type=str, default='./checkpoints')
    parser.add_argument('--img_size', type=int, default=256)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--val_split', type=float, default=0.15)
    parser.add_argument('--encoder', type=str, default='efficientnet-b0')
    parser.add_argument('--patience', type=int, default=6)
    args = parser.parse_args()
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    main(args)
