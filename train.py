"""
Training Script for AAHN Model

This script handles the complete training pipeline including:
- Data loading
- Model initialization
- Loss computation (Dice + Cross Entropy)
- Optimization
- Validation
- Model checkpointing

Usage:
    python train.py --epochs 50 --batch_size 8 --lr 0.001
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import argparse
import os
from tqdm import tqdm
import time

from models.aahn_model import AAHNModel
from data.brats_loader import get_dataloaders


class DiceLoss(nn.Module):
    """
    Dice Loss for segmentation tasks.
    
    Dice coefficient: 2 * |X ∩ Y| / (|X| + |Y|)
    Dice loss: 1 - Dice coefficient
    """
    def __init__(self, smooth=1e-6):
        super(DiceLoss, self).__init__()
        self.smooth = smooth
    
    def forward(self, pred, target):
        """
        Compute Dice loss.
        
        Args:
            pred: Predicted segmentation [B, 1, H, W]
            target: Ground truth [B, 1, H, W]
            
        Returns:
            Dice loss (scalar)
        """
        # Apply sigmoid to predictions
        pred = torch.sigmoid(pred)
        
        # Flatten tensors
        pred_flat = pred.view(-1)
        target_flat = target.view(-1)
        
        # Compute intersection and union
        intersection = (pred_flat * target_flat).sum()
        
        # Dice coefficient
        dice = (2. * intersection + self.smooth) / (pred_flat.sum() + target_flat.sum() + self.smooth)
        
        # Dice loss
        return 1 - dice


class CombinedLoss(nn.Module):
    """
    Combined Dice + Binary Cross Entropy Loss.
    
    Args:
        dice_weight: Weight for Dice loss
        bce_weight: Weight for BCE loss
    """
    def __init__(self, dice_weight=0.5, bce_weight=0.5):
        super(CombinedLoss, self).__init__()
        self.dice_loss = DiceLoss()
        self.bce_loss = nn.BCEWithLogitsLoss()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
    
    def forward(self, pred, target):
        """
        Compute combined loss.
        
        Args:
            pred: Predicted segmentation (logits) [B, 1, H, W]
            target: Ground truth [B, 1, H, W]
            
        Returns:
            Combined loss (scalar)
        """
        dice = self.dice_loss(pred, target)
        bce = self.bce_loss(pred, target)
        
        return self.dice_weight * dice + self.bce_weight * bce


def compute_dice_score(pred, target, threshold=0.5):
    """
    Compute Dice score for evaluation.
    
    Args:
        pred: Predicted segmentation (logits) [B, 1, H, W]
        target: Ground truth [B, 1, H, W]
        threshold: Threshold for binarization
        
    Returns:
        Dice score (scalar)
    """
    # Apply sigmoid and threshold
    pred = torch.sigmoid(pred)
    pred = (pred > threshold).float()
    
    # Flatten
    pred_flat = pred.view(-1)
    target_flat = target.view(-1)
    
    # Compute Dice
    intersection = (pred_flat * target_flat).sum()
    dice = (2. * intersection + 1e-6) / (pred_flat.sum() + target_flat.sum() + 1e-6)
    
    return dice.item()


def train_epoch(model, dataloader, criterion, optimizer, device):
    """
    Train for one epoch.
    
    Args:
        model: AAHN model
        dataloader: Training dataloader
        criterion: Loss function
        optimizer: Optimizer
        device: Device to use
        
    Returns:
        Average loss and Dice score for the epoch
    """
    model.train()
    total_loss = 0
    total_dice = 0
    num_batches = 0
    
    pbar = tqdm(dataloader, desc='Training')
    for leading, auxiliary, mask in pbar:
        # Move to device
        leading = leading.to(device)
        auxiliary = auxiliary.to(device)
        mask = mask.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        output = model(leading, auxiliary)
        
        # Compute loss
        loss = criterion(output, mask)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Compute metrics
        dice = compute_dice_score(output, mask)
        
        total_loss += loss.item()
        total_dice += dice
        num_batches += 1
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'dice': f'{dice:.4f}'
        })
    
    avg_loss = total_loss / num_batches
    avg_dice = total_dice / num_batches
    
    return avg_loss, avg_dice


def validate(model, dataloader, criterion, device):
    """
    Validate the model.
    
    Args:
        model: AAHN model
        dataloader: Validation dataloader
        criterion: Loss function
        device: Device to use
        
    Returns:
        Average loss and Dice score
    """
    model.eval()
    total_loss = 0
    total_dice = 0
    num_batches = 0
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc='Validation')
        for leading, auxiliary, mask in pbar:
            # Move to device
            leading = leading.to(device)
            auxiliary = auxiliary.to(device)
            mask = mask.to(device)
            
            # Forward pass
            output = model(leading, auxiliary)
            
            # Compute loss and metrics
            loss = criterion(output, mask)
            dice = compute_dice_score(output, mask)
            
            total_loss += loss.item()
            total_dice += dice
            num_batches += 1
            
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'dice': f'{dice:.4f}'
            })
    
    avg_loss = total_loss / num_batches
    avg_dice = total_dice / num_batches
    
    return avg_loss, avg_dice


def main(args):
    """
    Main training function.
    """
    print("=" * 70)
    print("AAHN Model Training")
    print("=" * 70)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")
    
    # Create dataloaders
    print(f"\nLoading data from: {args.data_dir}")
    dataloaders = get_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        img_size=args.img_size
    )
    
    print(f"Train batches: {len(dataloaders['train'])}")
    print(f"Val batches: {len(dataloaders['val'])}")
    
    # Create model
    print("\nInitializing AAHN model...")
    model = AAHNModel().to(device)
    
    # Print model summary
    summary = model.get_model_summary()
    print(f"Total parameters: {summary['total_parameters']:,}")
    
    # Loss function
    criterion = CombinedLoss(dice_weight=0.5, bce_weight=0.5)
    
    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=5
    )
    
    # Training loop
    best_dice = 0.0
    
    print("\n" + "=" * 70)
    print("Starting Training")
    print("=" * 70)
    
    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        print("-" * 70)
        
        # Train
        train_loss, train_dice = train_epoch(
            model, dataloaders['train'], criterion, optimizer, device
        )
        
        # Validate
        val_loss, val_dice = validate(
            model, dataloaders['val'], criterion, device
        )
        
        # Update learning rate
        scheduler.step(val_dice)
        
        # Print epoch summary
        print(f"\nEpoch {epoch} Summary:")
        print(f"  Train Loss: {train_loss:.4f} | Train Dice: {train_dice:.4f}")
        print(f"  Val Loss:   {val_loss:.4f} | Val Dice:   {val_dice:.4f}")
        
        # Save best model
        if val_dice > best_dice:
            best_dice = val_dice
            os.makedirs(args.save_dir, exist_ok=True)
            save_path = os.path.join(args.save_dir, 'best_model.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_dice': best_dice,
            }, save_path)
            print(f"  ✓ Saved best model (Dice: {best_dice:.4f})")
        
        # Save checkpoint
        if epoch % args.save_freq == 0:
            checkpoint_path = os.path.join(args.save_dir, f'checkpoint_epoch_{epoch}.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_dice': train_dice,
                'val_dice': val_dice,
            }, checkpoint_path)
            print(f"  ✓ Saved checkpoint")
    
    print("\n" + "=" * 70)
    print(f"Training Complete! Best Validation Dice: {best_dice:.4f}")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train AAHN model')
    
    # Data parameters
    parser.add_argument('--data_dir', type=str, default='data/BraTS',
                        help='Path to BraTS dataset')
    parser.add_argument('--img_size', type=int, default=128,
                        help='Image size')
    
    # Training parameters
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='Learning rate')
    parser.add_argument('--num_workers', type=int, default=0,
                        help='Number of data loading workers')
    
    # Saving parameters
    parser.add_argument('--save_dir', type=str, default='checkpoints',
                        help='Directory to save checkpoints')
    parser.add_argument('--save_freq', type=int, default=10,
                        help='Save checkpoint every N epochs')
    
    args = parser.parse_args()
    
    main(args)
