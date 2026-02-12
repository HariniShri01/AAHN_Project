"""
Inference Script for AAHN Model

This script performs inference on a single patient scan and saves the
predicted segmentation mask as an image.

Usage:
    python inference.py --checkpoint checkpoints/best_model.pth --patient_id 001
"""

import torch
import argparse
import os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

from models.aahn_model import AAHNModel
from data.brats_loader import BraTSDataset


def visualize_prediction(leading, auxiliary, mask, prediction, save_path):
    """
    Visualize the prediction alongside input and ground truth.
    
    Args:
        leading: Leading modality (T2) [1, H, W]
        auxiliary: Auxiliary modalities [3, H, W]
        mask: Ground truth mask [1, H, W]
        prediction: Predicted mask [1, H, W]
        save_path: Path to save the visualization
    """
    # Convert to numpy
    leading_np = leading.squeeze().cpu().numpy()
    t1_np = auxiliary[0].cpu().numpy()
    t1ce_np = auxiliary[1].cpu().numpy()
    flair_np = auxiliary[2].cpu().numpy()
    mask_np = mask.squeeze().cpu().numpy()
    pred_np = prediction.squeeze().cpu().numpy()
    
    # Create figure
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Plot modalities
    axes[0, 0].imshow(leading_np, cmap='gray')
    axes[0, 0].set_title('T2 (Leading)', fontsize=12, fontweight='bold')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(t1_np, cmap='gray')
    axes[0, 1].set_title('T1', fontsize=12, fontweight='bold')
    axes[0, 1].axis('off')
    
    axes[0, 2].imshow(t1ce_np, cmap='gray')
    axes[0, 2].set_title('T1Gd', fontsize=12, fontweight='bold')
    axes[0, 2].axis('off')
    
    axes[1, 0].imshow(flair_np, cmap='gray')
    axes[1, 0].set_title('FLAIR', fontsize=12, fontweight='bold')
    axes[1, 0].axis('off')
    
    # Plot ground truth and prediction
    axes[1, 1].imshow(mask_np, cmap='hot')
    axes[1, 1].set_title('Ground Truth', fontsize=12, fontweight='bold')
    axes[1, 1].axis('off')
    
    axes[1, 2].imshow(pred_np, cmap='hot')
    axes[1, 2].set_title('Prediction', fontsize=12, fontweight='bold')
    axes[1, 2].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ Visualization saved to: {save_path}")
    plt.close()


def save_prediction_mask(prediction, save_path):
    """
    Save the prediction mask as a PNG image.
    
    Args:
        prediction: Predicted mask [1, H, W]
        save_path: Path to save the mask
    """
    pred_np = prediction.squeeze().cpu().numpy()
    pred_np = (pred_np * 255).astype(np.uint8)
    
    img = Image.fromarray(pred_np, mode='L')
    img.save(save_path)
    print(f"✓ Prediction mask saved to: {save_path}")


def compute_dice(pred, target):
    """
    Compute Dice score.
    
    Args:
        pred: Predicted mask [1, H, W]
        target: Ground truth mask [1, H, W]
        
    Returns:
        Dice score
    """
    pred_flat = pred.view(-1)
    target_flat = target.view(-1)
    
    intersection = (pred_flat * target_flat).sum()
    dice = (2. * intersection + 1e-6) / (pred_flat.sum() + target_flat.sum() + 1e-6)
    
    return dice.item()


def main(args):
    """
    Main inference function.
    """
    print("=" * 70)
    print("AAHN Model Inference")
    print("=" * 70)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")
    
    # Load model
    print(f"\nLoading model from: {args.checkpoint}")
    model = AAHNModel().to(device)
    
    if os.path.exists(args.checkpoint):
        checkpoint = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"✓ Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
    else:
        print(f"Error: Checkpoint not found at {args.checkpoint}")
        return
    
    model.eval()
    
    # Load dataset
    print(f"\nLoading patient data from: {args.data_dir}")
    dataset = BraTSDataset(args.data_dir, split=args.split, img_size=args.img_size)
    
    # Get patient sample
    if args.patient_idx >= len(dataset):
        print(f"Error: Patient index {args.patient_idx} out of range (dataset size: {len(dataset)})")
        return
    
    leading, auxiliary, mask = dataset[args.patient_idx]
    print(f"✓ Loaded patient index: {args.patient_idx}")
    
    # Add batch dimension
    leading = leading.unsqueeze(0).to(device)
    auxiliary = auxiliary.unsqueeze(0).to(device)
    mask = mask.unsqueeze(0).to(device)
    
    # Inference
    print("\nRunning inference...")
    with torch.no_grad():
        output = model(leading, auxiliary)
    
    # Apply sigmoid and threshold
    prediction = torch.sigmoid(output)
    prediction_binary = (prediction > args.threshold).float()
    
    # Compute Dice score
    dice = compute_dice(prediction_binary, mask)
    print(f"✓ Inference complete")
    print(f"  Dice Score: {dice:.4f}")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Save prediction mask
    mask_path = os.path.join(args.output_dir, f'prediction_patient_{args.patient_idx:03d}.png')
    save_prediction_mask(prediction_binary, mask_path)
    
    # Create visualization
    viz_path = os.path.join(args.output_dir, f'visualization_patient_{args.patient_idx:03d}.png')
    visualize_prediction(
        leading.squeeze(0),
        auxiliary.squeeze(0),
        mask.squeeze(0),
        prediction_binary.squeeze(0),
        viz_path
    )
    
    print("\n" + "=" * 70)
    print("Inference Complete!")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Run inference with AAHN model')
    
    # Model parameters
    parser.add_argument('--checkpoint', type=str, default='checkpoints/best_model.pth',
                        help='Path to model checkpoint')
    
    # Data parameters
    parser.add_argument('--data_dir', type=str, default='data/BraTS',
                        help='Path to BraTS dataset')
    parser.add_argument('--split', type=str, default='test', choices=['train', 'val', 'test'],
                        help='Dataset split to use')
    parser.add_argument('--patient_idx', type=int, default=0,
                        help='Index of patient to run inference on')
    parser.add_argument('--img_size', type=int, default=128,
                        help='Image size')
    
    # Inference parameters
    parser.add_argument('--threshold', type=float, default=0.5,
                        help='Threshold for binary segmentation')
    
    # Output parameters
    parser.add_argument('--output_dir', type=str, default='output',
                        help='Directory to save output')
    
    args = parser.parse_args()
    
    main(args)
