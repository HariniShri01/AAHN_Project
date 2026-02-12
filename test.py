"""
Testing Script for AAHN Model

This script evaluates a trained AAHN model on the test set and reports
the Dice score and other metrics.

Usage:
    python test.py --checkpoint checkpoints/best_model.pth
"""

import torch
import torch.nn as nn
import argparse
import os
from tqdm import tqdm
import numpy as np

from models.aahn_model import AAHNModel
from data.brats_loader import get_dataloaders


def compute_metrics(pred, target, threshold=0.5):
    """
    Compute segmentation metrics.
    
    Args:
        pred: Predicted segmentation (logits) [B, 1, H, W]
        target: Ground truth [B, 1, H, W]
        threshold: Threshold for binarization
        
    Returns:
        Dictionary of metrics
    """
    # Apply sigmoid and threshold
    pred = torch.sigmoid(pred)
    pred = (pred > threshold).float()
    
    # Flatten
    pred_flat = pred.view(-1)
    target_flat = target.view(-1)
    
    # True Positives, False Positives, False Negatives, True Negatives
    tp = (pred_flat * target_flat).sum().item()
    fp = (pred_flat * (1 - target_flat)).sum().item()
    fn = ((1 - pred_flat) * target_flat).sum().item()
    tn = ((1 - pred_flat) * (1 - target_flat)).sum().item()
    
    # Compute metrics
    dice = (2 * tp + 1e-6) / (2 * tp + fp + fn + 1e-6)
    iou = (tp + 1e-6) / (tp + fp + fn + 1e-6)
    precision = (tp + 1e-6) / (tp + fp + 1e-6)
    recall = (tp + 1e-6) / (tp + fn + 1e-6)
    
    return {
        'dice': dice,
        'iou': iou,
        'precision': precision,
        'recall': recall
    }


def test_model(model, dataloader, device):
    """
    Test the model on a dataset.
    
    Args:
        model: AAHN model
        dataloader: Test dataloader
        device: Device to use
        
    Returns:
        Dictionary of average metrics
    """
    model.eval()
    
    all_metrics = {
        'dice': [],
        'iou': [],
        'precision': [],
        'recall': []
    }
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc='Testing')
        for leading, auxiliary, mask in pbar:
            # Move to device
            leading = leading.to(device)
            auxiliary = auxiliary.to(device)
            mask = mask.to(device)
            
            # Forward pass
            output = model(leading, auxiliary)
            
            # Compute metrics
            metrics = compute_metrics(output, mask)
            
            # Accumulate metrics
            for key in all_metrics:
                all_metrics[key].append(metrics[key])
            
            # Update progress bar
            pbar.set_postfix({
                'dice': f'{metrics["dice"]:.4f}',
                'iou': f'{metrics["iou"]:.4f}'
            })
    
    # Compute average metrics
    avg_metrics = {key: np.mean(values) for key, values in all_metrics.items()}
    std_metrics = {key: np.std(values) for key, values in all_metrics.items()}
    
    return avg_metrics, std_metrics


def main(args):
    """
    Main testing function.
    """
    print("=" * 70)
    print("AAHN Model Testing")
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
        print(f"Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
        if 'best_dice' in checkpoint:
            print(f"Best validation Dice: {checkpoint['best_dice']:.4f}")
    else:
        print(f"Error: Checkpoint not found at {args.checkpoint}")
        return
    
    # Load test data
    print(f"\nLoading test data from: {args.data_dir}")
    dataloaders = get_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        img_size=args.img_size
    )
    
    test_loader = dataloaders['test']
    print(f"Test batches: {len(test_loader)}")
    
    # Test the model
    print("\n" + "=" * 70)
    print("Running Evaluation")
    print("=" * 70 + "\n")
    
    avg_metrics, std_metrics = test_model(model, test_loader, device)
    
    # Print results
    print("\n" + "=" * 70)
    print("Test Results")
    print("=" * 70)
    print(f"\nDice Score:      {avg_metrics['dice']:.4f} ± {std_metrics['dice']:.4f}")
    print(f"IoU Score:       {avg_metrics['iou']:.4f} ± {std_metrics['iou']:.4f}")
    print(f"Precision:       {avg_metrics['precision']:.4f} ± {std_metrics['precision']:.4f}")
    print(f"Recall:          {avg_metrics['recall']:.4f} ± {std_metrics['recall']:.4f}")
    print("=" * 70)
    
    # Save results to file
    if args.save_results:
        results_file = os.path.join(os.path.dirname(args.checkpoint), 'test_results.txt')
        with open(results_file, 'w') as f:
            f.write("AAHN Model Test Results\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"Checkpoint: {args.checkpoint}\n")
            f.write(f"Test samples: {len(test_loader.dataset)}\n\n")
            f.write("Metrics:\n")
            f.write(f"  Dice Score:  {avg_metrics['dice']:.4f} ± {std_metrics['dice']:.4f}\n")
            f.write(f"  IoU Score:   {avg_metrics['iou']:.4f} ± {std_metrics['iou']:.4f}\n")
            f.write(f"  Precision:   {avg_metrics['precision']:.4f} ± {std_metrics['precision']:.4f}\n")
            f.write(f"  Recall:      {avg_metrics['recall']:.4f} ± {std_metrics['recall']:.4f}\n")
        print(f"\n✓ Results saved to: {results_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Test AAHN model')
    
    # Model parameters
    parser.add_argument('--checkpoint', type=str, default='checkpoints/best_model.pth',
                        help='Path to model checkpoint')
    
    # Data parameters
    parser.add_argument('--data_dir', type=str, default='data/BraTS',
                        help='Path to BraTS dataset')
    parser.add_argument('--img_size', type=int, default=128,
                        help='Image size')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='Batch size')
    parser.add_argument('--num_workers', type=int, default=0,
                        help='Number of data loading workers')
    
    # Output parameters
    parser.add_argument('--save_results', action='store_true',
                        help='Save results to file')
    
    args = parser.parse_args()
    
    main(args)
