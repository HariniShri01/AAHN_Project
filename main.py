import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim

# Project Imports
from data.dataloader_factory import get_dataloaders
from models.aahn_model import AAHNModel
from training.train import train_one_epoch
from training.validate import validate
from training.test import test
from visualization.visualize_predictions import visualize_results, plot_learning_curves
from utils.logger import get_logger
from utils.checkpoint import save_checkpoint, load_checkpoint
from utils.seed import set_seed
from metrics.dice import DiceLoss

def main(args):
    # 1. Setup
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    output_dir = os.path.join(args.output_dir, args.dataset)
    os.makedirs(output_dir, exist_ok=True)
    
    logger = get_logger(output_dir)
    logger.info(f"Starting AAHN Project on {args.dataset}")
    logger.info(f"Device: {device}")
    
    # 2. Data
    # Auxiliary modalities count varies by dataset
    if args.dataset.startswith("brats"):
        in_channels_trans = 3 # T1, T1Gd, FLAIR
    elif args.dataset == "prostate158":
        in_channels_trans = 2 # ADC, DWI
    else:
        in_channels_trans = 2 # Default for others
        
    train_loader, val_loader, test_loader = get_dataloaders(
        dataset_name=args.dataset,
        data_dir=args.data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )
    
    # 3. Model
    model = AAHNModel(
        in_channels_cnn=1,
        in_channels_trans=in_channels_trans,
        n_classes=1
    ).to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    criterion_ce = nn.BCELoss()
    criterion_dice = DiceLoss()
    
    # 4. Training Loop
    best_dice = 0
    train_history = {'loss': [], 'dice': []}
    val_history = {'dice': []}
    
    logger.info("Starting Training...")
    for epoch in range(1, args.epochs + 1):
        train_loss, train_dice = train_one_epoch(
            model, train_loader, optimizer, criterion_ce, criterion_dice, device, logger
        )
        
        val_dice = validate(model, val_loader, device)
        
        train_history['loss'].append(train_loss)
        train_history['dice'].append(train_dice)
        val_history['dice'].append(val_dice)
        
        logger.info(f"Epoch {epoch}/{args.epochs} - Loss: {train_loss:.4f}, Train Dice: {train_dice:.4f}, Val Dice: {val_dice:.4f}")
        
        is_best = val_dice > best_dice
        if is_best:
            best_dice = val_dice
            logger.info(f"New Best Dice: {best_dice:.4f} at epoch {epoch}")
            
        save_checkpoint(model, optimizer, epoch, val_dice, output_dir, is_best=is_best)
    
    # 5. Testing
    logger.info("Evaluating Best Model on Test Set...")
    model, _, _ = load_checkpoint(model, os.path.join(output_dir, 'best_model.pth'), device)
    
    mean_dice, mean_hd95 = test(model, test_loader, device, output_dir)
    logger.info(f"Final Test Results - Dice: {mean_dice:.4f}, HD95: {mean_hd95:.4f}")
    
    # 6. Visualization
    logger.info("Generating Visualizations...")
    # Get a batch for visualization
    vis_batch = next(iter(test_loader))
    model.eval()
    with torch.no_grad():
        vis_out = model(vis_batch["leading"].to(device), vis_batch["auxiliary"].to(device))
        visualize_results(vis_batch, vis_out["segmentation"], os.path.join(output_dir, "visualizations"))
    
    plot_learning_curves(train_history, val_history, output_dir)
    logger.info(f"Done! Results saved in {output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AAHN Training Pipeline")
    parser.add_argument("--dataset", type=str, default="brats2019", choices=["brats2019", "brats2023", "brats2024", "prostate158", "chaos"])
    parser.add_argument("--data_root", type=str, required=True, help="Root path to datasets slice folders")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--output_dir", type=str, default="results")
    parser.add_argument("--num_workers", type=int, default=4)
    
    args = parser.parse_args()
    main(args)
