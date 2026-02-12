"""
Test script for BraTS data loader
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from data.brats_loader import BraTSDataset, get_dataloaders

print("=" * 60)
print("BraTS Data Loader Verification Test")
print("=" * 60)

# Test dataset
print("\n1. Creating dataset...")
dataset = BraTSDataset('data/BraTS', split='train', img_size=128)
print(f"✓ Dataset created with {len(dataset)} samples")

# Get a sample
print("\n2. Loading a sample...")
leading, auxiliary, mask = dataset[0]
print(f"✓ Leading Modality (T2): {leading.shape}")
print(f"✓ Auxiliary Modalities: {auxiliary.shape}")
print(f"✓ Mask: {mask.shape}")
print(f"✓ Leading range: [{leading.min():.3f}, {leading.max():.3f}]")
print(f"✓ Auxiliary range: [{auxiliary.min():.3f}, {auxiliary.max():.3f}]")
print(f"✓ Mask range: [{mask.min():.3f}, {mask.max():.3f}]")

# Test dataloader
print("\n3. Creating dataloaders...")
dataloaders = get_dataloaders('data/BraTS', batch_size=4)
print(f"✓ Train batches: {len(dataloaders['train'])}")
print(f"✓ Val batches: {len(dataloaders['val'])}")
print(f"✓ Test batches: {len(dataloaders['test'])}")

# Get a batch
print("\n4. Loading a batch...")
leading_batch, auxiliary_batch, mask_batch = next(iter(dataloaders['train']))
print(f"✓ Batch - Leading: {leading_batch.shape}")
print(f"✓ Batch - Auxiliary: {auxiliary_batch.shape}")
print(f"✓ Batch - Mask: {mask_batch.shape}")

print("\n" + "=" * 60)
print("✅ ALL DATA LOADER TESTS PASSED!")
print("=" * 60)
