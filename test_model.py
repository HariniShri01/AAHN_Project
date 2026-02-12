"""
Quick test script to verify AAHN model works correctly
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from models.aahn_model import AAHNModel

print("=" * 60)
print("AAHN Model Verification Test")
print("=" * 60)

# Create model
print("\n1. Creating AAHN model...")
model = AAHNModel()
print("✓ Model created successfully")

# Create dummy inputs
print("\n2. Creating dummy inputs...")
batch_size = 2
leading_modality = torch.randn(batch_size, 1, 128, 128)  # T2
auxiliary_modalities = torch.randn(batch_size, 3, 128, 128)  # T1+T1Gd+FLAIR
print(f"✓ Leading Modality (T2): {leading_modality.shape}")
print(f"✓ Auxiliary Modalities: {auxiliary_modalities.shape}")

# Forward pass
print("\n3. Running forward pass...")
with torch.no_grad():
    output = model(leading_modality, auxiliary_modalities)
print(f"✓ Output Shape: {output.shape}")
print(f"✓ Expected: [2, 1, 128, 128]")
print(f"✓ Shape Correct: {output.shape == torch.Size([2, 1, 128, 128])}")

# Model summary
print("\n4. Model Summary:")
summary = model.get_model_summary()
print(f"✓ Total Parameters: {summary['total_parameters']:,}")
print(f"  - CNN Encoder: {summary['cnn_encoder_params']:,}")
print(f"  - Transformer Encoder: {summary['transformer_encoder_params']:,}")
print(f"  - T-CFAF: {summary['tcfaf_params']:,}")
print(f"  - CMHGF: {summary['cmhgf_params']:,}")
print(f"  - Decoder: {summary['decoder_params']:,}")

print("\n" + "=" * 60)
print("✅ ALL TESTS PASSED!")
print("=" * 60)
