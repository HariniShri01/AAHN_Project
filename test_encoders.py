import torch
from models.cnn_encoder import CNNEncoder
from models.transformer_encoder import TransformerEncoder

def test_cnn_encoder():
    print("\n--- Testing CNN Encoder ---")
    batch_size = 2
    in_channels = 1
    h, w = 128, 128
    
    model = CNNEncoder(in_channels=in_channels)
    x = torch.randn(batch_size, in_channels, h, w)
    
    output = model(x)
    
    # Check output keys
    assert "final" in output, "Missing 'final' in output"
    assert "features" in output, "Missing 'features' in output"
    
    # Check stage shapes
    expected_shapes = [
        (batch_size, 64, 128, 128),
        (batch_size, 128, 64, 64),
        (batch_size, 256, 32, 32),
        (batch_size, 512, 16, 16),
        (batch_size, 512, 8, 8)
    ]
    
    for i, feat in enumerate(output["features"]):
        print(f"Stage {i+1} shape: {feat.shape}")
        assert feat.shape == expected_shapes[i], f"Stage {i+1} shape mismatch: {feat.shape} vs {expected_shapes[i]}"
        
    assert output["final"].shape == (batch_size, 512, 8, 8), f"Final shape mismatch: {output['final'].shape}"
    print("CNN Encoder shape verification PASSED!")

def test_transformer_encoder():
    print("\n--- Testing Transformer Encoder ---")
    batch_size = 2
    in_channels = 3 # e.g., T1, T1Gd, FLAIR
    h, w = 128, 128
    
    model = TransformerEncoder(in_channels=in_channels, embed_dim=512, num_layers=4)
    x = torch.randn(batch_size, in_channels, h, w)
    
    output = model(x)
    
    # Check output keys
    assert "final" in output, "Missing 'final' in output"
    assert "features" in output, "Missing 'features' in output"
    
    # Check intermediate features (one per layer)
    assert len(output["features"]) == 4, f"Expected 4 intermediate features, got {len(output['features'])}"
    
    for i, feat in enumerate(output["features"]):
        print(f"Block {i+1} shape: {feat.shape}")
        assert feat.shape == (batch_size, 512, 8, 8), f"Block {i+1} shape mismatch: {feat.shape}"
        
    assert output["final"].shape == (batch_size, 512, 8, 8), f"Final shape mismatch: {output['final'].shape}"
    print("Transformer Encoder shape verification PASSED!")

if __name__ == "__main__":
    try:
        test_cnn_encoder()
        test_transformer_encoder()
        print("\nAll tests PASSED successfully!")
    except Exception as e:
        print(f"\nTests FAILED: {e}")
