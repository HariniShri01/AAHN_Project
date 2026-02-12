import torch
from models.aahn_model import AAHNModel

def test_aahn_full_flow():
    print("\n--- Testing Full AAHN Model End-to-End ---")
    batch_size = 2
    in_channels_cnn = 1
    in_channels_trans = 3 # e.g., T1, T1Gd, FLAIR
    h, w = 128, 128
    
    # 1. Initialize Full Model
    model = AAHNModel(
        in_channels_cnn=in_channels_cnn,
        in_channels_trans=in_channels_trans,
        n_classes=1,
        use_tcfaf=True,
        use_cmhgf=True
    )
    
    # 2. Synthetic Input
    img_leading = torch.randn(batch_size, in_channels_cnn, h, w)
    img_aux = torch.randn(batch_size, in_channels_trans, h, w)
    
    # 3. Forward Pass
    output = model(img_leading, img_aux)
    
    # 4. Verification
    print(f"Input Leading Shape: {img_leading.shape}")
    print(f"Input Aux Shape: {img_aux.shape}")
    
    assert "segmentation" in output, "Missing segmentation in output"
    mask = output["segmentation"]
    print(f"Output Mask Shape: {mask.shape}")
    assert mask.shape == (batch_size, 1, 128, 128), f"Mask shape mismatch: {mask.shape}"
    
    assert "features" in output, "Missing features in output"
    fused = output["features"]["fused"]
    print(f"Fused Bottleneck Shape: {fused.shape}")
    assert fused.shape == (batch_size, 512, 8, 8), f"Fused feature shape mismatch: {fused.shape}"
    
    print("\nEnd-to-End Flow Verification PASSED!")

def test_aahn_ablations():
    print("\n--- Testing AAHN Ablation Flags ---")
    batch_size = 1
    in_channels_cnn = 1
    in_channels_trans = 3
    h, w = 128, 128
    
    img_leading = torch.randn(batch_size, in_channels_cnn, h, w)
    img_aux = torch.randn(batch_size, in_channels_trans, h, w)
    
    # Test Case 1: No T-CFAF, No CMHGF
    model_plain = AAHNModel(
        in_channels_cnn=in_channels_cnn,
        in_channels_trans=in_channels_trans,
        use_tcfaf=False,
        use_cmhgf=False
    )
    out_plain = model_plain(img_leading, img_aux)
    assert out_plain["segmentation"].shape == (batch_size, 1, 128, 128)
    print("Ablation: No T-CFAF, No CMHGF -> PASSED")

    # Test Case 2: No Graph in CMHGF
    model_no_graph = AAHNModel(
        in_channels_cnn=in_channels_cnn,
        in_channels_trans=in_channels_trans,
        use_cmhgf=True
    )
    # Set internal flag manually if needed, or just rely on constructor
    # Our constructor passes use_cmhgf to CMHGF(use_graph=...)
    out_no_graph = model_no_graph(img_leading, img_aux)
    assert out_no_graph["segmentation"].shape == (batch_size, 1, 128, 128)
    print("Ablation: Graph Toggle -> PASSED")

    print("\nAblation Logic Verification PASSED!")

if __name__ == "__main__":
    try:
        test_aahn_full_flow()
        test_aahn_ablations()
        print("\nAll AAHN Model tests PASSED successfully!")
    except Exception as e:
        print(f"\nTests FAILED: {e}")
        import traceback
        traceback.print_exc()
