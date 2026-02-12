import torch
from models.tcfaf import TCFAF
from models.cmhgf import CMHGF

def test_tcfaf():
    print("\n--- Testing T-CFAF Module ---")
    batch_size = 2
    channels = 512
    res = 8
    
    cnn_in = torch.randn(batch_size, channels, res, res)
    trans_in = torch.randn(batch_size, channels, res, res)
    
    # 1. Full Module Test
    model = TCFAF(channels=channels, use_ca=True, use_cma=True)
    out = model(cnn_in, trans_in)
    print(f"Full T-CFAF output shape: {out.shape}")
    assert out.shape == (batch_size, channels, res, res)
    
    # 2. Ablation: CA only
    model_ca = TCFAF(channels=channels, use_ca=True, use_cma=False)
    out_ca = model_ca(cnn_in, trans_in)
    assert out_ca.shape == (batch_size, channels, res, res)
    print("T-CFAF (CA only) verification PASSED!")
    
    # 3. Ablation: CMA only
    model_cma = TCFAF(channels=channels, use_ca=False, use_cma=True)
    out_cma = model_cma(cnn_in, trans_in)
    assert out_cma.shape == (batch_size, channels, res, res)
    print("T-CFAF (CMA only) verification PASSED!")
    
    print("T-CFAF verification PASSED!")

def test_cmhgf():
    print("\n--- Testing CMHGF Module ---")
    batch_size = 2
    channels = 512
    res = 8
    
    cnn_in = torch.randn(batch_size, channels, res, res)
    trans_in = torch.randn(batch_size, channels, res, res)
    
    # 1. Full Module Test
    model = CMHGF(channels=channels, use_graph=True)
    out_dict = model(cnn_in, trans_in)
    
    assert "fused" in out_dict
    assert "cnn_graph" in out_dict
    assert "trans_graph" in out_dict
    
    print(f"Fused output shape: {out_dict['fused'].shape}")
    assert out_dict["fused"].shape == (batch_size, channels, res, res)
    assert out_dict["cnn_graph"].shape == (batch_size, channels, res, res)
    
    # 2. Ablation: No Graph
    model_no_graph = CMHGF(channels=channels, use_graph=False)
    out_no_graph = model_no_graph(cnn_in, trans_in)
    assert out_no_graph["fused"].shape == (batch_size, channels, res, res)
    print("CMHGF (No Graph) verification PASSED!")
    
    print("CMHGF verification PASSED!")

if __name__ == "__main__":
    try:
        test_tcfaf()
        test_cmhgf()
        print("\nAll fusion tests PASSED successfully!")
    except Exception as e:
        print(f"\nFusion tests FAILED: {e}")
