# AAHN Project - Quick Start Guide

## 🚀 Get Started in 3 Minutes

### Step 1: Install Dependencies (30 seconds)
```bash
cd "d:\Final Project\AAHN_Project"
pip install -r requirements.txt
```

### Step 2: Verify Everything Works (1 minute)
```bash
# Test the model
python test_model.py

# Test the data loader  
python test_dataloader.py
```

Expected output: "✅ ALL TESTS PASSED!"

### Step 3: Quick Demo Training (1-2 minutes)
```bash
# Run a quick 2-epoch demo with dummy data
python train.py --epochs 2 --batch_size 4
```

---

## 📊 Full Workflow

### Training (Real Dataset)
```powershell
python train.py `
    --data_dir data/BraTS `
    --epochs 50 `
    --batch_size 8 `
    --lr 0.001
```

### Testing
```bash
python test.py --checkpoint checkpoints/best_model.pth --save_results
```

### Inference
```bash
python inference.py --checkpoint checkpoints/best_model.pth --patient_idx 0
```

---

## 📁 Key Files to Review

1. **[README.md](file:///d:/Final%20Project/AAHN_Project/README.md)** - Full documentation
2. **[models/aahn_model.py](file:///d:/Final%20Project/AAHN_Project/models/aahn_model.py)** - Main model
3. **[train.py](file:///d:/Final%20Project/AAHN_Project/train.py)** - Training script
4. **[test.py](file:///d:/Final%20Project/AAHN_Project/test.py)** - Testing script

---

## 🎯 Architecture Overview

```
Input (Multi-Modal MRI)
  ├─ T2 (Leading) ──→ CNN Encoder ──┐
  │                                  │
  └─ T1+T1Gd+FLAIR ──→ Transformer ─┤
                                     ↓
                              T-CFAF (Asymmetric Fusion)
                                     ↓
                              CMHGF (Graph Fusion)
                                     ↓
                              Decoder (U-Net)
                                     ↓
                         Segmentation Mask (128x128)
```

---

## 🎓 For Viva

**Key Innovation**: Asymmetric heterogeneous architecture
- Different encoders for different modalities
- Adaptive feature fusion (T-CFAF)
- Graph-based cross-modal fusion (CMHGF)

**Main Advantage**: Better utilizes each modality's characteristics
- CNN preserves spatial details from T2
- Transformer captures global context from auxiliary modalities
- Asymmetric fusion combines both optimally

---

## ✅ Project Status

All components implemented and verified:
- ✅ CNN Encoder
- ✅ Transformer Encoder
- ✅ T-CFAF Module
- ✅ CMHGF Module
- ✅ Decoder
- ✅ Data Loader
- ✅ Training Pipeline
- ✅ Testing Pipeline
- ✅ Inference Pipeline

**Total**: 15 files, ~2000+ lines of clean, documented code

---

## 💡 Quick Tips

1. **No Real Data?** The project generates dummy data automatically
2. **Low Memory?** Reduce batch size: `--batch_size 2`
3. **Quick Test?** Use fewer epochs: `--epochs 2`
4. **GPU Available?** Training will automatically use it

---

