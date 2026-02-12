# AAHN: Asymmetric Adaptive Heterogeneous Network for Multi-Modality Medical Image Segmentation

## 🎯 Project Overview

This project implements the **Asymmetric Adaptive Heterogeneous Network (AAHN)**, a state-of-the-art (SOTA) architecture for multi-modal medical image segmentation. Designed for high accuracy in segmenting complex tissues like brain tumors (BraTS) or prostate lesions (Prostate158), AAHN leverages heterogeneous encoders to handle different modality types effectively.

### 🌟 Key Innovations

✅ **Asymmetric Encoders**
- **CNN Branch**: Processes the leading modality (e.g., T2) to preserve fine spatial details and local patterns.
- **Transformer Branch**: Processes auxiliary modalities (e.g., T1, FLAIR) using self-attention to capture global context and long-range dependencies.

✅ **Advanced Fusion Modules**
- **T-CFAF**: Transformer-CNN Feature Alignment & Fusion. One-way feature bridging that enhances CNN features with global guidance.
- **CMHGF**: Cross-Modality Heterogeneous Graph Fusion. Uses graph reasoning in semantic space to resolve modality heterogeneity.

✅ **Integrated Research Pipeline**
- **SOTA Benchmarking**: Automated comparison against 10 modern models (nnUNet, TransUNet, etc.).
- **Ablation Study Engine**: quantitative and qualitative evaluation of individual AAHN components.

---

## 🏗️ Project Structure

```text
AAHN_Project/
├── main.py                   # Unified Entry Point (Train/Val/Test)
├── data/                     # Data Loaders & Preprocessing
│   ├── dataloader_factory.py # Intelligent loader creator
│   ├── brats2019_dataset.py  # Specific BraTS implementations
│   └── ...
├── models/                   # Asymmetric Architecture
│   ├── cnn_encoder.py        # Residual-based local feature extractor
│   ├── transformer_encoder.py # ViT-based global context extractor
│   ├── tcfaf.py              # Feature alignment module
│   ├── cmhgf.py              # Cross-modal graph fusion
│   └── aahn_model.py         # Complete Integrated Model
├── training/                 # Pipeline Logic
│   ├── train.py              # Training epoch logic
│   ├── validate.py           # Validation logic
│   └── test.py               # HD95 & Dice testing
├── sota_comparison/          # Benchmark Suite
│   └── run_sota_comparison.py # Runner for SOTA reports
├── ablation_study/           # Research Validation
│   └── run_ablation.py       # Runner for Ablation study
└── visualization/            # Reporting Tools
    └── visualize_predictions.py # Side-by-side segmentation plots
```

---

## 📦 Installation & Setup

### Requirements
- Python 3.9+
- PyTorch 1.10+
- CUDA Compatible GPU (Recommended)
- `pip install -r requirements.txt`

---

## 🚀 Usage Instructions

### 1. Data Preprocessing
Before training, ensure your medical data (.nii.gz) is preprocessed into 2D slices:
```bash
python compress_data.py
python data/preprocessing/slice_extraction.py `
>>   --input_dir E:/MICCAI_BraTS_2019_Data_Training `
>>   --output_dir data/BraTS `
>>   --img_size 128
```

> [!TIP]
> **No Real Data?** Use our mock generator to create a synthetic dataset for verification:
> ```bash
> python data/create_mock_data.py --out_dir data/processed
> ```

### 2. Training the AAHN Model
The `main.py` is the unified entry point. It handles training, automatic validation, best-model checkpointing, and final testing.

```bash
python main.py --dataset brats2019 --data_root data/processed --epochs 50 --batch_size 8 --lr 1e-4
```

### 3. SOTA Comparison
Compare AAHN performance with 10 SOTA methods (reported vs. calculated):
```bash
python sota_comparison/run_sota_comparison.py --results_root results --output_root reports
```
*Outputs: Academic comparison tables (CSV/MD/LaTeX) and boxplots for Dice/HD95.*

### 4. Ablation Study
Evaluate the impact of T-CFAF and CMHGF modules:
```bash
python ablation_study/run_ablation.py --data_root data/processed --checkpoint_root results
```
*Outputs: Multi-variant comparison tables and visual grid plots.*

---

## 📊 Evaluation Metrics

The pipeline provides two primary research-grade metrics:
1. **Dice Coefficient**: Measures overlap between prediction and ground truth (1.0 is perfect).
2. **HD95 (Hausdorff Distance 95%)**: Evaluates boundary accuracy; measures the 95th percentile distance between surfaces (Lower is better).

---

## 🛠️ Implementation Details

### 1. Asymmetric Model Architecture
The **AAHN** architecture is designed to handle the inherent differences between medical imaging modalities (e.g., T2 vs T1ce) by using two specialized streams:

#### **A. CNN Branch (Leading Modality)**
- **Role**: Processes the most informative modality (e.g., T2 in BraTS).
- **Design**: Built on residual blocks to maintain high-resolution spatial features and fine-grained anatomical details.
- **Output**: Provides skip-connections to the decoder for precise boundary localization.

#### **B. Transformer Branch (Auxiliary Modalities)**
- **Role**: Processes auxiliary modalities (e.g., T1, FLAIR) to capture global dependencies.
- **Design**: Uses a Vision Transformer (ViT) backbone with self-attention mechanisms.
- **Benefit**: Captures long-range interactions between distant anatomical structures that CNNs might miss.

### 2. Advanced Adaptive Fusion
AAHN employs a two-stage fusion strategy to bridge the "Modality Gap":

#### **Stage 1: T-CFAF (Feature Alignment)**
- **Channel Attention (CA)**: Recalibrates channel-wise features based on combined modality information.
- **Cross-Modality Attention (CMA)**: Uses Transformer features as a **Query** to filter and refine the CNN **Key/Value** features, ensuring the leading modality is guided by global context.

#### **Stage 2: CMHGF (Heterogeneous Graph Fusion)**
- **Concept**: Represents high-level features as nodes in a graph.
- **Mechanism**: Performs spatial-flattened graph convolutions to model semantic relationships across modalities, resolving heterogeneity before decoding.

### 3. Training Protocol
- **Loss Function**: $\mathcal{L}_{total} = 0.5 \times \text{Dice} + 0.5 \times \text{BCE}$. 
- **Optimization**: Adam optimizer with a learning rate scheduler (`ReduceLROnPlateau`) that monitors validation Dice score.
- **Input Pipeline**: 2D slices (128x128) with modality-specific normalization.

---

## 📊 Evaluation Strategy

### Metrics
1. **Dice Coefficient**:
   $$Dice(P, G) = \frac{2 |P \cap G|}{|P| + |G|}$$
   Used to evaluate the overlap between predicted mask $P$ and ground truth $G$.
2. **HD95 (Hausdorff Distance)**:
   Calculates the 95th percentile of the maximum distance between the boundaries of $P$ and $G$, providing a robust measure of surface alignment.

### Validation Flow
- **Automatic Checkpointing**: Saves the model with the highest validation Dice score.
- **Performance Logging**: Generates per-epoch loss and Dice metrics for both training and validation sets.

---

## 🎓 Academic Features (Viva Ready)

- **Modular Design**: Every component (Encoder, Fusion, Decoder) is isolated for easy explanation.
- **Reproducibility**: Global seed control and deterministic loading are integrated.
- **Reporting**: Generates learning curves, CSV logs, and high-resolution PNG visualizations for reports.

---

## 👨‍💻 Author
**AAHN Project - Multi-Modality Medical Image Segmentation**

---

## 📚 References
1. **Asymmetric Adaptive Heterogeneous Network** (Inspired by IEEE TMI 2025).
2. **BraTS Dataset**: Multimodal Brain Tumor Segmentation Benchmarks.
3. **Vision Transformer (ViT)**: Global Context capture for Medical Imaging.
