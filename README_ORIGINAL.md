# NeuroSketch: Multimodal Deep Learning for Early Parkinson's Detection

A comprehensive deep learning pipeline for Parkinson's disease classification using both brain MRI and hand-drawn spiral/wave patterns. This project implements robust subject-level cross-validation, interpretable models, and multimodal fusion to achieve state-of-the-art performance on early PD detection.

## 🎯 Project Overview

This repository builds a reproducible, well-validated deep learning system that:
- Combines brain MRI and drawing-based biomarkers for PD classification
- Implements proper subject-level splitting to prevent data leakage
- Provides comprehensive interpretability through Grad-CAM and attention visualization
- Delivers clinical-grade evaluation with detailed performance metrics

## 📊 Datasets

1. **Parkinson's Drawings**: Spiral and wave drawings from patients and healthy controls
   - Source: Kaggle dataset `kmader/parkinsons-drawings`
   - Modalities: Spiral drawings, Wave drawings
   - Classes: Healthy controls vs. Parkinson's disease

2. **Parkinson's MRI**: Brain imaging data
   - Source: Kaggle (extracted from notebook inputs)
   - Format: Auto-detected (NIfTI, DICOM, or preprocessed images)
   - Processing: Both 2D slice-based and 3D volume approaches

## 🚀 Quick Start

### 1. Environment Setup
```bash
# Clone and setup
cd parkinsons_multimodal
make setup  # Creates conda environment
conda activate parkinsons_multimodal

# Alternative pip setup
make setup-pip && source venv/bin/activate
```

### 2. Data Download
```bash
# Configure Kaggle API (place kaggle.json in ~/.kaggle/)
make download_data
```

### 3. Training
```bash
# Train individual models
make train-drawings     # Drawings-only baseline
make train-mri-2d      # MRI 2D with Multiple Instance Learning
make train-mri-3d      # MRI 3D volumetric
make train-fusion      # Multimodal late fusion

# Or run complete pipeline
make all
```

### 4. Evaluation & Reports
```bash
make eval CHECKPOINT=outputs/best_model.pth
make report  # Generate comprehensive analysis
```

## 📁 Project Structure

```
parkinsons_multimodal/
├── data/                    # Raw data (not committed)
├── notebooks/
│   └── 00_eda.ipynb        # Exploratory data analysis
├── src/
│   ├── data/               # Data loading and preprocessing
│   ├── models/             # Model architectures
│   ├── training/           # Training and evaluation
│   ├── inference/          # Inference utilities
│   └── utils/              # Helper functions
├── configs/                # YAML configuration files
├── reports/                # Generated reports and visualizations
├── outputs/                # Model checkpoints and results
├── requirements.txt        # Python dependencies
├── environment.yml         # Conda environment
└── Makefile               # Automation commands
```

## 🏗️ Model Architectures

### Baseline Models
- **Drawings-only**: EfficientNet-B3 with pretrained weights
- **MRI 2D MIL**: Slice-level CNN with attention-based Multiple Instance Learning
- **MRI 3D**: 3D ResNet for volumetric analysis

### Advanced Models
- **Late Fusion**: Learned combination of MRI and drawings features
- **Attention Mechanisms**: Interpretable attention weights for slice/region importance

## 📊 Evaluation Framework

### Cross-Validation Strategy
- **5-fold StratifiedGroupKFold** by subject ID
- Strict subject-level splitting (no image-level leakage)
- Held-out test set for final evaluation

### Metrics
- **Primary**: AUROC, AUPRC, Balanced Accuracy
- **Clinical**: Sensitivity at 90% Specificity, F1-score
- **Calibration**: Expected Calibration Error (ECE)

### Interpretability
- **Grad-CAM**: Visual explanations for both MRI and drawings
- **Attention Maps**: Top contributing slices/regions
- **SHAP**: Feature importance analysis

## 🔬 Results

*(To be populated after training)*

| Model | AUROC | AUPRC | Bal Acc | Sens@90%Spec |
|-------|-------|-------|---------|--------------|
| Drawings-only | - | - | - | - |
| MRI 2D MIL | - | - | - | - |
| MRI 3D | - | - | - | - |
| **Late Fusion** | - | - | - | - |

## 📋 Model Card

See `reports/model_card.md` for detailed model documentation including:
- Intended use and limitations
- Training data and evaluation
- Risk assessments and mitigations
- Clinical considerations

## 🧪 Testing

```bash
make test     # Run unit tests
make format   # Code formatting
```

## ⚠️ Important Notes

- **Not a diagnostic tool**: This is a research prototype for early detection proxy
- **Subject-level evaluation**: All metrics computed at patient level
- **Reproducibility**: Fixed random seeds and deterministic operations
- **Data privacy**: No patient data committed to repository

## 📚 Citation

```bibtex
@software{neurosketch2024,
  title={NeuroSketch: Multimodal Deep Learning for Early Parkinson's Detection},
  author={[Author Name]},
  year={2024},
  url={https://github.com/[username]/parkinsons_multimodal}
}
```

## 📄 License

MIT License - see LICENSE file for details.

## 🔧 Configuration

Model training is configured via YAML files in `configs/`:
- `baseline_2d_drawings.yaml` - Drawings-only baseline
- `mri_2d_mil.yaml` - MRI 2D Multiple Instance Learning
- `mri_3d.yaml` - MRI 3D volumetric model
- `fusion_late.yaml` - Multimodal late fusion

## 🤝 Contributing

Please ensure all code follows the project standards:
- Black code formatting
- Flake8 linting
- Unit tests for core functionality
- Subject-level evaluation only

---

**⚕️ Disclaimer**: This software is for research purposes only and is not intended for clinical diagnosis or treatment decisions.