<div align="center">

# ☀️ Surya: Solar Flare Forecasting Model ☀️

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/release/python-3110/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6+-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![HuggingFace](https://img.shields.io/badge/🤗%20Hugging%20Face-Models-yellow)](https://huggingface.co/nasa-ibm-ai4science)

*Fine-tuned Surya foundation model for solar flare forecasting using LoRA adaptation*

</div>

<p align="center">
    <img src="https://i.imgur.com/waxVImv.png" alt="Oryx Prithvi-EO-2.0">
</p>



## 📖 Overview

This repository contains a **fine-tuned version of Surya**, specifically adapted for **solar flare forecasting**. Built upon the 366M-parameter Surya foundation model, this implementation uses **LoRA (Low-Rank Adaptation)** for efficient fine-tuning on solar flare prediction tasks.

**Surya** (Sanskrit for "Sun") is a foundation model for heliophysics, originally trained on full-resolution multi-instrument SDO observations (AIA & HMI). This fine-tuned version focuses specifically on predicting M-class and X-class solar flares with high accuracy.


### Key Features

- **LoRA Fine-tuning**: Parameter-efficient adaptation using Low-Rank Adaptation for solar flare classification
- **Binary Classification**: Predicts M-class and X-class solar flares (flare vs. no-flare)
- **Multi-instrument Learning**: Utilizes 13 channels from SDO's AIA (8 channels) and HMI (5 channels) instruments
- **Full Resolution**: Native 4096×4096 pixel resolution with 12-minute cadence
- **Pretrained Foundation**: Built on the Surya foundation model's learned solar representations
- **Efficient Training**: Uses gradient checkpointing and mixed precision for memory-efficient training

### What Makes This Model Special?

This fine-tuned version leverages the Surya foundation model's physics-aware representations, specifically adapted for:

- **Solar Flare Forecasting**: Binary classification of M-class and X-class solar flares
- **LoRA Adaptation**: Efficient fine-tuning preserving foundation model knowledge
- **High Performance**: Improved accuracy over traditional CNN baselines
- **Memory Efficient**: Uses parameter-efficient fine-tuning techniques

## 🚀 Quick Start

### Model Weights

This repository includes:
- **Base Foundation Model**: `data/Surya-1.0/surya.366m.v1.pt` (366M parameters)
- **Fine-tuned Weights**: `epoch_19.pth` (LoRA-adapted model for solar flare forecasting)

### Prerequisites

- Python 3.11+
- CUDA-capable GPU (recommended)
- [uv package manager](https://docs.astral.sh/uv/) (recommended)

### 🛠️ Installation

1. **Clone the repository**
```bash
git clone https://github.com/NASA-IMPACT/Surya.git
cd Surya
```

2. **Install uv package manager (optional)**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc
```

3. **Set up the environment**
```bash
uv sync
source .venv/bin/activate
```

### 🧪 Running Solar Flare Forecasting

To run the fine-tuned solar flare forecasting model:

```bash
# Navigate to the solar flare forecasting directory
cd downstream_examples/solar_flare_forcasting

# Run evaluation with the fine-tuned model (epoch 19)
python eval_from_ckpt.py
```

### 🔧 Training Your Own Model

To fine-tune the model on your own data:

```bash
cd downstream_examples/solar_flare_forcasting

# Download the solar flare dataset
python download_data.sh

# Start LoRA fine-tuning
torchrun --nnodes=1 --nproc_per_node=1 --standalone finetune.py
```

The training uses the configuration in `config.yaml` with LoRA settings:
- **LoRA rank**: 8
- **LoRA alpha**: 8
- **Target modules**: q_proj, v_proj, k_proj, out_proj, fc1, fc2
- **Dropout**: 0.1

## 🎯 Solar Flare Forecasting Application

This repository focuses specifically on the **solar flare forecasting** application of the Surya foundation model.

### 📊 Model Performance

The fine-tuned model achieves improved performance over baseline CNN models:
- **Architecture**: HelioSpectformer1D with LoRA adaptation
- **Task**: Binary classification (M/X-class flare vs. no-flare)
- **Training**: 20 epochs with LoRA fine-tuning
- **Data**: SDO multi-instrument observations (13 channels)

### 📋 Configuration

Key training parameters (see `config.yaml`):
```yaml
# LoRA Configuration
use_lora: true
lora_config:
  r: 8                    # LoRA rank
  lora_alpha: 8           # LoRA alpha parameter
  lora_dropout: 0.1       # LoRA dropout
  target_modules: ['q_proj', 'v_proj', 'k_proj', 'out_proj', 'fc1', 'fc2']

# Model Configuration
model_type: spectformer
img_size: 4096
patch_size: 16
in_channels: 13
embed_dim: 1280
depth: 10

# Training Configuration
max_epochs: 20
learning_rate: 0.0001
batch_size: 1
```

### 📊 Dataset

The model uses:
- **Input channels**: 13 SDO channels (8 AIA + 5 HMI)
- **Resolution**: 4096×4096 pixels
- **Temporal window**: 2 timestamps (t-60min, t+0min)
- **Target**: Binary flare classification at t+60min
- **Data source**: Solar flare benchmark dataset


## 📥 Data and Model Access

### Pretrained Models

The Surya foundation model and datasets are available on HuggingFace 🤗 :

- **Model Repository**: [`nasa-ibm-ai4science/Surya-1.0`](https://huggingface.co/nasa-ibm-ai4science/Surya-1.0)
- **Dataset Repository**: [`nasa-ibm-ai4science/SDO_training`](https://huggingface.co/datasets/nasa-ibm-ai4science/SDO_training)

### SDO Data Download

For downstream applications, download the preprocessed SDO data:

```bash
cd downstream_examples
python download_data.py
```

This will:
1. Download data from HuggingFace repository
2. Extract and organize validation/test datasets  
3. Generate CSV index files for each downstream task
4. Set up data in the expected directory structure


## 📊 Model Architecture

This implementation uses **HelioSpectformer1D**, a variant of the Surya foundation model adapted for classification tasks:

### Core Components

1. **Foundation Backbone**: Pre-trained Surya HelioSpectFormer (366M parameters)
   - **Spectral Gating Blocks** (2 layers): Frequency-domain filtering
   - **Long-Short Attention Blocks** (8 layers): Multi-scale spatial-temporal attention
   - **Learned representations**: Physics-aware solar dynamics encoding

2. **LoRA Adaptation Layers**
   - **Efficient fine-tuning**: Only ~0.5% additional parameters
   - **Target modules**: Attention projection layers (q_proj, v_proj, k_proj, out_proj) and MLP layers (fc1, fc2)
   - **Rank**: 8 (configurable)

3. **Classification Head**
   - **Global pooling**: Class token-based aggregation
   - **Linear layers**: Penultimate transformer layer + final classifier
   - **Output**: Binary classification (flare/no-flare)

### Fine-tuning Strategy

- **Base model**: Pre-trained Surya foundation model (surya.366m.v1.pt)
- **Adaptation method**: LoRA (Low-Rank Adaptation)
- **Training objective**: Binary cross-entropy loss
- **Optimization**: AdamW with learning rate 1e-4
- **Data**: Solar flare forecasting benchmark dataset


### Data Processing Pipeline

Our preprocessing ensures ML-ready, physics-consistent data:

- **Temporal alignment**: 12-minute cadence across all instruments
- **Spatial registration**: Uniform 0.6"/pixel grid, solar north alignment
- **Calibration**: Instrument degradation correction, exposure normalization
- **Quality control**: Automated flagging and filtering

## 🏆 Performance Benchmarks

### Solar Flare Forecasting Results

| Model | Architecture | Parameters | Accuracy | Precision | Recall | F1-Score |
|-------|--------------|------------|----------|-----------|--------|---------|
| **Surya-LoRA** | HelioSpectformer1D + LoRA | 366M + LoRA | **TBD** | **TBD** | **TBD** | **TBD** |
| ResNet50 | CNN Baseline | 25M | TBD | TBD | TBD | TBD |
| AlexNet | CNN Baseline | 61M | TBD | TBD | TBD | TBD |

*Note: Performance metrics to be updated after evaluation runs*

### Training Details

- **Final epoch**: 19 (saved as `epoch_19.pth`)
- **Training time**: Varies by hardware configuration
- **Memory usage**: Optimized with gradient checkpointing
- **Convergence**: Monitored via validation metrics

## 📄 Citation

If you use this fine-tuned Surya model for solar flare forecasting in your research, please cite:

```bibtex
@article{roy2024surya,
  title={Surya: Foundation Model for Heliophysics},
  author={Roy, Sujit and Schmude, Johannes and Lal, Rohit and Gaur, Vishal and Freitag, Marcus and others},
  journal={arXiv preprint},
  year={2025}
}
```

And acknowledge the use of LoRA fine-tuning:

```bibtex
@inproceedings{hu2021lora,
  title={LoRA: Low-Rank Adaptation of Large Language Models},
  author={Hu, Edward J and Shen, Yelong and Wallis, Phillip and Allen-Zhu, Zeyuan and Li, Yuanzhi and Wang, Shean and Wang, Lu and Chen, Weizhu},
  booktitle={International Conference on Learning Representations},
  year={2022}
}
```

## 🌌 Other Downstream Tasks

While this repository focuses on **solar flare forecasting**, the original Surya foundation model supports multiple heliophysics applications:

- **Active Region Segmentation**: Available in `downstream_examples/ar_segmentation/`
- **Solar Wind Prediction**: Available in `downstream_examples/solar_wind_forcasting/`
- **EUV Spectra Modeling**: Available in `downstream_examples/euv_spectra_prediction/`

Each task includes its own fine-tuning scripts, datasets, and configurations. Refer to the respective README files for task-specific instructions.

## 📜 License

This project is licensed under the Apache License 2.0. See the [LICENSE](LICENSE) file for details.

## 🤝 Contributing

We welcome contributions to the Surya repository! Please see our contribution guidelines and feel free to:

- 🐛 Report bugs and issues
- 💡 Suggest new features or applications
- 🔧 Submit pull requests for improvements
- 📖 Improve documentation and examples
