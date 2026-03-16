# EcoX-Edge: Explainable & Energy-Aware Edge AI for Predictive Maintenance

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch 2.1](https://img.shields.io/badge/PyTorch-2.1-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official implementation of the paper:

> **EcoX-Edge: An Explainable and Energy-Aware Edge AI Framework for Predictive
> Maintenance Using Hybrid CNN–Transformer Models**
> Mohsin Sheraz, Ghulam Mustafa, Amer Zaheer — Shifa Tameer-e-Milat University

---

## Project Structure

```
ecox_edge_code/
├── configs/
│   ├── milling.yaml          # Hyperparameters for NASA Milling dataset
│   └── cmapss.yaml           # Hyperparameters for C-MAPSS FD001 dataset
├── data/
│   └── README.md             # Instructions for downloading datasets
├── src/
│   ├── data/
│   │   ├── milling_dataset.py    # Milling .mat loader & Dataset class
│   │   └── cmapss_dataset.py     # C-MAPSS loader & Dataset class
│   ├── preprocessing/
│   │   └── preprocessor.py       # Adaptive Butterworth filter + windowing
│   ├── models/
│   │   ├── conv_vae.py           # Convolutional Variational Autoencoder
│   │   ├── cnn_transformer.py    # Hybrid CNN–Transformer for RUL
│   │   └── ppo_agent.py          # PPO policy + value networks + MDP env
│   ├── training/
│   │   ├── train_vae.py          # Conv-VAE training with β warm-up
│   │   ├── train_predictor.py    # CNN–Transformer training loop
│   │   └── train_ppo.py          # PPO training with offline MDP
│   ├── explainability/
│   │   └── shap_explainer.py     # KernelSHAP analysis & plots
│   ├── compression/
│   │   └── compressor.py         # Pruning + INT8 quantisation
│   └── utils/
│       ├── metrics.py            # RMSE, R², C-MAPSS Score
│       └── visualizer.py         # All plotting utilities
├── run_pipeline.py               # End-to-end pipeline entrypoint
├── requirements.txt
└── README.md
```

---

## Setup

```bash
git clone https://github.com/<your-username>/ecox-edge.git
cd ecox-edge
pip install -r requirements.txt
```

---

## Datasets

See `data/README.md` for download instructions.

| Dataset | Source |
|---------|--------|
| NASA Milling | https://data.phmsociety.org/nasa/ |
| C-MAPSS FD001 | https://data.nasa.gov/dataset/C-MAPSS |

Place files as:
```
data/
  milling/mill.mat
  cmapss/train_FD001.txt
  cmapss/test_FD001.txt
  cmapss/RUL_FD001.txt
```

---

## Quick Start

```bash
# Full pipeline on NASA Milling dataset
python run_pipeline.py --config configs/milling.yaml

# Full pipeline on C-MAPSS FD001
python run_pipeline.py --config configs/cmapss.yaml

# Individual stages
python run_pipeline.py --config configs/milling.yaml --stage vae
python run_pipeline.py --config configs/milling.yaml --stage predictor
python run_pipeline.py --config configs/milling.yaml --stage ppo
python run_pipeline.py --config configs/milling.yaml --stage shap
python run_pipeline.py --config configs/milling.yaml --stage compress
```

---

## Key Results

| Dataset | Model | R² | RMSE | Latency |
|---------|-------|-----|------|---------|
| NASA Milling | EcoX-Edge | **0.985** | **0.054** | 18.6 ms |
| C-MAPSS FD001 | EcoX-Edge | — | **10.82** | 18.6 ms |

---

## Citation

```bibtex
@article{sheraz2025ecoxedge,
  title   = {EcoX-Edge: An Explainable and Energy-Aware Edge AI Framework
             for Predictive Maintenance Using Hybrid CNN–Transformer Models},
  author  = {Sheraz, Mohsin and Mustafa, Ghulam and Zaheer, Amer},
  journal = {Under Review},
  year    = {2025}
}
```
