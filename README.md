# NARX Transformer: Dynamic Multicycle Battery SoH Estimation

[![IEEE TIM](https://img.shields.io/badge/IEEE%20TIM-2024-00629B.svg)](https://doi.org/10.1109/TIM.2024.3460947)
[![DOI](https://img.shields.io/badge/DOI-10.1109%2FTIM.2024.3460947-blue.svg)](https://doi.org/10.1109/TIM.2024.3460947)

Official implementation of "NARX Transformer: A Dynamic Model for Leveraging Multicycle Data in Long-Term Battery State of Health Estimation", published in *IEEE Transactions on Instrumentation and Measurement* (Vol. 73, 2024, pp. 1–8).

Authors: Amirhossein Heydarian Ardakani, **Seyed Ali Abdollahian**, and Farzaneh Abdollahi  
Department of Electrical Engineering, Amirkabir University of Technology (Tehran Polytechnic), Tehran, Iran

> Personal fork of co-author Seyed Ali Abdollahian ([@aliansgp](https://github.com/aliansgp)), forked from [`arbit3rr/NARX-Transformer-SoH`](https://github.com/arbit3rr/NARX-Transformer-SoH). This fork adds paper details, benchmark tables, and a summary of my contributions.

![Model Structure](https://github.com/user-attachments/assets/c45def5a-09f5-4d6b-aa99-6d0a1707f7ed)

## Overview

Single-cycle State of Health (SoH) estimators miss how degradation evolves across consecutive cycles, which causes errors to compound over long horizons. NARX Transformer addresses this by placing Nonlinear Auto-Regressive with Exogenous Inputs (NARX) feedback inside a Transformer encoder-decoder.

- 3D multicycle input: $n$ consecutive cycles of current, voltage, and temperature $(I, V, T)$ signals ($s = 256$ samples per cycle) are stacked into a $(n, s, 3)$ tensor.
- Exogenous data branch: two 2D convolutional layers ($3 \times 3$ kernels, 6 filters) extract intra-cycle and inter-cycle features for the Transformer encoder.
- NARX feedback branch: prior predicted SoH values $C_{t-1} = [c_{t-1}, \dots, c_{t-n}]$ pass through a fully connected layer to match the encoder dimension and feed into the Transformer decoder.
- Multicycle predictive loss: predictions unroll iteratively for $P = 7$ steps, and Mean Absolute Error (MAE) is computed across all $P$ steps to stabilize long-horizon forecasting.
- Half-half evaluation: tested on the NASA Battery Degradation Dataset (20 18650 Li-ion cells, 1,500 multicycle time series). Each cell is split in half. The model trains on the first 50% of cycles and forecasts the remaining 50% from the last known SoH alone.

## Key Results (NASA Battery Dataset)

### Model and Training Configuration
| Parameter | Value | Parameter | Value |
| :--- | :---: | :--- | :---: |
| Number of cycles ($n$) | 7 | Batch size | 32 |
| Time series samples ($s$) | 256 | Learning rate | $10^{-3}$ |
| Prediction horizon ($P$) | 7 | Trainable parameters | 142,097 |
| Hidden dimension | 16 | Inference time (GPU) | 5.1 ms |

### Comparison with Baseline Methods (Half-Half Experiment)
| Method | MSE | RMSE | MAE |
| :--- | :---: | :---: | :---: |
| CNN | 0.00509 | 0.0678 | 0.0478 |
| RNN | 0.00694 | 0.0803 | 0.0513 |
| GRU-CNN | 0.00417 | 0.0605 | 0.0374 |
| AST-LSTM | 0.00794 | 0.0863 | 0.0630 |
| DeTransformer | 0.01494 | 0.1202 | 0.0948 |
| Vision Transformer | 0.00461 | 0.0644 | 0.0427 |
| **NARX Transformer (Ours)** | **0.00049** | **0.0183** | **0.0140** |

## Repository Structure

- `model.py`: PyTorch implementation of the 2D-CNN and Transformer encoder-decoder NARX architecture.
- `dataset.py`: Multicycle $(n, s, 3)$ dataset construction and preprocessing for the NASA battery cells.
- `main.py`: Training loop, multicycle predictive loss optimization, checkpointing, and loss plotting.
- `config.yaml`: Hyperparameters for dataset windowing, model dimensions, and training.
- `train_NARX_Transformer.ipynb` / `train_GRU_CNN.ipynb`: Training notebooks for NARX Transformer and baseline models.
- `results_NARX_Transformer.ipynb` / `error_comp.ipynb`: Half-half evaluation, per-cell SoH forecasting, and error distribution analysis.
- `NASA_DATA/`: Processed NASA 18650 battery dataset files.
- `model_wights/`: Saved model checkpoints.
- `assets/`: Plots and evaluation metrics.

## My Contributions (Seyed Ali Abdollahian, `@aliansgp`)

I am the second author of the IEEE TIM 2024 paper and contributed 17 commits to `main` in the upstream repository:

- Research and methodology: co-authored the paper, worked on the multicycle NARX-Transformer formulation, and helped design the half-half evaluation and baseline comparisons.
- Model and data pipeline (`model.py`, `config.yaml`): implemented multicycle tensor stacking across selected cycles (`torch.stack`), V0/V1 model updates, and hyperparameter configuration.
- Training and logging (`main.py`): added progress-bar tracking, automated train/validation loss plots up to the best epoch, and checkpoint saving with epoch and loss values in filenames.
- Experimental runs: ran V0 and V1 experiments and generated per-battery SoH prediction plots across the NASA dataset.

## Citation

```bibtex
@ARTICLE{10680610,
  author={Ardakani, Amirhossein Heydarian and Abdollahian, Seyed Ali and Abdollahi, Farzaneh},
  journal={IEEE Transactions on Instrumentation and Measurement},
  title={NARX Transformer: A Dynamic Model for Leveraging Multicycle Data in Long-Term Battery State of Health Estimation},
  year={2024},
  volume={73},
  pages={1-8},
  doi={10.1109/TIM.2024.3460947}
}
```
