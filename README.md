# CRRC: Fault Diagnosis & Classification with SAM

This repository contains implementations of **Sharpness-Aware Minimization (SAM)** for improving the generalization of deep learning models. It applies SAM to two main tasks:
1.  **Image Classification** on CIFAR-10 using a WideResNet.
2.  **Fault Diagnosis** on the CWRU (Case Western Reserve University) bearing dataset using a custom CNN-LSTM-Attention model.

## Features

-   **SAM Optimizer**: Implementation of Sharpness-Aware Minimization to simultaneously minimize loss value and loss sharpness.
-   **Models**:
    -   `WideResNet`: For standard image classification benchmarks.
    -   `CNNLSTMAttention`: A hybrid model combining CNN for feature extraction, LSTM for temporal dependencies, and Attention mechanism for key feature highlighting, tailored for 1D vibration signal analysis.
-   **Datasets**:
    -   **CIFAR-10**: Automatically downloaded and processed.
    -   **CWRU**: Support for bearing fault diagnosis using vibration data.

## Requirements

The project requires Python and the following libraries:

-   `torch` (Tested with 1.9.0)
-   `torchmeta` (Tested with 1.8.0)
-   `tqdm` (>= 4.50.0)
-   `pandas` (For CWRU data loading)
-   `scikit-learn` (For data preprocessing)
-   `numpy`

To install the dependencies, run:

```bash
pip install -r requirements.txt
```

*Note: You may need to install `pandas`, `scikit-learn`, and `numpy` manually if they are not in `requirements.txt` but are used in the scripts.*

## Usage

### 1. Training on CIFAR-10

To train a WideResNet model on CIFAR-10 using SAM:

```bash
python train_sam.py --adaptive True --batch_size 32 --epochs 200 --rho 2.0
```

**Key Arguments:**
-   `--adaptive`: Use Adaptive SAM (default: True).
-   `--rho`: Neighborhood size parameter for SAM (default: 2.0).
-   `--learning_rate`: Base learning rate (default: 0.1).

### 2. Fault Diagnosis on CWRU Dataset

To train the CNN-LSTM-Attention model on the CWRU dataset:

```bash
python sam_cnnatten_LSTM.py --adaptive True --batch_size 32 --epochs 50 --rho 0.1
```

**Key Arguments:**
-   `--data_dir`: Path to the directory containing `TRAIN.tsv` and `TEST.tsv` (default: `data/cwru_dataset/CWRU_10`).
-   `--dropout`: Dropout rate (default: 0.2).
-   `--rho`: Neighborhood size parameter for SAM (default: 0.1).

## Data Preparation

### CWRU Dataset
The code expects the CWRU dataset to be processed into TSV files (`TRAIN.tsv` and `TEST.tsv`) located in `data/cwru_dataset/CWRU_10`.
-   **Format**: The TSV files should have no header.
    -   **Column 0**: Label (Integer 0-9).
    -   **Columns 1-500**: Vibration signal values.

## Project Structure

-   `sam.py`: The core implementation of the SAM optimizer.
-   `train_sam.py`: Training script for CIFAR-10.
-   `sam_cnnatten_LSTM.py`: Training script for CWRU Fault Diagnosis.
-   `model/`: Contains model definitions (`WideResNet`, `CNNLSTMAttention` is defined in the script, `smooth_cross_entropy.py`).
-   `data/`: Data loading utilities and dataset storage.
-   `utility/`: Helper functions for logging, initialization, etc.
