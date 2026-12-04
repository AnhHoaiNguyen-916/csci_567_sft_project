# Data Overload: Why Is Surgical Fine-Tuning Effective?

**USC CSCI 567 (Machine Learning) — Fall 2026 Final Project**  
**Team:** Diran Jimenez · Cassius Mohapi · Anh Hoai Nguyen · Rajdeep Singh

---

## Overview

[Lee et al. (2022)](https://arxiv.org/html/2210.11466v3) propose **Surgical Fine-Tuning (SFT)**—freezing most of a pretrained neural network and updating only the block corresponding to a distribution shift—and attribute its success to the **Independent Causal Mechanisms (ICM)** principle.

This repository tests an alternative hypothesis: **SFT outperforms Full Fine-Tuning (FFT) primarily because it drastically limits the number of trainable weights (reducing overfitting on small target sets), rather than by matching causal modules.** We evaluate **FFT**, **1-Layer SFT**, and **2-Layer SFT** on a pretrained **WideResNet-28-10** under **two simultaneous distribution shifts**—an input-level shift (**CIFAR-10-C**, `defocus_blur`, severity 5) combined with an output-level shift (**CIFAR-FLIP**, $y \to 9 - y$)—while sweeping across increasing retraining set sizes $N$.

## Repository Structure

```text
csci-567-sft-project/
├── dataset.py          # CIFAR-10-C + CIFAR-FLIP Dataset & train/val/test DataLoaders
├── model.py            # Pretrained WideResNet-28-10 loader, block freezing & param counter
├── train.py            # Fine-tuning loop (frozen BatchNorm option) & validation early stopping
├── run.py              # Experiment sweep across N, seeds, and tuning methods -> CSV
├── plot.py             # Aggregates seed stats (mean ± std) and exports report-ready PNG
├── requirements.txt    # Python dependencies
├── data/               # (Git-ignored) CIFAR-10-C archive and extracted .npy files
├── checkpoints/        # (Git-ignored) Cached RobustBench pretrained weights
└── results/            # Experiment CSV logs and generated figures
```

## Tuning Configurations Compared

| Method | Unfrozen Blocks | Trainable Parameters | % of Model |
| :--- | :--- | ---: | ---: |
| **1-Output-Layer SFT (`fc`)** | `fc` | 6,410 | 0.02% |
| **1-Input-Layer SFT (`block1`)** | `block1` | 1,640,672 | 4.50% |
| **2-Layer SFT (`block1+fc`)** | `block1`, `fc` | 1,647,082 | 4.52% |
| **Full Fine-Tuning (`all`)** | All layers | 36,479,194 | 100.00% |

## Quickstart & Execution Steps

### 1. Set Up and Activate Virtual Environment

```bash
python3 -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows PowerShell
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Download CIFAR-10-C Dataset

Download the official [CIFAR-10-C archive (2.9 GB)](https://zenodo.org/records/2535967) into `data/` (`-C -` supports resuming interrupted downloads):

```bash
mkdir -p data
curl -L -C - -o data/CIFAR-10-C.tar "https://zenodo.org/records/2535967/files/CIFAR-10-C.tar?download=1"
```

### 4. Extract Required Files

Extract only `labels.npy` and `defocus_blur.npy` (our input-level shift; `dataset.py` flips `labels.npy` via $y \to 9 - y$ to create the combined output-level shift):

```bash
tar -xf data/CIFAR-10-C.tar -C data/ CIFAR-10-C/labels.npy CIFAR-10-C/defocus_blur.npy
```

### 5. Pretrained Model Checkpoint (Automatic)

The first time `load_base_model()` in `model.py` runs, [RobustBench](https://github.com/RobustBench/robustbench) automatically downloads the pretrained CIFAR-10 WideResNet-28-10 checkpoint (`Standard.pt`, ~292 MB) into `checkpoints/` and caches it for all subsequent runs.

*(Optional sanity checks before running the full sweep)*:

```bash
python3 dataset.py
python3 model.py
python3 train.py
```

### 6. Run Experiments (SFT vs. FFT)

Run the sweep across retraining set sizes, seeds, and fine-tuning configurations (auto-detects CUDA GPU when available, otherwise runs on CPU):

```bash
python3 run.py
```

Results are flushed incrementally after each run into `results/` as a CSV containing `corruption`, `method`, `n_train`, `seed`, `trainable_params`, `val_acc`, and `test_acc`.

### 7. Generate Plots

Aggregate `mean ± std` across seeds and export the `Test Accuracy vs. Retraining Set Size (N)` figure:

```bash
python3 plot.py
```

## Compute Notes (Jetstream2 A100)

* Develop and smoke-test locally on CPU or on the default **10 GB slice** before running the full multi-seed sweep on a full **NVIDIA A100**.
* Always shelve the instance with `js2 stop` when finished and copy artifacts back via `js2 pull-results` or `git push`.

## References & Acknowledgments

* Y. Lee, A. S. Chen, F. Tajwar, A. Kumar, H. Yao, P. Liang, and C. Finn, *"Surgical Fine-Tuning Improves Adaptation to Distribution Shifts,"* ICLR 2023 ([arXiv:2210.11466](https://arxiv.org/html/2210.11466v3)).
* This work uses GPU compute resources provided by **NSF ACCESS** and **Jetstream2 (Indiana University)**.