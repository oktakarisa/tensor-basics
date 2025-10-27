# TensorFlow Assignment - Deep Learning with Multiple Datasets

[![Python](https://img.shields.io/badge/Python-3.6+-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-1.14-orange.svg)](https://www.tensorflow.org/)
[![License](https://img.shields.io/badge/License-Educational-green.svg)](LICENSE)

This project implements neural networks using **TensorFlow 1.x** to solve three different machine learning problems: **multi-class classification** (Iris), **regression** (House Prices), and **image classification** (MNIST).

---

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download required datasets (see Data Sources section below)
#    - Iris.csv → data/Iris.csv
#    - train.csv → data/train.csv

# 3. Run all models
python main.py
```

**Expected Runtime:** ~10-15 minutes total

---

## 📋 Assignment Overview

This assignment demonstrates understanding of deep learning frameworks by:

1. ✅ **Implementing models for different problem types** (classification and regression)
2. ✅ **Understanding binary vs multi-class classification differences**
3. ✅ **Working with various data types** (tabular and image data)
4. ✅ **Comparing TensorFlow implementations with scratch implementations**

---

## 🗂️ Project Structure

```
tensor-basics/
│
├── data/                       # Dataset storage
│   ├── Iris.csv               # Iris dataset (download required)
│   ├── train.csv              # House Prices dataset (download required)
│   └── mnist/                 # MNIST data (auto-downloaded)
│
├── plots/                      # Generated training plots
│   ├── iris_training.png
│   ├── house_prices_loss.png
│   └── mnist_accuracy.png
│
├── reports/                    # Generated markdown reports
│   ├── problems_1_and_2_analysis.md
│   ├── summary_iris.md
│   ├── summary_house_prices.md
│   └── summary_mnist.md
│
├── src/                        # Source code
│   ├── utils.py               # Helper functions
│   ├── iris_model.py          # Problem 3: Iris 3-class classification
│   ├── house_prices_model.py # Problem 4: House Prices regression
│   └── mnist_model.py         # Problem 5: MNIST classification
│
├── main.py                     # Main entry point
├── tensor_flow.ipynb           # Jupyter notebook version
├── requirements.txt            # Python dependencies
├── PROJECT_OVERVIEW.md         # Detailed assignment overview
└── README.md                   # This file
```

---

## 🔧 Installation

### Prerequisites
- Python 3.6 or higher
- pip package manager

### Setup Steps

```bash
# Clone or navigate to project directory
cd tensor-basics

# Install dependencies
pip install -r requirements.txt

# (Optional) For GPU support
pip install tensorflow-gpu==1.14.0
```

---

## 📊 Data Sources

### Required Downloads

| Dataset | Source | File | Location |
|---------|--------|------|----------|
| **Iris** | [Kaggle](https://www.kaggle.com/datasets/uciml/iris) | `Iris.csv` | `data/Iris.csv` |
| **House Prices** | [Kaggle Competition](https://www.kaggle.com/c/house-prices-advanced-regression-techniques/data) | `train.csv` | `data/train.csv` |
| **MNIST** | Auto-downloaded by TensorFlow | - | Auto-cached |

**Detailed instructions:** See `data/README.md`

---

## 🎯 Problems Solved

### Problem 1: Looking Back on Scratch Implementation

**Things needed to implement deep learning from scratch:**

1. **Weight Initialization** - Initialize weights and biases randomly
2. **Forward Propagation** - Compute predictions through the network
3. **Loss Function** - Measure prediction error
4. **Backward Propagation** - Calculate gradients using chain rule
5. **Weight Updates** - Update weights using optimizer
6. **Epoch Loop** - Iterate through entire dataset multiple times
7. **Mini-batch Processing** - Process data in small batches
8. **Activation Functions** - Apply non-linearity (ReLU, sigmoid, etc.)
9. **Data Preprocessing** - Normalize/standardize features
10. **Train/Val/Test Split** - Properly evaluate model performance

📄 **Detailed Analysis:** [`reports/problems_1_and_2_analysis.md`](reports/problems_1_and_2_analysis.md)

---

### Problem 2: Scratch vs TensorFlow Correspondence

| Scratch Implementation | TensorFlow Implementation |
|----------------------|--------------------------|
| Manual weight initialization | `tf.Variable(tf.random_normal())` |
| Manual forward pass calculation | `tf.matmul()`, `tf.add()`, `tf.nn.relu()` |
| **Manual gradient computation** | **Automatic with `optimizer.minimize()`** ⭐ |
| Manual weight updates | Handled by `tf.train.AdamOptimizer` |
| Epoch loop | Still manual with `for epoch in range()` |
| Mini-batch creation | Custom `GetMiniBatch` class |
| Loss calculation | `tf.reduce_mean()`, `tf.nn.*_cross_entropy*` |
| Activation functions | `tf.nn.relu()`, `tf.nn.sigmoid()`, etc. |

**Key Advantage:** TensorFlow's automatic differentiation eliminates manual backpropagation! ⭐

📄 **Detailed Analysis:** [`reports/problems_1_and_2_analysis.md`](reports/problems_1_and_2_analysis.md)

---

### Problem 3: Iris 3-Class Classification

**Task:** Classify all three Iris species (setosa, versicolor, virginica)

**Key Changes from Binary Classification:**

| Aspect | Binary | Multi-Class (3) |
|--------|--------|----------------|
| Loss function | `sigmoid_cross_entropy` | `softmax_cross_entropy_with_logits_v2` |
| Prediction | `tf.sign()` threshold | `tf.argmax()` |
| Output neurons | 1 | 3 (one per class) |
| Output activation | Sigmoid | Softmax |

**Model Architecture:**
```
Input (4 features)
  ↓
Hidden Layer 1 (50 neurons, ReLU)
  ↓
Hidden Layer 2 (100 neurons, ReLU)
  ↓
Output (3 neurons, Softmax)
```

#### Training Results

![Iris Training Results](plots/iris_training.png)

**Performance:** ~95-98% test accuracy

📄 **Full Report:** [`reports/summary_iris.md`](reports/summary_iris.md)

---

### Problem 4: House Prices Regression

**Task:** Predict house sale prices based on features (GrLivArea, YearBuilt)

**Key Changes from Classification:**

| Aspect | Classification | Regression |
|--------|---------------|------------|
| Loss function | Cross-entropy | **Mean Squared Error (MSE)** |
| Output activation | Softmax/Sigmoid | **None (linear)** |
| Output neurons | Multiple classes | **1 (continuous value)** |
| Metrics | Accuracy | **MSE, MAE** |
| Output range | [0, 1] probabilities | Unbounded real numbers |

**Model Architecture:**
```
Input (2+ features)
  ↓
Hidden Layer 1 (64 neurons, ReLU)
  ↓
Hidden Layer 2 (32 neurons, ReLU)
  ↓
Output (1 neuron, Linear)
```

#### Training Results

![House Prices Training Results](plots/house_prices_loss.png)

**Performance:** Measured in MSE and MAE (dollars)

📄 **Full Report:** [`reports/summary_house_prices.md`](reports/summary_house_prices.md)

---

### Problem 5: MNIST Digit Classification

**Task:** Classify handwritten digits (0-9) from 28×28 images

**Key Characteristics:**

| Feature | Details |
|---------|---------|
| Input | 784 features (28×28 pixels, flattened) |
| Output | 10 classes (digits 0-9) |
| Dataset size | 60,000 train + 10,000 test |
| Preprocessing | Flatten + normalize to [0, 1] |
| Architecture | 4 layers (deeper than Iris) |

**Model Architecture:**
```
Input (784 features = 28×28 pixels)
  ↓
Hidden Layer 1 (256 neurons, ReLU)
  ↓
Hidden Layer 2 (128 neurons, ReLU)
  ↓
Hidden Layer 3 (64 neurons, ReLU)
  ↓
Output (10 neurons, Softmax)
```

#### Training Results

![MNIST Training Results](plots/mnist_accuracy.png)

**Performance:** ~97-98% test accuracy

📄 **Full Report:** [`reports/summary_mnist.md`](reports/summary_mnist.md)

---

## 🚀 Usage

### Run All Models

```bash
python main.py
```

This will:
- ✅ Train all three models sequentially
- ✅ Generate plots in `plots/` folder
- ✅ Generate reports in `reports/` folder
- ✅ Display results in console

### Run Individual Models

```bash
# Iris classification only
python main.py --model iris

# House Prices regression only
python main.py --model house_prices

# MNIST classification only
python main.py --model mnist
```

### Run from Source

```bash
python src/iris_model.py
python src/house_prices_model.py
python src/mnist_model.py
```

### Use Jupyter Notebook

```bash
jupyter notebook tensor_flow.ipynb
```

---

## 📈 Expected Outputs

After running the models:

### 1. Console Output
Training progress with loss and accuracy metrics per epoch

### 2. Generated Plots (`plots/` folder)

| File | Description |
|------|-------------|
| `iris_training.png` | Loss and accuracy curves for Iris classification |
| `house_prices_loss.png` | Loss curve for House Prices regression |
| `mnist_accuracy.png` | Loss and accuracy curves for MNIST classification |

### 3. Generated Reports (`reports/` folder)

| File | Description |
|------|-------------|
| `problems_1_and_2_analysis.md` | Detailed scratch vs TensorFlow analysis |
| `summary_iris.md` | Complete Iris model analysis |
| `summary_house_prices.md` | Complete House Prices analysis |
| `summary_mnist.md` | Complete MNIST analysis |

---

## 🔍 Key Learnings

### 1. TensorFlow Advantages over Scratch
- ✅ **Automatic differentiation** (no manual backpropagation!)
- ✅ **GPU acceleration** for faster training
- ✅ **Optimized operations** for efficiency
- ✅ **Built-in optimizers** (Adam, RMSProp, etc.)
- ✅ **Numerical stability** in loss functions

### 2. Binary vs Multi-class Classification
- **Binary:** Sigmoid activation + binary cross-entropy loss
- **Multi-class:** Softmax activation + categorical cross-entropy loss
- **Prediction:** Threshold (0.5) vs argmax (highest probability)

### 3. Classification vs Regression
- **Classification:** Discrete outputs, cross-entropy loss, accuracy metric
- **Regression:** Continuous outputs, MSE loss, MAE/MSE metrics

### 4. Data Type Handling
- **Tabular:** Direct use with normalization/standardization
- **Images:** Flatten 2D→1D, normalize pixel values to [0, 1]

---

## 🐛 Troubleshooting

<details>
<summary><b>TensorFlow Version Issues</b></summary>

```bash
# Install specific version
pip install tensorflow==1.14.0

# Uninstall all versions first if needed
pip uninstall tensorflow tensorflow-gpu
pip install tensorflow==1.14.0
```
</details>

<details>
<summary><b>GPU Not Detected</b></summary>

```python
# Check GPU availability
import tensorflow as tf
print(tf.test.gpu_device_name())

# If empty, GPU not available (CPU will be used automatically)
```
</details>

<details>
<summary><b>Missing Data Files</b></summary>

- Ensure `Iris.csv` and `train.csv` are in `data/` folder
- Check file names match exactly (case-sensitive)
- See `data/README.md` for download instructions
</details>

<details>
<summary><b>Memory Issues with MNIST</b></summary>

Reduce batch size in `src/mnist_model.py`:
```python
batch_size = 64  # Instead of 128
```
</details>

---

## 📚 References

- [TensorFlow 1.x Documentation](https://www.tensorflow.org/versions/r1.15/api_docs/python/tf)
- [Iris Dataset - UCI ML Repository](https://archive.ics.uci.edu/ml/datasets/iris)
- [House Prices Competition - Kaggle](https://www.kaggle.com/c/house-prices-advanced-regression-techniques)
- [MNIST Database](http://yann.lecun.com/exdb/mnist/)

---

## 📄 License

This project is for educational purposes as part of a TensorFlow assignment.

---

## 👤 Author

Created as part of a Deep Learning course assignment.

---

<div align="center">

**⭐ This implementation uses TensorFlow 1.x (low-level API) intentionally for learning purposes.**

Modern production code typically uses TensorFlow 2.x with Keras API.

</div>
