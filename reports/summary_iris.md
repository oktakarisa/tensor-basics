# Iris 3-Class Classification Report

## Problem Description
This model classifies all three species of Iris flowers:
- Iris-setosa
- Iris-versicolor
- Iris-virginica

## Dataset
- Total samples: 150
- Features: 4 (SepalLengthCm, SepalWidthCm, PetalLengthCm, PetalWidthCm)
- Classes: 3
- Train samples: 96
- Validation samples: 24
- Test samples: 30

## Model Architecture
- Input layer: 4 neurons
- Hidden layer 1: 50 neurons (ReLU activation)
- Hidden layer 2: 100 neurons (ReLU activation)
- Output layer: 3 neurons (Softmax)

## Hyperparameters
- Learning rate: 0.001
- Batch size: 10
- Number of epochs: 150
- Optimizer: Adam

## Key Differences from Binary Classification
1. **Loss function**: Changed from `sigmoid_cross_entropy_with_logits` to `softmax_cross_entropy_with_logits_v2`
   - Sigmoid is for binary classification
   - Softmax is for multi-class classification (normalizes across all classes)

2. **Prediction**: Changed from `tf.sign` comparison to `tf.argmax`
   - Binary: Used threshold at 0.5
   - Multi-class: Find the class with highest probability

3. **Output layer**: Changed from 1 neuron to 3 neurons
   - Each neuron represents one class

## Results
- Final train loss: 0.0083
- Final validation loss: 0.5292
- Final train accuracy: 1.000
- Final validation accuracy: 0.958
- **Test accuracy: 1.000**

## Analysis
The model successfully classifies all three Iris species with high accuracy. The use of softmax cross-entropy 
loss and argmax for prediction are the key changes needed for multi-class classification compared to binary 
classification.

Training plot saved to: `plots/iris_training.png`
