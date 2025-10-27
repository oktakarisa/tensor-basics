# MNIST Digit Classification Report

## Problem Description
This model classifies handwritten digits (0-9) from the MNIST dataset. MNIST is a classic benchmark 
dataset in machine learning containing 28x28 grayscale images of handwritten digits.

## Dataset
- Total train samples: 60000
- Total test samples: 10000
- Input features: 784 (28x28 pixels, flattened)
- Classes: 10 (digits 0-9)

### Split:
- Train samples: 54000
- Validation samples: 6000
- Test samples: 10000

## Model Architecture
- Input layer: 784 neurons (784 = 28×28 pixels)
- Hidden layer 1: 256 neurons (ReLU activation)
- Hidden layer 2: 128 neurons (ReLU activation)
- Hidden layer 3: 64 neurons (ReLU activation)
- Output layer: 10 neurons (Softmax)

## Hyperparameters
- Learning rate: 0.001
- Batch size: 128
- Number of epochs: 20
- Optimizer: Adam

## Comparison with Iris Classification
Both MNIST and Iris are multi-class classification problems, but they differ in:

### Similarities:
1. **Loss function**: Both use `softmax_cross_entropy_with_logits_v2`
2. **Prediction**: Both use `tf.argmax` to find predicted class
3. **Activation**: Both use ReLU in hidden layers

### Differences:
1. **Input size**: 
   - Iris: 4 features (simple measurements)
   - MNIST: 784 features (28×28 pixel image, flattened)

2. **Number of classes**:
   - Iris: 3 classes
   - MNIST: 10 classes

3. **Dataset size**:
   - Iris: ~150 samples
   - MNIST: 60,000 training samples

4. **Network depth**:
   - Iris: 2 hidden layers
   - MNIST: 3 hidden layers (deeper network for more complex patterns)

5. **Batch size**:
   - Iris: 10 (small dataset)
   - MNIST: 128 (larger dataset allows bigger batches)

6. **Training time**:
   - Iris: Seconds
   - MNIST: Minutes (much larger dataset)

## Input Type Handling
MNIST demonstrates how to handle **image data**:
- Images are flattened from 2D (28×28) to 1D (784) vectors
- Pixel values are normalized to [0, 1] range (divided by 255)
- This preprocessing is crucial for neural network training

## Results
- Final train loss: 0.0031
- Final validation loss: 0.0983
- Final train accuracy: 0.999
- Final validation accuracy: 0.979
- **Test accuracy: 0.975**

## Analysis
The model successfully classifies handwritten digits with high accuracy. MNIST demonstrates:
1. How to handle image data (flattening 2D to 1D)
2. How to scale up to larger datasets
3. The need for deeper networks for more complex patterns
4. Efficient batch processing for large datasets

Training plot saved to: `plots/mnist_accuracy.png`
