"""
Problem 5: MNIST digit classification using TensorFlow
Implements a neural network for classifying handwritten digits (0-9)
"""
import numpy as np
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
from sklearn.model_selection import train_test_split
from src.utils import GetMiniBatch, load_mnist_data, plot_training_history, save_report


def create_mnist_network(x, n_input, n_hidden1, n_hidden2, n_hidden3, n_classes):
    """
    Create a 4-layer neural network for MNIST classification
    
    Parameters
    ----------
    x : tf.placeholder
        Input placeholder
    n_input : int
        Number of input features (784 for MNIST)
    n_hidden1 : int
        Number of neurons in first hidden layer
    n_hidden2 : int
        Number of neurons in second hidden layer
    n_hidden3 : int
        Number of neurons in third hidden layer
    n_classes : int
        Number of output classes (10 for digits 0-9)
    
    Returns
    -------
    logits : tf.Tensor
        Output logits
    """
    tf.set_random_seed(0)
    
    # Declaration of weights and biases
    weights = {
        'w1': tf.Variable(tf.random_normal([n_input, n_hidden1], stddev=0.1)),
        'w2': tf.Variable(tf.random_normal([n_hidden1, n_hidden2], stddev=0.1)),
        'w3': tf.Variable(tf.random_normal([n_hidden2, n_hidden3], stddev=0.1)),
        'w4': tf.Variable(tf.random_normal([n_hidden3, n_classes], stddev=0.1))
    }
    
    biases = {
        'b1': tf.Variable(tf.zeros([n_hidden1])),
        'b2': tf.Variable(tf.zeros([n_hidden2])),
        'b3': tf.Variable(tf.zeros([n_hidden3])),
        'b4': tf.Variable(tf.zeros([n_classes]))
    }
    
    # Layer 1
    layer_1 = tf.add(tf.matmul(x, weights['w1']), biases['b1'])
    layer_1 = tf.nn.relu(layer_1)
    
    # Layer 2
    layer_2 = tf.add(tf.matmul(layer_1, weights['w2']), biases['b2'])
    layer_2 = tf.nn.relu(layer_2)
    
    # Layer 3
    layer_3 = tf.add(tf.matmul(layer_2, weights['w3']), biases['b3'])
    layer_3 = tf.nn.relu(layer_3)
    
    # Output layer
    logits = tf.matmul(layer_3, weights['w4']) + biases['b4']
    
    return logits


def train_mnist_model():
    """
    Train MNIST digit classification model
    
    Returns
    -------
    history : dict
        Training history containing loss and accuracy
    test_acc : float
        Test set accuracy
    """
    print("=" * 60)
    print("Problem 5: MNIST Digit Classification")
    print("=" * 60)
    
    # Load dataset
    print("\nLoading MNIST dataset...")
    X_train_full, y_train_full, X_test, y_test = load_mnist_data()
    print(f"Dataset loaded:")
    print(f"  Train samples: {X_train_full.shape[0]}")
    print(f"  Test samples: {X_test.shape[0]}")
    print(f"  Image size: 28x28 = {X_train_full.shape[1]} pixels")
    print(f"  Classes: 10 (digits 0-9)")
    
    # Split train into train and val
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.1, random_state=0
    )
    
    print(f"\nSplit:")
    print(f"  Train samples: {X_train.shape[0]}")
    print(f"  Validation samples: {X_val.shape[0]}")
    print(f"  Test samples: {X_test.shape[0]}")
    
    # Hyperparameter settings
    learning_rate = 0.001
    batch_size = 128
    num_epochs = 20
    n_hidden1 = 256
    n_hidden2 = 128
    n_hidden3 = 64
    n_input = X_train.shape[1]  # 784
    n_samples = X_train.shape[0]
    n_classes = y_train.shape[1]  # 10
    
    print(f"\nHyperparameters:")
    print(f"  Learning rate: {learning_rate}")
    print(f"  Batch size: {batch_size}")
    print(f"  Epochs: {num_epochs}")
    print(f"  Hidden layers: [{n_hidden1}, {n_hidden2}, {n_hidden3}]")
    
    # Determine the shape of the argument to be passed to the calculation graph
    X_placeholder = tf.placeholder("float", [None, n_input])
    Y_placeholder = tf.placeholder("float", [None, n_classes])
    
    # Build network
    logits = create_mnist_network(
        X_placeholder, n_input, n_hidden1, n_hidden2, n_hidden3, n_classes
    )
    
    # Objective function - softmax cross entropy for multi-class classification
    loss_op = tf.reduce_mean(
        tf.nn.softmax_cross_entropy_with_logits_v2(labels=Y_placeholder, logits=logits)
    )
    
    # Optimization method
    optimizer = tf.train.AdamOptimizer(learning_rate=learning_rate)
    train_op = optimizer.minimize(loss_op)
    
    # Estimated result - use argmax for multi-class classification
    correct_pred = tf.equal(tf.argmax(Y_placeholder, 1), tf.argmax(logits, 1))
    
    # Indicator value calculation
    accuracy = tf.reduce_mean(tf.cast(correct_pred, tf.float32))
    
    # Initialization of variable
    init = tf.global_variables_initializer()
    
    # Training history
    history = {
        'epochs': [],
        'train_loss': [],
        'val_loss': [],
        'train_acc': [],
        'val_acc': []
    }
    
    # Run calculation graph
    print("\nTraining started...")
    print("(This may take a few minutes...)")
    with tf.Session() as sess:
        sess.run(init)
        
        for epoch in range(num_epochs):
            # Create mini batch iterator for each epoch
            get_mini_batch_train = GetMiniBatch(X_train, y_train, batch_size=batch_size, seed=epoch)
            
            # Loop for each epoch
            total_batch = np.ceil(X_train.shape[0] / batch_size).astype(np.int64)
            total_loss = 0
            total_acc = 0
            
            for i, (mini_batch_x, mini_batch_y) in enumerate(get_mini_batch_train):
                # Loop for each mini-batch
                sess.run(train_op, feed_dict={
                    X_placeholder: mini_batch_x,
                    Y_placeholder: mini_batch_y
                })
                
                loss, acc = sess.run([loss_op, accuracy], feed_dict={
                    X_placeholder: mini_batch_x,
                    Y_placeholder: mini_batch_y
                })
                total_loss += loss
                total_acc += acc
            
            # Average training metrics
            total_loss /= total_batch
            total_acc /= total_batch
            
            # Validation metrics
            val_loss, val_acc = sess.run([loss_op, accuracy], feed_dict={
                X_placeholder: X_val,
                Y_placeholder: y_val
            })
            
            # Store history
            history['epochs'].append(epoch)
            history['train_loss'].append(total_loss)
            history['val_loss'].append(val_loss)
            history['train_acc'].append(total_acc)
            history['val_acc'].append(val_acc)
            
            print(f"Epoch {epoch:2d}/{num_epochs}, loss: {total_loss:.4f}, val_loss: {val_loss:.4f}, "
                  f"acc: {total_acc:.3f}, val_acc: {val_acc:.3f}")
        
        # Test accuracy
        test_acc = sess.run(accuracy, feed_dict={
            X_placeholder: X_test,
            Y_placeholder: y_test
        })
        print(f"\nTest accuracy: {test_acc:.3f}")
    
    # Save plot
    plot_training_history(
        history,
        'MNIST Digit Classification',
        'plots/mnist_accuracy.png'
    )
    
    # Generate report
    report = f"""# MNIST Digit Classification Report

## Problem Description
This model classifies handwritten digits (0-9) from the MNIST dataset. MNIST is a classic benchmark 
dataset in machine learning containing 28x28 grayscale images of handwritten digits.

## Dataset
- Total train samples: {X_train_full.shape[0]}
- Total test samples: {X_test.shape[0]}
- Input features: {n_input} (28x28 pixels, flattened)
- Classes: {n_classes} (digits 0-9)

### Split:
- Train samples: {X_train.shape[0]}
- Validation samples: {X_val.shape[0]}
- Test samples: {X_test.shape[0]}

## Model Architecture
- Input layer: {n_input} neurons (784 = 28×28 pixels)
- Hidden layer 1: {n_hidden1} neurons (ReLU activation)
- Hidden layer 2: {n_hidden2} neurons (ReLU activation)
- Hidden layer 3: {n_hidden3} neurons (ReLU activation)
- Output layer: {n_classes} neurons (Softmax)

## Hyperparameters
- Learning rate: {learning_rate}
- Batch size: {batch_size}
- Number of epochs: {num_epochs}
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
- Final train loss: {history['train_loss'][-1]:.4f}
- Final validation loss: {history['val_loss'][-1]:.4f}
- Final train accuracy: {history['train_acc'][-1]:.3f}
- Final validation accuracy: {history['val_acc'][-1]:.3f}
- **Test accuracy: {test_acc:.3f}**

## Analysis
The model successfully classifies handwritten digits with high accuracy. MNIST demonstrates:
1. How to handle image data (flattening 2D to 1D)
2. How to scale up to larger datasets
3. The need for deeper networks for more complex patterns
4. Efficient batch processing for large datasets

Training plot saved to: `plots/mnist_accuracy.png`
"""
    
    save_report(report, 'reports/summary_mnist.md')
    
    return history, test_acc


if __name__ == "__main__":
    train_mnist_model()

