"""
Problem 3: Iris 3-class classification using TensorFlow
Implements a neural network for classifying all three Iris species
"""
import numpy as np
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
from sklearn.model_selection import train_test_split
from src.utils import GetMiniBatch, load_iris_data, plot_training_history, save_report


def create_iris_network(x, n_input, n_hidden1, n_hidden2, n_classes):
    """
    Create a 3-layer neural network for Iris classification
    
    Parameters
    ----------
    x : tf.placeholder
        Input placeholder
    n_input : int
        Number of input features
    n_hidden1 : int
        Number of neurons in first hidden layer
    n_hidden2 : int
        Number of neurons in second hidden layer
    n_classes : int
        Number of output classes
    
    Returns
    -------
    logits : tf.Tensor
        Output logits
    """
    tf.set_random_seed(0)
    
    # Declaration of weights and biases
    weights = {
        'w1': tf.Variable(tf.random_normal([n_input, n_hidden1])),
        'w2': tf.Variable(tf.random_normal([n_hidden1, n_hidden2])),
        'w3': tf.Variable(tf.random_normal([n_hidden2, n_classes]))
    }
    
    biases = {
        'b1': tf.Variable(tf.random_normal([n_hidden1])),
        'b2': tf.Variable(tf.random_normal([n_hidden2])),
        'b3': tf.Variable(tf.random_normal([n_classes]))
    }
    
    # Layer 1
    layer_1 = tf.add(tf.matmul(x, weights['w1']), biases['b1'])
    layer_1 = tf.nn.relu(layer_1)
    
    # Layer 2
    layer_2 = tf.add(tf.matmul(layer_1, weights['w2']), biases['b2'])
    layer_2 = tf.nn.relu(layer_2)
    
    # Output layer
    layer_output = tf.matmul(layer_2, weights['w3']) + biases['b3']
    
    return layer_output


def train_iris_model(data_path='data/Iris.csv'):
    """
    Train Iris 3-class classification model
    
    Parameters
    ----------
    data_path : str
        Path to Iris.csv file
    
    Returns
    -------
    history : dict
        Training history containing loss and accuracy
    test_acc : float
        Test set accuracy
    """
    print("=" * 60)
    print("Problem 3: Iris 3-Class Classification")
    print("=" * 60)
    
    # Load dataset (all 3 classes)
    X, y, label_names = load_iris_data(data_path, binary=False)
    print(f"\nDataset loaded: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Classes: {label_names}")
    
    # Split into train and test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=0
    )
    
    # Further split train into train and val
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=0
    )
    
    print(f"Train set: {X_train.shape[0]} samples")
    print(f"Validation set: {X_val.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    
    # Hyperparameter settings
    learning_rate = 0.001
    batch_size = 10
    num_epochs = 150
    n_hidden1 = 50
    n_hidden2 = 100
    n_input = X_train.shape[1]
    n_samples = X_train.shape[0]
    n_classes = y_train.shape[1]  # 3 classes
    
    print(f"\nHyperparameters:")
    print(f"  Learning rate: {learning_rate}")
    print(f"  Batch size: {batch_size}")
    print(f"  Epochs: {num_epochs}")
    print(f"  Hidden layers: [{n_hidden1}, {n_hidden2}]")
    
    # Determine the shape of the argument to be passed to the calculation graph
    X_placeholder = tf.placeholder("float", [None, n_input])
    Y_placeholder = tf.placeholder("float", [None, n_classes])
    
    # Create mini batch iterator
    get_mini_batch_train = GetMiniBatch(X_train, y_train, batch_size=batch_size)
    
    # Build network
    logits = create_iris_network(
        X_placeholder, n_input, n_hidden1, n_hidden2, n_classes
    )
    
    # Objective function - use softmax cross entropy for multi-class classification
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
    with tf.Session() as sess:
        sess.run(init)
        
        for epoch in range(num_epochs):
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
            
            if epoch % 20 == 0 or epoch == num_epochs - 1:
                print(f"Epoch {epoch:3d}, loss: {total_loss:.4f}, val_loss: {val_loss:.4f}, "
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
        'Iris 3-Class Classification',
        'plots/iris_training.png'
    )
    
    # Generate report
    report = f"""# Iris 3-Class Classification Report

## Problem Description
This model classifies all three species of Iris flowers:
- Iris-setosa
- Iris-versicolor
- Iris-virginica

## Dataset
- Total samples: {X.shape[0]}
- Features: 4 (SepalLengthCm, SepalWidthCm, PetalLengthCm, PetalWidthCm)
- Classes: 3
- Train samples: {X_train.shape[0]}
- Validation samples: {X_val.shape[0]}
- Test samples: {X_test.shape[0]}

## Model Architecture
- Input layer: 4 neurons
- Hidden layer 1: {n_hidden1} neurons (ReLU activation)
- Hidden layer 2: {n_hidden2} neurons (ReLU activation)
- Output layer: {n_classes} neurons (Softmax)

## Hyperparameters
- Learning rate: {learning_rate}
- Batch size: {batch_size}
- Number of epochs: {num_epochs}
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
- Final train loss: {history['train_loss'][-1]:.4f}
- Final validation loss: {history['val_loss'][-1]:.4f}
- Final train accuracy: {history['train_acc'][-1]:.3f}
- Final validation accuracy: {history['val_acc'][-1]:.3f}
- **Test accuracy: {test_acc:.3f}**

## Analysis
The model successfully classifies all three Iris species with high accuracy. The use of softmax cross-entropy 
loss and argmax for prediction are the key changes needed for multi-class classification compared to binary 
classification.

Training plot saved to: `plots/iris_training.png`
"""
    
    save_report(report, 'reports/summary_iris.md')
    
    return history, test_acc


if __name__ == "__main__":
    train_iris_model()

