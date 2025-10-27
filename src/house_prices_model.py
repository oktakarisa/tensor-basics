"""
Problem 4: House Prices regression using TensorFlow
Implements a neural network for predicting house prices
"""
import numpy as np
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
from sklearn.model_selection import train_test_split
from src.utils import GetMiniBatch, load_house_prices_data, plot_regression_history, save_report


def create_regression_network(x, n_input, n_hidden1, n_hidden2, n_output):
    """
    Create a 3-layer neural network for regression
    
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
    n_output : int
        Number of output values (1 for regression)
    
    Returns
    -------
    output : tf.Tensor
        Output predictions
    """
    tf.set_random_seed(0)
    
    # Declaration of weights and biases
    weights = {
        'w1': tf.Variable(tf.random_normal([n_input, n_hidden1], stddev=0.1)),
        'w2': tf.Variable(tf.random_normal([n_hidden1, n_hidden2], stddev=0.1)),
        'w3': tf.Variable(tf.random_normal([n_hidden2, n_output], stddev=0.1))
    }
    
    biases = {
        'b1': tf.Variable(tf.zeros([n_hidden1])),
        'b2': tf.Variable(tf.zeros([n_hidden2])),
        'b3': tf.Variable(tf.zeros([n_output]))
    }
    
    # Layer 1
    layer_1 = tf.add(tf.matmul(x, weights['w1']), biases['b1'])
    layer_1 = tf.nn.relu(layer_1)
    
    # Layer 2
    layer_2 = tf.add(tf.matmul(layer_1, weights['w2']), biases['b2'])
    layer_2 = tf.nn.relu(layer_2)
    
    # Output layer (no activation for regression)
    output = tf.matmul(layer_2, weights['w3']) + biases['b3']
    
    return output


def calculate_metrics(sess, predictions, X_ph, Y_ph, X, y, y_mean, y_std):
    """
    Calculate MSE and MAE in original scale
    
    Parameters
    ----------
    sess : tf.Session
        TensorFlow session
    predictions : tf.Tensor
        Model predictions
    X_ph : tf.placeholder
        Input placeholder
    Y_ph : tf.placeholder
        Target placeholder
    X : ndarray
        Input data
    y : ndarray
        Target data (normalized)
    y_mean : float
        Mean of original targets
    y_std : float
        Std of original targets
    
    Returns
    -------
    mse : float
        Mean squared error
    mae : float
        Mean absolute error
    """
    y_pred_norm = sess.run(predictions, feed_dict={X_ph: X})
    
    # Denormalize predictions and targets
    y_pred = y_pred_norm * y_std + y_mean
    y_true = y * y_std + y_mean
    
    mse = np.mean((y_true - y_pred) ** 2)
    mae = np.mean(np.abs(y_true - y_pred))
    
    return mse, mae


def train_house_prices_model(data_path='data/train.csv', features=['GrLivArea', 'YearBuilt']):
    """
    Train House Prices regression model
    
    Parameters
    ----------
    data_path : str
        Path to train.csv file
    features : list
        List of feature names to use
    
    Returns
    -------
    history : dict
        Training history containing loss
    test_metrics : dict
        Test set metrics (MSE, MAE)
    """
    print("=" * 60)
    print("Problem 4: House Prices Regression")
    print("=" * 60)
    
    # Load dataset
    X, y, y_mean, y_std = load_house_prices_data(data_path, features=features)
    print(f"\nDataset loaded: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Features: {features}")
    print(f"Target: SalePrice")
    print(f"  Mean: ${y_mean:.2f}")
    print(f"  Std: ${y_std:.2f}")
    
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
    batch_size = 32
    num_epochs = 200
    n_hidden1 = 64
    n_hidden2 = 32
    n_input = X_train.shape[1]
    n_samples = X_train.shape[0]
    n_output = 1  # Regression output
    
    print(f"\nHyperparameters:")
    print(f"  Learning rate: {learning_rate}")
    print(f"  Batch size: {batch_size}")
    print(f"  Epochs: {num_epochs}")
    print(f"  Hidden layers: [{n_hidden1}, {n_hidden2}]")
    
    # Determine the shape of the argument to be passed to the calculation graph
    X_placeholder = tf.placeholder("float", [None, n_input])
    Y_placeholder = tf.placeholder("float", [None, n_output])
    
    # Create mini batch iterator
    get_mini_batch_train = GetMiniBatch(X_train, y_train, batch_size=batch_size)
    
    # Build network
    predictions = create_regression_network(
        X_placeholder, n_input, n_hidden1, n_hidden2, n_output
    )
    
    # Objective function - use MSE for regression
    loss_op = tf.reduce_mean(tf.square(Y_placeholder - predictions))
    
    # Optimization method
    optimizer = tf.train.AdamOptimizer(learning_rate=learning_rate)
    train_op = optimizer.minimize(loss_op)
    
    # Initialization of variable
    init = tf.global_variables_initializer()
    
    # Training history
    history = {
        'epochs': [],
        'train_loss': [],
        'val_loss': [],
        'train_acc': [],  # Not used for regression but kept for compatibility
        'val_acc': []     # Not used for regression but kept for compatibility
    }
    
    # Run calculation graph
    print("\nTraining started...")
    with tf.Session() as sess:
        sess.run(init)
        
        for epoch in range(num_epochs):
            # Loop for each epoch
            total_batch = np.ceil(X_train.shape[0] / batch_size).astype(np.int64)
            total_loss = 0
            
            for i, (mini_batch_x, mini_batch_y) in enumerate(get_mini_batch_train):
                # Loop for each mini-batch
                sess.run(train_op, feed_dict={
                    X_placeholder: mini_batch_x,
                    Y_placeholder: mini_batch_y
                })
                
                loss = sess.run(loss_op, feed_dict={
                    X_placeholder: mini_batch_x,
                    Y_placeholder: mini_batch_y
                })
                total_loss += loss
            
            # Average training loss
            total_loss /= total_batch
            
            # Validation loss
            val_loss = sess.run(loss_op, feed_dict={
                X_placeholder: X_val,
                Y_placeholder: y_val
            })
            
            # Store history
            history['epochs'].append(epoch)
            history['train_loss'].append(total_loss)
            history['val_loss'].append(val_loss)
            history['train_acc'].append(0)  # Placeholder
            history['val_acc'].append(0)    # Placeholder
            
            if epoch % 25 == 0 or epoch == num_epochs - 1:
                print(f"Epoch {epoch:3d}, train_loss: {total_loss:.6f}, val_loss: {val_loss:.6f}")
        
        # Calculate test metrics in original scale
        test_mse, test_mae = calculate_metrics(
            sess, predictions, X_placeholder, Y_placeholder, 
            X_test, y_test, y_mean, y_std
        )
        train_mse, train_mae = calculate_metrics(
            sess, predictions, X_placeholder, Y_placeholder,
            X_train, y_train, y_mean, y_std
        )
        
        print(f"\nTrain MSE: ${train_mse:.2f}, MAE: ${train_mae:.2f}")
        print(f"Test MSE: ${test_mse:.2f}, MAE: ${test_mae:.2f}")
    
    # Save plot
    plot_regression_history(
        history,
        'House Prices Regression',
        'plots/house_prices_loss.png'
    )
    
    # Generate report
    report = f"""# House Prices Regression Report

## Problem Description
This model predicts house sale prices based on selected features using regression.

## Dataset
- Total samples: {X.shape[0]}
- Features: {len(features)} ({', '.join(features)})
- Target: SalePrice
  - Mean: ${y_mean:.2f}
  - Std: ${y_std:.2f}
- Train samples: {X_train.shape[0]}
- Validation samples: {X_val.shape[0]}
- Test samples: {X_test.shape[0]}

## Model Architecture
- Input layer: {n_input} neurons
- Hidden layer 1: {n_hidden1} neurons (ReLU activation)
- Hidden layer 2: {n_hidden2} neurons (ReLU activation)
- Output layer: {n_output} neuron (Linear activation)

## Hyperparameters
- Learning rate: {learning_rate}
- Batch size: {batch_size}
- Number of epochs: {num_epochs}
- Optimizer: Adam

## Key Differences from Classification
1. **Loss function**: Changed from cross-entropy to Mean Squared Error (MSE)
   - MSE = mean((y_true - y_pred)²)
   - Suitable for continuous value prediction

2. **Output layer**: Single neuron with no activation (linear output)
   - Classification: Multiple neurons with softmax
   - Regression: Single neuron, outputs continuous value

3. **Evaluation metrics**: MSE and MAE instead of accuracy
   - MSE: Mean Squared Error
   - MAE: Mean Absolute Error

4. **Output range**: Unbounded continuous values
   - Classification: Discrete classes with probabilities [0, 1]
   - Regression: Can output any real number

## Results
- Final train loss (normalized): {history['train_loss'][-1]:.6f}
- Final validation loss (normalized): {history['val_loss'][-1]:.6f}
- **Train MSE: ${train_mse:.2f}**
- **Train MAE: ${train_mae:.2f}**
- **Test MSE: ${test_mse:.2f}**
- **Test MAE: ${test_mae:.2f}**

## Analysis
The model successfully predicts house prices using the selected features. The Mean Absolute Error (MAE) 
indicates the average prediction error in dollars. Lower MSE and MAE values indicate better model performance.

Training plot saved to: `plots/house_prices_loss.png`
"""
    
    save_report(report, 'reports/summary_house_prices.md')
    
    test_metrics = {
        'mse': test_mse,
        'mae': test_mae
    }
    
    return history, test_metrics


if __name__ == "__main__":
    train_house_prices_model()

