"""
Utility functions for TensorFlow assignment
Includes data loading, preprocessing, and plotting helpers
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for headless environments
import matplotlib.pyplot as plt
import os


class GetMiniBatch:
    """
    Iterator to get a mini-batch
    
    Parameters
    ----------
    X : ndarray, shape (n_samples, n_features)
        Training data
    y : ndarray, shape (n_samples, n_classes) or (n_samples, 1)
        Correct answer value
    batch_size : int
        Batch size
    seed : int
        NumPy random seed
    """
    def __init__(self, X, y, batch_size=10, seed=0):
        self.batch_size = batch_size
        np.random.seed(seed)
        shuffle_index = np.random.permutation(np.arange(X.shape[0]))
        self.X = X[shuffle_index]
        self.y = y[shuffle_index]
        self._stop = np.ceil(X.shape[0] / self.batch_size).astype(int)
    
    def __len__(self):
        return self._stop
    
    def __getitem__(self, item):
        p0 = item * self.batch_size
        p1 = item * self.batch_size + self.batch_size
        return self.X[p0:p1], self.y[p0:p1]
    
    def __iter__(self):
        self._counter = 0
        return self
    
    def __next__(self):
        if self._counter >= self._stop:
            raise StopIteration()
        p0 = self._counter * self.batch_size
        p1 = self._counter * self.batch_size + self.batch_size
        self._counter += 1
        return self.X[p0:p1], self.y[p0:p1]


def load_iris_data(file_path='data/Iris.csv', binary=False):
    """
    Load and preprocess Iris dataset
    
    Parameters
    ----------
    file_path : str
        Path to Iris.csv file
    binary : bool
        If True, use only 2 classes (versicolor and virginica)
        If False, use all 3 classes
    
    Returns
    -------
    X : ndarray, shape (n_samples, 4)
        Features
    y : ndarray, shape (n_samples, n_classes)
        One-hot encoded labels
    label_names : list
        Names of the classes
    """
    df = pd.read_csv(file_path)
    
    if binary:
        # Binary classification: versicolor vs virginica
        df = df[(df["Species"] == "Iris-versicolor") | (df["Species"] == "Iris-virginica")]
        label_names = ["Iris-versicolor", "Iris-virginica"]
    else:
        # Multi-class classification: all 3 species
        label_names = ["Iris-setosa", "Iris-versicolor", "Iris-virginica"]
    
    y = df["Species"]
    X = df.loc[:, ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]]
    
    # Convert to NumPy array
    X = np.array(X)
    y = np.array(y)
    
    # Convert labels to numbers
    for i, label in enumerate(label_names):
        y[y == label] = i
    
    y = y.astype(np.int32)
    
    # One-hot encode labels
    n_classes = len(label_names)
    y_onehot = np.eye(n_classes)[y]
    
    return X, y_onehot, label_names


def load_house_prices_data(file_path='data/train.csv', features=['GrLivArea', 'YearBuilt']):
    """
    Load and preprocess House Prices dataset
    
    Parameters
    ----------
    file_path : str
        Path to train.csv file
    features : list
        List of feature column names to use
    
    Returns
    -------
    X : ndarray, shape (n_samples, n_features)
        Features
    y : ndarray, shape (n_samples, 1)
        Target variable (SalePrice)
    """
    df = pd.read_csv(file_path)
    
    # Remove rows with missing values in selected features
    df = df.dropna(subset=features + ['SalePrice'])
    
    X = df[features].values
    y = df['SalePrice'].values.reshape(-1, 1)
    
    # Normalize features
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    
    # Normalize target (makes training more stable)
    y_mean = y.mean()
    y_std = y.std()
    y = (y - y_mean) / y_std
    
    return X, y, y_mean, y_std


def load_mnist_data():
    """
    Load MNIST dataset using TensorFlow/Keras
    
    Returns
    -------
    X_train : ndarray, shape (n_train, 784)
        Training images (flattened)
    y_train : ndarray, shape (n_train, 10)
        Training labels (one-hot encoded)
    X_test : ndarray, shape (n_test, 784)
        Test images (flattened)
    y_test : ndarray, shape (n_test, 10)
        Test labels (one-hot encoded)
    """
    try:
        from tensorflow.keras.datasets import mnist
        (X_train, y_train), (X_test, y_test) = mnist.load_data()
        
        # Flatten images
        X_train = X_train.reshape(X_train.shape[0], -1).astype(np.float32) / 255.0
        X_test = X_test.reshape(X_test.shape[0], -1).astype(np.float32) / 255.0
        
        # One-hot encode labels
        y_train = np.eye(10)[y_train]
        y_test = np.eye(10)[y_test]
        
        return X_train, y_train, X_test, y_test
    except Exception as e:
        print(f"Error loading MNIST: {e}")
        print("Please ensure TensorFlow is installed with: pip install tensorflow")
        raise


def plot_training_history(history, title, save_path):
    """
    Plot training history (loss and accuracy)
    
    Parameters
    ----------
    history : dict
        Dictionary containing training history with keys:
        'train_loss', 'val_loss', 'train_acc', 'val_acc', 'epochs'
    title : str
        Title for the plot
    save_path : str
        Path to save the plot
    """
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    plt.figure(figsize=(12, 5))
    
    # Plot loss
    plt.subplot(1, 2, 1)
    plt.plot(history['epochs'], history['train_loss'], label='Train Loss')
    plt.plot(history['epochs'], history['val_loss'], label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title(f'{title} - Loss')
    plt.legend()
    plt.grid(True)
    
    # Plot accuracy
    plt.subplot(1, 2, 2)
    plt.plot(history['epochs'], history['train_acc'], label='Train Accuracy')
    plt.plot(history['epochs'], history['val_acc'], label='Val Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title(f'{title} - Accuracy')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Plot saved to {save_path}")


def plot_regression_history(history, title, save_path):
    """
    Plot regression training history (loss only)
    
    Parameters
    ----------
    history : dict
        Dictionary containing training history with keys:
        'train_loss', 'val_loss', 'epochs'
    title : str
        Title for the plot
    save_path : str
        Path to save the plot
    """
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    plt.figure(figsize=(8, 6))
    
    plt.plot(history['epochs'], history['train_loss'], label='Train Loss')
    plt.plot(history['epochs'], history['val_loss'], label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (MSE)')
    plt.title(f'{title} - Training Loss')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Plot saved to {save_path}")


def save_report(content, file_path):
    """
    Save markdown report to file
    
    Parameters
    ----------
    content : str
        Markdown content to save
    file_path : str
        Path to save the report
    """
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(content)
    print(f"Report saved to {file_path}")

