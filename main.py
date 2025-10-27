"""
TensorFlow Assignment - Main Entry Point
This script runs all three problems:
- Problem 3: Iris 3-class classification
- Problem 4: House Prices regression
- Problem 5: MNIST digit classification
"""
import os
import sys
import argparse

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.iris_model import train_iris_model
from src.house_prices_model import train_house_prices_model
from src.mnist_model import train_mnist_model


def check_data_files():
    """Check if required data files exist and provide download instructions"""
    data_dir = 'data'
    required_files = {
        'Iris.csv': 'https://www.kaggle.com/datasets/uciml/iris',
        'train.csv': 'https://www.kaggle.com/c/house-prices-advanced-regression-techniques/data'
    }
    
    missing_files = []
    for filename, url in required_files.items():
        filepath = os.path.join(data_dir, filename)
        if not os.path.exists(filepath):
            missing_files.append((filename, url))
    
    if missing_files:
        print("=" * 70)
        print("MISSING DATA FILES")
        print("=" * 70)
        print("\nThe following data files are required but not found:\n")
        for filename, url in missing_files:
            print(f"  • {filename}")
            print(f"    Download from: {url}")
            print(f"    Place in: {data_dir}/{filename}\n")
        print("=" * 70)
        return False
    
    return True


def run_all_models():
    """Run all three models in sequence"""
    print("\n" + "=" * 70)
    print(" TensorFlow Assignment - Running All Models")
    print("=" * 70)
    
    # Check for required data files
    if not check_data_files():
        print("\nPlease download the required data files before running.")
        print("MNIST will be downloaded automatically when running Problem 5.\n")
        response = input("Continue anyway? (y/n): ")
        if response.lower() != 'y':
            return
    
    results = {}
    
    # Problem 3: Iris Classification
    try:
        print("\n\n")
        history_iris, test_acc_iris = train_iris_model()
        results['iris'] = {'history': history_iris, 'test_acc': test_acc_iris}
        print("\n[OK] Problem 3 completed successfully!")
    except FileNotFoundError as e:
        print(f"\n[FAIL] Problem 3 failed: {e}")
        print("  Please ensure Iris.csv is in the data/ folder")
    except Exception as e:
        print(f"\n[FAIL] Problem 3 failed with error: {e}")
    
    # Problem 4: House Prices Regression
    try:
        print("\n\n")
        history_house, test_metrics_house = train_house_prices_model()
        results['house_prices'] = {'history': history_house, 'metrics': test_metrics_house}
        print("\n[OK] Problem 4 completed successfully!")
    except FileNotFoundError as e:
        print(f"\n[FAIL] Problem 4 failed: {e}")
        print("  Please ensure train.csv is in the data/ folder")
    except Exception as e:
        print(f"\n[FAIL] Problem 4 failed with error: {e}")
    
    # Problem 5: MNIST Classification
    try:
        print("\n\n")
        history_mnist, test_acc_mnist = train_mnist_model()
        results['mnist'] = {'history': history_mnist, 'test_acc': test_acc_mnist}
        print("\n[OK] Problem 5 completed successfully!")
    except Exception as e:
        print(f"\n[FAIL] Problem 5 failed with error: {e}")
    
    # Print summary
    print("\n\n" + "=" * 70)
    print(" SUMMARY OF RESULTS")
    print("=" * 70)
    
    if 'iris' in results:
        print(f"\nProblem 3 - Iris Classification:")
        print(f"  Test Accuracy: {results['iris']['test_acc']:.3f}")
        print(f"  Report: reports/summary_iris.md")
        print(f"  Plot: plots/iris_training.png")
    
    if 'house_prices' in results:
        print(f"\nProblem 4 - House Prices Regression:")
        print(f"  Test MSE: ${results['house_prices']['metrics']['mse']:.2f}")
        print(f"  Test MAE: ${results['house_prices']['metrics']['mae']:.2f}")
        print(f"  Report: reports/summary_house_prices.md")
        print(f"  Plot: plots/house_prices_loss.png")
    
    if 'mnist' in results:
        print(f"\nProblem 5 - MNIST Classification:")
        print(f"  Test Accuracy: {results['mnist']['test_acc']:.3f}")
        print(f"  Report: reports/summary_mnist.md")
        print(f"  Plot: plots/mnist_accuracy.png")
    
    print("\n" + "=" * 70)
    print(" All tasks completed!")
    print("=" * 70 + "\n")


def main():
    """Main function with command line argument parsing"""
    parser = argparse.ArgumentParser(
        description='TensorFlow Assignment - Deep Learning with Multiple Datasets'
    )
    parser.add_argument(
        '--model',
        type=str,
        choices=['iris', 'house_prices', 'mnist', 'all'],
        default='all',
        help='Which model to run (default: all)'
    )
    
    args = parser.parse_args()
    
    if args.model == 'all':
        run_all_models()
    elif args.model == 'iris':
        print("\nRunning Problem 3: Iris Classification\n")
        train_iris_model()
    elif args.model == 'house_prices':
        print("\nRunning Problem 4: House Prices Regression\n")
        train_house_prices_model()
    elif args.model == 'mnist':
        print("\nRunning Problem 5: MNIST Classification\n")
        train_mnist_model()


if __name__ == "__main__":
    main()

