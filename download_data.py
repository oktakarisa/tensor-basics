"""
Helper script to download required datasets for the TensorFlow assignment
"""
import os
import sys
import urllib.request
import pandas as pd

# Fix Windows console encoding
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8')

def download_iris():
    """Download Iris dataset from UCI ML Repository"""
    print("Downloading Iris dataset...")
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data"
    
    try:
        # Download the data
        data = urllib.request.urlopen(url).read().decode('utf-8')
        
        # Convert to pandas DataFrame
        lines = [line.split(',') for line in data.strip().split('\n') if line]
        columns = ['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm', 'Species']
        
        df = pd.DataFrame(lines, columns=columns)
        
        # Add Id column
        df.insert(0, 'Id', range(1, len(df) + 1))
        
        # Save to CSV
        os.makedirs('data', exist_ok=True)
        df.to_csv('data/Iris.csv', index=False)
        
        print(f"[OK] Iris.csv downloaded successfully! ({len(df)} samples)")
        return True
        
    except Exception as e:
        print(f"[ERROR] Failed to download Iris dataset: {e}")
        print("  Please download manually from: https://www.kaggle.com/datasets/uciml/iris")
        return False


def check_house_prices():
    """Check if House Prices dataset exists"""
    if os.path.exists('data/train.csv'):
        df = pd.read_csv('data/train.csv')
        print(f"[OK] House Prices train.csv found! ({len(df)} samples)")
        return True
    else:
        print("[NOT FOUND] House Prices train.csv not found.")
        print("  Please download from: https://www.kaggle.com/c/house-prices-advanced-regression-techniques/data")
        print("  Save as: data/train.csv")
        return False


def main():
    """Main function to download all datasets"""
    print("=" * 60)
    print("TensorFlow Assignment - Data Download Helper")
    print("=" * 60)
    print()
    
    # Download Iris
    iris_ok = download_iris()
    print()
    
    # Check House Prices
    house_ok = check_house_prices()
    print()
    
    # MNIST info
    print("[INFO] MNIST dataset:")
    print("  Will be auto-downloaded by TensorFlow when running the model")
    print()
    
    # Summary
    print("=" * 60)
    print("Summary:")
    print("=" * 60)
    if iris_ok:
        print("[OK] Iris dataset: Ready")
    else:
        print("[MISSING] Iris dataset: Manual download required")
    
    if house_ok:
        print("[OK] House Prices dataset: Ready")
    else:
        print("[MISSING] House Prices dataset: Manual download required")
    
    print("[OK] MNIST dataset: Will auto-download")
    print()
    
    if iris_ok and house_ok:
        print("SUCCESS: All datasets ready! You can now run:")
        print("   python main.py")
    elif iris_ok:
        print("PARTIAL: You can run Iris and MNIST models:")
        print("   python main.py --model iris")
        print("   python main.py --model mnist")
    else:
        print("WARNING: Please download missing datasets to run all models")
    print()


if __name__ == "__main__":
    main()

