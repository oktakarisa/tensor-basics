# House Prices Regression Report

## Problem Description
This model predicts house sale prices based on selected features using regression.

## Dataset
- Total samples: 1460
- Features: 2 (GrLivArea, YearBuilt)
- Target: SalePrice
  - Mean: $180921.20
  - Std: $79415.29
- Train samples: 934
- Validation samples: 234
- Test samples: 292

## Model Architecture
- Input layer: 2 neurons
- Hidden layer 1: 64 neurons (ReLU activation)
- Hidden layer 2: 32 neurons (ReLU activation)
- Output layer: 1 neuron (Linear activation)

## Hyperparameters
- Learning rate: 0.001
- Batch size: 32
- Number of epochs: 200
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
- Final train loss (normalized): 0.265903
- Final validation loss (normalized): 0.210033
- **Train MSE: $1677042977.20**
- **Train MAE: $27103.70**
- **Test MSE: $2481822095.87**
- **Test MAE: $28087.00**

## Analysis
The model successfully predicts house prices using the selected features. The Mean Absolute Error (MAE) 
indicates the average prediction error in dollars. Lower MSE and MAE values indicate better model performance.

Training plot saved to: `plots/house_prices_loss.png`
