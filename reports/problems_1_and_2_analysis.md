# Problems 1 & 2: Analysis of Scratch vs TensorFlow Implementation

## Problem 1: Looking Back on Scratch Implementation

When implementing deep learning from scratch, we needed to handle the following components:

### 1. Weight Initialization
**What we needed:** Initialize all weights and biases with appropriate random values
- Typically used random normal or Xavier/He initialization
- Had to manually create weight matrices for each layer
- Had to track all parameters for updates

### 2. Forward Propagation
**What we needed:** Manually compute the output of each layer
- Matrix multiplication between inputs and weights
- Adding bias terms
- Applying activation functions
- Passing outputs through each layer sequentially

### 3. Loss Function Calculation
**What we needed:** Compute the error between predictions and actual labels
- For classification: Cross-entropy loss
- For regression: Mean Squared Error (MSE)
- Had to implement the mathematical formula ourselves

### 4. Backward Propagation
**What we needed:** Calculate gradients for all parameters
- Compute partial derivatives using chain rule
- Backpropagate errors through each layer
- Calculate gradients for weights and biases
- This was the most complex part of scratch implementation

### 5. Weight Updates
**What we needed:** Update parameters using calculated gradients
- Implement optimization algorithm (SGD, Adam, etc.)
- Apply learning rate
- Update each weight and bias
- Maintain momentum or other optimizer state variables

### 6. Epoch Loop
**What we needed:** Iterate through entire dataset multiple times
- Loop over all training epochs
- Track training progress
- Implement early stopping if needed

### 7. Mini-batch Processing
**What we needed:** Process data in small batches
- Shuffle the dataset
- Divide data into batches
- Iterate through batches
- Calculate gradients per batch

### 8. Activation Functions
**What we needed:** Apply non-linearity
- Implement ReLU, sigmoid, tanh, etc.
- Apply in forward pass
- Calculate derivatives for backward pass

### 9. Data Preprocessing
**What we needed:** Prepare data for training
- Normalize/standardize features
- Encode categorical labels
- Handle missing values
- Split into train/val/test sets

### 10. Model Evaluation
**What we needed:** Assess model performance
- Calculate accuracy for classification
- Calculate MSE/MAE for regression
- Track metrics on validation set
- Prevent overfitting

---

## Problem 2: Correspondence Between Scratch and TensorFlow

Here's how TensorFlow implements each component we needed in scratch:

### 1. Weight Initialization
**Scratch:**
```python
W1 = np.random.randn(n_input, n_hidden) * 0.01
b1 = np.zeros((1, n_hidden))
```

**TensorFlow:**
```python
weights = {
    'w1': tf.Variable(tf.random_normal([n_input, n_hidden])),
    'w2': tf.Variable(tf.random_normal([n_hidden, n_output]))
}
biases = {
    'b1': tf.Variable(tf.random_normal([n_hidden])),
    'b2': tf.Variable(tf.random_normal([n_output]))
}
```

**Correspondence:** TensorFlow uses `tf.Variable()` to create trainable parameters and `tf.random_normal()` for initialization. These variables are automatically tracked for gradient computation.

---

### 2. Forward Propagation
**Scratch:**
```python
Z1 = np.dot(X, W1) + b1
A1 = relu(Z1)
Z2 = np.dot(A1, W2) + b2
A2 = sigmoid(Z2)
```

**TensorFlow:**
```python
layer_1 = tf.add(tf.matmul(X, weights['w1']), biases['b1'])
layer_1 = tf.nn.relu(layer_1)
layer_2 = tf.matmul(layer_1, weights['w2']) + biases['b2']
output = tf.nn.sigmoid(layer_2)
```

**Correspondence:** 
- `np.dot()` → `tf.matmul()` for matrix multiplication
- `+` → `tf.add()` for addition (can also use `+`)
- Custom activation functions → `tf.nn.relu()`, `tf.nn.sigmoid()`, etc.

---

### 3. Loss Function Calculation
**Scratch:**
```python
# Binary cross-entropy
loss = -np.mean(y * np.log(y_pred) + (1 - y) * np.log(1 - y_pred))
```

**TensorFlow:**
```python
# Binary classification
loss_op = tf.reduce_mean(
    tf.nn.sigmoid_cross_entropy_with_logits(labels=Y, logits=logits)
)

# Multi-class classification
loss_op = tf.reduce_mean(
    tf.nn.softmax_cross_entropy_with_logits_v2(labels=Y, logits=logits)
)

# Regression
loss_op = tf.reduce_mean(tf.square(Y - predictions))
```

**Correspondence:**
- Manual loss calculation → Built-in `tf.nn.*_cross_entropy*()` functions
- `np.mean()` → `tf.reduce_mean()`
- TensorFlow handles numerical stability automatically

---

### 4. Backward Propagation (Gradient Calculation)
**Scratch:**
```python
# Manual gradient calculation using chain rule
dZ2 = A2 - Y
dW2 = np.dot(A1.T, dZ2) / m
db2 = np.sum(dZ2, axis=0, keepdims=True) / m

dA1 = np.dot(dZ2, W2.T)
dZ1 = dA1 * relu_derivative(Z1)
dW1 = np.dot(X.T, dZ1) / m
db1 = np.sum(dZ1, axis=0, keepdims=True) / m
```

**TensorFlow:**
```python
# Automatic differentiation - NO MANUAL GRADIENT CALCULATION!
optimizer = tf.train.AdamOptimizer(learning_rate=learning_rate)
train_op = optimizer.minimize(loss_op)
```

**Correspondence:** This is TensorFlow's BIGGEST advantage! 
- All gradient calculations are **automatic**
- Uses computational graph to track operations
- Applies chain rule automatically
- No manual derivative implementation needed
- Just call `optimizer.minimize(loss_op)` and TensorFlow handles everything

---

### 5. Weight Updates
**Scratch:**
```python
# SGD with momentum
v_W1 = beta * v_W1 + (1 - beta) * dW1
v_b1 = beta * v_b1 + (1 - beta) * db1
W1 = W1 - learning_rate * v_W1
b1 = b1 - learning_rate * v_b1
```

**TensorFlow:**
```python
optimizer = tf.train.AdamOptimizer(learning_rate=learning_rate)
train_op = optimizer.minimize(loss_op)

# In session:
sess.run(train_op, feed_dict={X: mini_batch_x, Y: mini_batch_y})
```

**Correspondence:**
- Manual update logic → `optimizer.minimize()` handles everything
- Various optimizers available: `AdamOptimizer`, `GradientDescentOptimizer`, `RMSPropOptimizer`
- TensorFlow maintains optimizer state (momentum, adaptive learning rates, etc.)

---

### 6. Epoch Loop
**Scratch:**
```python
for epoch in range(num_epochs):
    # Training logic here
    print(f"Epoch {epoch}, Loss: {loss}")
```

**TensorFlow:**
```python
for epoch in range(num_epochs):
    # Training logic here
    sess.run(train_op, feed_dict={X: mini_batch_x, Y: mini_batch_y})
```

**Correspondence:** **Still manual!** Both require explicit epoch loops. TensorFlow doesn't automate this part (in TF 1.x low-level API).

---

### 7. Mini-batch Processing
**Scratch:**
```python
indices = np.random.permutation(n_samples)
for i in range(0, n_samples, batch_size):
    batch_indices = indices[i:i+batch_size]
    X_batch = X[batch_indices]
    y_batch = y[batch_indices]
```

**TensorFlow:**
```python
class GetMiniBatch:
    def __init__(self, X, y, batch_size=10, seed=0):
        np.random.seed(seed)
        shuffle_index = np.random.permutation(np.arange(X.shape[0]))
        self.X = X[shuffle_index]
        self.y = y[shuffle_index]
        # ... iterator implementation
```

**Correspondence:** **Also mostly manual!** We created a custom `GetMiniBatch` class. TensorFlow 1.x low-level API doesn't automate this. (Note: TF 2.x has `tf.data.Dataset` which automates this better)

---

### 8. Activation Functions
**Scratch:**
```python
def relu(x):
    return np.maximum(0, x)

def sigmoid(x):
    return 1 / (1 + np.exp(-x))
```

**TensorFlow:**
```python
layer_1 = tf.nn.relu(layer_1)
output = tf.nn.sigmoid(output)
```

**Correspondence:**
- Manual implementation → Built-in `tf.nn.relu()`, `tf.nn.sigmoid()`, `tf.nn.tanh()`, etc.
- TensorFlow handles numerical stability
- Gradients are automatically computed in backprop

---

### 9. Data Preprocessing
**Scratch & TensorFlow:**
Both typically use NumPy/Pandas for this:
```python
X = (X - X.mean()) / X.std()  # Normalization
y = np.eye(n_classes)[y]       # One-hot encoding
```

**Correspondence:** **Very similar!** Data preprocessing is usually done with NumPy/Pandas in both cases. TensorFlow 1.x doesn't provide much advantage here.

---

### 10. Model Evaluation
**Scratch:**
```python
predictions = forward_propagation(X_test)
accuracy = np.mean((predictions > 0.5) == y_test)
```

**TensorFlow:**
```python
correct_pred = tf.equal(tf.argmax(Y, 1), tf.argmax(logits, 1))
accuracy = tf.reduce_mean(tf.cast(correct_pred, tf.float32))

# In session:
acc = sess.run(accuracy, feed_dict={X: X_test, Y: y_test})
```

**Correspondence:**
- Manual comparison → `tf.equal()` for comparison
- Manual averaging → `tf.reduce_mean()`
- More complex logic for multi-class: `tf.argmax()`

---

## Summary: Key Differences

### What TensorFlow Automates:
1. ✅ **Gradient calculation** (biggest benefit!)
2. ✅ **Weight updates** (optimizer handles it)
3. ✅ **Activation functions** (built-in, optimized)
4. ✅ **Loss functions** (built-in, numerically stable)
5. ✅ **GPU acceleration** (automatic if available)

### What's Still Manual in TensorFlow 1.x:
1. ❌ **Epoch loops** (still need `for epoch in range()`)
2. ❌ **Mini-batch creation** (custom iterator class)
3. ❌ **Data preprocessing** (still use NumPy/Pandas)
4. ❌ **Model architecture** (still define layers manually)
5. ❌ **Session management** (need `with tf.Session()`)

### Overall Benefits of TensorFlow:
- **Automatic differentiation** - No manual backpropagation!
- **Computational graph** - Optimizes operations
- **GPU support** - Massive speedup for large models
- **Built-in optimizers** - Adam, RMSProp, etc.
- **Numerical stability** - Better handling of edge cases
- **Production ready** - Easier to deploy

---

## Conclusion

TensorFlow's main advantage over scratch implementation is **automatic differentiation**. We don't need to manually calculate gradients using the chain rule, which is error-prone and time-consuming. However, in TensorFlow 1.x low-level API, we still need to:
- Define the network architecture manually
- Create epoch loops
- Handle mini-batch processing
- Manage sessions

This gives us a good understanding of what's happening under the hood, which is the learning objective of this assignment!

