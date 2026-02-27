# CineMate Logistic Regression (1-Input Model)

## Overview

This project implements a **binary classification model from scratch** using **logistic regression** with only **one input feature**. No external machine learning libraries like `scikit-learn` are used — everything is built using **pure Python and NumPy**, including:

- Sigmoid function
- Cost function (binary cross-entropy)
- Gradient computation
- Gradient descent
- Prediction

The goal is to understand **how logistic regression works mathematically**, visualize the decision boundary, and test the model on a dataset.

---

## 1. Data

The dataset consists of:

- **X** → one real-valued feature per sample
- **y** → binary class labels `{0, 1}`

Example:

| x   | y |
|-----|---|
| 0.5 | 0 |
| 1.2 | 0 |
| 2.3 | 1 |
| 1.8 | 1 |
| 2.5 | 1 |

---

## 2. Model

### Logistic Regression

The model computes a **linear combination** of the input feature:

\[ z = w \cdot x + b \]

Then applies the **sigmoid function** to get the probability of class 1:

\[ g(x) = \sigma(z) = \frac{1}{1 + e^{- (wx + b)}} \]

- `w` → weight  
- `b` → bias

**Prediction rule:**

\[ \hat{y} = \begin{cases} 1 & g(x) \ge 0.5 \\ 0 & g(x) < 0.5 \end{cases} \]

---

## 3. Cost Function

We use **binary cross-entropy (log loss)**:

\[ J(w,b) = \frac{1}{m} \sum_{i=1}^{m} [-y^{(i)} \log(g^{(i)}) - (1-y^{(i)}) \log(1-g^{(i)})] \]

Where `m` = number of samples.

- Cost close to **0** → model predictions almost perfect
- Cost ≈ 0.3 → good prediction for 1D data
- Cost ≈ 0.693 → random guessing

The cost is minimized during **gradient descent**.

---

## 4. Gradients

Using the **chain rule**, the derivatives of the cost with respect to `w` and `b` are:

\[ \frac{\partial J}{\partial w} = \frac{1}{m} \sum_{i=1}^m (g^{(i)} - y^{(i)}) x^{(i)} \]

\[ \frac{\partial J}{\partial b} = \frac{1}{m} \sum_{i=1}^m (g^{(i)} - y^{(i)}) \]

- `(g - y)` → error
- Multiply by `x` for `dw` because `z = wx + b`

---

## 5. Gradient Descent

We iteratively update parameters:

\[ w := w - \alpha \frac{\partial J}{\partial w} \]
\[ b := b - \alpha \frac{\partial J}{\partial b} \]

- `alpha` → learning rate  
- `num_iters` → number of iterations

This moves the **decision boundary** to reduce the cost.

---

## 6. Prediction

```python
import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def predict(x, w, b):
    g = sigmoid(w * x + b)
    return (g >= 0.5).astype(int)
```

- Returns 0 or 1 for each input sample
- Can also return probabilities using the sigmoid output

---

## 7. Visualization

**1D logistic regression** visualization:

```python
import matplotlib.pyplot as plt

# Decision boundary
decision_x = -b / w

# x values for sigmoid curve
x_line = np.linspace(min(x_test)-1, max(x_test)+1, 200)
y_line = sigmoid(w * x_line + b)

plt.scatter(x_test, y_test, color='red', label='Test data')
plt.plot(x_line, y_line, color='blue', label='Sigmoid curve')
plt.axvline(decision_x, color='green', linestyle='--', label='Decision boundary')
plt.xlabel('x')
plt.ylabel('Probability / Class')
plt.legend()
plt.show()
```

- Red points → actual test data
- Blue curve → model probability
- Green dashed line → threshold at g(x)=0.5

---

## 8. Testing

- Compute **test cost** using `cost_function(x_test, y_test, w, b)`
- Example test cost: `0.3269` → good for 1D logistic regression
- Evaluate accuracy:

```python
preds = predict(x_test, w, b)
accuracy = np.mean(preds == y_test)
print('Test Accuracy:', accuracy)
```

---

## 9. Summary

This project demonstrates:

- How **logistic regression works from scratch**
- Manual computation of **gradients and gradient descent**
- Use of **binary cross-entropy loss**
- Visualization of **decision boundary and sigmoid curve**
- Testing on a **real dataset**

This forms a foundation for more advanced models like **neural networks** and **deep learning**.

