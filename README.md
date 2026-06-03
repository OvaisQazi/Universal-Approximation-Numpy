# Universal Approximation with NumPy

From-scratch implementation of the Universal Approximation Theorem using a one-hidden-layer neural network with **tanh activations**, trained via **mini-batch Stochastic Gradient Descent (SGD)**. The project demonstrates how increasing the number of hidden neurons improves the network's ability to approximate both discontinuous and smooth functions.

## Overview

The Universal Approximation Theorem states that a feedforward neural network with a single hidden layer and a sufficient number of neurons can approximate any continuous function on a compact domain to arbitrary accuracy.

This project implements:

- A fully connected neural network with one hidden layer
- Hyperbolic tangent (`tanh`) activation functions
- Manual forward propagation
- Analytically derived gradients using the chain rule
- Mini-batch SGD optimization
- Evaluation using:
  - Mean Squared Error (MSE)
  - Supremum Norm (Maximum Absolute Error)

No deep learning frameworks are used. Everything is implemented directly with NumPy.

---

## Functions Approximated

### 1. Piecewise Step Function

\[
f_1(x)=
\begin{cases}
1, & -1 \le x \le 0\\
-1, & 0 < x \le \frac13\\
1, & \frac13 < x \le \frac12\\
-1, & \frac12 < x \le 1
\end{cases}
\]

This function is discontinuous and tests the network's ability to approximate sharp transitions.

### 2. Smooth Sinusoidal Function

\[
f_2(x)=\sin(4x)
\]

This function is smooth and demonstrates approximation of continuous nonlinear functions.

---

## Network Architecture

Input:

\[
x \in \mathbb{R}
\]

Hidden Layer:

\[
h_i = \tanh(a_i x + b_i)
\]

Output Layer:

\[
g_M(x) = c_0 + \sum_{i=1}^{M} c_i h_i
\]

where:

- \(M\) = number of hidden neurons
- \(a_i\) = hidden layer weights
- \(b_i\) = hidden layer biases
- \(c_i\) = output weights
- \(c_0\) = output bias

---

## Training

The network is trained using:

- Mini-batch SGD
- Learning rate: `0.05`
- Epochs: `500`
- Batch size: `32`

Gradients are derived manually using the chain rule rather than automatic differentiation.

---

## Project Structure

```text
.
├── main.py
├── loss_history.svg
├── test_metrics.svg
└── README.md
```

---

## Requirements

Install dependencies:

```bash
pip install numpy matplotlib
```

---

## Running the Experiment

```bash
python main.py
```

The script trains networks with varying hidden-layer sizes:

```python
M_values = [2, 5, 10, 20, 50]
```

For each value of `M`, the network is trained on both target functions and evaluated on a test set.

---

## Outputs

### Loss History

Tracks:

- Mean Squared Error (MSE)
- Supremum Norm

Generated file:

```text
loss_history.svg
```

This plot shows convergence behavior during training for each network size.

---

### Test Metrics

Generated file:

```text
test_metrics.svg
```

This plot compares:

- Test MSE
- Test Supremum Norm

across different hidden-layer widths.

---

## Experimental Goals

This implementation investigates:

- How approximation quality changes as the number of hidden neurons increases.
- Differences between approximating smooth and discontinuous functions.
- The practical implications of the Universal Approximation Theorem.
- The effectiveness of manually derived gradients in training neural networks.

---

## Key Learning Outcomes

- Neural networks can approximate highly nonlinear functions using only a single hidden layer.
- Larger hidden layers generally provide better approximation capability.
- Smooth functions are typically easier to approximate than discontinuous step functions.
- The Universal Approximation Theorem guarantees representational power, but training quality still depends on optimization and network size.

---

## Example Configuration

```python
M_values = [2, 5, 10, 20, 50]

lr = 0.05
epochs = 500
batch_size = 32

n_train = 1000
n_test = 500
```

---

## Technologies Used

- Python
- NumPy
- Matplotlib

---

## Future Improvements

- Vectorized gradient computation for faster training
- Additional activation functions (ReLU, Sigmoid)
- Gradient checking via finite differences
- Multiple hidden layers
- Adam and Momentum optimizers
- Approximation of higher-dimensional functions

---

## License

This project is provided for educational and research purposes.