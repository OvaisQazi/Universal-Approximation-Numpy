# Universal Approximation with NumPy

From-scratch implementation of the Universal Approximation Theorem using a single-hidden-layer neural network with **tanh activations**. The network is trained using **mini-batch SGD** with manually derived gradients (via the chain rule) to approximate both discontinuous and smooth functions.

## Features

- Pure NumPy implementation
- One-hidden-layer neural network
- Manual forward and backward propagation
- Mini-batch SGD training
- MSE and Supremum Norm evaluation
- Function approximation experiments with varying hidden-layer widths

## Target Functions

### Piecewise Step Function

\[
f_1(x)=
\begin{cases}
1, & -1 \le x \le 0\\
-1, & 0 < x \le \frac13\\
1, & \frac13 < x \le \frac12\\
-1, & \frac12 < x \le 1
\end{cases}
\]

### Smooth Function

\[
f_2(x)=\sin(4x)
\]

## Network

\[
g_M(x) = c_0 + \sum_{i=1}^{M} c_i \tanh(a_i x + b_i)
\]

where \(M\) is the number of hidden neurons.

## Installation

```bash
pip install numpy matplotlib
```

## Run

```bash
python main.py
```

Default experiment settings:

```python
M_values = [2, 5, 10, 20, 50]
lr = 0.05
epochs = 500
batch_size = 32
```

## Results

### Training Loss History

![Loss History](loss_history.svg)

### Test Metrics Across Hidden-Layer Sizes

![Test Metrics](test_metrics.svg)

## Key Observation

As the number of hidden neurons increases, the network generally achieves lower approximation error on both the discontinuous step function and the smooth sinusoidal function, illustrating the practical effect of the Universal Approximation Theorem.

## Technologies

- Python
- NumPy
- Matplotlib