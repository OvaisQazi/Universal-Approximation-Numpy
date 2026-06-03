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

$$f_1(x) = \chi_{[-1,0]}(x) - \chi_{(0,\frac{1}{3}]}(x) + \chi_{(\frac{1}{3},\frac{1}{2}]}(x) - \chi_{(\frac{1}{2},1]}(x)$$

### Smooth Function

$$f_2(x) = \sin(4x)$$

## Network

$$\ell_{(c_0,c_1,b1,a_1)}(x, y) = \left(y - \left(c_0 + c_1 \tanh(b_1 + a_1 x)\right)\right)^2$$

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