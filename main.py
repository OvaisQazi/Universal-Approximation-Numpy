import numpy as np
import matplotlib.pyplot as plt

# setting randomness seed
np.random.seed(0)


def f1(x):
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x)
    out += 1.0 * ((x >= -1) & (x <= 0))
    out -= 1.0 * ((x > 0) & (x <= 1/3))
    out += 1.0 * ((x > 1/3) & (x <= 1/2))
    out -= 1.0 * ((x > 1/2) & (x <= 1))
    return out

def f2(x):
    return np.sin(4 * np.asarray(x, dtype=float))

def pack(c0, c, a, b):
    return np.concatenate([[c0], c, a, b])

def unpack(p, M):
    c0 = p[0]
    c = p[1 : 1+M]
    a = p[1+M : 1+2*M]
    b = p[1+2*M : 1+3*M]
    return c0, c, a, b

def gm(p, x, M):
    c0, c, a, b = unpack(p, M)
    # a is of shape M and x is salar and b is of shape M (pre activation)
    h = np.tanh(a * x + b) # activation function in hidden layer
    o = c0 + c @ h # @ is dot multiplication which gives out scalar if done between two 1-D Arrays
    return o

def mse(p, x, y, M):
    return np.mean((y - np.array([gm(p, xi, M) for xi in x])) ** 2)

def sup_norm(p, x, y, M):
    return np.max(np.abs(y - np.array([gm(p, xi, M) for xi in x])))

def gradient(p, x, y, M):
    c0, c, a, b = unpack(p, M)
    n = len(x)

    g_c0 = 0.0
    g_c = np.zeros(M)
    g_a = np.zeros(M)
    g_b = np.zeros(M)

    for xi, yi in zip(x, y):
        z = a * xi + b
        h = np.tanh(z)
        r = yi - c0 - c @ h

        sech2 = 1.0 - h ** 2

        # partial derivates wrt to each for gradient
        g_c0 += -2 * r
        g_c += -2 * r * h
        g_b += -2 * r * c * sech2
        g_a += -2 * r * c * sech2 * xi

    # return mean of each gradient
    return pack(g_c0/n, g_c/n, g_a/n, g_b/n)

def train(p, x, y, M, lr = 0.05, epochs = 500, batch_size = 32):
    p = p.copy() # to avoid editig original weights
    loss_history_mse = []
    loss_history_sup = []
    n = len(x)

    for epoch in range(epochs):
        idx = np.random.permutation(n)
        x, y = x[idx], y[idx]

        for i in range(0, n, batch_size):
            xb = x[i : i+batch_size]
            yb = y[i : i+batch_size]
            grad = gradient(p, xb, yb, M)
            p -= lr * grad

        l1 = mse(p, x, y, M)
        l2 = sup_norm(p, x, y, M)
        loss_history_mse.append(l1)
        loss_history_sup.append(l2)

        if (epoch + 1) % 50 == 0:
            print(f"  epoch {epoch+1:4d} | MSE = {l1:.3f} | Sup Norm = {l2:.3f}")

    return p, loss_history_mse, loss_history_sup

def run_experiment(M_values, n_train = 1000, n_test = 500, lr = 0.05, epochs = 500, batch_size =32):
    x_train = np.random.uniform(-1, 1, n_train)
    y_train_f1 = f1(x_train)
    y_train_f2 = f2(x_train)
    x_test = np.linspace(-1, 1, n_test)
    y_test_f1 = f1(x_test)
    y_test_f2 = f2(x_test)
    test_mse_f1 = []
    test_sup_f1 = []
    test_mse_f2 = []
    test_sup_f2 = []
    
    # Store loss histories for all M values
    loss_histories = []

    for M in M_values:
        print(f"Training with M = {M} hidden neurons")
        p0 = np.random.randn(1 + 3 * M) * 0.1
        p_f1, loss_mse_f1, loss_sup_f1 = train(p0, x_train, y_train_f1, M, lr, epochs, batch_size)
        p_f2, loss_mse_f2, loss_sup_f2 = train(p0, x_train, y_train_f2, M, lr, epochs, batch_size)

        test_mse_f1.append(mse(p_f1, x_test, y_test_f1, M))
        test_sup_f1.append(sup_norm(p_f1, x_test, y_test_f1, M))
        test_mse_f2.append(mse(p_f2, x_test, y_test_f2, M))
        test_sup_f2.append(sup_norm(p_f2, x_test, y_test_f2, M))
        
        # Store loss histories
        loss_histories.append({
            'M': M,
            'loss_mse_f1': loss_mse_f1,
            'loss_sup_f1': loss_sup_f1,
            'loss_mse_f2': loss_mse_f2,
            'loss_sup_f2': loss_sup_f2
        })
    
    # Create combined figure with all loss histories
    n_M = len(M_values)
    fig, axes = plt.subplots(n_M, 2, figsize=(14, 5*n_M))
    
    # Handle case where there's only one M value
    if n_M == 1:
        axes = axes.reshape(1, -1)
    
    for idx, history in enumerate(loss_histories):
        M = history['M']
        
        # Plot f1
        axes[idx, 0].plot(history['loss_mse_f1'], label='MSE Loss', linewidth=2)
        axes[idx, 0].plot(history['loss_sup_f1'], label='Sup Norm', linewidth=2)
        axes[idx, 0].set_title(f'Loss History for f1 (M={M})', fontsize=12, fontweight='bold')
        axes[idx, 0].set_xlabel('Epoch')
        axes[idx, 0].set_ylabel('Loss')
        axes[idx, 0].legend()
        axes[idx, 0].grid(True, alpha=0.3)
        
        # Plot f2
        axes[idx, 1].plot(history['loss_mse_f2'], label='MSE Loss', linewidth=2)
        axes[idx, 1].plot(history['loss_sup_f2'], label='Sup Norm', linewidth=2)
        axes[idx, 1].set_title(f'Loss History for f2 (M={M})', fontsize=12, fontweight='bold')
        axes[idx, 1].set_xlabel('Epoch')
        axes[idx, 1].set_ylabel('Loss')
        axes[idx, 1].legend()
        axes[idx, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('loss_history.svg', format='svg', dpi=300, bbox_inches='tight')
    print("\nLoss history plot saved as 'loss_history.svg'")

    # Create combined figure with test metrics across all M values
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    axes[0].plot(M_values, test_mse_f1, marker='o', linestyle='-', label='MSE')
    axes[0].plot(M_values, test_sup_f1, marker='o', linestyle='--', label='Sup Norm')
    axes[0].set_title('Test Metrics for f1')
    axes[0].set_xlabel('M')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(M_values, test_mse_f2, marker='o', linestyle='-', label='MSE')
    axes[1].plot(M_values, test_sup_f2, marker='o', linestyle='--', label='Sup Norm')
    axes[1].set_title('Test Metrics for f2')
    axes[1].set_xlabel('M')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('test_metrics.svg', format='svg', dpi=300, bbox_inches='tight')
    print("Test metrics plot saved as 'test_metrics.svg'")

if __name__ == "__main__":
    M_values = [2, 5, 10, 20, 50]
    lr = 0.05
    epochs = 500
    batch_size = 32
    n_train = 1000
    n_test = 500
    run_experiment(M_values, n_train, n_test, lr, epochs, batch_size)
    