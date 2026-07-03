"""
Two-layer feed-forward neural network built entirely from scratch with NumPy.

No autograd, no deep learning framework — every piece (forward pass, backprop,
mini-batch gradient descent) is implemented by hand to build a concrete
understanding of how a neural network actually trains.

Architecture: 784 -> hidden -> 10 (ReLU hidden layer, softmax output)
Trained and evaluated on Fashion-MNIST (70,000 28x28 grayscale images, 10 classes).
"""

import numpy as np
import matplotlib.pyplot as plt
import torchvision


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_fashion_mnist():
    """Download Fashion-MNIST and return flattened, normalised NumPy arrays."""
    raw_train = torchvision.datasets.FashionMNIST(root="./data", train=True, download=True)
    raw_test = torchvision.datasets.FashionMNIST(root="./data", train=False, download=True)

    X_train = raw_train.data.numpy().reshape(-1, 784) / 255.0
    y_train = raw_train.targets.numpy()
    X_test = raw_test.data.numpy().reshape(-1, 784) / 255.0
    y_test = raw_test.targets.numpy()

    return X_train, y_train, X_test, y_test


def one_hot(y, n_classes=10):
    out = np.zeros((y.shape[0], n_classes))
    out[np.arange(y.shape[0]), y] = 1
    return out


# ---------------------------------------------------------------------------
# Core network: activations, forward pass, loss, backward pass
# ---------------------------------------------------------------------------

def relu(Z):
    return np.maximum(0, Z)


def relu_backward(dA, Z):
    dZ = dA.copy()
    dZ[Z <= 0] = 0
    return dZ


def softmax(Z):
    Z_shifted = Z - np.max(Z, axis=0, keepdims=True)
    exp_Z = np.exp(Z_shifted)
    return exp_Z / np.sum(exp_Z, axis=0, keepdims=True)


def initialise_params(input_size, hidden_size, output_size, seed=42):
    np.random.seed(seed)
    return {
        "W1": np.random.randn(hidden_size, input_size) * 0.01,
        "b1": np.zeros((hidden_size, 1)),
        "W2": np.random.randn(output_size, hidden_size) * 0.01,
        "b2": np.zeros((output_size, 1)),
    }


def forward_pass(X, params):
    W1, b1, W2, b2 = params["W1"], params["b1"], params["W2"], params["b2"]
    Z1 = W1 @ X + b1
    A1 = relu(Z1)
    Z2 = W2 @ A1 + b2
    A2 = softmax(Z2)
    cache = {"Z1": Z1, "A1": A1, "Z2": Z2, "A2": A2, "X": X}
    return A2, cache


def cross_entropy_loss(y_hat, y_one_hot, eps=1e-8):
    m = y_hat.shape[0]
    log_probs = np.log(y_hat + eps)
    return -np.sum(y_one_hot * log_probs) / m


def backward_pass(y_hat, y_one_hot, cache, params):
    m = y_hat.shape[1]
    Y = y_one_hot.T

    A1, Z1, X = cache["A1"], cache["Z1"], cache["X"]
    W2 = params["W2"]

    dZ2 = y_hat - Y
    dW2 = (dZ2 @ A1.T) / m
    db2 = np.sum(dZ2, axis=1, keepdims=True) / m

    dA1 = W2.T @ dZ2
    dZ1 = relu_backward(dA1, Z1)
    dW1 = (dZ1 @ X.T) / m
    db1 = np.sum(dZ1, axis=1, keepdims=True) / m

    return {"dW1": dW1, "db1": db1, "dW2": dW2, "db2": db2}


# ---------------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------------

def train_scratch(X_train, Y_train_oh, hidden_size=128, lr=0.1, epochs=20, batch_size=512):
    N = X_train.shape[0]
    params = initialise_params(X_train.shape[1], hidden_size, Y_train_oh.shape[1])
    losses_per_epoch = []

    for epoch in range(epochs):
        perm = np.random.permutation(N)
        X_shuf, Y_shuf = X_train[perm], Y_train_oh[perm]

        epoch_loss, num_batches = 0, 0
        for start in range(0, N, batch_size):
            end = start + batch_size
            X_batch, Y_batch = X_shuf[start:end], Y_shuf[start:end]

            A2, cache = forward_pass(X_batch.T, params)
            loss = cross_entropy_loss(A2.T, Y_batch)
            epoch_loss += loss
            num_batches += 1

            grads = backward_pass(A2, Y_batch, cache, params)
            params["W1"] -= lr * grads["dW1"]
            params["b1"] -= lr * grads["db1"]
            params["W2"] -= lr * grads["dW2"]
            params["b2"] -= lr * grads["db2"]

        avg_loss = epoch_loss / num_batches
        losses_per_epoch.append(avg_loss)
        print(f"Epoch {epoch + 1}/{epochs} - Loss: {avg_loss:.4f}")

    return params, losses_per_epoch


def evaluate_scratch(X, y, params):
    A2, _ = forward_pass(X.T, params)
    predictions = np.argmax(A2, axis=0)
    return np.mean(predictions == y)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    X_train, y_train, X_test, y_test = load_fashion_mnist()
    Y_train_oh = one_hot(y_train)

    params, losses = train_scratch(
        X_train, Y_train_oh, hidden_size=128, lr=0.1, epochs=20, batch_size=512
    )

    test_acc = evaluate_scratch(X_test, y_test, params)
    print(f"\nTest Accuracy: {test_acc:.4f}")

    plt.figure(figsize=(8, 4))
    plt.plot(range(1, len(losses) + 1), losses, marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss (NumPy implementation)")
    plt.grid(True)
    plt.savefig("training_loss_scratch.png")
    print("Saved loss curve to training_loss_scratch.png")
