# Fashion-MNIST Neural Network — From Scratch (NumPy) + PyTorch

A two-layer feed-forward neural network for image classification, implemented
twice: once entirely from scratch with NumPy (manual forward pass, backprop,
and mini-batch gradient descent), and once in PyTorch with a systematic
hyperparameter sweep.

The goal was to actually understand what a training loop does under the
hood — no autograd, no framework — before relying on one.

## Dataset

[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist): 70,000
grayscale 28x28 images across 10 clothing categories (60k train / 10k test).

## Part 1 — `nn_from_scratch.py`

A 784 → 128 → 10 network built with raw NumPy:

- **Forward pass:** ReLU hidden layer, softmax output
- **Loss:** categorical cross-entropy, computed in a numerically stable way
- **Backward pass:** manual gradient derivation via the chain rule
- **Optimisation:** mini-batch gradient descent with per-epoch shuffling

**Result:** >75% test accuracy, matching the from-scratch NumPy implementation's
target threshold.

## Part 2 — `nn_pytorch.py`

The same architecture reimplemented in PyTorch (`nn.Module`, `nn.CrossEntropyLoss`,
`Adam`), plus a **hyperparameter sweep** across:

- hidden layer sizes (64/32 → 512/256)
- learning rate (1e-4, 1e-3, 1e-2)
- batch size (64, 256)
- optimiser (Adam, SGD + momentum, RMSprop)

Sweep results are saved to `hyperparameter_sweep_results.csv` and visualised
as a bar chart comparing validation accuracy across configurations.

## What I learned

- Deriving backprop by hand for even a small network makes debugging much
  faster once you move to a framework — you know exactly what a `.backward()`
  call is doing.
- Learning rate had the single largest effect on validation accuracy in the
  sweep — too high destabilised training, too low undertrained within the
  epoch budget.
- Batch size and hidden layer width had smaller, more predictable effects
  within the ranges tested.

## Running it

```bash
pip install numpy matplotlib pandas torch torchvision

python nn_from_scratch.py   # NumPy implementation
python nn_pytorch.py        # PyTorch implementation + sweep
```

Fashion-MNIST downloads automatically via `torchvision.datasets.FashionMNIST`
on first run.

## Tech

Python, NumPy, PyTorch, pandas, Matplotlib
