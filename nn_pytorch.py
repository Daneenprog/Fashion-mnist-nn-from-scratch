"""
PyTorch reimplementation of the same feed-forward network, plus a
hyperparameter sweep over hidden-layer sizes, learning rate, batch size,
and optimiser choice.

Reuses the same Fashion-MNIST dataset as nn_from_scratch.py; this file
focuses on framework usage, training/eval loops, and systematic experiments
rather than re-deriving forward/backward passes by hand.
"""

import pandas as pd
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Subset, random_split

CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_dataloaders(batch_size=64):
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize(mean=(0.5,), std=(0.5,))]
    )
    dataset = torchvision.datasets.FashionMNIST(
        root="./data", train=True, download=True, transform=transform
    )

    total = len(dataset)
    train_size = int(0.8 * total)
    val_size = int(0.1 * total)
    test_size = total - train_size - val_size
    train_ds, val_ds, test_ds = random_split(dataset, [train_size, val_size, test_size])

    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True),
        DataLoader(val_ds, batch_size=batch_size, shuffle=False),
        DataLoader(test_ds, batch_size=batch_size, shuffle=False),
        train_ds, val_ds,
    )


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class FashionFFNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.network(x)


def build_model(hidden_sizes):
    """Dynamically build an MLP with the given hidden layer sizes."""
    layers = [nn.Flatten()]
    in_features = 784
    for h in hidden_sizes:
        layers.append(nn.Linear(in_features, h))
        layers.append(nn.ReLU())
        in_features = h
    layers.append(nn.Linear(in_features, 10))
    return nn.Sequential(*layers)


# ---------------------------------------------------------------------------
# Train / eval loops
# ---------------------------------------------------------------------------

def train_loop(model, loader, optimizer, loss_fn, device):
    model.train()
    total_loss, num_batches = 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = loss_fn(model(images), labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        num_batches += 1
    return total_loss / num_batches


def evaluate(model, loader, loss_fn, device):
    model.eval()
    total_loss, num_batches, correct, total = 0, 0, 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            total_loss += loss_fn(outputs, labels).item()
            num_batches += 1
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)
    return total_loss / num_batches, correct / total


# ---------------------------------------------------------------------------
# Hyperparameter sweep
# ---------------------------------------------------------------------------

def run_experiment(train_subset, val_subset, device, hidden_sizes, lr, batch_size, optimizer_name, epochs=5):
    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=256, shuffle=False)

    model = build_model(hidden_sizes).to(device)
    loss_fn = nn.CrossEntropyLoss()

    if optimizer_name == "Adam":
        opt = torch.optim.Adam(model.parameters(), lr=lr)
    elif optimizer_name == "SGD":
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    elif optimizer_name == "RMSprop":
        opt = torch.optim.RMSprop(model.parameters(), lr=lr)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")

    final_train_loss = None
    for _ in range(epochs):
        final_train_loss = train_loop(model, train_loader, opt, loss_fn, device)

    _, val_acc = evaluate(model, val_loader, loss_fn, device)
    return val_acc, final_train_loss


SWEEP_CONFIGS = [
    {"label": "Baseline",         "hidden_sizes": [256, 128], "lr": 1e-3, "batch_size": 64,  "optimizer_name": "Adam"},
    {"label": "lr = 1e-4 (low)",  "hidden_sizes": [256, 128], "lr": 1e-4, "batch_size": 64,  "optimizer_name": "Adam"},
    {"label": "lr = 1e-2 (high)", "hidden_sizes": [256, 128], "lr": 1e-2, "batch_size": 64,  "optimizer_name": "Adam"},
    {"label": "small hidden",     "hidden_sizes": [64, 32],   "lr": 1e-3, "batch_size": 64,  "optimizer_name": "Adam"},
    {"label": "large hidden",     "hidden_sizes": [512, 256], "lr": 1e-3, "batch_size": 64,  "optimizer_name": "Adam"},
    {"label": "batch = 256",      "hidden_sizes": [256, 128], "lr": 1e-3, "batch_size": 256, "optimizer_name": "Adam"},
    {"label": "SGD",              "hidden_sizes": [256, 128], "lr": 1e-3, "batch_size": 64,  "optimizer_name": "SGD"},
    {"label": "RMSprop",          "hidden_sizes": [256, 128], "lr": 1e-3, "batch_size": 64,  "optimizer_name": "RMSprop"},
]


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader, test_loader, train_ds, val_ds = load_dataloaders()

    model = FashionFFNN().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    epochs = 15
    train_losses, val_losses = [], []
    for epoch in range(epochs):
        train_loss = train_loop(model, train_loader, optimizer, loss_fn, device)
        val_loss, val_acc = evaluate(model, val_loader, loss_fn, device)
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        print(f"Epoch {epoch + 1}: train={train_loss:.4f} val={val_loss:.4f} val_acc={val_acc:.4f}")

    test_loss, test_acc = evaluate(model, test_loader, loss_fn, device)
    print(f"\nTest Accuracy: {test_acc:.4f}")

    plt.plot(train_losses, label="Train")
    plt.plot(val_losses, label="Val")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.legend()
    plt.title("PyTorch model: train vs. val loss")
    plt.savefig("training_loss_pytorch.png")

    # Hyperparameter sweep on a 15k-sample subset for speed
    train_subset = Subset(train_ds, list(range(15_000)))
    val_subset = Subset(val_ds, list(range(2_000)))

    results = []
    for cfg in SWEEP_CONFIGS:
        print("Running:", cfg["label"])
        val_acc, final_loss = run_experiment(train_subset, val_subset, device, **{k: v for k, v in cfg.items() if k != "label"})
        results.append({"label": cfg["label"], "val_acc": val_acc, "final_train_loss": final_loss})

    results_df = pd.DataFrame(results)
    print("\n", results_df.to_string(index=False))
    results_df.to_csv("hyperparameter_sweep_results.csv", index=False)
