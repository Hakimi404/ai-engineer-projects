"""Compare a small MLP with a ResNet18 on handwritten digits (MNIST).

python -m neural_networks.digits
"""

import json
import time
from pathlib import Path

import torch
from torch import nn
from torchvision import datasets, models

HERE = Path(__file__).parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 256), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.layers(x)


def build_resnet():
    """ResNet18 without pretrained weights, changed for 28x28 grey images."""
    model = models.resnet18(weights=None, num_classes=10)
    model.conv1 = nn.Conv2d(1, 64, kernel_size=3, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def load_data():
    """Return (images, labels) for training and testing, already on the device."""
    def prepare(train):
        data = datasets.MNIST(HERE / "data", train=train, download=True)
        images = (data.data.unsqueeze(1).float() / 255 - 0.1307) / 0.3081
        return images.to(DEVICE), data.targets.to(DEVICE)

    return prepare(True), prepare(False)


def train(model, data, epochs, lr=1e-3, batch_size=128):
    images, labels = data
    model.to(DEVICE).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for epoch in range(epochs):
        total = 0.0
        for index in torch.randperm(len(images), device=DEVICE).split(batch_size):
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(images[index]), labels[index])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(index)
        print("  epoch {0}: loss {1:.4f}".format(epoch + 1, total / len(images)))


@torch.no_grad()
def accuracy(model, data):
    model.eval()
    predictions = torch.cat([model(batch).argmax(1) for batch in data[0].split(512)])
    return (predictions == data[1]).float().mean().item()


def main():
    torch.manual_seed(42)
    train_data, test_data = load_data()
    results = {}
    for name, model, epochs in [("MLP", MLP(), 5), ("ResNet18", build_resnet(), 2)]:
        print(name)
        start = time.perf_counter()
        train(model, train_data, epochs)
        results[name] = {
            "parameters": count_parameters(model),
            "epochs": epochs,
            "train_seconds": round(time.perf_counter() - start, 1),
            "test_accuracy": round(accuracy(model, test_data), 4),
        }
        print(" ", results[name])
    (HERE / "digits_results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
