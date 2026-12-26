"""How much does an autoencoder hurt CLIP's zero-shot accuracy on CIFAR-10?

python -m clip_cifar10.compare
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import accuracy_score, classification_report
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from transformers import CLIPModel, CLIPProcessor

HERE = Path(__file__).parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
CLIP_NAME = "openai/clip-vit-base-patch32"


class Autoencoder(nn.Module):
    """Squeezes a 3x32x32 image into 48x4x4 numbers (a quarter) and back."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 4, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 48, 4, stride=2, padding=1),
        )
        self.decoder = nn.Sequential(
            nn.ReLU(),
            nn.ConvTranspose2d(48, 64, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1), nn.Sigmoid(),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


def train_autoencoder(dataset, epochs=8):
    model = Autoencoder().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(epochs):
        total = 0.0
        for images, _ in DataLoader(dataset, 256, shuffle=True):
            images = images.to(DEVICE)
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(model(images), images)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(images)
        print("  epoch {0}: mse {1:.5f}".format(epoch + 1, total / len(dataset)))
    return model.eval()


@torch.no_grad()
def zero_shot(model, processor, images, batch_size=64):
    """Return the predicted class index for every image tensor."""
    prompts = ["a photo of a {0}".format(name) for name in CLASSES]
    to_pil = transforms.ToPILImage()
    predictions = []
    for batch in images.split(batch_size):
        inputs = processor(text=prompts, images=[to_pil(i) for i in batch], return_tensors="pt", padding=True)
        predictions += model(**inputs.to(DEVICE)).logits_per_image.argmax(1).tolist()
    return predictions


def save_examples(originals, copies, path, count=10):
    figure, axes = plt.subplots(2, count, figsize=(count * 1.2, 2.8))
    for row, (title, images) in enumerate([("original", originals), ("rebuilt", copies)]):
        for column in range(count):
            axes[row, column].imshow(images[column].permute(1, 2, 0))
            axes[row, column].axis("off")
        axes[row, 0].set_title(title, loc="left", fontsize=9)
    figure.tight_layout()
    figure.savefig(path, dpi=120)


def main(test_images=2000):
    torch.manual_seed(42)
    root, to_tensor = HERE / "data", transforms.ToTensor()
    autoencoder = train_autoencoder(datasets.CIFAR10(root, train=True, download=True, transform=to_tensor))

    test = Subset(datasets.CIFAR10(root, train=False, download=True, transform=to_tensor), range(test_images))
    batches = list(DataLoader(test, 256))
    images, labels = torch.cat([b[0] for b in batches]), torch.cat([b[1] for b in batches]).tolist()
    with torch.no_grad():
        rebuilt = torch.cat([autoencoder(b.to(DEVICE)).cpu() for b in images.split(256)])

    clip = CLIPModel.from_pretrained(CLIP_NAME).to(DEVICE).eval()
    processor = CLIPProcessor.from_pretrained(CLIP_NAME)
    results = {"test_images": test_images, "reconstruction_mse": round((images - rebuilt).pow(2).mean().item(), 5)}
    for name, batch in [("original", images), ("rebuilt", rebuilt)]:
        predictions = zero_shot(clip, processor, batch)
        report = classification_report(labels, predictions, target_names=CLASSES, output_dict=True, zero_division=0)
        results[name] = {"accuracy": round(accuracy_score(labels, predictions), 4),
                         "f1_per_class": {c: round(report[c]["f1-score"], 3) for c in CLASSES}}
        print(name, results[name])
    save_examples(images, rebuilt, HERE / "examples.png")
    (HERE / "results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
