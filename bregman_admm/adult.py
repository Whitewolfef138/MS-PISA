"""Adult/a9a, one-label federation from the authors' public SISA launcher."""

import hashlib
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

UPSTREAM = "2752354f18bf7fb8808449795d651037bc6eeb1a"
DIGESTS = {
    "a9a": "f5d5ffd8d865ff41328e7ee043e4b020816914ff6843ff15b98905ddbedce906",
    "a9a.t": "1f448a153f0320399a7e40836eb207655b0bde0f21fc941cc472193daa9f5de9",
}
FEATURES = 123
BATCH_SIZE = 64
RIDGE = 0.05
INITIAL_SIGMA = 1000.0
PENALTY_DECAY = 0.997
MOMENT_DECAY = 0.999
MOMENT_WEIGHT = 100.0
MOMENT_EPS = 1e-8


def read_split(root, filename, download):
    path = root / filename
    if path.exists():
        content = path.read_bytes()
    elif download:
        remote_path = quote(f"Data Heterogenerity/data/{filename}")
        url = f"https://raw.githubusercontent.com/Tracy-Wang7/PISA/{UPSTREAM}/{remote_path}"
        with urlopen(url, timeout=60) as response:
            content = response.read()
    else:
        raise FileNotFoundError(f"{path} is missing. Supply --download to fetch it.")
    if hashlib.sha256(content).hexdigest() != DIGESTS[filename]:
        raise ValueError(f"Unexpected data checksum for {filename}")
    if not path.exists():
        root.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)

    lines = content.splitlines()
    features = np.zeros((len(lines), FEATURES), dtype=np.float32)
    labels = np.empty(len(lines), dtype=np.int64)
    for row, line in enumerate(lines):
        label, *entries = line.split()
        labels[row] = (int(label) + 1) // 2
        for entry in entries:
            index, value = entry.split(b":")
            features[row, int(index) - 1] = float(value)
    return torch.from_numpy(features), torch.from_numpy(labels)


def load_adult(root: Path, download=False):
    return read_split(root, "a9a", download), read_split(root, "a9a.t", download)


def partition(labels, seed):
    # Legacy MT19937 matches upstream np.random.seed + np.random.shuffle.
    rng = np.random.RandomState(seed)
    clients = [None] * 4
    for label in range(2):
        indices = np.flatnonzero(labels.numpy() == label)
        rng.shuffle(indices)
        clients[label], clients[label + 2] = map(torch.from_numpy, np.array_split(indices, 2))
    return clients


def make_model():
    sizes = (FEATURES, 32, 16, 8, 2)
    layers = [nn.Linear(source, target) for source, target in zip(sizes, sizes[1:])]
    with torch.no_grad():
        for layer in layers:
            layer.weight.normal_(0, 0.1)
            layer.bias.fill_(0.1)
    return nn.Sequential(layers[0], nn.ReLU(), layers[1], nn.ReLU(), layers[2], nn.ReLU(), layers[3])


def shuffled_indices(size):
    # A fresh upstream DataLoader iterator draws a base seed, then the
    # default RandomSampler draws its seed from the same global CPU stream.
    torch.empty((), dtype=torch.int64).random_()
    seed = int(torch.empty((), dtype=torch.int64).random_())
    return torch.randperm(size, generator=torch.Generator().manual_seed(seed))


def accumulated_gradient(model, images, labels):
    model.zero_grad(set_to_none=True)
    order = shuffled_indices(len(labels))
    # Fuse complete mini-batches without changing the sum of their means.
    # The final short batch still contributes a separate full batch mean.
    complete = len(order) // BATCH_SIZE * BATCH_SIZE
    for selection in order[:complete].split(4096):
        if selection.numel():
            loss = F.cross_entropy(model(images[selection]), labels[selection], reduction="sum")
            (loss / BATCH_SIZE).backward()
    if complete < len(order):
        selection = order[complete:]
        F.cross_entropy(model(images[selection]), labels[selection]).backward()
    return nn.utils.parameters_to_vector(p.grad for p in model.parameters()).detach()


@dataclass(frozen=True)
class Evaluation:
    correct: int
    size: int
    loss: float
    true_positive: int
    predicted_positive: int
    actual_positive: int

    @property
    def accuracy(self):
        return self.correct / self.size

    @property
    def f1(self):
        denominator = self.predicted_positive + self.actual_positive
        return 2 * self.true_positive / denominator if denominator else 0.0

    @property
    def macro_f1(self):
        true_negative = self.correct - self.true_positive
        denominator = 2 * self.size - self.predicted_positive - self.actual_positive
        negative_f1 = 2 * true_negative / denominator if denominator else 0.0
        return (negative_f1 + self.f1) / 2


@torch.no_grad()
def evaluate(model, split):
    features, labels = split
    correct, true_positive, predicted_positive, loss = 0, 0, 0, 0.0
    for xb, yb in zip(features.split(1024), labels.split(1024)):
        logits = model(xb)
        predicted = logits.argmax(dim=1)
        correct += int((predicted == yb).sum())
        true_positive += int(((predicted == 1) & (yb == 1)).sum())
        predicted_positive += int(predicted.sum())
        loss += float(F.cross_entropy(logits, yb, reduction="sum"))
    return Evaluation(correct, len(labels), loss / len(labels), true_positive,
                      predicted_positive, int(labels.sum()))
