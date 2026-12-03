"""Dataset loading and label-skew partitioning.

The raw public archives are parsed directly, so the codebase has no
torchvision/keras dependency and is bit-reproducible across machines.
"""

from __future__ import annotations

import gzip
import os
import pickle
import struct
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import torch


@dataclass
class Split:
    x: torch.Tensor
    y: torch.Tensor

    def __len__(self) -> int:
        return int(self.y.numel())

    def subset(self, idx: np.ndarray) -> "Split":
        return Split(self.x[idx], self.y[idx])


def _read_idx(path: str) -> np.ndarray:
    with gzip.open(path, "rb") as fh:
        magic, = struct.unpack(">I", fh.read(4))
        ndim = magic & 0xFF
        dims = struct.unpack(">" + "I" * ndim, fh.read(4 * ndim))
        payload = np.frombuffer(fh.read(), dtype=np.uint8)
    return payload.reshape(dims)


def load_mnist(root: str, fashion: bool = False) -> Tuple[Split, Split]:
    if fashion:
        root = os.path.join(root, "fashion-mnist")
    x_tr = _read_idx(os.path.join(root, "train-images-idx3-ubyte.gz"))
    y_tr = _read_idx(os.path.join(root, "train-labels-idx1-ubyte.gz"))
    x_te = _read_idx(os.path.join(root, "t10k-images-idx3-ubyte.gz"))
    y_te = _read_idx(os.path.join(root, "t10k-labels-idx1-ubyte.gz"))
    return _as_split(x_tr, y_tr, 1), _as_split(x_te, y_te, 1)


def load_cifar10(root: str) -> Tuple[Split, Split]:
    def unpickle(path: str) -> dict:
        with open(path, "rb") as fh:
            return pickle.load(fh, encoding="latin1")

    xs, ys = [], []
    for k in range(1, 6):
        d = unpickle(os.path.join(root, f"data_batch_{k}"))
        xs.append(d["data"])
        ys.append(np.asarray(d["labels"]))
    x_tr = np.concatenate(xs, axis=0).reshape(-1, 3, 32, 32)
    y_tr = np.concatenate(ys, axis=0)
    d = unpickle(os.path.join(root, "test_batch"))
    x_te = d["data"].reshape(-1, 3, 32, 32)
    y_te = np.asarray(d["labels"])
    return _as_split(x_tr, y_tr, 3), _as_split(x_te, y_te, 3)


def _as_split(x: np.ndarray, y: np.ndarray, channels: int) -> Split:
    xt = torch.from_numpy(np.array(x, copy=True)).float().div_(255.0)
    if channels == 1:
        xt = xt.unsqueeze(1)
    mean = xt.mean(dim=(0, 2, 3), keepdim=True)
    std = xt.std(dim=(0, 2, 3), keepdim=True).clamp_min(1e-6)
    xt = (xt - mean) / std
    yt = torch.from_numpy(np.array(y, copy=True)).long()
    return Split(xt, yt)


def label_skew_partition(
    train: Split,
    num_clients: int,
    labels_per_client: int,
    seed: int = 0,
) -> List[np.ndarray]:
    """The s-label skew of Zhou et al., Table 2.

    Client ``i`` owns the cyclic label window ``{i, ..., i+s-1} mod C``.
    Each label is therefore held by exactly ``s`` clients, and its samples are
    divided evenly among those clients with a seeded shuffle.
    """
    rng = np.random.default_rng(seed)
    y = train.y.numpy()
    num_classes = int(y.max()) + 1
    windows = [
        [(i + k) % num_classes for k in range(labels_per_client)]
        for i in range(num_clients)
    ]
    per_client: List[List[np.ndarray]] = [[] for _ in range(num_clients)]
    for c in range(num_classes):
        owners = [i for i in range(num_clients) if c in windows[i]]
        pool = np.flatnonzero(y == c)
        rng.shuffle(pool)
        for j, i in enumerate(owners):
            per_client[i].append(pool[j:: len(owners)])
    return [np.sort(np.concatenate(chunks)) for chunks in per_client]


def stratified_holdout(split: Split, frac: float, seed: int = 0):
    rng = np.random.default_rng(seed)
    y = split.y.numpy()
    tr_idx, va_idx = [], []
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        rng.shuffle(idx)
        cut = int(round(frac * len(idx)))
        va_idx.append(idx[:cut])
        tr_idx.append(idx[cut:])
    return split.subset(np.sort(np.concatenate(tr_idx))), split.subset(
        np.sort(np.concatenate(va_idx))
    )


def iterate_batches(
    x: torch.Tensor, y: torch.Tensor, batch_size: int, generator: torch.Generator
):
    n = x.shape[0]
    while True:
        perm = torch.randperm(n, generator=generator)
        for s in range(0, n - batch_size + 1, batch_size):
            idx = perm[s : s + batch_size]
            yield x[idx], y[idx]


@torch.no_grad()
def evaluate(model, split: Split, batch_size: int = 1000):
    model.eval()
    correct = 0.0
    loss = 0.0
    for s in range(0, len(split), batch_size):
        xb = split.x[s : s + batch_size]
        yb = split.y[s : s + batch_size]
        logits = model(xb)
        loss += float(torch.nn.functional.cross_entropy(logits, yb, reduction="sum"))
        correct += float((logits.argmax(1) == yb).sum())
    model.train()
    n = max(len(split), 1)
    return correct / n, loss / n

