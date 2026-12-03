"""Federated label-skew simulation for ADMM and local-update baselines."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from .baselines import LocalSGD
from .data import (
    Split,
    evaluate,
    iterate_batches,
    label_skew_partition,
    load_cifar10,
    load_mnist,
    stratified_holdout,
)
from .models import build_model
from .optim import BPISA, PISA, SISA


@dataclass
class Config:
    dataset: str = "mnist"
    labels_per_client: int = 1
    clients: int = 10
    rounds: int = 150
    batch_size: int = 128
    seed: int = 0
    method: str = "bpisa"
    # ADMM
    sigma0: float = 100.0
    gamma: float = 0.999
    rho: float = 1.0
    kernel: str = "quadratic"
    p: float = 1.5
    # local baselines
    lr: float = 0.05
    momentum: float = 0.9
    weight_decay: float = 0.0
    local_steps: int = 5
    mu: float = 0.01
    data_root: str = "data"
    arch: str = "mlp"
    corrupt_clients: int = 0
    outlier_scale: float = 1.0
    val_frac: float = 0.05


def load_dataset(cfg: Config):
    if cfg.dataset == "mnist":
        return load_mnist(f"{cfg.data_root}/mnist")
    if cfg.dataset == "fmnist":
        return load_mnist(f"{cfg.data_root}/mnist", fashion=True)
    if cfg.dataset == "cifar10":
        return load_cifar10(f"{cfg.data_root}/cifar-10-batches-py")
    raise ValueError(cfg.dataset)


def _make_admm(cfg: Config, model):
    if cfg.method == "pisa":
        return PISA(model.parameters(), cfg.clients, cfg.sigma0, cfg.gamma)
    if cfg.method == "sisa":
        return SISA(
            model.parameters(), cfg.clients, cfg.sigma0, cfg.gamma,
            cfg.rho, eta=1e3,
        )
    return BPISA(
        model.parameters(),
        cfg.clients,
        kernel=cfg.kernel,
        sigma0=cfg.sigma0,
        gamma=cfg.gamma,
        rho=cfg.rho if cfg.kernel == "quadratic" else 0.0,
        eta=10.0,
        p=cfg.p,
    )


def _grads_at_w(model, clients, batches, w: torch.Tensor):
    grads = []
    losses = []
    for i, c in enumerate(clients):
        off, o = 0, 0
        for p in c.parameters():
            n = p.numel()
            with torch.no_grad():
                p.copy_(w[off : off + n].view_as(p))
            off += n
        c.zero_grad(set_to_none=True)
        xb, yb = next(batches[i])
        loss = F.cross_entropy(c(xb), yb)
        loss.backward()
        g = torch.cat(
            [p.grad.reshape(-1) if p.grad is not None else torch.zeros_like(p).reshape(-1)
             for p in c.parameters()]
        )
        grads.append(g)
        losses.append(float(loss.detach()))
        c.zero_grad(set_to_none=True)
    return torch.stack(grads), float(np.mean(losses))


def run(cfg: Config) -> Dict:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.set_num_threads(8)

    train, test = load_dataset(cfg)
    # Stratified validation split used only for hyperparameter selection.
    train, val = stratified_holdout(train, cfg.val_frac, seed=cfg.seed)
    parts = label_skew_partition(
        train, cfg.clients, cfg.labels_per_client, seed=cfg.seed
    )
    client_splits = [train.subset(p) for p in parts]
    if cfg.corrupt_clients > 0:
        rng = np.random.default_rng(cfg.seed + 7919)
        for i in range(min(cfg.corrupt_clients, cfg.clients)):
            s = client_splits[i]
            client_splits[i] = Split(
                s.x, torch.from_numpy(rng.integers(0, 10, size=len(s))).long()
            )

    model = build_model(cfg.dataset, arch=cfg.arch)
    clients = [copy.deepcopy(model) for _ in range(cfg.clients)]

    gens = [torch.Generator().manual_seed(cfg.seed * 1000 + i)
            for i in range(cfg.clients)]
    batches = [
        iterate_batches(s.x, s.y, cfg.batch_size, gens[i])
        for i, s in enumerate(client_splits)
    ]

    is_admm = cfg.method in ("pisa", "sisa", "bpisa")
    if is_admm:
        opt = _make_admm(cfg, model)
    else:
        opt = LocalSGD(
            model,
            clients,
            algorithm=cfg.method,
            lr=cfg.lr,
            momentum=cfg.momentum,
            weight_decay=cfg.weight_decay,
            local_steps=cfg.local_steps,
            mu=cfg.mu,
        )

    hist = {"round": [], "test_acc": [], "test_loss": [], "train_loss": [],
            "val_acc": [], "wall": []}
    t0 = time.time()
    for r in range(1, cfg.rounds + 1):
        if is_admm:
            w = opt.begin_round()
            grads, tr_loss = _grads_at_w(model, clients, batches, w)
            if cfg.corrupt_clients > 0 and cfg.outlier_scale != 1.0:
                grads[: cfg.corrupt_clients] *= cfg.outlier_scale
            opt.end_round(grads)
        else:
            opt.step(batches)
            # Report the loss of one fresh mini-batch per client at the new w.
            tr_loss = 0.0
            with torch.no_grad():
                model.eval()
                for i, c in enumerate(clients):
                    c.load_state_dict(model.state_dict())
                    xb, yb = next(batches[i])
                    tr_loss += float(F.cross_entropy(c(xb), yb))
            tr_loss /= cfg.clients
        if r % 5 == 0 or r == cfg.rounds:
            acc, loss = evaluate(model, test)
            val_acc, _ = evaluate(model, val)
            hist["round"].append(r)
            hist["test_acc"].append(acc)
            hist["test_loss"].append(loss)
            hist["val_acc"].append(val_acc)
            hist["train_loss"].append(tr_loss)
            hist["wall"].append(time.time() - t0)

    hist["final_acc"], hist["final_loss"] = evaluate(model, test)
    hist["final_val_acc"], _ = evaluate(model, val)
    hist["config"] = cfg.__dict__
    hist["params"] = sum(p.numel() for p in model.parameters())
    return hist

