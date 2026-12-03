"""Federated local-update baselines: FedAvg, FedProx, FedNova, SCAFFOLD."""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


def _flat(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


@torch.no_grad()
def _set(model: nn.Module, flat: torch.Tensor) -> None:
    offset = 0
    for p in model.parameters():
        n = p.numel()
        p.copy_(flat[offset : offset + n].view_as(p))
        offset += n


def _chunks(flat: torch.Tensor, tensors):
    out, off = [], 0
    for t in tensors:
        n = t.numel()
        out.append(flat[off : off + n].view_as(t))
        off += n
    return out


class LocalSGD:
    """Local-update federated optimizer with a shared communication round."""

    def __init__(
        self,
        global_model: nn.Module,
        client_models: List[nn.Module],
        algorithm: str = "fedavg",
        lr: float = 0.05,
        momentum: float = 0.9,
        weight_decay: float = 0.0,
        local_steps: int = 5,
        mu: float = 0.01,
    ):
        if algorithm not in ("fedavg", "fedprox", "fednova", "scaffold"):
            raise ValueError(algorithm)
        self.global_model = global_model
        self.clients = client_models
        self.algorithm = algorithm
        self.local_steps = int(local_steps)
        self.mu = float(mu)
        self.lr = float(lr)
        self.m = len(client_models)
        self.opt = [
            torch.optim.SGD(
                c.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay
            )
            for c in client_models
        ]
        self.w = _flat(global_model)
        self.c_global = torch.zeros_like(self.w)
        self.c_local = [torch.zeros_like(self.w) for _ in range(self.m)]

    def step(self, batches) -> torch.Tensor:
        w0 = self.w.clone()
        w0_tensors = _chunks(w0, list(self.clients[0].parameters()))
        deltas = []
        for i, client in enumerate(self.clients):
            _set(client, w0)
            client.train()
            for _ in range(self.local_steps):
                xb, yb = next(batches[i])
                self.opt[i].zero_grad(set_to_none=True)
                loss = F.cross_entropy(client(xb), yb)
                if self.algorithm == "fedprox":
                    prox = sum(
                        (p - q).pow(2).sum()
                        for p, q in zip(client.parameters(), w0_tensors)
                    )
                    loss = loss + 0.5 * self.mu * prox
                loss.backward()
                if self.algorithm == "scaffold":
                    corr = _chunks(
                        self.c_global - self.c_local[i], list(client.parameters())
                    )
                    for p, c in zip(client.parameters(), corr):
                        if p.grad is not None:
                            p.grad.add_(c)
                self.opt[i].step()
            new_local = _flat(client)
            deltas.append(new_local - w0)
            if self.algorithm == "scaffold":
                self.c_local[i] = (
                    self.c_local[i]
                    - self.c_global
                    + (w0 - new_local) / (self.local_steps * self.lr)
                )
        mean_delta = torch.stack(deltas).mean(0)
        self.w = w0 + mean_delta
        if self.algorithm == "scaffold":
            self.c_global = (
                self.c_global
                + torch.stack(deltas).mean(0) / (self.local_steps * self.lr)
            )
            norm = self.c_global.norm()
            if norm > 50:
                self.c_global.mul_(50 / norm)
                for i in range(self.m):
                    self.c_local[i].mul_(50 / norm)
        _set(self.global_model, self.w)
        return self.w.clone()

