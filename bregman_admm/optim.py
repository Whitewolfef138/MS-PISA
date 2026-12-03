"""Bregman-preconditioned inexact stochastic ADMM.

Server (Bregman consensus):

    grad(phi)(w) = sum_i a_i (sigma_i grad(phi)(x_i) + pi_i) / sum_i a_i sigma_i

Agent (inexact, linearised loss, Bregman proximal):

    x_i = inv_grad( grad(phi)(w) - (pi_i + g_i) / (sigma_i * s_i) )

where ``s_i`` is an optional coordinate metric (second moment).  With
``phi = ||.||^2 / 2`` and ``s_i = 1 + rho sqrt(m_i) / sigma_i`` this reduces
exactly to PISA/SISA of Zhou et al.
"""

from __future__ import annotations

from typing import Callable, Iterable

import torch

from .kernels import BregmanKernel, make_kernel


def _flatten(params: Iterable[torch.Tensor]) -> torch.Tensor:
    return torch.cat([p.detach().reshape(-1) for p in params])


@torch.no_grad()
def _assign(params: Iterable[torch.Tensor], flat: torch.Tensor) -> None:
    offset = 0
    for p in params:
        n = p.numel()
        p.copy_(flat[offset : offset + n].view_as(p))
        offset += n


class BPISA:
    def __init__(
        self,
        params,
        num_agents: int,
        kernel: BregmanKernel | str = "quadratic",
        sigma0: float = 100.0,
        gamma: float = 0.999,
        rho: float = 0.0,
        beta: float = 0.999,
        eta: float = 10.0,
        p: float = 1.5,
        alpha: torch.Tensor | None = None,
    ):
        self.params = list(params)
        self.m = int(num_agents)
        self.kernel = (
            make_kernel(kernel, p=p) if isinstance(kernel, str) else kernel
        )
        self.gamma = float(gamma)
        self.rho = float(rho)
        self.beta = float(beta)
        self.eta = float(eta)
        self.p = sum(t.numel() for t in self.params)
        self.alpha = (
            torch.full((self.m,), 1.0 / self.m) if alpha is None else alpha.float()
        )
        self.sigma = torch.full((self.m,), float(sigma0))
        self.w = _flatten(self.params)
        self.x = self.w.repeat(self.m, 1).clone()
        self.pi = torch.zeros(self.m, self.p)
        self.m2 = torch.full((self.m, self.p), 1e-8)
        self.round = 0
        self.last_grad_norm = 0.0
        _assign(self.params, self.w)

    def server_parameters(self) -> torch.Tensor:
        return self.w.clone()

    @torch.no_grad()
    def begin_round(self) -> torch.Tensor:
        num = (
            self.alpha[:, None]
            * (self.sigma[:, None] * self.kernel.grad(self.x) + self.pi)
        ).sum(0)
        den = (self.alpha * self.sigma).sum()
        self.w = self.kernel.inv_grad(num / den)
        _assign(self.params, self.w)
        return self.w.clone()

    @torch.no_grad()
    def end_round(self, grads: torch.Tensor) -> None:
        grads = grads.detach().reshape(self.m, self.p)
        self.last_grad_norm = float(grads.norm(dim=1).mean())
        self.sigma = self.sigma / self.gamma
        if self.rho > 0:
            self.m2 = self.beta * self.m2 + (1 - self.beta) * grads.pow(2)
            m_hat = self.m2 / (1 - self.beta ** (self.round + 1))
            scale = 1.0 + self.rho * m_hat.sqrt() / self.sigma[:, None]
            scale = scale.clamp(max=self.eta)
        else:
            scale = torch.ones_like(self.sigma)[:, None]
        gw = self.kernel.grad(self.w)[None, :]
        v = gw - (self.pi + grads) / (self.sigma[:, None] * scale)
        self.x = self.kernel.inv_grad(v)
        self.pi = self.pi + self.sigma[:, None] * (self.x - self.w[None, :])
        self.round += 1

    def step(self, grad_fn: Callable[[], torch.Tensor]) -> torch.Tensor:
        w = self.begin_round()
        self.end_round(grad_fn())
        return w


class PISA(BPISA):
    def __init__(self, params, num_agents, sigma0=100.0, gamma=0.999, alpha=None):
        super().__init__(
            params,
            num_agents,
            kernel="quadratic",
            sigma0=sigma0,
            gamma=gamma,
            rho=0.0,
            alpha=alpha,
        )


class SISA(BPISA):
    """Second-moment PISA (Euclidean kernel, sqrt-second-moment metric)."""

    def __init__(
        self,
        params,
        num_agents,
        sigma0=100.0,
        gamma=0.999,
        rho=1.0,
        beta=0.999,
        eta=1e3,
        alpha=None,
    ):
        super().__init__(
            params,
            num_agents,
            kernel="quadratic",
            sigma0=sigma0,
            gamma=gamma,
            rho=rho,
            beta=beta,
            eta=eta,
            alpha=alpha,
        )

