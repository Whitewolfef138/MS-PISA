"""Bregman potentials for the consensus geometry.

All kernels are separable:  phi(w) = sum_j phi_j(w_j).
Thus grad/divergence are elementwise and the consensus inverse is vectorised.
"""

from __future__ import annotations

import math

import torch


class BregmanKernel:
    """Strongly convex separable potential with an elementwise inverse map."""

    name = "abstract"
    strongly_convex = 1.0  # mu_phi
    smooth = 1.0  # L_phi

    def grad(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def inv_grad(self, v: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def divergence(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return (self.grad(x) - self.grad(y)).flatten().dot(
            (x - y).flatten()
        ) - float(self._phi(x).sum() - self._phi(y).sum())

    def _phi(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class QuadraticKernel(BregmanKernel):
    """phi(w) = 0.5 ||w||^2: recovers the Euclidean proximal term of PISA."""

    name = "quadratic"
    strongly_convex = 1.0
    smooth = 1.0

    def grad(self, x):
        return x

    def inv_grad(self, v):
        return v

    def divergence(self, x, y):
        return 0.5 * (x - y).pow(2).sum()

    def _phi(self, x):
        return 0.5 * x.pow(2).sum()


class PNormKernel(BregmanKernel):
    """phi(w) = ||w||_p^p / p for p in (1, 2].

    mu_phi = p-1, L_phi = (p-1) max_j |w_j|^{p-2} on a bounded region.
    For p = 2 this is the quadratic kernel up to a constant.
    """

    def __init__(self, p: float = 1.5):
        if not (1.0 < p <= 2.0):
            raise ValueError("p must lie in (1, 2]")
        self.p = float(p)
        self.name = f"pnorm(p={p:g})"
        self.strongly_convex = self.p - 1.0

    @property
    def smooth(self):
        return 1.0  # on the unit ball after normalisation; see paper Sec. III

    def grad(self, x):
        return torch.sign(x) * x.abs().pow(self.p - 1.0)

    def inv_grad(self, v):
        return torch.sign(v) * v.abs().pow(1.0 / (self.p - 1.0))

    def divergence(self, x, y):
        return (x.pow(self.p) - y.pow(self.p)).sum() / self.p - (
            self.grad(y) * (x - y)
        ).sum()

    def _phi(self, x):
        return x.abs().pow(self.p).sum() / self.p


class EntropicKernel(BregmanKernel):
    """phi(w) = (w + c) log(w + c): positive-domain (simplex-type) geometry.

    The inverse gradient is a shifted exponential, so the consensus step is a
    normalised geometric mean of the agents' mirror points.
    """

    name = "entropic"
    strongly_convex = 1.0
    smooth = 1.0

    def __init__(self, shift: float = 1.0):
        self.c = float(shift)

    def _shifted(self, x):
        return (x + self.c).clamp_min(1e-8)

    def grad(self, x):
        return torch.log(self._shifted(x)) + 1.0

    def inv_grad(self, v):
        return torch.exp(v - 1.0) - self.c

    def divergence(self, x, y):
        xs, ys = self._shifted(x), self._shifted(y)
        return (xs * (torch.log(xs) - torch.log(ys)) - xs + ys).sum()

    def _phi(self, x):
        xs = self._shifted(x)
        return (xs * torch.log(xs)).sum()


class LogCoshKernel(BregmanKernel):
    """phi(w) = sum_j log cosh(w_j): bounded-gradient, robust geometry.

    grad = tanh(w), inv_grad = atanh(v).  On the box [-R, R]^p the potential is
    mu-strongly convex with mu = sech^2(R) and 1-smooth, so the constants in
    the convergence analysis are explicit and do not require global strong
    convexity.
    """

    name = "logcosh"

    def __init__(self, radius: float = 3.0):
        self.radius = float(radius)
        self.strongly_convex = 1.0 / math.cosh(self.radius) ** 2
        self.smooth = 1.0

    def grad(self, x):
        return torch.tanh(x)

    def inv_grad(self, v):
        return torch.atanh(v.clamp(-0.999999, 0.999999))

    def divergence(self, x, y):
        return (
            torch.log(torch.cosh(x))
            - torch.log(torch.cosh(y))
            - torch.tanh(y) * (x - y)
        ).sum()

    def _phi(self, x):
        return torch.log(torch.cosh(x)).sum()


def make_kernel(name: str, **kwargs) -> BregmanKernel:
    name = name.lower()
    if name in ("quadratic", "l2", "euclidean"):
        return QuadraticKernel()
    if name.startswith("pnorm") or name in ("p", "lp"):
        return PNormKernel(float(kwargs.get("p", 1.5)))
    if name in ("entropic", "entropy", "exp"):
        return EntropicKernel(float(kwargs.get("shift", 1.0)))
    if name in ("logcosh", "log-cosh", "robust"):
        return LogCoshKernel(float(kwargs.get("radius", 3.0)))
    raise ValueError(f"unknown kernel {name!r}")

