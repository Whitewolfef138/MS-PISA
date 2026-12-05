"""Separable Bregman kernels for the Adult benchmark.

The shifted inverse solves h'(x) + shift*x = target. The shift keeps the
server's Euclidean ridge penalty identical across geometries.
"""

from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class Geometry:
    name: str
    mix: float = 0.5
    scale: float = 0.1
    quadratic_step_scale: float = 1.0

    def __post_init__(self):
        if self.name not in {"quadratic", "logcosh", "pseudohuber"}:
            raise ValueError(f"Unknown geometry {self.name!r}")
        if not 0 <= self.mix < 1 or not math.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("Require 0 <= mix < 1 and finite scale > 0")
        if not math.isfinite(self.quadratic_step_scale) or self.quadratic_step_scale <= 0:
            raise ValueError("Require a finite, positive quadratic step scale")
        if self.name != "quadratic" and self.quadratic_step_scale != 1.0:
            raise ValueError("The quadratic step scale applies only to the quadratic kernel")

    @property
    def quadratic_curvature(self) -> float:
        return 1.0 / self.quadratic_step_scale

    def gradient(self, x: torch.Tensor) -> torch.Tensor:
        if self.name == "quadratic":
            return self.quadratic_curvature * x
        scaled = x / self.scale
        if self.name == "logcosh":
            nonlinear = self.scale * scaled.tanh()
        else:
            nonlinear = x * (1 + scaled.square()).rsqrt()
        return (1 - self.mix) * x + self.mix * nonlinear

    def inverse(self, target: torch.Tensor, shift: float = 0.0) -> torch.Tensor:
        if self.name == "quadratic":
            return target / (self.quadratic_curvature + shift)
        # On [0, infinity), h' is increasing and concave. Start above
        # the root, so exact Newton iterations decrease to it from above.
        magnitude = target.abs()
        lower_curvature = 1 - self.mix + shift
        root = magnitude / lower_curvature
        tolerance = 8 * torch.finfo(target.dtype).eps
        for _ in range(32):
            scaled = root / self.scale
            if self.name == "logcosh":
                tangent = scaled.tanh()
                nonlinear = self.scale * tangent
                curvature = 1 - tangent.square()
            else:
                inverse_radius = (1 + scaled.square()).rsqrt()
                nonlinear = root * inverse_radius
                curvature = inverse_radius.pow(3)
            residual = lower_curvature * root + self.mix * nonlinear - magnitude
            if torch.all(residual.abs() <= tolerance * (1 + magnitude)):
                return target.sign() * root
            root = root - residual / (lower_curvature + self.mix * curvature)
        raise RuntimeError("Kernel inverse failed to reach floating-point tolerance")
