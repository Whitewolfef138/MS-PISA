"""Server-first consensus ADMM with signed Bregman geometry."""

import torch

from .geometry import Geometry


class Consensus:
    """Simulate synchronous agents with persistent multipliers and moments.

    ``advance`` takes one aggregated loss gradient from each agent, evaluated
    at the current ``model_vector``. The coefficient of each extra local
    divergence is the corresponding entry of ``metric``.
    """

    def __init__(
        self, initial: torch.Tensor, weights: torch.Tensor, geometry: Geometry,
        sigma: float, ridge: float,
    ):
        self.geometry = geometry
        self.weights = weights.to(initial).reshape(-1, 1)
        self.ridge = ridge
        self.multipliers = initial.new_zeros((weights.numel(), initial.numel()))
        self.model_vector = self._server(
            geometry.gradient(initial).unsqueeze(0), self.multipliers, sigma,
        )

    def _server(
        self, local_coordinates: torch.Tensor, multipliers: torch.Tensor, sigma: float,
    ) -> torch.Tensor:
        # Translate by the first coordinate to preserve weighted consensus
        # exactly in floating point when all replicas are equal.
        origin = local_coordinates[0]
        mean = origin + (self.weights * (local_coordinates - origin)).sum(0)
        multiplier = (self.weights * multipliers).sum(0)
        return self.geometry.inverse(mean + multiplier / sigma, self.ridge / sigma)

    @torch.no_grad()
    def advance(self, gradients: torch.Tensor, metric: torch.Tensor, sigma: float) -> float:
        model = self.model_vector
        mirror_model = self.geometry.gradient(model)
        direction = gradients + self.multipliers
        mirror_disagreement = -direction / (sigma + metric)
        coordinates = mirror_model + mirror_disagreement
        local = self.geometry.inverse(coordinates)
        multipliers = self.multipliers + sigma * mirror_disagreement
        residual = (self.weights * (local - model).square()).sum().sqrt()
        self.model_vector = self._server(coordinates, multipliers, sigma)
        self.multipliers = multipliers
        return float(residual)
