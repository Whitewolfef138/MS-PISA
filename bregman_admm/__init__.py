"""Bregman consensus ADMM and the existing federated-learning experiments."""

from .kernels import (
    BregmanKernel,
    QuadraticKernel,
    PNormKernel,
    EntropicKernel,
    make_kernel,
)
from .optim import BPISA, PISA, SISA
from .baselines import LocalSGD
from .geometry import Geometry
from .mirror import Consensus

__all__ = [
    "BregmanKernel",
    "QuadraticKernel",
    "PNormKernel",
    "EntropicKernel",
    "make_kernel",
    "BPISA",
    "PISA",
    "SISA",
    "LocalSGD",
    "Geometry",
    "Consensus",
]

