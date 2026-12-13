"""Compatibility shim for scripts and examples run from the repository root.

The model definitions live in ``neurocuda.models``. This file re-exports them so
that existing ``from models import ...`` statements keep working when a script
is run from a checkout. It is not installed with the package.
"""
from neurocuda.models import (  # noqa: F401
    GradFloor,
    QCFS,
    IFNeuron,
    surrogate_spike,
    LIFNeuron,
    reset_spiking,
    BasicBlock,
    ResNet18CIFAR,
    resnet18_cifar,
    build_snn_from_qcfs,
    reset_snn,
)
