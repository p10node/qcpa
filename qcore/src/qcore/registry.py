"""Backend registry. Select with get_backend("qulacs") or env QCPA_BACKEND=aer."""
from __future__ import annotations

import importlib
import importlib.util
import os

from .backend import Backend

_REGISTRY: dict[str, tuple[str, str, str | None]] = {
    # name: (module, class, import-probe)
    "numpy": ("qcore.providers.numpy_sv", "NumpyBackend", None),
    "density": ("qcore.providers.density", "DensityMatrixBackend", None),
    "qulacs": ("qcore.providers.qulacs_sv", "QulacsBackend", "qulacs"),
    "aer": ("qcore.providers.aer", "AerBackend", "qiskit_aer"),
    "pennylane": ("qcore.providers.pennylane_dev", "PennyLaneBackend", "pennylane"),
    "cirq": ("qcore.providers.cirq_qsim", "CirqBackend", "cirq"),
    "stim": ("qcore.providers.stim_clifford", "StimBackend", "stim"),
    "quimb": ("qcore.providers.quimb_tn", "QuimbBackend", "quimb"),
    "ibm": ("qcore.providers.ibm_runtime", "IBMRuntimeBackend", "qiskit_ibm_runtime"),
}
_PREFERENCE = ["aer", "cirq", "pennylane", "qulacs", "numpy"]


def register(name: str, module: str, cls: str, probe: str | None = None) -> None:
    _REGISTRY[name] = (module, cls, probe)


def list_backends() -> list[str]:
    return list(_REGISTRY)


def available_backends() -> list[str]:
    out = []
    for name, (_, _, probe) in _REGISTRY.items():
        if probe is None or importlib.util.find_spec(probe) is not None:
            out.append(name)
    return out


def get_backend(name: str | None = None, **kwargs) -> Backend:
    name = name or os.environ.get("QCPA_BACKEND") or next(b for b in _PREFERENCE if b in available_backends())
    if name not in _REGISTRY:
        raise KeyError(f"unknown backend {name!r}; known: {list_backends()}")
    mod, cls, probe = _REGISTRY[name]
    if probe and importlib.util.find_spec(probe) is None:
        raise ImportError(f"backend {name!r} needs package {probe!r}: uv add 'qcore[{name}]'")
    return getattr(importlib.import_module(mod), cls)(**kwargs)
