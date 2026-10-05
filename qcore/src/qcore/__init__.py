"""qcore: minimal provider-agnostic quantum IR + backend registry.

Usage
-----
>>> from qcore import Circuit, get_backend
>>> c = Circuit(2).h(0).cx(0, 1).measure_all()
>>> get_backend("numpy").run(c, shots=100).counts
"""
from .ir import Circuit, Gate
from .hamiltonian import Hamiltonian, PauliTerm
from .backend import Backend, RunResult
from .registry import get_backend, list_backends, available_backends
from .noise import NoiseModel

__all__ = [
    "Circuit", "Gate", "Hamiltonian", "PauliTerm",
    "Backend", "RunResult", "NoiseModel", "get_backend", "list_backends", "available_backends",
]
__version__ = "0.1.0"
