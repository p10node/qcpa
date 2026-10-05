"""tn_count: tensor-network #SAT counting and feature-inclusion probabilities for
software product-line feature models.

Quantum-inspired, not quantum: this package builds hypergraph tensor networks with
`quimb.tensor` and contracts them with `cotengra`, directly (not through a qcore
backend), because #SAT-by-contraction has no qubit/circuit representation for qcore's
`Circuit`/`Backend` IR to carry -- there are no qubits, no shots and no simulator here,
only the tensor-network toolchain the quantum-simulation community produced. See
README.md Section 3 for the justification. The dependency on `qcore[quimb]` is therefore
a helper dependency only: it pins the quimb/cotengra versions and supplies
`qcore.__version__` for the provenance stamp in `results/results.json`.
"""
from __future__ import annotations

__version__ = "0.1.0"
