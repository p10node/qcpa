"""Cross-backend benchmark: random layered circuit, statevector time vs n_qubits."""
from __future__ import annotations
import time
import numpy as np
from .ir import Circuit
from .registry import get_backend, available_backends


def random_layered_circuit(n: int, depth: int, seed: int = 0) -> Circuit:
    rng = np.random.default_rng(seed)
    c = Circuit(n)
    for d in range(depth):
        for q in range(n):
            c.ry(float(rng.uniform(0, 2 * np.pi)), q).rz(float(rng.uniform(0, 2 * np.pi)), q)
        for q in range(d % 2, n - 1, 2):
            c.cx(q, q + 1)
    return c


def benchmark(qubits=(10, 14, 18, 20, 22), depth: int = 10, backends: list[str] | None = None, repeat: int = 1):
    backends = backends or [b for b in available_backends() if b not in ("ibm", "stim")]
    rows = []
    for name in backends:
        try:
            be = get_backend(name)
        except Exception as e:  # noqa
            print(f"skip {name}: {e}"); continue
        for n in qubits:
            if n > be.max_qubits:
                continue
            c = random_layered_circuit(n, depth)
            try:
                ts = []
                for _ in range(repeat):
                    t0 = time.perf_counter(); be.statevector(c); ts.append(time.perf_counter() - t0)
                rows.append((name, n, min(ts)))
                print(f"{name:10s} n={n:2d} depth={depth} statevector {min(ts):8.3f}s")
            except Exception as e:  # noqa
                print(f"{name:10s} n={n:2d} FAILED: {type(e).__name__}: {e}")
    return rows


if __name__ == "__main__":
    benchmark()
