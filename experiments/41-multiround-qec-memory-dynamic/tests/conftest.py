import sys
from pathlib import Path

import numpy as np
import pytest
import stim

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def inject(c: stim.Circuit, errors: list[tuple[int, int]]) -> stim.Circuit:
    """Insert X on qubit q at the end of moment k (moments are separated by TICKs) — a deterministic 'error'."""
    out = stim.Circuit()
    k = 0
    pending = {}
    for kk, q in errors:
        pending.setdefault(kk, []).append(q)
    for inst in c.flattened():
        if inst.name == "TICK":
            for q in pending.get(k, []):
                out.append("X", [q])
            k += 1
        out.append(inst)
    for q in pending.get(k, []):          # after the last moment's gates (before nothing): only for k = last
        out.append("X", [q])
    return out


def aer_records(qc, shots=64, seed=1, method="stabilizer") -> np.ndarray:
    """Run a dynamic qiskit circuit on Aer through SamplerV2 and return Stim-ordered records via the harness's own
    joint-count reader (qcore.hwjob.pub_joint_counts)."""
    from qiskit_aer.primitives import SamplerV2
    from qcore.hwjob import pub_joint_counts
    from multiround_qec.decode import counts_to_records
    s = SamplerV2(default_shots=shots, seed=seed, options={"backend_options": {"method": method}})
    pub = s.run([qc]).result()[0]
    return counts_to_records(pub_joint_counts(pub))


@pytest.fixture(scope="session")
def fez():
    pytest.importorskip("qiskit_ibm_runtime")
    from qcore.hwjob import get_backend
    return get_backend("fake:fez")
