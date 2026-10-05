"""IBM Quantum hardware / cloud simulators through qiskit-ibm-runtime (SamplerV2).
Requires: `uv add qiskit-ibm-runtime` and a saved account (QiskitRuntimeService.save_account).
Statevector is not available on hardware -> expval falls back to shot-based estimation.
"""
from __future__ import annotations

import time
import numpy as np

from ..backend import Backend, RunResult, counts_reverse_keys
from ..ir import Circuit
from .aer import to_qiskit


class IBMRuntimeBackend(Backend):
    name = "ibm"
    supports_statevector = False

    def __init__(self, seed: int | None = None, backend_name: str | None = None, channel: str | None = None,
                 optimization_level: int = 1):
        super().__init__(seed)
        from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
        from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
        svc = QiskitRuntimeService(channel=channel) if channel else QiskitRuntimeService()
        self.backend = svc.backend(backend_name) if backend_name else svc.least_busy(operational=True, simulator=False)
        self.name = f"ibm:{self.backend.name}"
        self.sampler = SamplerV2(mode=self.backend)
        self.pm = generate_preset_pass_manager(optimization_level=optimization_level, backend=self.backend)

    def statevector(self, circuit: Circuit) -> np.ndarray:
        raise NotImplementedError("hardware backend has no statevector; use run()/expval(shots=...)")

    def run(self, circuit: Circuit, shots: int = 1024) -> RunResult:
        t0 = time.perf_counter()
        c = circuit if circuit.measured_qubits else circuit.copy().measure_all()
        qc = self.pm.run(to_qiskit(c))
        job = self.sampler.run([qc], shots=shots)
        res = job.result()[0]
        counts = res.data.c.get_counts()
        return RunResult(counts_reverse_keys(counts), shots, self.name, time.perf_counter() - t0,
                         meta={"job_id": job.job_id()})
