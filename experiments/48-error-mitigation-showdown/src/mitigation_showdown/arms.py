"""The five mitigation arms, their qcore.hwjob flags and their QPU-second bookkeeping.

Four EstimatorV2 jobs run the SAME circuits with different options (the harness takes options per job), and a fifth,
Sampler-side arm repeats experiment 38's own mitigation (global folding C(C†C) with barriers, 2-point ZNE at scales
1 and 3, per-qubit readout inversion from two calibration circuits per lattice):

    raw   --resilience 0                                   no mitigation
    trex  --resilience 1                                   twirled readout error extinction (TREX)
    zne   --resilience 2 --zne-factors 1 3 5               two-qubit gate folding, exponential → linear extrapolation
    pea   --resilience 2 --zne-factors 1 1.5 2 --pea       probabilistic error amplification (Kim et al. 2023)
    fold  (Sampler; scales 1, 3; readout inversion)        experiment 38's manual mitigation

QPU seconds follow the harness rule of thumb (1.4 s per 4 000-shot circuit, × number of noise factors). PEA also runs a
layer-noise-learning phase before the job whose cost the harness cannot estimate (see `pea_learning_estimate`)."""
from __future__ import annotations

from dataclasses import dataclass

SECONDS_PER_4000_SHOT_CIRCUIT = 1.4


@dataclass(frozen=True)
class Arm:
    name: str
    mode: str                         # "estimator" | "sampler"
    resilience: int | None
    factors: tuple[float, ...]        # noise factors (1,) = none
    amplifier: str | None             # None | "gate_folding" | "pea" | "global_folding"
    readout_mitigated: bool
    extrapolators: tuple[str, ...] = ()
    description: str = ""

    @property
    def n_factors(self) -> int:
        return len(self.factors)

    def harness_flags(self) -> list[str]:
        """The qcore.hwjob CLI flags this arm stands for (the Sampler arm needs none)."""
        if self.mode != "estimator":
            return []
        out = ["--resilience", str(self.resilience)]
        if self.amplifier in ("gate_folding", "pea"):
            out += ["--zne-factors"] + [f"{f:g}" for f in self.factors]
        if self.amplifier == "pea":
            out.append("--pea")
        return out

    def qpu_seconds(self, n_circuits: int, shots: int = 4000) -> float:
        return SECONDS_PER_4000_SHOT_CIRCUIT * n_circuits * self.n_factors * shots / 4000


ARMS: dict[str, Arm] = {
    "raw": Arm("raw", "estimator", 0, (1.0,), None, False, (), "resilience 0: no mitigation"),
    "trex": Arm("trex", "estimator", 1, (1.0,), None, True, (), "resilience 1: TREX readout twirling"),
    "zne": Arm("zne", "estimator", 2, (1.0, 3.0, 5.0), "gate_folding", True, ("exponential", "linear"),
               "resilience 2: TREX + gate twirling + ZNE by 2q gate folding (1, 3, 5)"),
    "pea": Arm("pea", "estimator", 2, (1.0, 1.5, 2.0), "pea", True, ("exponential", "linear"),
               "resilience 2 + PEA: learned Pauli-Lindblad layer noise amplified by (1, 1.5, 2)"),
    "fold": Arm("fold", "sampler", None, (1.0, 3.0), "global_folding", True, ("linear",),
                "experiment 38's Sampler-side mitigation: global folding (1, 3), 2-point ZNE, readout inversion"),
}
ESTIMATOR_ARMS = ("raw", "trex", "zne", "pea")

# qcore.hwjob default when --pea is given without --zne-factors
HARNESS_PEA_DEFAULT_FACTORS = (1.0, 1.5, 2.0)


def pea_learning_estimate(n_unique_layers: int) -> dict:
    """Order-of-magnitude cost of PEA's layer noise learning with qiskit-ibm-runtime's documented defaults
    (LayerNoiseLearningOptions: 32 randomizations × layer-pair depths (0, 1, 2, 4, 16, 32) × 128 shots per layer;
    9 measurement bases per layer is our assumption for learning all 2-local Pauli fidelities on heavy-hex). It turns
    shots into QPU seconds with the same 1.4 s / 4 000 shots rule — which was measured on circuits of a few hundred µs
    and is NOT validated for thousands of short learning circuits. The harness cannot estimate this; the job's
    `usage` after a real run is the only number to trust."""
    rand, depths, shots, bases = 32, 6, 128, 9
    per_layer = rand * depths * bases * shots
    total = per_layer * n_unique_layers
    return {"n_unique_layers": n_unique_layers, "shots_per_layer": per_layer, "total_shots": total,
            "circuits": rand * depths * bases * n_unique_layers,
            "qpu_s_rule_of_thumb": SECONDS_PER_4000_SHOT_CIRCUIT * total / 4000,
            "assumptions": "defaults of LayerNoiseLearningOptions (32 randomizations, depths 0,1,2,4,16,32, 128 shots) "
                           "and 9 bases per layer (our assumption); 1.4 s per 4000 shots (not validated for "
                           "learning circuits); IBM does not publish an Open Plan figure"}
