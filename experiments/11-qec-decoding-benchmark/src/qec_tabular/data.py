"""Dataset generation: surface-code circuit-level noise -> (detector events, observable flip).

This experiment uses **Stim directly**, not qcore's `Circuit` IR: qcore's IR has no notion of
DETECTOR / OBSERVABLE_INCLUDE annotations or a detector-error-model, so it cannot express a
syndrome-extraction circuit or build the decoding graph MWPM needs. See qcore/README.md (Stim
is listed only as a fast Clifford simulator, `be.run` / `be.expval`, with no QEC-specific API)
and this experiment's README ("Relation to qcore") for the rationale.

Each sample is one run of `d` rounds of the rotated surface-code Z-memory circuit
(`stim.Circuit.generated("surface_code:rotated_memory_z", ...)`) under uniform circuit-level
depolarizing/reset/measurement noise at physical error rate `p`. The feature vector is the
vector of detector (syndrome) bits; the label is whether the logical Z observable was flipped
relative to its d-round-noiseless value. This is exactly the input/output pair a real-time
decoder must map — see Stim (Gidney, arXiv:2103.02202) and the "rotated_memory_z" family used
as the reference benchmark circuit by PyMatching (Higgott & Gidney, arXiv:2303.15933) and
Google's Willow surface-code memory experiment (arXiv:2408.13687).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import stim


def make_circuit(d: int, p: float, rounds: int | None = None) -> stim.Circuit:
    """Rotated surface-code Z-memory circuit, distance `d`, `rounds` QEC rounds (default d),
    uniform circuit-level noise at rate `p` (depolarizing on gates/idles, reset and measurement
    flips)."""
    rounds = d if rounds is None else rounds
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=d,
        rounds=rounds,
        after_clifford_depolarization=p,
        before_round_data_depolarization=p,
        before_measure_flip_probability=p,
        after_reset_flip_probability=p,
    )


def sample_dataset(d: int, p: float, n_train: int, n_test: int, seed: int) -> dict:
    """Sample a train/test split of (detection events, observable flip) pairs.

    Train and test shots are drawn from independent seeded samplers (`seed`, `seed + 1`) of the
    *same* circuit: same physics, i.i.d. shots, no leakage between splits.
    """
    circuit = make_circuit(d, p)
    n_det = circuit.num_detectors
    sampler_train = circuit.compile_detector_sampler(seed=seed)
    sampler_test = circuit.compile_detector_sampler(seed=seed + 1)
    det_train, obs_train = sampler_train.sample(n_train, separate_observables=True)
    det_test, obs_test = sampler_test.sample(n_test, separate_observables=True)
    return {
        "circuit": circuit,
        "d": d,
        "p": p,
        "n_det": n_det,
        "det_train": det_train.astype(np.uint8),
        "obs_train": obs_train.astype(np.uint8)[:, 0],
        "det_test": det_test.astype(np.uint8),
        "obs_test": obs_test.astype(np.uint8)[:, 0],
    }


def npz_path(out_dir, d: int, p: float) -> Path:
    return Path(out_dir) / f"dataset_d{d}_p{p}.npz"


def save_dataset_npz(path, data: dict) -> None:
    """Persist a dataset compactly: detector bits are bit-packed then zlib-compressed (they are
    mostly zero at these physical error rates, so this shrinks the file by ~1-2 orders of
    magnitude relative to a dense float array)."""
    np.savez_compressed(
        path,
        d=data["d"],
        p=data["p"],
        n_det=data["n_det"],
        n_train=len(data["obs_train"]),
        n_test=len(data["obs_test"]),
        det_train_packed=np.packbits(data["det_train"], axis=1),
        obs_train=data["obs_train"],
        det_test_packed=np.packbits(data["det_test"], axis=1),
        obs_test=data["obs_test"],
    )


def load_dataset_npz(path) -> dict:
    """Inverse of `save_dataset_npz` (unpacks detector bits back to a 0/1 uint8 matrix)."""
    z = np.load(path)
    n_det = int(z["n_det"])
    det_train = np.unpackbits(z["det_train_packed"], axis=1, count=n_det)
    det_test = np.unpackbits(z["det_test_packed"], axis=1, count=n_det)
    return {
        "d": int(z["d"]),
        "p": float(z["p"]),
        "n_det": n_det,
        "n_train": int(z["n_train"]),
        "n_test": int(z["n_test"]),
        "det_train": det_train,
        "obs_train": z["obs_train"],
        "det_test": det_test,
        "obs_test": z["obs_test"],
    }
