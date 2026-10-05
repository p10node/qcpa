"""Synthetic syscall-trace generator (Markov chain) + a documented, non-invoked BETH loader stub.

Why synthetic: reproducible, seeded, no network access at import time (contract rule 7), and it lets us
control exactly how "close" benign and anomalous processes are (via the Dirichlet concentration below),
which is what the diagnostics in `diagnostics.py` are meant to probe.

Real deployment target: BETH (BPF-extended tracking honeypot, Kaggle, Highnam et al. 2021,
arXiv:2109.05238), a public Linux syscall-trace dataset with labelled malicious processes. See
`load_beth_dataset` for how to plug it in -- it is never called by `run.py`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

# ---------------------------------------------------------------------------------------- vocabulary
SYSCALLS: list[str] = [
    "openat", "read", "write", "close", "mmap", "mprotect", "munmap", "brk",
    "access", "stat", "fstat", "lseek", "ioctl", "execve", "socket", "connect",
    "accept", "bind", "dup2", "rename",
]
N_SYSCALLS = len(SYSCALLS)
IDX = {s: i for i, s in enumerate(SYSCALLS)}


def _profile_matrix(preferred: dict[int, list[int]], concentration: float, noise: float, rng: np.random.Generator) -> np.ndarray:
    """Row-stochastic transition matrix built by biasing a Dirichlet prior towards `preferred[i]`
    next-states for each state `i`. Larger `concentration` / smaller `noise` -> a more deterministic,
    "peaked" workflow (used to make the malicious motifs stand out sharply from the benign traffic)."""
    n = N_SYSCALLS
    P = np.zeros((n, n))
    for i in range(n):
        alpha = np.full(n, noise, dtype=float)
        for j in preferred.get(i, []):
            alpha[j] += concentration
        P[i] = rng.dirichlet(alpha)
    return P


def _cyclic_preferred(order: Sequence[int], branch: Sequence[int] = ()) -> dict[int, list[int]]:
    """`order[k] -> order[k+1]` (wrap-around), plus every state in `order` may also branch to `branch`."""
    n = len(order)
    out: dict[int, list[int]] = {}
    for k in range(n):
        out[order[k]] = [order[(k + 1) % n], *branch]
    return out


# ---------------------------------------------------------------------------------------- benign profiles
def benign_profiles(rng: np.random.Generator) -> dict[str, np.ndarray]:
    """3 benign program profiles, each a distinct realistic-ish syscall workflow."""
    web_order = [IDX[s] for s in ("accept", "read", "openat", "read", "write", "close")]
    build_order = [IDX[s] for s in ("openat", "read", "mmap", "close", "stat", "execve")]
    db_order = [IDX[s] for s in ("read", "lseek", "ioctl", "write", "fstat", "brk")]
    return {
        "web_server": _profile_matrix(_cyclic_preferred(web_order, branch=[IDX["mprotect"]]), concentration=12.0, noise=0.6, rng=rng),
        "compiler_build": _profile_matrix(_cyclic_preferred(build_order, branch=[IDX["munmap"]]), concentration=12.0, noise=0.6, rng=rng),
        "database": _profile_matrix(_cyclic_preferred(db_order, branch=[IDX["access"]]), concentration=12.0, noise=0.6, rng=rng),
    }


# ---------------------------------------------------------------------------------------- anomaly profiles
def anomaly_profiles(rng: np.random.Generator) -> dict[str, np.ndarray]:
    """2 attack patterns, sharply concentrated (low noise) so they read as anomalies relative to the
    smoother benign workflows above -- not because they use "forbidden" syscalls (all 20 syscalls are
    shared with benign traffic), but because of the *transition structure*."""
    reverse_shell = [IDX[s] for s in ("socket", "connect", "dup2", "execve")]
    ransomware = [IDX[s] for s in ("read", "write", "rename")]
    return {
        "reverse_shell": _profile_matrix(_cyclic_preferred(reverse_shell), concentration=40.0, noise=0.2, rng=rng),
        "ransomware": _profile_matrix(_cyclic_preferred(ransomware), concentration=40.0, noise=0.2, rng=rng),
    }


def generate_trace(P: np.ndarray, length: int, rng: np.random.Generator, start: int | None = None) -> np.ndarray:
    state = int(rng.integers(N_SYSCALLS)) if start is None else start
    trace = np.empty(length, dtype=np.int64)
    for t in range(length):
        trace[t] = state
        state = int(rng.choice(N_SYSCALLS, p=P[state]))
    return trace


@dataclass
class Dataset:
    train_traces: list[np.ndarray]
    test_traces: list[np.ndarray]
    test_labels: np.ndarray  # 0 = benign, 1 = anomaly
    test_kinds: list[str]  # profile name, for bookkeeping
    train_kinds: list[str]
    meta: dict = field(default_factory=dict)


def generate_dataset(
    n_train_benign: int,
    n_test_benign: int,
    n_test_anomaly: int,
    trace_len: int,
    seed: int = 0,
) -> Dataset:
    """Benign-only training set (one-class setting); test set mixes benign + the two attack profiles
    in equal proportion. Each benign trace is drawn from one of the 3 benign profiles uniformly at
    random (profile identity is not given to the model -- only the trace)."""
    rng = np.random.default_rng(seed)
    benign = benign_profiles(rng)
    anomaly = anomaly_profiles(rng)
    benign_names = list(benign)
    anomaly_names = list(anomaly)

    def draw_benign(n: int) -> tuple[list[np.ndarray], list[str]]:
        traces, kinds = [], []
        for _ in range(n):
            name = benign_names[rng.integers(len(benign_names))]
            traces.append(generate_trace(benign[name], trace_len, rng))
            kinds.append(name)
        return traces, kinds

    train_traces, train_kinds = draw_benign(n_train_benign)
    test_benign_traces, test_benign_kinds = draw_benign(n_test_benign)

    n_per_attack = n_test_anomaly // len(anomaly_names)
    test_anom_traces, test_anom_kinds = [], []
    for i, name in enumerate(anomaly_names):
        cnt = n_per_attack + (n_test_anomaly - n_per_attack * len(anomaly_names) if i == len(anomaly_names) - 1 else 0)
        for _ in range(cnt):
            test_anom_traces.append(generate_trace(anomaly[name], trace_len, rng))
            test_anom_kinds.append(name)

    test_traces = test_benign_traces + test_anom_traces
    test_kinds = test_benign_kinds + test_anom_kinds
    test_labels = np.array([0] * len(test_benign_traces) + [1] * len(test_anom_traces), dtype=np.int64)

    return Dataset(
        train_traces=train_traces, test_traces=test_traces, test_labels=test_labels,
        test_kinds=test_kinds, train_kinds=train_kinds,
        meta={"benign_profiles": benign_names, "anomaly_profiles": anomaly_names,
              "trace_len": trace_len, "n_syscalls": N_SYSCALLS, "seed": seed},
    )


# ---------------------------------------------------------------------------------------- real-data stub
def load_beth_dataset(path: str | None = None):
    """Loader stub for the real BETH dataset (Kaggle: `katehighnam/beth-dataset`,
    Highnam et al. 2021, arXiv:2109.05238). NOT called anywhere in `run.py` (no network access at
    import/run time, per experiment contract rule 7).

    To plug it in:
      1. `kaggle datasets download -d katehighnam/beth-dataset -p <path>` (needs Kaggle API credentials).
      2. Load `labelled_training_data.csv` / `labelled_testing_data.csv` with pandas.
      3. Group rows by `processId`+`hostName` (or the provided process id), ordered by `timestamp`,
         to get one syscall-name sequence per process, using the `eventName` / syscall-id column mapped
         through BETH's syscall table.
      4. Feed the resulting `list[list[str]]` (or indices into a fixed vocabulary) into
         `features.bigram_counts` in place of `SYSCALLS`-indexed synthetic traces -- the rest of the
         pipeline (top-k bigrams -> PCA -> [0, pi] scaling -> feature maps -> kernels) is unchanged.
      5. `sus` / `evil` columns give ground-truth anomaly labels for evaluation.
    """
    raise NotImplementedError(
        "load_beth_dataset is a documented stub (no network access). "
        "See this function's docstring for how to plug in the real Kaggle BETH dataset."
    )
