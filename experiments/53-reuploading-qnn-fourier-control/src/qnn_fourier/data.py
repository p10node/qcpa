"""Synthetic, seeded tasks with known Fourier structure (no downloads). Inputs live on the torus [0, 2pi)^d so that
integer-frequency models are well specified; train labels carry Gaussian noise (regression) or 5 % label flips
(classification); test targets are noise-free so that MSE / accuracy measure distance to the true function.
Regression test sets are a dense offset grid on the torus (test MSE = L2 distance to the target); classification
test sets are 1 000 uniform points with clean labels."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

import numpy as np

TWO_PI = 2 * np.pi


def f_in_spectrum(x):
    """Three integer frequencies {1, 2, 3}: inside every 1-D QNN spectrum used here (K >= 3)."""
    return 0.4 * np.cos(x + 0.3) + 0.3 * np.cos(2 * x - 1.0) + 0.2 * np.sin(3 * x + 0.5)


def f_above_cutoff(x):
    """Frequencies {1, 5}: the 5 lies above the cutoff K <= 4 of the 1-D QNNs used here."""
    return 0.5 * np.sin(x + 0.2) + 0.4 * np.cos(5 * x)


def f_square(x):
    """0.8 sign(sin x): odd harmonics with amplitude 3.2 / (pi k); every truncation leaves a floor."""
    return 0.8 * np.sign(np.sin(x))


def f_product_2d(X):
    """0.8 sin(x1) sin(2 x2) = 0.4 [cos(x1 - 2x2) - cos(x1 + 2x2)]: inside {-2..2}^2."""
    X = np.atleast_2d(X)
    return 0.8 * np.sin(X[:, 0]) * np.sin(2 * X[:, 1])


def g_cls_4d(X):
    """Decision function with frequency vectors (1,-1,0,0), (0,0,0,2), (1,0,1,0); label = sign(g)."""
    X = np.atleast_2d(X)
    return np.cos(X[:, 0] - X[:, 1]) + 0.8 * np.sin(2 * X[:, 3]) + 0.6 * np.cos(X[:, 0] + X[:, 2])


TEACHER_SEED = 12345


@lru_cache(maxsize=1)
def teacher_theta():
    """Teacher for the in-class classification task: QNN(n=4, L=2, one feature per qubit) with the first uniform
    random theta (stream TEACHER_SEED) whose sign is balanced (40-60 % positive) and whose output std >= 0.25 on a
    4 000-point reference sample. Deterministic."""
    from .qnn import QNN, random_theta
    T = QNN(4, 2, "z0", one_d=False); r = np.random.default_rng(TEACHER_SEED)
    ref = r.uniform(0, TWO_PI, (4000, 4))
    while True:
        th = random_theta(T, r); f = T.forward(th, ref)
        if 0.4 <= np.mean(f > 0) <= 0.6 and f.std() >= 0.25:
            return T, th


def g_teacher_4d(X):
    T, th = teacher_theta()
    return T.forward(th, np.atleast_2d(X))


@dataclass(frozen=True)
class TaskSpec:
    name: str
    kind: str          # "reg" or "cls"
    d: int
    fn: Callable
    n_train: int
    n_test: int
    noise: float       # Gaussian sigma (reg) or flip probability (cls)
    note: str


TASKS: dict[str, TaskSpec] = {
    "in_spectrum": TaskSpec("in_spectrum", "reg", 1, f_in_spectrum, 40, 400, 0.05, "sum of frequencies 1, 2, 3"),
    "above_cutoff": TaskSpec("above_cutoff", "reg", 1, f_above_cutoff, 40, 400, 0.05, "frequencies 1 and 5"),
    "square_wave": TaskSpec("square_wave", "reg", 1, f_square, 40, 400, 0.05, "0.8 sign(sin x)"),
    "product_2d": TaskSpec("product_2d", "reg", 2, f_product_2d, 80, 400, 0.05, "0.8 sin(x1) sin(2 x2)"),
    "fourier_cls_4d": TaskSpec("fourier_cls_4d", "cls", 4, g_cls_4d, 200, 1000, 0.05,
                               "sign[cos(x0-x1) + 0.8 sin(2x3) + 0.6 cos(x0+x2)], 5 % train flips"),
    "qnn_teacher_cls_4d": TaskSpec("qnn_teacher_cls_4d", "cls", 4, g_teacher_4d, 200, 1000, 0.05,
                                   "sign of a random-theta QNN(4 qubits, L=2) of the student's architecture, 5 % train flips"),
}

GRID_TEST = {1: 1024, 2: 48}   # regression test sets: offset uniform grid (N points per axis) = L2 error on the torus


def grid_test_set(d: int) -> np.ndarray:
    N = GRID_TEST[d]; g = TWO_PI * (np.arange(N) + 0.5) / N
    return g if d == 1 else np.stack(np.meshgrid(*([g] * d), indexing="ij"), -1).reshape(-1, d)


def make(task: str, seed: int, n_train: int | None = None, n_test: int | None = None) -> dict:
    """Seeded draw of one task instance. Distinct, reproducible streams per (task, seed)."""
    spec = TASKS[task]
    rng = np.random.default_rng([seed, sum(map(ord, task))])
    ntr, nte = n_train or spec.n_train, n_test or spec.n_test
    shape = (lambda m: (m,)) if spec.d == 1 else (lambda m: (m, spec.d))
    Xtr = rng.uniform(0, TWO_PI, size=shape(ntr)); Xte = rng.uniform(0, TWO_PI, size=shape(nte))
    if spec.kind == "reg" and n_test is None:
        Xte = grid_test_set(spec.d)
    if spec.kind == "reg":
        ytr = spec.fn(Xtr) + spec.noise * rng.standard_normal(ntr); yte = spec.fn(Xte)
    else:
        ytr = np.where(spec.fn(Xtr) >= 0, 1.0, -1.0); yte = np.where(spec.fn(Xte) >= 0, 1.0, -1.0)
        flip = rng.random(ntr) < spec.noise; ytr = np.where(flip, -ytr, ytr)
    return {"task": task, "kind": spec.kind, "d": spec.d, "Xtr": Xtr, "ytr": ytr, "Xte": Xte, "yte": yte}
