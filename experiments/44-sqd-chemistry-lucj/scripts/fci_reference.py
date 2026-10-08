"""Exact (10e, 16o) CASCI/FCI referee for N2 / 6-31G at both geometries, cached for run.py.

pyscf `direct_spin1_symm` in the A1g (D2h Ag) sector: the 4 368^2 = 19 079 424 determinants of the 32-qubit space
split over the eight D2h irreps, so only ~2.4 M of them are touched. Writes results/fci_reference.json with the
energies, wall-clock and the top-weight determinants (the full vectors are 153 MB each; `--save-vec` writes them to
results/fci_vec_<label>.npy, which run.py uses for the perfect-ground-state sampler if present; not committed).

    uv run python scripts/fci_reference.py [--R 1.0977 1.5] [--save-vec]
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from sqd_chemistry.chem import R_EQ, R_STRETCH, ci_strings, run_fci_symm

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--R", type=float, nargs="+", default=[R_EQ, R_STRETCH])
    ap.add_argument("--space", default="16o")
    ap.add_argument("--save-vec", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "results"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "fci_reference.json"
    rec = json.loads(path.read_text()) if path.exists() else {"systems": {}}
    for R in args.R:
        label = f"N2_R{R:g}_{args.space}"
        e, vec, wall = run_fci_symm(R, args.space)
        norb = 16 if args.space == "16o" else 10
        sa = ci_strings(norb, 5)
        flat = np.abs(vec.ravel()) ** 2
        top = np.argsort(flat)[::-1][:20]
        ia, ib = np.divmod(top, len(sa))
        n_nonzero = int(np.count_nonzero(np.abs(vec) > 1e-12))
        rec["systems"][label] = {
            "R": R, "space": args.space, "E_FCI": e, "wall_s": wall, "n_det_total": int(vec.size),
            "n_det_nonzero_1e-12": n_nonzero, "c0_sq": float(flat.max()),
            "top_dets": [{"alpha": int(sa[a]), "beta": int(sa[b]), "weight": float(flat[t])} for a, b, t in zip(ia, ib, top)],
            "solver": "pyscf mcscf.CASCI + fci.direct_spin1_symm, wfnsym A1g, conv_tol 1e-9",
            "omp_threads": os.environ.get("OMP_NUM_THREADS"), "timestamp": datetime.now(timezone.utc).isoformat(),
            "machine": platform.platform()}
        print(f"{label}: E_FCI = {e:.8f} Ha  ({wall:.0f} s; c0^2 = {flat.max():.4f}; nonzero {n_nonzero})", flush=True)
        if args.save_vec:
            np.save(out / f"fci_vec_{label}.npy", vec.astype(np.float64))
        path.write_text(json.dumps(rec, indent=1))
    print(f"written {path}")


if __name__ == "__main__":
    main()
