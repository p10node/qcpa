"""Why the device circuit's noiseless state is almost the HF determinant: the same CCSD amplitudes as a full UCJ (every
Jastrow pair, every double-factorisation term) versus the heavy-hex zig-zag LUCJ (neighbour alpha-alpha pairs, alpha-beta
only on p = 0, 4, 8), at 1, 2 and all repetitions, plus ffsim's compressed ("optimize=True") factorisation of the
zig-zag pattern. 20-qubit (10e,10o) systems only (63 504 amplitudes, seconds). Writes results/lucj_locality.json.

    uv run python scripts/lucj_locality_check.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from sqd_chemistry import lucj
from sqd_chemistry.chem import R_EQ, R_STRETCH, build_system

ROOT = Path(__file__).resolve().parents[1]


def main():
    import ffsim
    out = {"note": "E - E_FCI in mHa and |<HF|psi>|^2; zig-zag pairs = run.py's device pattern with ab pairs (0,0),(4,4),(8,8)",
           "systems": {}}
    for R in (R_EQ, R_STRETCH):
        s = build_system(R, "10o", cisd=False)
        pa, pab = lucj.interaction_pairs(s.norb)
        rows = []
        for name, ip, opt in (("UCJ, all pairs", None, False), ("LUCJ zig-zag", (pa, pab), False),
                              ("LUCJ zig-zag, compressed DF (optimize=True)", (pa, pab), True)):
            for reps in (1, 2, None):
                if opt and reps is None:
                    continue
                t0 = time.perf_counter()
                op = ffsim.UCJOpSpinBalanced.from_t_amplitudes(s.t2, t1=s.t1, n_reps=reps, interaction_pairs=ip,
                                                               optimize=opt)
                vec = lucj.lucj_state(op, s.norb, s.nelec)
                E = lucj.energy(vec, s.h1, s.h2, s.ecore, s.norb, s.nelec)
                rows.append({"ansatz": name, "n_reps": op.n_reps, "reps_requested": reps,
                             "error_mha": (E - s.e_fci) * 1000, "p_hf": float(abs(vec[0]) ** 2),
                             "seconds": time.perf_counter() - t0})
                print(f"{s.label} {name:45s} reps {op.n_reps:3d}: E - E_FCI {rows[-1]['error_mha']:8.2f} mHa, "
                      f"p_HF {rows[-1]['p_hf']:.4f}")
        out["systems"][s.label] = {"E_FCI": s.e_fci, "E_HF_err_mha": (s.e_hf - s.e_fci) * 1000,
                                   "fci_c0_sq": float(abs(s.fci_vec.ravel()[0]) ** 2), "rows": rows}
    (ROOT / "results" / "lucj_locality.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
