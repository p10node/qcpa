"""Between-trajectory spread of the Aer-noise (5, 5)-sector fraction for the device circuits (run.py's fake_fez_aer arm
reports the pooled fraction; samples within one trajectory share their gate errors, so the binomial SE over samples
understates the uncertainty). Writes results/trajectory_spread.json.

    uv run python scripts/trajectory_spread.py --systems 10o_eq --traj 24          # statevector, ~4 min
    uv run python scripts/trajectory_spread.py --systems 16o_eq --traj 6 --chi 64  # MPS, ~4 min per trajectory
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", category=DeprecationWarning)
ROOT = Path(__file__).resolve().parents[1]


def main():
    from qcore.hwjob import Item, get_backend, transpile_items
    from qiskit_aer.noise import NoiseModel
    from sqd_chemistry import circuits as C, noise
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", nargs="+", default=["10o_eq"])
    ap.add_argument("--traj", type=int, default=24)
    ap.add_argument("--shots-per-traj", type=int, default=2000)
    ap.add_argument("--chi", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--backend", default="fake:fez")
    args = ap.parse_args()
    be = get_backend(args.backend)
    nm = NoiseModel.from_backend(be)
    path = ROOT / "results" / "trajectory_spread.json"
    rec = json.loads(path.read_text()) if path.exists() else {}
    for i, key in enumerate(args.systems):
        dc = C.build_device_circuit(key, be)
        it = Item(dc.label, dc.circuit, meta=dc.meta())
        transpile_items([it], be, opt_level=3, seed=args.seed)
        s = dc.system
        if s.space == "10o":
            tr = noise.aer_trajectory_samples(it.isa, be, args.traj, args.shots_per_traj, args.seed + 100 + i, noise_model=nm)
            method = "statevector"
        else:
            tr = noise.aer_mps_trajectory_samples(it.isa, be, args.traj, args.shots_per_traj, args.seed + 100 + i,
                                                  chi=args.chi, noise_model=nm)
            method = f"matrix_product_state chi {args.chi}"
        st = noise.per_trajectory_sector(tr["bits"], tr["traj"], s.norb, s.nelec)
        anc = tr["anc"].any(1) if tr["anc"] is not None else None
        st["ancilla_flag_per_trajectory"] = None if anc is None else [float(anc[tr["traj"] == k].mean()) for k in range(args.traj)]
        st.update({"label": dc.label, "method": method, "n_traj": args.traj, "shots_per_traj": args.shots_per_traj,
                   "seconds": tr["seconds"], "seed": args.seed})
        rec[dc.label] = st
        print(f"{dc.label}: (5,5) fraction {st['mean']:.4f} ± {st['se_between_trajectories']} (between {args.traj} "
              f"trajectories; per trajectory {np.round(st['per_trajectory'], 3).tolist()}), {tr['seconds']:.0f} s")
        path.write_text(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
