"""The frozen twin's witness ⟨Z_b⟩ on the patch a real census day actually used (README §5.3 method, §5.6 item 5).

Reads the day's census record, takes `metrics.witness.patch_physical_qubits` (lattice order), and runs
`noise_census.twin_witness.twin_witness` on the matching fake twin (fake_<device>): exact expectation values per Pauli
trajectory, the bulk qubit's twin readout folded in. Writes results/twin_witness_<JOB>.json with the device value next to
it and the inverse-variance pool over this patch and experiment 38's three patches (`results/results.json`).

    uv run python scripts/twin_witness_day.py results/hardware/exp43-noise-census_ibm_fez_<JOB>.json [--traj 10]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from noise_census.twin_witness import pool_twin_minus_device, twin_witness
from noise_census.witness import patch_lattice

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("record")
    ap.add_argument("--traj", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    rec = json.loads(Path(args.record).read_text())
    w = rec["metrics"]["witness"]
    from qiskit_ibm_runtime import fake_provider
    name = "Fake" + rec["backend"].replace("ibm_", "").capitalize()
    fb = getattr(fake_provider, name)()
    r = twin_witness(fb, w["patch_physical_qubits"], n_traj=args.traj, seed=args.seed)
    lat = patch_lattice()
    errs = [getattr(fb.target["cz"].get((w["patch_physical_qubits"][a], w["patch_physical_qubits"][b])), "error", None)
            for a, b in lat.edges]
    r.update({"what": f"census witness patch of {rec['backend']} {rec['metrics']['tag']} on {fb.name}",
              "twin_broken_couplers_on_patch": sum(e is None or e >= 0.5 for e in errs),
              "twin_cz_error_median_on_patch": float(sorted(e for e in errs if e is not None)[len(errs) // 2]),
              "device_record": Path(args.record).name, "device_z_bulk": w["z_bulk"], "device_se": w["se_z_bulk"],
              "device_dd": bool(rec.get("dd")), "twin_minus_device": r["z_bulk"] - w["z_bulk"],
              "exact": (w.get("exact") or {}).get("z_bulk")})
    prior = json.loads((ROOT / "results" / "results.json").read_text())["metrics"].get("twin_witness") or []
    pooled_38 = pool_twin_minus_device(prior)
    pooled_all = pool_twin_minus_device(prior + [r])
    out = {"census_day": r, "pooled_exp38_patches": pooled_38, "pooled_with_census_day": pooled_all}
    p = ROOT / "results" / f"twin_witness_{rec['job_id']}.json"
    p.write_text(json.dumps(out, indent=1))
    print(f"twin ⟨Z_b⟩ = {r['z_bulk']:+.3f} ± {r['se']:.3f} on {r['patch']} (bulk {r['bulk_physical']}, "
          f"{r['mean_pauli_errors_per_trajectory']:.1f} Pauli errors/trajectory, {r['seconds']:.0f} s); device "
          f"{w['z_bulk']:+.3f} ± {w['se_z_bulk']:.3f}; twin − device = {r['twin_minus_device']:+.3f}")
    if pooled_all:
        print(f"pooled twin − device over {pooled_all['n_patches']} patches: {pooled_all['twin_minus_device']:+.3f} ± "
              f"{pooled_all['se']:.3f} (z = {pooled_all['z']:+.1f})")
    print(f"wrote {p}")
    return out


if __name__ == "__main__":
    main()
