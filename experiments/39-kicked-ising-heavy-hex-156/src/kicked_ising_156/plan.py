"""The hardware plan (which circuits run) and the referee bundle attached to every circuit, shared by run.py (laptop
side) and scripts/hardware_run_ibm.py (device side) so both see exactly the same circuits and numbers."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from .circuits import is_clifford_angle
from .device import ChipGraph
from .noise import from_calibration
from .observables import NAMES
from .referee import (DEFAULTS, classical_referees, ladder_errors, lightcone_mps_referees, mps_referees,
                      noisy_predictions, point_referee, tkey)

HALF_PI = math.pi / 2
DEFAULT = {"thetas": [0.4, 0.8, HALF_PI], "steps": [5, 10, 20], "fold_thetas": [0.8], "fold_scale": 3, "control_zero": False}
FULL = {"thetas": [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, HALF_PI], "steps": [2, 5, 10, 15, 20],
        "fold_thetas": [0.2, 0.4, 0.6, 0.8, 1.0, 1.2], "fold_scale": 3, "control_zero": True}


def plan_points(thetas, steps, fold_thetas, fold_scale: int = 3, control_zero: bool = False) -> list[dict]:
    pts = []
    for th in thetas:
        for k in steps:
            pts.append({"theta": float(th), "k": int(k), "scale": 1})
        if any(abs(th - f) < 1e-9 for f in fold_thetas) and not is_clifford_angle(th):
            for k in steps:
                pts.append({"theta": float(th), "k": int(k), "scale": int(fold_scale)})
    if control_zero:                                  # θ_h = 0: CZ layers on |0…0⟩, every Z string exactly +1
        pts.append({"theta": 0.0, "k": int(max(steps)), "scale": 1})   # (needs opt level 1: level 3 deletes it)
    return pts


def label(sig: str, p: dict) -> str:
    return f"g{sig}_th{p['theta']:.3f}_k{p['k']:02d}_x{p['scale']}"


def folds_by_theta(points) -> dict:
    out: dict[str, list[int]] = {}
    for p in points:
        if p["scale"] > 1:
            out.setdefault(tkey(p["theta"]), [])
            if p["scale"] not in out[tkey(p["theta"])]:
                out[tkey(p["theta"])].append(p["scale"])
    return out


def build_bundle(cg: ChipGraph, points: list[dict], cfg: dict | None = None, with_mps: bool = True,
                 with_predictions: bool = True, log: bool = True, checkpoint: Path | None = None) -> dict:
    """Referees (noiseless) + MPS + calibration-model predictions for every point; JSON-serialisable. With
    `checkpoint`, every finished θ of every stage is saved there and reused by a rerun on the same graph/points/config."""
    cfg = {**DEFAULTS, **(cfg or {})}
    thetas = sorted({p["theta"] for p in points})
    ks = sorted({p["k"] for p in points})
    key = json.dumps([cg.signature(), points, {k: v for k, v in cfg.items()
                                               if not (k.startswith("lc_mps") or k.startswith("mps_big"))}],
                     sort_keys=True, default=str)
    ck = {"key": key, "ref": {}, "mps": {}, "pred": {}, "lcmps": {}}
    if checkpoint is not None and Path(checkpoint).exists():
        old = load_bundle(checkpoint)
        if old and old.get("key") == key:
            ck = old
            if log:
                print(f"  checkpoint {checkpoint}: reusing {len(ck['ref'])} referee, {len(ck['mps'])} MPS, "
                      f"{len(ck['pred'])} prediction θ", flush=True)
        elif old:                                     # different graph/points/config: keep the old file, start fresh
            Path(checkpoint).rename(Path(checkpoint).with_suffix(".stale.json"))

    def save():
        if checkpoint is not None:
            save_bundle(ck, Path(checkpoint))

    ck.setdefault("t", {"referees": 0.0, "mps": 0.0, "predictions": 0.0})

    def timed(stage, fn):
        t = time.perf_counter()
        r = fn()
        ck["t"][stage] = ck["t"].get(stage, 0.0) + time.perf_counter() - t
        return r

    t0 = time.perf_counter()
    for th in thetas:
        if tkey(th) not in ck["ref"]:
            ck["ref"][tkey(th)] = timed("referees", lambda: classical_referees(cg, [th], ks, cfg, log))
            save()
    first = ck["ref"][tkey(thetas[0])]
    ref = {k: v for k, v in first.items() if k != "per_theta"}
    ref["config"] = cfg
    ref["per_theta"] = {tkey(th): ck["ref"][tkey(th)]["per_theta"][tkey(th)] for th in thetas}
    ck.setdefault("lcmps", {})
    if cfg.get("lc_mps_chi"):
        for th in thetas:
            if is_clifford_angle(th):
                continue
            ck_key = f"{tkey(th)}_{cfg['lc_mps_chi']}_{cfg['lc_mps_max_qubits']}"
            if ck_key not in ck["lcmps"]:
                ck["lcmps"][ck_key] = timed("referees", lambda: lightcone_mps_referees(cg, th, ks, ref["per_theta"][tkey(th)],
                                                                                    cfg, log))
                save()
            ref["per_theta"][tkey(th)]["lightcone_mps"] = ck["lcmps"][ck_key]
    t_ref = time.perf_counter() - t0
    mps = {}
    if with_mps:
        chis = sorted(cfg["mps_chis"])
        for th in thetas:
            if is_clifford_angle(th):
                continue
            want = [c for c in chis if c != chis[-1] or len(chis) == 1
                    or any(abs(th - t) < 1e-9 for t in cfg["mps_big_chi_thetas"])]
            have = ck["mps"].setdefault(tkey(th), {})
            for chi in want:
                if str(chi) not in have:
                    one = {**cfg, "mps_chis": [chi], "mps_big_chi_thetas": [th]}
                    have.update(timed("mps", lambda: mps_referees(cg, [th], ks, one, log)).get(tkey(th), {}))
                    save()
            if have:
                mps[tkey(th)] = {c: have[c] for c in sorted(have, key=int) if int(c) in want}
    t_mps = time.perf_counter() - t0 - t_ref
    noise = from_calibration(cg)
    zst = {tkey(th): ref["per_theta"][tkey(th)].get("zstab") for th in thetas}
    pred = {}
    if with_predictions:
        for th in thetas:
            if tkey(th) not in ck["pred"]:
                ck["pred"][tkey(th)] = timed("predictions", lambda: noisy_predictions(
                    cg, noise, [th], ks, folds_by_theta(points), cfg, zst.get(tkey(th)), log))[tkey(th)]
                save()
            pred[tkey(th)] = ck["pred"][tkey(th)]
    t_pred = time.perf_counter() - t0 - t_ref - t_mps
    return {"signature": cg.signature(), "graph_name": cg.name, "config": cfg, "referees": ref, "mps": mps,
            "predictions": pred, "noise_model": noise.summary(),
            "timing_s": {"referees": t_ref, "mps": t_mps, "predictions": t_pred},
            "compute_s_including_checkpointed": dict(ck["t"])}


def point_exact(bundle: dict, p: dict) -> dict:
    """The `exact=` dict of one hardware circuit: per observable the referee (class, value, uncertainty, sources) and
    the calibration-model prediction for this exact circuit (scale included); for Clifford points the Z-stabiliser
    checks."""
    th, k, s = p["theta"], p["k"], p["scale"]
    ref = bundle["referees"]
    if tkey(th) not in ref["per_theta"]:
        return {}
    out = {"theta": th, "k": k, "scale": s, "observables": {}}
    for name in NAMES:
        out["observables"][name] = point_referee(ref, bundle.get("mps", {}), th, k, name)
    rec = ref["per_theta"][tkey(th)]
    if rec["clifford"]:
        zs = rec["zstab"][str(k)]
        out["zstab"] = {"dimension": zs["dimension"], "weights": zs["weights"], "checks": zs["checks"]}
    pr = bundle.get("predictions", {}).get(tkey(th), {}).get("per_point", {}).get(f"{k}_{s}")
    if pr is not None:
        pr = dict(pr)
        cfg = {**DEFAULTS, **bundle.get("config", {})}
        if not rec["clifford"]:
            # the noisy SPD runs at one δ; trust it only where the noiseless SPD at that δ reproduces the referee
            notes = {}
            for name, dkey in (("z_bulk", "noisy_delta_site"), ("m", "noisy_delta_m"), ("z10", "noisy_delta_str"),
                               ("z17", "noisy_delta_str")):
                r = rec["spd"].get(name, {}).get(f"{cfg[dkey]:g}")
                ref_v = out["observables"][name].get("value")
                if r is None or r["steps_done"] < k:
                    why = "noiseless SPD at this δ unavailable"
                elif r["collapsed_at_step"] is not None and r["collapsed_at_step"] <= k:
                    why = f"noiseless SPD at δ={cfg[dkey]:g} collapsed at step {r['collapsed_at_step']}"
                elif ref_v is not None and abs(r["values"][k - 1] - ref_v) > 0.05:
                    why = f"noiseless SPD at δ={cfg[dkey]:g} is {abs(r['values'][k - 1] - ref_v):.3f} from the referee"
                elif pr.get(f"{name}_collapsed"):
                    why = f"noisy SPD at δ={cfg[dkey]:g} collapsed (every coefficient below δ)"
                else:
                    why = None
                if why:
                    notes[name] = why
                    pr[f"{name}_raw"] = pr.get(name)
                    pr[name] = None
            if notes:
                pr["unreliable"] = notes
        out["prediction_calibration_model"] = pr
    return out


def save_bundle(bundle: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(bundle, default=_jd))
    return path


def load_bundle(path: Path) -> dict | None:
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return None


def bundle_covers(bundle: dict | None, points: list[dict]) -> bool:
    if not bundle:
        return False
    ref = bundle["referees"]
    for p in points:
        r = ref["per_theta"].get(tkey(p["theta"]))
        if r is None or p["k"] not in ref["steps"]:
            return False
        if p["scale"] > 1 and f"{p['k']}_{p['scale']}" not in bundle.get("predictions", {}).get(tkey(p["theta"]), {}).get("per_point", {}):
            return False
    return True


def _jd(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)
