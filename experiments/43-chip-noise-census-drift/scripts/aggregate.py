"""Aggregate every experiment-43 census record in results/hardware/ (real days and fake-twin pseudo-days):
per-qubit RB / readout / T1 / T2* vs calibration, per-edge mirror error vs calibration CZ error, readout-correlation
heat maps, the witness number day by day, drift (per-day medians, coefficient of variation, qubits that change class)
and device-vs-twin ratios. Same code as the last step of run.py.

    uv run python scripts/aggregate.py [--records results/hardware] [--out results] [--reanalyse] [--no-figures]
"""
from noise_census.aggregate import main

if __name__ == "__main__":
    main()
