"""
parameter_study.py

Evaluates the sensitivity of the macroscopic quantum network performance to
individual NV-centre hardware parameters.

The script sweeps five distinct physics parameters individually while holding
all other parameters at their baseline values. The spatial node density is
fixed at 1.0 nodes/km^2 to ensure the network is operating well within the
percolated regime. The study is performed for a non-multiplexed architecture (M=1).

Importantly, distance-based pruning is dependent on the elementary-link rate
threshold, which itself depends on the hardware parameters being swept. Therefore,
a fresh QuantumRepeaterNetwork and pruning pass are generated for every parameter
value, capturing the topological consequences of the hardware variation. The
underlying S2 geometry (coordinates and initial edges), however, depends only
on the fixed spatial density and is correctly reused across the sweep.

Parameters evaluated:
  * P_BSM              : 0.1  -> 1.0    (baseline 0.9993)
  * T_coh              : 0.01 -> 10 s   (baseline 0.05), log-spaced
  * eta_total          : 0.03 -> 0.50   (baseline 0.368, varied via eta_M)
  * alpha (fibre loss) : 0.10 -> 0.22 dB/km (baseline 0.18)
  * V (visibility)     : 0.8  -> 0.99   (baseline 0.95)

Outputs are aggregated and saved to the `results/` directory as a CSV.
"""

import os
import sys
import argparse
import copy
import time
import numpy as np
import pandas as pd
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Path Configuration
# ---------------------------------------------------------------------------
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

from src.repeaters_NV import RepeaterParams, QuantumRepeaterNetwork, build_density_graph

# ---------------------------------------------------------------------------
# Simulation Hyperparameters
# ---------------------------------------------------------------------------
N          = 1000
BETA       = 2.6261
MU         = 0.0233
RHO_FIXED  = 1.0          # Fixed spatial density (nodes/km^2)

N_REPS     = 10           # Number of network topologies generated per parameter value
N_SOURCES  = 150          # Sampled sources per topology
SWEEP_POINTS = 10         # Number of evaluation points per parameter

KMIN_NO_MUX = 100         # Minimum elementary-link rate threshold for pruning

# Output Configuration
RESULTS_DIR = os.path.join(parent_dir, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
OUTPUT_CSV = os.path.join(RESULTS_DIR, "parameter_results.csv")

# ---------------------------------------------------------------------------
# Baseline Hardware Configuration
# ---------------------------------------------------------------------------

def get_baseline_params():
    params = RepeaterParams()
    params.p_det     = 0.95
    params.alpha     = 0.18
    params.V         = 0.95
    params.nu        = 167e3
    params.R_dark    = 100
    params.delta_det = 100e-12
    params.eta_c     = 0.8
    params.P_BSM     = 0.9993
    params.eta_M     = 0.46
    params.T_coh     = 0.05
    return params

BASE = get_baseline_params()

# ---------------------------------------------------------------------------
# Parameter Sweep Definitions
# ---------------------------------------------------------------------------

def _copy_params(overrides):
    """Returns a deep copy of the baseline parameters with specific overrides."""
    p = copy.deepcopy(BASE)
    for k, v in overrides.items():
        setattr(p, k, v)
    return p

def make_pbsm_params(v):
    return _copy_params({"P_BSM": v})

def make_tcoh_params(v):
    return _copy_params({"T_coh": v})

def make_efficiency_params(total_eff):
    """
    Evaluates total efficiency variations by holding cavity coupling (eta_c)
    constant and varying ZPL emission probability (eta_M).
    """
    eta_c = BASE.eta_c
    eta_M = total_eff / eta_c
    return _copy_params({"eta_c": eta_c, "eta_M": eta_M})

def make_alpha_params(v):
    return _copy_params({"alpha": v})

def make_visibility_params(v):
    return _copy_params({"V": v})

SWEEPS = {
    "P_BSM":     (np.linspace(0.1, 1.0, SWEEP_POINTS),                       make_pbsm_params),
    "T_coh":     (np.logspace(np.log10(0.01), np.log10(10), SWEEP_POINTS),   make_tcoh_params),
    "eta_total": (np.linspace(0.03, 0.50, SWEEP_POINTS),                     make_efficiency_params),
    "alpha":     (np.linspace(0.10, 0.22, SWEEP_POINTS),                     make_alpha_params),
    "V":         (np.linspace(0.8, 0.99, SWEEP_POINTS),                      make_visibility_params),
}

# ---------------------------------------------------------------------------
# Metric Evaluation
# ---------------------------------------------------------------------------

def compute_network_metrics(net, n_sources, rng):
    """
    Evaluates macroscopic network performance over a random sample of source nodes.
    The network must be pruned prior to metric evaluation.
    """
    n_nodes = net.A.shape[0]
    sample_size = min(n_sources, n_nodes)
    sources = rng.choice(n_nodes, size=sample_size, replace=False)

    skrs, qbers, fids, ent_rates = [], [], [], []
    n_viable = 0
    n_total = sample_size * (n_nodes - 1)

    for src in sources:
        df = net.analyze_all_paths(int(src))

        for _, row in df.iterrows():
            path = row["path"]
            if path is None or len(path) == 0:
                continue

            skrs.append(max(row["SKR"], 0.0))
            qbers.append(row["Q"])
            fids.append(row["F"])
            ent_rates.append(row["R"])

            if row["SKR"] > 0:
                n_viable += 1

    return {
        "avg_skr": float(np.sum(skrs)) / n_total if n_total > 0 else 0.0,
        "avg_qber": float(np.mean(qbers)) if qbers else np.nan,
        "avg_fidelity": float(np.mean(fids)) if fids else np.nan,
        "avg_ent_rate": float(np.sum(ent_rates)) / n_total if n_total > 0 else 0.0,
        "reachability": n_viable / n_total if n_total > 0 else 0.0,
    }

# ---------------------------------------------------------------------------
# Core Simulation Sweep
# ---------------------------------------------------------------------------

def run_full_sweep(n_reps, progress=True):
    rng = np.random.default_rng(42)
    rows = []

    total_iters = sum(len(vals) for vals, _ in SWEEPS.values()) * n_reps
    pbar = tqdm(total=total_iters, desc="Executing Parameter Sweep") if progress else None

    for rep in range(n_reps):
        # Graph geometry depends solely on spatial density, so build once per repetition
        A, dist, coords, scale_km = build_density_graph(N, RHO_FIXED, BETA, MU)

        for param_label, (values, make_params_fn) in SWEEPS.items():
            for val in values:
                # Generate a fresh parameter set for this specific sweep point
                params = make_params_fn(val)

                net = QuantumRepeaterNetwork(
                    params, A, dist, coords, scale=scale_km, M=1,
                )

                # Prune loss-dominated links based on the specific hardware parameters
                net_pruned = net.prune_by_min_rate(KMIN_NO_MUX)

                # Route and evaluate end-to-end performance
                metrics = compute_network_metrics(net_pruned, N_SOURCES, rng)

                rows.append({
                    "param": param_label,
                    "param_value": float(val),
                    "mux_type": "no_mux",
                    "k_min": KMIN_NO_MUX,
                    "M": 1,
                    "density": RHO_FIXED,
                    "rep": rep,
                    "N": N,
                    "avg_skr": metrics["avg_skr"],
                    "avg_qber": metrics["avg_qber"],
                    "avg_fidelity": metrics["avg_fidelity"],
                    "avg_ent_rate": metrics["avg_ent_rate"],
                    "reachability": metrics["reachability"],
                })

                if pbar is not None:
                    pbar.update(1)

    if pbar is not None:
        pbar.close()
    return rows

# ---------------------------------------------------------------------------
# Benchmarking Execution Time
# ---------------------------------------------------------------------------

def benchmark():
    """
    Times a single topological instantiation and parameter evaluation,
    extrapolating the duration to provide an estimate for the entire sweep.
    """
    rng = np.random.default_rng(0)
    print("Benchmarking single graph instantiation and evaluation...")

    t0 = time.time()
    A, dist, coords, scale_km = build_density_graph(N, RHO_FIXED, BETA, MU)
    t_graph = time.time() - t0

    t1 = time.time()
    net = QuantumRepeaterNetwork(BASE, A, dist, coords, scale=scale_km, M=1)
    net_pruned = net.prune_by_min_rate(KMIN_NO_MUX)
    _ = compute_network_metrics(net_pruned, N_SOURCES, rng)
    t_eval = time.time() - t1

    total_sweep_points = sum(len(vals) for vals, _ in SWEEPS.values())
    per_rep_time = t_graph + (total_sweep_points * t_eval)
    est_total = per_rep_time * N_REPS

    print(f"\nTopological instantiation: {t_graph:.2f} s")
    print(f"Single parameter evaluation: {t_eval:.2f} s")
    print(f"Total sweep iterations: {total_sweep_points * N_REPS}")
    print(f"\nEstimated total runtime: {est_total:.1f} s (~{est_total/60:.1f} min)")

# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", action="store_true",
                         help="Perform a timing benchmark and exit.")
    args = parser.parse_args()

    if args.benchmark:
        benchmark()
    else:
        t0 = time.time()
        rows = run_full_sweep(N_REPS)

        df = pd.DataFrame(rows)
        df.to_csv(OUTPUT_CSV, index=False)

        print(f"Simulation complete. Saved {len(df)} rows to {OUTPUT_CSV}")
        print(f"Total execution time: {time.time() - t0:.1f} seconds")
