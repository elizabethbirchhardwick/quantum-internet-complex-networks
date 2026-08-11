"""
percolation_study_def.py

High-resolution percolation transition study designed to accurately
isolate the critical spatial node density (rho_c) by evaluating the
susceptibility peak of the Giant Connected Component.

This script performs a focused, dense scan over a narrow density window
where the macroscopic transition occurs. By dramatically increasing the
network size (N=5000) and the number of topological realisations (N_REPS=40),
it accurately resolves the statistical fluctuations necessary to calculate
network susceptibility.

The evaluation is restricted to the specific k_min pruning thresholds
adopted in the primary analysis:
    - Non-multiplexed (M=1)  : k_min = 100 pairs/s
    - Multiplexed (M=20)     : k_min = 1000 pairs/s

Outputs are saved to the `results/` directory as a CSV.
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import networkx as nx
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
N       = 5000       # Increased network size for sharp susceptibility resolution
BETA    = 2.6261
MU      = 0.0233
N_REPS  = 40         # Matches the reference paper's 40-instance averaging

# Focused, dense scan of the transition window (nodes / km^2)
DENSITIES = np.logspace(np.log10(2e-4), np.log10(8e-4), 10)

# Target k_min thresholds
KMIN_NO_MUX = [1e2]
KMIN_MUX20  = [1e3]

# Output Configuration
RESULTS_DIR = os.path.join(parent_dir, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
OUTPUT_CSV = os.path.join(RESULTS_DIR, "percolation_results_peak_focus_5.csv")

# ---------------------------------------------------------------------------
# NV-Centre Hardware Parameters
# ---------------------------------------------------------------------------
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

# ---------------------------------------------------------------------------
# Network Evaluation Helpers
# ---------------------------------------------------------------------------

def giant_component_fraction(A):
    """
    Computes the fraction of nodes belonging to the largest connected
    component (Giant Connected Component) of the adjacency matrix A.
    """
    G = nx.from_numpy_array(A)
    largest_cc = max(nx.connected_components(G), key=len)
    return len(largest_cc) / A.shape[0]

def run_case(mux_label, M, kmin_values):
    """
    Executes the high-resolution density sweep for a given multiplexing
    architecture and specific pruning thresholds.
    """
    rows = []
    for rho in tqdm(DENSITIES, desc=f"[{mux_label}] High-res density sweep"):
        for rep in range(N_REPS):
            # Generate the spatial S2 topology
            A, dist, coords, scale_km = build_density_graph(N, rho, BETA, MU)

            # Map the physical hardware constraints to the topology
            net = QuantumRepeaterNetwork(
                params, A, dist, coords, scale=scale_km, M=M,
            )

            # Generate pruned networks for the target threshold
            pruned_networks = net.prune_sweep(kmin_values)

            # Evaluate macroscopic connectivity
            for k_min, pruned in zip(kmin_values, pruned_networks):
                frac = giant_component_fraction(pruned.A)
                rows.append({
                    "mux_type": mux_label,
                    "k_min": k_min,
                    "density": rho,
                    "rep": rep,
                    "N": N,
                    "N_gcc": frac * N,
                    "giant_fraction": frac,
                })
    return rows

# ---------------------------------------------------------------------------
# Main Sweep Execution
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    t0 = time.time()

    all_rows = []

    # Evaluate Non-Multiplexed Architecture
    all_rows += run_case("no_mux", M=1, kmin_values=KMIN_NO_MUX)

    # Evaluate Multiplexed Architecture
    all_rows += run_case("mux20", M=20, kmin_values=KMIN_MUX20)

    # Aggregate and Save Results
    df = pd.DataFrame(all_rows)
    df.to_csv(OUTPUT_CSV, index=False)

    print(f"Simulation complete. Saved {len(df)} rows to {OUTPUT_CSV}")
    print(f"Total execution time: {time.time() - t0:.1f} seconds")
