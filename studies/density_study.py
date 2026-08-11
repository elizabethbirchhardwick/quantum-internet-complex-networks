"""
density_study.py

Simulates the performance of a quantum repeater network across varying spatial node densities.
This script evaluates both non-multiplexed (M=1) and multiplexed (M=20) architectures
over a spatially embedded complex network (S2 graph).

For each density and multiplexing setting, the simulation pipeline proceeds as follows:
  1. Topology Generation: A random geometric S2 graph is generated at the specified density.
  2. Physical Pruning: The network is pruned using a minimum entanglement generation rate
     threshold (k_min) to eliminate physically unviable, loss-dominated long-distance links.
  3. Metric Evaluation: Macroscopic network performance metrics (Secret Key Rate, QBER,
     Fidelity, Entanglement Rate, and Reachability) are evaluated over a random sample
     of source nodes using a sequential entanglement swapping protocol.

Outputs are aggregated and saved to a CSV file to facilitate downstream data visualization.
"""

import os
import sys
import time
import numpy as np
import pandas as pd
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Path Configuration
# ---------------------------------------------------------------------------
# Dynamically resolve absolute paths to ensure imports and file saves work
# consistently regardless of the directory from which the script is executed.
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)

if parent_dir not in sys.path:
    sys.path.append(parent_dir)

from src.repeaters_NV import RepeaterParams, QuantumRepeaterNetwork, build_density_graph

# ---------------------------------------------------------------------------
# Simulation Hyperparameters
# ---------------------------------------------------------------------------

# Network Topology Parameters
N = 1000                             # Total number of nodes in the network
BETA = 2.6261                        # Clustering coefficient parameter (S2 model)
MU = 0.0233                          # Average degree parameter (S2 model)
N_REPS = 10                          # Number of independent network topologies generated per density
N_SOURCES = 150                      # Number of source nodes sampled per topology to estimate macroscopic averages

# Density Sweep Array (nodes / km^2)
DENSITIES = np.logspace(-4, 1, 50)

# Pruning Thresholds and Architecture Modes
KMIN_NO_MUX = 100                    # Minimum elementary-link rate (pairs/s) for M=1
KMIN_MUX20  = 1000                   # Minimum elementary-link rate (pairs/s) for M=20
M_MUX       = 20                     # Number of multiplexed temporal modes

# Output Configuration
RESULTS_DIR = os.path.join(parent_dir, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
OUTPUT_CSV = os.path.join(RESULTS_DIR, "density_results.csv")

# ---------------------------------------------------------------------------
# NV-Centre Hardware Parameters
# ---------------------------------------------------------------------------
params = RepeaterParams()
params.p_det     = 0.95              # SNSPD detection efficiency
params.alpha     = 0.18              # Optical fibre attenuation [dB/km]
params.V         = 0.95              # Interferometric visibility
params.nu        = 167e3             # Source repetition attempt rate [Hz]
params.R_dark    = 100               # Detector dark-count rate [Hz]
params.delta_det = 100e-12           # Detector time-gate duration [s]
params.eta_c     = 0.8               # Cavity-to-fibre coupling efficiency
params.P_BSM     = 0.9993            # Internal BSM gate success probability
params.eta_M     = 0.46              # ZPL emission probability
params.T_coh     = 0.05              # Nuclear-spin memory coherence time [s]

# ---------------------------------------------------------------------------
# Metric Evaluation
# ---------------------------------------------------------------------------

def compute_network_metrics(net, n_sources, rng):
    """
    Evaluates macroscopic network performance by averaging routing outcomes over
    a random sample of source nodes.

    Note: The network object (`net`) must be pruned prior to this step, as the
    pruning threshold inherently alters the topology available to the routing algorithm.

    Parameters
    ----------
    net : QuantumRepeaterNetwork
        The pruned network graph populated with physical edge weights.
    n_sources : int
        The number of source nodes to evaluate.
    rng : numpy.random.Generator
        Random number generator for reproducible sampling.

    Returns
    -------
    dict
        A dictionary containing the aggregated network averages for SKR, QBER,
        Fidelity, Entanglement Rate, and Reachability.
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

            # Discard unreachable destinations
            if path is None or len(path) == 0:
                continue

            skrs.append(max(row["SKR"], 0.0))
            qbers.append(row["Q"])
            fids.append(row["F"])
            ent_rates.append(row["R"])

            # A connection is viable if it satisfies the information-theoretic security threshold
            if row["SKR"] > 0:
                n_viable += 1

    return {
        'avg_skr': float(np.sum(skrs)) / n_total if n_total > 0 else 0.0,
        "avg_qber": float(np.mean(qbers)) if qbers else np.nan,
        "avg_fidelity": float(np.mean(fids)) if fids else np.nan,
        'avg_ent_rate': float(np.sum(ent_rates)) / n_total if n_total > 0 else 0.0,
        "reachability": n_viable / n_total if n_total > 0 else 0.0,
    }


# ---------------------------------------------------------------------------
# Main Sweep Execution
# ---------------------------------------------------------------------------

def run_case(mux_label, M, k_min, rng):
    """
    Executes the simulation sweep over all spatial densities and network repetitions
    for a specified multiplexing architecture.
    """
    rows = []
    for rho in tqdm(DENSITIES, desc=f"[{mux_label}] density sweep"):
        for rep in range(N_REPS):

            # 1. Generate the spatial S2 topology
            A, dist, coords, scale_km = build_density_graph(N, rho, BETA, MU)

            # 2. Map the physical hardware constraints to the topology
            net = QuantumRepeaterNetwork(
                params, A, dist, coords, scale=scale_km, M=M,
            )

            # 3. Prune loss-dominated links
            net_pruned = net.prune_by_min_rate(k_min)

            # 4. Route and evaluate end-to-end performance
            metrics = compute_network_metrics(net_pruned, N_SOURCES, rng)

            rows.append({
                "mux_type": mux_label,
                "k_min": k_min,
                "M": M,
                "density": rho,
                "rep": rep,
                "N": N,
                "avg_skr": metrics["avg_skr"],
                "avg_qber": metrics["avg_qber"],
                "avg_fidelity": metrics["avg_fidelity"],
                "avg_ent_rate": metrics["avg_ent_rate"],
                "reachability": metrics["reachability"],
            })
    return rows

# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    t0 = time.time()
    rng = np.random.default_rng(42)

    all_rows = []

    # Evaluate Non-Multiplexed Architecture
    all_rows += run_case("no_mux", M=1, k_min=KMIN_NO_MUX, rng=rng)

    # Evaluate Multiplexed Architecture
    all_rows += run_case("mux20", M=M_MUX, k_min=KMIN_MUX20, rng=rng)

    # Aggregate and Save Results
    df = pd.DataFrame(all_rows)
    df.to_csv(OUTPUT_CSV, index=False)

    print(f"Simulation complete. Saved {len(df)} rows to {OUTPUT_CSV}")
    print(f"Total execution time: {time.time() - t0:.1f} seconds")