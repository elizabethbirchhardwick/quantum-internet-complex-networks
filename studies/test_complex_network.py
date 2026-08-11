"""
test_complex_network.py

Implements the "Complex Network Validation" outlined in Appendix D.

This script tests the effectiveness of the surrogate Dijkstra routing metric
against the full physical simulation within the complex network topology.
The evaluation pipeline proceeds as follows:
    - Generates a fully embedded N=1000 node S2 graph at a fixed density.
    - Prunes the network to remove loss-dominated edges exceeding a maximum
      physical distance (dmax).
    - Randomly samples 100 source-target pairs from the connected components.
    - For each pair, utilises Yen's algorithm to identify the k=20 shortest
      paths according to the surrogate Dijkstra routing metric.
    - Evaluates the true physical SKR for all 20 candidates using the full
      `calculate_metrics` method.
    - Computes the Optimality Ratio: SKR(surrogate-selected path) / SKR(true best path).
    - Aggregates the statistics and generates a histogram of the optimality
      ratio distribution.

Outputs:
    - results/complex_network_results.csv
    - figures/optimality_ratio_histogram.png
"""

import os
import sys
import copy
import itertools
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Path Setup
# ---------------------------------------------------------------------------
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

from src.repeaters_NV import RepeaterParams, QuantumRepeaterNetwork, build_density_graph

# ---------------------------------------------------------------------------
# 1. Baseline Hardware Parameters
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
params.M         = 20       # Use multiplexed architecture for validation

# Simulation Config
N_NODES   = 1000
RHO       = 1.0             # nodes / km^2
DMAX_KM   = 128.0           # Physical pruning distance [km]
N_PAIRS   = 100             # Number of source-destination pairs to sample
K_PATHS   = 20              # Number of candidate paths to extract via Yen's algorithm
RNG_SEED  = 42

USE_REAL_GRAPH = True       # Ensures the actual S2 generation routine is employed

# File Output Config
RESULTS_DIR = os.path.join(parent_dir, "results")
FIGURES_DIR = os.path.join(parent_dir, "figures")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

CSV_OUT = os.path.join(RESULTS_DIR, "complex_network_results.csv")
PLOT_OUT = os.path.join(FIGURES_DIR, "optimality_ratio_histogram.png")

# ---------------------------------------------------------------------------
# 2. Topology Construction and Pruning
# ---------------------------------------------------------------------------

def build_network():
    """Generates the base macroscopic quantum network topology."""
    if USE_REAL_GRAPH:
        try:
            A, dist, coords, scale_km = build_density_graph(N=N_NODES, rho=RHO, beta=2.6261, mu=0.0233)
        except Exception as e:
            raise RuntimeError(
                "Could not build the real S2 graph. Ensure src/network_funcs.py is accessible."
            ) from e
    else:
        # Fallback to random geometric graph strictly for pipeline testing
        rng = np.random.default_rng(RNG_SEED)
        coords2d = rng.uniform(0, 31, size=(N_NODES, 2))
        G = nx.random_geometric_graph(N_NODES, radius=4.0, seed=RNG_SEED, pos={i: coords2d[i] for i in range(N_NODES)})
        A = nx.to_numpy_array(G)
        dist = np.zeros((N_NODES, N_NODES))
        for i, j in G.edges():
            d = np.linalg.norm(coords2d[i] - coords2d[j])
            dist[i, j] = dist[j, i] = d
        coords = None
        scale_km = 1.0

    net = QuantumRepeaterNetwork(
        params, A, dist, coords=coords, scale=scale_km, M=params.M
    )
    return net

def prune_by_distance(net, dmax):
    """Prunes edges exceeding dmax and rebuilds elementary-link probabilities."""
    net2 = copy.copy(net)
    A2 = net.A.copy()
    A2[net.dist > dmax] = 0
    net2.A = A2
    net2.Probs_mtx, net2.P_click, net2.Probs_raw = net2._build_prob_matrix()
    return net2

# ---------------------------------------------------------------------------
# 3. Path Extraction and Evaluation
# ---------------------------------------------------------------------------

def build_weight_graph(net):
    """
    Constructs a NetworkX graph using the exact surrogate Dijkstra metric
    implemented within the optimal_path function.
    """
    p = net.params
    W = np.zeros_like(net.Probs_mtx)
    nz = net.Probs_mtx > 0
    W[nz] = -np.log2(net.Probs_mtx[nz]) - np.log2(p.P_BSM)
    return nx.from_numpy_array(W)


def evaluate_pair(net, G, source, target, k=K_PATHS):
    """
    Evaluates the surrogate routing metric against the physical SKR for
    the top k shortest paths between a source and target node.
    """
    if not nx.has_path(G, source, target):
        return None

    try:
        path_gen = nx.shortest_simple_paths(G, source, target, weight='weight')
        candidates = list(itertools.islice(path_gen, k))
    except nx.NetworkXNoPath:
        return None

    skrs = []
    for path in candidates:
        try:
            _, _, SKR, _ = net.calculate_metrics(path)
        except Exception:
            SKR = 0.0
        skrs.append(SKR)

    skrs = np.array(skrs)
    skr_selected = skrs[0]                 # Rank 0: the path selected by the routing algorithm
    skr_true_best = skrs.max()             # Physical optimal path across all candidates

    return {
        "source": source,
        "target": target,
        "n_candidates": len(candidates),
        "SKR_selected": skr_selected,
        "SKR_true_best": skr_true_best,
    }

# ---------------------------------------------------------------------------
# 4. Main Execution
# ---------------------------------------------------------------------------

def main():
    rng = np.random.default_rng(RNG_SEED)

    print("Building and pruning network topology...")
    net = build_network()
    net = prune_by_distance(net, DMAX_KM)
    G = build_weight_graph(net)

    N = net.A.shape[0]
    results = []
    attempts = 0

    print(f"Sampling {N_PAIRS} source-target pairs...")
    while len(results) < N_PAIRS and attempts < N_PAIRS * 20:
        attempts += 1
        s, t = rng.integers(0, N, size=2)
        if s == t:
            continue
        r = evaluate_pair(net, G, int(s), int(t))
        if r is not None:
            results.append(r)

    df = pd.DataFrame(results)

    # Calculate Optimality Ratio
    # Only valid where the true best path achieves a positive SKR
    valid = df["SKR_true_best"] > 0
    df["optimality_ratio"] = np.nan
    df.loc[valid, "optimality_ratio"] = (
        df.loc[valid, "SKR_selected"] / df.loc[valid, "SKR_true_best"]
    )

    n_no_viable_path = int((~valid).sum())
    n_valid = int(valid.sum())

    print("\n--- Validation Statistics ---")
    print(f"Pairs sampled:                 {len(df)}")
    print(f"Pairs incapable of secure SKR: {n_no_viable_path}")
    print(f"Pairs used for evaluation:     {n_valid}")

    if n_valid > 0:
        ratios = df.loc[valid, "optimality_ratio"]
        print(f"\nMean optimality ratio:          {ratios.mean():.4f}")
        print(f"Median optimality ratio:        {ratios.median():.4f}")
        print(f"Fraction exactly optimal (=1):  {(ratios >= 0.9999).mean():.4f}")
        print(f"Fraction ratio >= 0.9:          {(ratios >= 0.9).mean():.4f}")

    # Save outputs
    df.to_csv(CSV_OUT, index=False)
    print(f"\nSaved per-pair results to {CSV_OUT}")

    if n_valid > 0:
        plt.figure(figsize=(7, 4.5))
        plt.hist(df.loc[valid, "optimality_ratio"], bins=20, range=(0, 1),
                  color="#3b6ea5", edgecolor="white")
        plt.xlabel(r"Optimality ratio (SKR$_{\rm selected}$ / SKR$_{\rm true\ best}$)")
        plt.ylabel("Number of source-target pairs")
        plt.title(f"Surrogate Routing Metric Optimality Ratio (N={N} nodes, k={K_PATHS})")
        plt.tight_layout()
        plt.savefig(PLOT_OUT, dpi=200)
        print(f"Saved histogram plot to {PLOT_OUT}")

    return df

if __name__ == "__main__":
    main()