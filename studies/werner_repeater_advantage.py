"""
werner_repeater_advantage.py

Validates the underlying physical model by simulating entanglement
distribution over a simple 1D linear repeater chain.

Instead of duplicating math, this script constructs a linear adjacency
matrix and feeds it directly into the core `QuantumRepeaterNetwork` class.
This guarantees the baseline validation perfectly matches the physics
used in the macroscopic complex network simulations.

Generates the 2x2 thesis-style panel showing Rate and QBER for Sequential
and Multiplexed architectures. Outputs to the `figures/` directory.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------------------------------------------------------
# Path Setup
# ---------------------------------------------------------------------------
# Get absolute path to the 'studies' directory
current_dir = os.path.dirname(os.path.abspath(__file__))
# Get the parent directory (project root)
parent_dir = os.path.dirname(current_dir)
# Add parent directory to sys.path to allow importing from 'src'
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

from src.repeaters_NV import RepeaterParams, QuantumRepeaterNetwork


# ---------------------------------------------------------------------------
# Simulation Functions
# ---------------------------------------------------------------------------

def get_linear_chain_metrics(params, M, L_total, num_links):
    """
    Creates a linear network of `num_links + 1` nodes, where each link
    has a physical distance of L_total / num_links. Evaluates metrics
    using the core QuantumRepeaterNetwork class.
    """
    nodes = num_links + 1
    A = np.zeros((nodes, nodes))
    dist = np.zeros((nodes, nodes))

    hop_dist = L_total / num_links
    for i in range(num_links):
        A[i, i + 1] = 1
        A[i + 1, i] = 1
        dist[i, i + 1] = hop_dist
        dist[i + 1, i] = hop_dist

    # Scale=1.0 because distances are already perfectly mapped in km
    net = QuantumRepeaterNetwork(params, A, dist, coords=None, scale=1.0, M=M)

    # The path is just a straight line from node 0 to node N
    path = list(range(nodes))

    # Extract the metrics using the exact same function as the complex network
    R_ent, QBER, SKR, F = net.calculate_metrics(path)
    return R_ent, QBER


def werner_curve_for_distance(params, M, L_total, max_hops):
    """
    Compute the end-to-end metrics for a fixed distance across 1 to max_hops.
    """
    hops_arr = np.arange(1, max_hops + 1)
    rates, qbers = [], []

    for n in hops_arr:
        R_ent, Q = get_linear_chain_metrics(params, M, L_total, n)
        rates.append(R_ent)
        qbers.append(Q)

    return {
        'hops': hops_arr,
        'rate': np.array(rates),
        'QBER': np.array(qbers),
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_werner_validation_thesis_style(params, L_list, max_hops=10):
    """
    Generates a 2x2 thesis-style panel showing Rate and QBER.
    """
    print("Generating validation plots...")
    sns.set_theme(style="ticks")

    fig, axs = plt.subplots(2, 2, figsize=(9, 9))
    colors = ['#003f5c', '#7a5195', '#ef5675', '#ffa600']

    # --- ROW 1: SEQUENTIAL (M = 1) ---
    for L_total, color in zip(L_list, colors):
        curve = werner_curve_for_distance(params, M=1, L_total=L_total, max_hops=max_hops)
        label = f"$L = {L_total}$ km"
        axs[0, 0].plot(curve['hops'], curve['rate'], '-o', lw=1.5, markersize=4, color=color, label=label)
        axs[0, 1].plot(curve['hops'], curve['QBER'], '-o', lw=1.5, markersize=4, color=color, label=label)

    # --- ROW 2: MULTIPLEXED (M = 20) ---
    for L_total, color in zip(L_list, colors):
        curve = werner_curve_for_distance(params, M=20, L_total=L_total, max_hops=max_hops)
        label = f"$L = {L_total}$ km"
        axs[1, 0].plot(curve['hops'], curve['rate'], '-o', lw=1.5, markersize=4, color=color, label=label)
        axs[1, 1].plot(curve['hops'], curve['QBER'], '-o', lw=1.5, markersize=4, color=color, label=label)

    # --- FORMATTING ---
    labels = ['(a)', '(b)', '(c)', '(d)']
    axes_flat = axs.flatten()

    for i, ax in enumerate(axes_flat):
        ax.set_box_aspect(1)
        ax.grid(False)

        # Increased font sizes for axes and ticks
        ax.tick_params(axis='both', which='major', labelsize=16)
        ax.set_xlabel(r'$N_{\rm links}$', fontsize=18)
        ax.set_xlim(0.5, max_hops + 0.5)

        # Shifted letters further left (-0.22) and slightly up (1.05) to clear the axis ticks
        ax.text(-0.22, 1.05, labels[i], transform=ax.transAxes,
                fontsize=16, fontweight='bold', va='bottom')

    # Rate Panels formatting (Column 0)
    for ax in [axs[0, 0], axs[1, 0]]:
        ax.set_yscale('log')
        ax.set_ylabel(r'$R_{\rm ent}$ (pairs/s)', fontsize=18)
        ax.legend(loc='lower right', frameon=False, fontsize=12)

    # QBER Panels formatting (Column 1)
    for ax in [axs[0, 1], axs[1, 1]]:
        ax.axhline(0.11, color='gray', linestyle=':', lw=1.5, label='Security Limit (11%)')
        ax.set_ylabel('End-to-End QBER', fontsize=16)

        # Extended Y-axis to 0.80 to ensure the legend never touches the 800 km line
        ax.set_ylim(0, 0.80)
        ax.legend(loc='upper right', frameon=False, fontsize=11)

    sns.despine()
    plt.tight_layout()

    # Define Save Path
    figures_dir = os.path.join(parent_dir, "figures")
    os.makedirs(figures_dir, exist_ok=True)
    save_path = os.path.join(figures_dir, 'werner_validation_thesis_style.pdf')

    plt.savefig(save_path, bbox_inches='tight')
    print(f"Graph successfully saved to: {save_path}")
    plt.show()


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    # Initialize baseline NV hardware parameters
    params = RepeaterParams()
    params.p_det = 0.95
    params.alpha = 0.18
    params.V = 0.95
    params.nu = 167e3
    params.R_dark = 100
    params.delta_det = 100e-12
    params.eta_c = 0.8
    params.P_BSM = 0.9993
    params.eta_M = 0.46
    params.T_coh = 0.05
    # M will be dynamically set during the plot generation

    L_list = [50, 200, 500, 800]
    plot_werner_validation_thesis_style(params, L_list, max_hops=10)