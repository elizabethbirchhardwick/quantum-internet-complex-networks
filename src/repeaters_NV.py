"""
repeaters_NV.py

Analysis of sequential quantum repeater chains over arbitrary network graphs.

This is the "definite" version of the sequential-repeater model:
  - Midpoint architecture only (photons interfere at a midpoint beam
    splitter placed halfway along each elementary link).
  - No entanglement distillation.
  - Multiplexing is always the "accumulated" scheme: each elementary
    link attempts M independent temporal modes per round, and the
    per-round success probability is boosted accordingly.

Typical usage
-------------
from repeaters_NV import RepeaterParams, QuantumRepeaterNetwork, build_s2_graph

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
params.M         = 20

A, dist, coords = build_s2_graph(N=1000, beta=2.6261, mu=0.0233, scale='city')
net = QuantumRepeaterNetwork(params, A, dist, coords, scale='city', M=20)

df = net.analyze_all_paths(source=0)
"""

import copy
import numpy as np
import networkx as nx
import pandas as pd

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def binary_entropy(p):
    """Binary entropy H(p) = -p*log2(p) - (1-p)*log2(1-p)."""
    if p == 0 or p == 1:
        return 0.0
    return -p * np.log2(p) - (1 - p) * np.log2(1 - p)


# ---------------------------------------------------------------------------
# Parameter container
# ---------------------------------------------------------------------------

class RepeaterParams:
    """
    Physical parameters for a DV quantum repeater link.

    All attributes initialised to None; set them before passing to
    QuantumRepeaterNetwork.

    Attributes
    ----------
    p_det     : float  Detector efficiency (0-1).
    alpha     : float  Fibre loss [dB/km].
    V         : float  Interferometric visibility (0-1), sets the
                       heralded-pair fidelity together with dark counts.
    nu        : float  Source repetition rate [Hz].
    R_dark    : float  Dark-count rate [Hz].
    delta_det : float  Detector time-gate duration [s].
    p_pair    : float  Pair-generation probability per pulse.
    eta_c     : float  Source-to-fibre coupling efficiency (0-1).
    P_BSM     : float  BSM (entanglement-swap) success probability.
    eta_M     : float  Memory read/write (or heralding-arm) efficiency.
    T_coh     : float  Memory coherence time [s]. Governs the
                       decoherence of a stored pair while it waits for
                       a neighbouring link to succeed, during
                       sequential entanglement swapping.
    M         : int    Number of temporal modes attempted per round in
                       the accumulated-multiplexing scheme.
    """

    def __init__(self):
        self.p_det     = None
        self.alpha     = None
        self.V         = None
        self.nu        = None
        self.R_dark    = None
        self.delta_det = None
        self.p_pair    = None
        self.eta_c     = None
        self.P_BSM     = None
        self.T_coh     = None   # memory coherence time [s]
        self.eta_M     = None
        self.M         = None   # number of multiplexed temporal modes


# ---------------------------------------------------------------------------
# Graph builders
# ---------------------------------------------------------------------------

_SCALE_FACTORS = {
    'city':    10,    # max distance ~31 km
    'country': 100,   # max distance ~310 km
    'europe':  1000,  # max distance ~3100 km
}


def build_s2_graph(N, beta, mu, scale='city', D=2, sample_from_file=False):
    """
    Build an S2 random-geometric graph.

    Parameters
    ----------
    N              : int    Number of nodes.
    beta           : float  Inverse-temperature of the S2 model.
    mu             : float  Average-degree parameter.
    scale          : {'city','country','europe'} or float
    D              : int    Embedding dimension.
    sample_from_file : bool

    Returns
    -------
    A      : np.ndarray (N, N)  Binary adjacency matrix.
    dist   : np.ndarray (N, N)  Scaled distance matrix [km].
    coords : np.ndarray (N, 3)  Unit-sphere coordinates.
    """
    from network_funcs import S2_graph_definite_N

    A, dist, coords = S2_graph_definite_N(
        N, beta, mu, D=D,
        sample_from_file=sample_from_file,
        return_coords=True,
    )

    factor = _SCALE_FACTORS[scale.lower()] if isinstance(scale, str) else float(scale)
    dist   = factor * dist
    return A, dist, coords


def build_graph(n_hubs, avg_n_branches):
    """
    Build a hub-and-spoke graph with a linear backbone.

    Parameters
    ----------
    n_hubs         : int  Number of backbone hubs.
    avg_n_branches : int  Average number of leaf nodes per hub.

    Returns
    -------
    A    : np.ndarray (N, N)  Binary adjacency matrix.
    dist : np.ndarray (N, N)  Distance matrix [km].
    """
    import random
    G = nx.Graph()

    for i in range(n_hubs - 1):
        d = random.randint(150, 250) * 0.1   # 15–25 km
        G.add_edge(i, i + 1, weight=d)

    next_leaf = n_hubs
    for i in range(n_hubs):
        n_branches = max(0, random.randint(avg_n_branches - 3, avg_n_branches + 3))
        for _ in range(n_branches):
            d = random.randint(20, 50) * 0.1  # 2–5 km
            G.add_edge(i, next_leaf, weight=d)
            next_leaf += 1

    A    = nx.to_numpy_array(G, weight=None)
    dist = nx.to_numpy_array(G, weight='weight')
    return A, dist


def density_to_scale(N, rho):
    """
    Convert a spatial node density to the km scale factor used by build_s2_graph.

    The S2 graph embeds N nodes across the surface of a sphere.
    To achieve a specific spatial density rho [nodes / km²] over the
    full surface area A = 4 * pi * r², we need:

        4 * pi * r² = N / rho   ->   r = sqrt(N / (4 * pi * rho))

    This radius [km] is then passed as the ``scale`` argument of build_s2_graph
    so that all edge distances are expressed in km consistently.

    Parameters
    ----------
    N   : int    Number of nodes.
    rho : float  Spatial density  [nodes / km²].

    Returns
    -------
    scale_km : float  Scale factor [km / radian] for build_s2_graph.
    """
    return np.sqrt(N / (4 * np.pi * rho))


def build_density_graph(N, rho, beta, mu, D=2, sample_from_file=False):
    """
    Build an S2 random-geometric graph at a given spatial node density.

    This is a thin wrapper around :func:`build_s2_graph` that converts
    *rho* [nodes/km²] to the appropriate km scale factor.

    Parameters
    ----------
    N   : int    Number of nodes.
    rho : float  Spatial density  [nodes / km²].
    beta, mu, D, sample_from_file : passed through to build_s2_graph.

    Returns
    -------
    A      : np.ndarray (N, N)  Binary adjacency matrix.
    dist   : np.ndarray (N, N)  Distance matrix [km].
    coords : np.ndarray (N, 3)  Unit-sphere coordinates.
    scale_km : float            Scale used (useful for QuantumRepeaterNetwork).
    """
    scale_km = density_to_scale(N, rho)
    A, dist, coords = build_s2_graph(
        N, beta, mu, scale=scale_km, D=D, sample_from_file=sample_from_file
    )
    return A, dist, coords, scale_km


def build_radius_graph(N, radius_km, beta, mu, D=2, sample_from_file=False):
    """
    Build an S2 random-geometric graph whose nodes live in a circular region
    of physical radius *radius_km* [km].  The S2 scale factor equals the
    radius directly, so edge distances are in km.

    Returns
    -------
    A, dist, coords, radius_km
    """
    A, dist, coords = build_s2_graph(N, beta, mu, scale=float(radius_km),
                                     D=D, sample_from_file=sample_from_file)
    return A, dist, coords, float(radius_km)


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class QuantumRepeaterNetwork:
    """
    Sequential quantum repeater analysis over a fixed network graph.

    Midpoint architecture (photons interfere at a midpoint beam
    splitter, so the effective transmission distance per elementary
    link is dist/2), accumulated temporal multiplexing (M modes
    attempted per round), and no entanglement distillation.

    Parameters
    ----------
    params : RepeaterParams
    A      : np.ndarray (N, N)  Binary adjacency matrix.
    dist   : np.ndarray (N, N)  Distance matrix [km].
    coords : np.ndarray (N, 3) or None
             Unit-sphere coords; kept for reference / downstream plotting.
    scale  : str or float   Scale used when building the graph.
    M      : int   Number of multiplexed temporal modes per round.
             Falls back to params.M if not given.
    """

    def __init__(self, params, A, dist, coords=None, scale='city', M=None):
        self.params = params
        self.A      = A
        self.dist   = dist
        self.coords = coords
        self.M      = M if M is not None else params.M

        if isinstance(scale, str):
            self.scale_km    = _SCALE_FACTORS[scale.lower()]
            self.scale_label = scale
        else:
            self.scale_km    = float(scale)
            self.scale_label = f'{scale} km'

        self.Probs_mtx, self.P_click, self.Probs_raw = \
            self._build_prob_matrix()

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _build_prob_matrix(self):
        """
        Compute per-link entanglement probability matrix (with
        accumulated multiplexing over M temporal modes) and the
        single-arm transmission matrix.
        """
        p    = self.params
        A, d = self.A, self.dist

        dist = d / 2   # midpoint architecture: half the link distance per arm
        P_succ = p.p_det * p.eta_c * 10 ** (-p.alpha * dist / 10) * A * p.eta_M
        p_dc = p.R_dark * p.delta_det
        P_both_succ = 0.5 * P_succ ** 2
        P_both_acc = 4 * P_succ * p_dc  # dark-count noise contribution
        P_both_raw = P_both_succ + P_both_acc  # total raw yield

        # Accumulated multiplexing: M independent temporal-mode attempts
        # per round, any one of which can herald success.
        P_both_succ = 1 - (1 - P_both_succ) ** self.M
        P_both_raw  = 1 - (1 - P_both_raw) ** self.M

        return P_both_succ, P_succ, P_both_raw

    # ------------------------------------------------------------------
    # Pruning
    # ------------------------------------------------------------------

    def prune_by_min_rate(self, k_min):
        """
        Remove elementary links whose raw entanglement generation rate
        (nu * P_both, i.e. before BSM/QBER effects) falls below k_min.

        Parameters
        ----------
        k_min : float
            Minimum acceptable elementary-link entanglement rate [pairs/s].
            k_min = 0 keeps the graph unchanged.

        Returns
        -------
        QuantumRepeaterNetwork
            A new network instance (same params/coords/M) with the
            pruned adjacency matrix. The original network (self) is
            left untouched.
        """
        rate_mtx = self.params.nu * self.Probs_mtx  # nu * P_both, per edge

        A_pruned = self.A.copy()
        A_pruned[rate_mtx < k_min] = 0

        net_pruned = copy.copy(self)          # shallow copy: same params/coords/etc.
        net_pruned.A = A_pruned
        net_pruned.Probs_mtx, net_pruned.P_click, net_pruned.Probs_raw = net_pruned._build_prob_matrix()
        return net_pruned

    def prune_sweep(self, k_min_values):
        """
        Run prune_by_min_rate over a list/array of thresholds.

        Parameters
        ----------
        k_min_values : array-like of float

        Returns
        -------
        list of QuantumRepeaterNetwork
            One pruned network per threshold, same order as k_min_values.
        """
        return [self.prune_by_min_rate(k) for k in k_min_values]

    # ------------------------------------------------------------------
    # Public analysis methods
    # ------------------------------------------------------------------

    def optimal_path(self, source, target=None):
        """
        Dijkstra shortest path maximising log-probability of success.

        Edge weight: w(i,j) = -log2(p_ij) - log2(P_BSM).

        Parameters
        ----------
        source : int
        target : int or None

        Returns
        -------
        weights : dict or float
        paths   : dict or list
        """
        p = self.params
        W = np.zeros_like(self.Probs_mtx)
        nz = self.Probs_mtx > 0
        W[nz] = -np.log2(self.Probs_mtx[nz]) - np.log2(p.P_BSM)
        G = nx.from_numpy_array(W)
        return nx.single_source_dijkstra(G, source, target=target, weight='weight')

    def entanglement_rate(self, total_time):
        """
        Raw entanglement generation rate [pairs/s] = nu / T.

        Parameters
        ----------
        total_time : float   Expected number of rounds T.

        Returns
        -------
        float
        """
        return self.params.nu / total_time

    def F_link(self, a, b):
        """
        Per-link fidelity for link (a, b), accounting for visibility
        and dark-count contributions via the exact Barrett-Kok
        double-click probabilities.

        Parameters
        ----------
        a, b : int   Node indices.

        Returns
        -------
        float   Fidelity in [0.25, 1]
        """
        p     = self.params
        P_click = self.P_click[a, b]
        p_dc = p.R_dark * p.delta_det

        # Exact Barrett-Kok double-click probabilities
        p_sig = 0.5 * (P_click ** 2)
        p_acc = 4 * P_click * p_dc

        P_total = p_sig + p_acc

        # Fidelity is the weighted sum of the true signal and the completely mixed state (0.25)
        F = (0.5 * (1 + p.V) * (p_sig / P_total)) + (0.25 * (p_acc / P_total))
        return F

    def calculate_metrics(self, path):
        """
        Compute end-to-end entanglement rate, QBER, SKR, and fidelity
        for *path*, incorporating memory decoherence accumulated
        across sequential entanglement swaps.
        """
        p = self.params

        # ── first link ───────────────────────────────────────────────
        a, b = path[0], path[1]
        T      = 1.0 / self.Probs_raw[a, b]
        F_link = self.F_link(a, b)
        W      = (4 * F_link - 1) / 3

        # ── subsequent links: sequential wait + swap ────────────────
        for i in range(2, len(path)):
            a, b = path[i - 1], path[i]
            T_link     = 1.0 / self.Probs_raw[a, b]
            F_link_new = self.F_link(a, b)
            W_link     = (4 * F_link_new - 1) / 3

            # Total time to have both the accumulated pair and the new
            # link's pair ready, then perform the swap.
            T = (T + T_link) / p.P_BSM

            # The already-stored pair decoheres while waiting for the
            # new link to succeed, then combines with it at the swap.
            W = W * np.exp(-(T_link / p.nu) / p.T_coh) * W_link

        QBER  = (1 - W) / 2
        F     = (1 + 3 * W) / 4
        R_raw = self.entanglement_rate(T)
        R_entanglement = R_raw * F
        R     = 0.5 * R_raw
        H     = binary_entropy(QBER)
        SKR   = R * (1 - 2 * H)
        return R_entanglement, QBER, SKR, F

    def path_distances(self, path):
        """
        Physical distance of each hop along *path* [km].

        Parameters
        ----------
        path : list of int

        Returns
        -------
        list of float
        """
        return [
            float(self.dist[path[i - 1], path[i]])
            for i in range(1, len(path))
        ]

    def analyze_all_paths(self, source):
        """
        Compute SKR, QBER, and entanglement rate for every reachable
        destination from *source* using calculate_metrics.

        Parameters
        ----------
        source : int

        Returns
        -------
        df : pd.DataFrame
            Columns: 'R', 'Q', 'SKR', 'path', 'F'.
            Indexed by destination node index.
        """
        _, paths = self.optimal_path(source)
        paths.pop(source, None)

        records = []
        for dest, path in paths.items():
            R, Q, SKR, F = self.calculate_metrics(path)
            records.append({
                'R':    R,
                'Q':    Q,
                'SKR':  SKR,
                'path': path,
                'F':    F,
            })

        return pd.DataFrame(records, index=list(paths.keys()))

    # ------------------------------------------------------------------
    # Network-wide metrics
    # ------------------------------------------------------------------
    def network_metrics(self, sources=None, verbose=True):
        N = self.A.shape[0]
        all_sources = list(range(N)) if sources is None else list(sources)

        rates_all = []  # R_raw for all pairs where a path exists
        f_all = []
        rates_skr = []  # R_raw for SKR > 0 pairs only (kept for reference)
        skrs = []  # SKR clipped to 0 for all pairs where path exists
        n_viable = 0  # pairs with SKR > 0
        n_connected = 0  # pairs where a path exists at all
        n_total = len(all_sources) * (N - 1) if sources is not None else N * (N - 1)

        per_source_results = []

        for src in all_sources:
            if verbose:
                print(f"  Computing paths from source {src} / {all_sources[-1]} …")

            df = self.analyze_all_paths(src)

            src_rates_all = []
            src_skrs = []
            src_viable = 0
            src_connected = 0

            for dest, row in df.iterrows():
                skr = row['SKR']
                r = row['R']
                path = row['path']
                F = row['F']

                if path is None or len(path) == 0:
                    continue  # no path exists, skip entirely

                # Path exists — include in rate average regardless of SKR
                rates_all.append(r)
                f_all.append(F)
                skrs.append(max(skr, 0.0))
                src_rates_all.append(r)
                src_skrs.append(max(skr, 0.0))
                src_connected += 1
                n_connected += 1

                if skr > 0:
                    rates_skr.append(r)
                    n_viable += 1
                    src_viable += 1

            per_source_results.append({
                'source': src,
                'df': df,
                'avg_rate': float(np.mean(src_rates_all)) if src_rates_all else 0.0,
                'avg_fidelity': float(np.mean(f_all)) if f_all else 0.0,
                'avg_skr': float(np.mean(src_skrs)) if src_skrs else 0.0,
                'reachability': src_viable / (N - 1) if N > 1 else 0.0,
            })

        metrics = {
            'avg_rate': float(np.sum(rates_all)) / n_total if n_total > 0 else 0.0,
            'avg_fidelity': float(np.mean(f_all)) if f_all else 0.0,
            'avg_rate_skr': float(np.mean(rates_skr)) if rates_skr else 0.0,  # old behaviour, kept for reference
            'avg_skr': float(np.sum(skrs)) / n_total if n_total > 0 else 0.0,
            'reachability': n_viable / n_total if n_total > 0 else 0.0,
            'n_viable_pairs': n_viable,
            'n_connected_pairs': n_connected,
            'n_total_pairs': n_total,
            'per_source': per_source_results,
        }

        if verbose:
            print("\n── Network metrics ──────────────────────────────────")
            print(f"  Avg rate (all connected)  : {metrics['avg_rate']:.4e} pairs/s")
            print(f"  Avg fidelity              : {metrics['avg_fidelity']:.4e}")
            print(f"  Avg rate (SKR > 0 only)   : {metrics['avg_rate_skr']:.4e} pairs/s")
            print(f"  Avg SKR  (negatives → 0)  : {metrics['avg_skr']:.4e} bits/s")
            print(f"  Reachability              : {metrics['reachability'] * 100:.2f} %")
            print(f"  Viable pairs (SKR > 0)    : {metrics['n_viable_pairs']} / {metrics['n_total_pairs']}")
            print(f"  Connected pairs           : {metrics['n_connected_pairs']} / {metrics['n_total_pairs']}")
            print("─────────────────────────────────────────────────────\n")

        return metrics