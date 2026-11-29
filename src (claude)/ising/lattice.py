"""Numba-compiled kernels for the 2D Ising model on an L x L periodic lattice.

Energy:  E(s) = -J sum_<ij> s_i s_j - B sum_i s_i,  with J = k_B = 1.

Spins are stored as an int8 array of shape (L, L) with values +/-1.
"""
import numpy as np
from numba import njit


# ---------------------------------------------------------------------------
# RNG / initial configurations
# ---------------------------------------------------------------------------
@njit(cache=True)
def seed_rng(seed):
    """Seed numba's internal RNG (separate from NumPy's global RNG)."""
    np.random.seed(seed)


def init_lattice(L, init="hot", rng=None):
    """Return an L x L int8 spin array.

    init: "hot"  -> independent random +/-1 spins (T = infinity state)
          "up"   -> all +1 (T = 0 ground state for B >= 0)
          "down" -> all -1 (T = 0 ground state for B <= 0)
    """
    rng = np.random.default_rng() if rng is None else rng
    if init == "hot":
        return rng.choice(np.array([-1, 1], dtype=np.int8), size=(L, L))
    if init == "up":
        return np.ones((L, L), dtype=np.int8)
    if init == "down":
        return -np.ones((L, L), dtype=np.int8)
    raise ValueError(f"unknown init {init!r}")


# ---------------------------------------------------------------------------
# Observables
# ---------------------------------------------------------------------------
@njit(cache=True)
def energy(s, B):
    """Total energy, counting each bond once (right and down neighbours)."""
    L = s.shape[0]
    e_bond = 0
    m = 0
    for i in range(L):
        ip = (i + 1) % L
        for j in range(L):
            jp = (j + 1) % L
            e_bond += s[i, j] * (s[ip, j] + s[i, jp])
            m += s[i, j]
    return -float(e_bond) - B * float(m)


@njit(cache=True)
def magnetization(s):
    return float(np.sum(s.astype(np.int64)))


# ---------------------------------------------------------------------------
# Metropolis
# ---------------------------------------------------------------------------
@njit(cache=True)
def _acceptance_table(T, B):
    """P_acc[s_idx, nn_idx] = min(1, exp(-dE/T)) for flipping spin s.

    dE = 2 s (J * h_nn + B), h_nn = sum of 4 neighbours in {-4,-2,0,2,4}.
    s_idx = 0 for s=-1, 1 for s=+1 ; nn_idx = (h_nn + 4) / 2.
    """
    tab = np.empty((2, 5))
    for si in range(2):
        sv = 2 * si - 1
        for k in range(5):
            h = 2 * k - 4
            dE = 2.0 * sv * (h + B)
            tab[si, k] = 1.0 if dE <= 0.0 else np.exp(-dE / T)
    return tab


@njit(cache=True)
def metropolis_sweep(s, T, B, tab):
    """One Monte Carlo sweep = L*L single-spin Metropolis proposals.

    Sites are visited in a checkerboard order (all even sites, then all odd
    sites). Each single-site update obeys detailed balance, so the sweep leaves
    the Boltzmann distribution invariant. Returns (dE, dM) for the sweep so the
    caller can track E and M without recomputing them.
    """
    L = s.shape[0]
    dE_tot = 0.0
    dM_tot = 0
    for parity in range(2):
        for i in range(L):
            ip = (i + 1) % L
            im = (i - 1) % L
            for j in range((i + parity) % 2, L, 2):
                jp = (j + 1) % L
                jm = (j - 1) % L
                sv = s[i, j]
                h = s[ip, j] + s[im, j] + s[i, jp] + s[i, jm]
                p = tab[(sv + 1) // 2, (h + 4) // 2]
                if p >= 1.0 or np.random.random() < p:
                    s[i, j] = -sv
                    dE_tot += 2.0 * sv * (h + B)
                    dM_tot -= 2 * sv
    return dE_tot, dM_tot


@njit(cache=True)
def run_metropolis(s, T, B, n_sweeps, thin, record):
    """Run n_sweeps Metropolis sweeps in place.

    If record is True, store E and M every `thin` sweeps and return the
    arrays; otherwise return empty arrays (used for burn-in).
    """
    tab = _acceptance_table(T, B)
    E = energy(s, B)
    M = magnetization(s)
    n_rec = n_sweeps // thin if record else 0
    Es = np.empty(n_rec)
    Ms = np.empty(n_rec)
    k = 0
    for t in range(n_sweeps):
        dE, dM = metropolis_sweep(s, T, B, tab)
        E += dE
        M += dM
        if record and (t + 1) % thin == 0:
            Es[k] = E
            Ms[k] = M
            k += 1
    return Es, Ms


# ---------------------------------------------------------------------------
# Wolff cluster algorithm (B = 0 only)
# ---------------------------------------------------------------------------
@njit(cache=True)
def wolff_step(s, p_add, stack):
    """Grow and flip one Wolff cluster. Returns the cluster size."""
    L = s.shape[0]
    i0 = np.random.randint(L)
    j0 = np.random.randint(L)
    s0 = s[i0, j0]
    s[i0, j0] = -s0           # flip on insertion => acts as 'visited' mark
    stack[0, 0] = i0
    stack[0, 1] = j0
    top = 1
    size = 1
    while top > 0:
        top -= 1
        i = stack[top, 0]
        j = stack[top, 1]
        for d in range(4):
            if d == 0:
                ni, nj = (i + 1) % L, j
            elif d == 1:
                ni, nj = (i - 1) % L, j
            elif d == 2:
                ni, nj = i, (j + 1) % L
            else:
                ni, nj = i, (j - 1) % L
            if s[ni, nj] == s0 and np.random.random() < p_add:
                s[ni, nj] = -s0
                stack[top, 0] = ni
                stack[top, 1] = nj
                top += 1
                size += 1
    return size


@njit(cache=True)
def run_wolff(s, T, n_meas, clusters_per_meas, record):
    """Run Wolff updates at B = 0.

    A FIXED number of clusters is grown between measurements. (Stopping after
    'enough spins have been flipped' would make the measurement time depend on
    the trajectory and bias the averages.) Choosing
    clusters_per_meas ~ L^2 / <cluster size> makes one measurement interval a
    'sweep-equivalent', comparable to one Metropolis sweep.
    Returns (E, M, mean cluster size).
    """
    L = s.shape[0]
    N = L * L
    p_add = 1.0 - np.exp(-2.0 / T)
    stack = np.empty((N, 2), dtype=np.int64)
    n_rec = n_meas if record else 0
    Es = np.empty(n_rec)
    Ms = np.empty(n_rec)
    tot_size = 0
    n_clusters = 0
    for t in range(n_meas):
        for _ in range(clusters_per_meas):
            tot_size += wolff_step(s, p_add, stack)
            n_clusters += 1
        if record:
            Es[t] = energy(s, 0.0)
            Ms[t] = magnetization(s)
    return Es, Ms, tot_size / max(n_clusters, 1)
