"""High-level driver: run one Markov chain and return its time series."""
import os
import numpy as np
from multiprocessing import Pool

from .lattice import init_lattice, seed_rng, run_metropolis, run_wolff


def default_init(T, B, Tc=2.269185314213022):
    """Initial-configuration strategy (see README / report, Problem A).

    * B != 0: start fully aligned with B (the unique equilibrium phase).
    * B == 0, T < Tc: start ordered ('up'); a hot start can freeze into
      long-lived stripe domains that take ~L^2 sweeps to anneal away.
    * B == 0, T >= Tc: hot (random) start.
    """
    if B > 0:
        return "up"
    if B < 0:
        return "down"
    return "up" if T < Tc else "hot"


def run_chain(L, T, B=0.0, n_burn=2000, n_meas=20000, thin=1,
              init=None, algo="metropolis", seed=0, return_state=False,
              state=None):
    """Run a single chain and return a dict with E and M time series.

    n_burn, n_meas are in sweeps (L*L attempted flips; Wolff uses
    sweep-equivalents of L*L flipped spins).
    """
    rng = np.random.default_rng(seed)
    seed_rng(int(rng.integers(2**31 - 1)))
    if state is not None:
        s = state.copy()
    else:
        s = init_lattice(L, init or default_init(T, B), rng)
    out = {"L": L, "T": T, "B": B, "thin": thin, "algo": algo,
           "n_burn": n_burn, "seed": seed}
    if algo == "metropolis":
        run_metropolis(s, T, B, n_burn, 1, False)
        E, M = run_metropolis(s, T, B, n_meas * thin, thin, True)
    elif algo == "wolff":
        if B != 0:
            raise ValueError("Wolff implemented for B = 0 only")
        # Burn-in. The number of clusters per sweep-equivalent, k ~ L^2/<c>,
        # is tuned on the fly; k may at most double per stage because a
        # disordered start has tiny clusters that would badly overestimate k.
        k = 1
        for _ in range(30):
            _, _, csize = run_wolff(s, T, 10, k, False)
            k_new = min(2 * k, max(1, int(round(L * L / csize))))
            if k_new == k:
                break
            k = k_new
        _, _, csize = run_wolff(s, T, n_burn, k, False)
        k = max(1, int(round(L * L / csize)))
        E, M, csize = run_wolff(s, T, n_meas, k, True)
        out["cluster_size"] = csize
        out["clusters_per_meas"] = k
    else:
        raise ValueError(algo)
    out["E"], out["M"] = E, M
    if return_state:
        out["state"] = s
    return out


def _star(kw):
    return run_chain(**kw)


def run_many(jobs, processes=None):
    """Run a list of run_chain keyword dicts in parallel."""
    processes = processes or max(1, os.cpu_count() or 1)
    if processes == 1:
        return [run_chain(**kw) for kw in jobs]
    with Pool(processes) as pool:
        return pool.map(_star, jobs, chunksize=1)
