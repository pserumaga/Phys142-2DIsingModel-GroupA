#This file checks the simulation against the exact answer for a 4x4 lattice. 
#Checks that the exact answer is within 4 standard deviations of the simulation result.

import itertools
import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src (claude)"))
from ising import run_chain, energy, summarize  #noqa: E402

def exact_4x4(T, B):
    """Exact <|m|>, <e>, chi, C for L=4 by summing all 2^16 states."""
    L, N = 4, 16
    states = np.array(list(itertools.product([-1, 1], repeat=N)), dtype=np.int8)
    Es = np.array([energy(s.reshape(L, L), B) for s in states])
    Ms = states.sum(axis=1).astype(float)
    w = np.exp(-(Es - Es.min()) / T)
    Z = w.sum()
    avg = lambda f: np.sum(w * f) / Z  #noqa: E731
    am = np.abs(Ms) / N
    return {
        "absm": avg(am),
        "e": avg(Es) / N,
        "chi": N / T * (avg(am**2) - avg(am) ** 2),
        "C": (avg(Es**2) - avg(Es) ** 2) / (N * T * T),
    }


def check(T, B, algo, nsig=4.0):
    ex = exact_4x4(T, B)
    r = run_chain(4, T, B, n_burn=2000, n_meas=400_000, algo=algo, seed=7,
                  init="hot")
    s = summarize(r["E"], r["M"], 4, T)
    for k in ("absm", "e", "chi", "C"):
        z = (s[k] - ex[k]) / s[k + "_err"]
        print(f"  {algo:10s} T={T:.3f} B={B:+.2f} {k:5s} MC={s[k]:.5f}"
              f"±{s[k + '_err']:.5f}  exact={ex[k]:.5f}  z={z:+.2f}")
        assert abs(z) < nsig, (k, s[k], ex[k])


def test_metropolis():
    for T, B in [(1.5, 0.0), (2.269, 0.0), (3.0, 0.0), (2.0, 0.3), (2.5, -0.2)]:
        check(T, B, "metropolis")


def test_wolff():
    for T in (1.5, 2.269, 3.0):
        check(T, 0.0, "wolff")


if __name__ == "__main__":
    test_metropolis()
    test_wolff()
    print("all exact-enumeration checks passed")
