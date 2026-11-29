"""Extension: Wolff cluster updates vs single-spin Metropolis at T = Tc, B = 0.

Measures tau_int of |m| and E for both algorithms as a function of L and
fits the dynamic exponent tau ~ L^z. Time unit for Wolff is one
'sweep-equivalent' (enough clusters to flip ~L^2 spins on average), so the two
are compared at equal numbers of spin updates. Wall-clock cost per unit time is
also reported.

Outputs figures/E3_wolff_vs_metropolis.png, results/ext_wolff.json
"""
import time
from multiprocessing import Pool

import numpy as np
import matplotlib.pyplot as plt

from common import savefig, save_json, fast_mode, TC, COLORS
from ising import run_chain, tau_int, tau_int_error

f = 0.1 if fast_mode() else 1.0
Ls = [16, 24, 32, 48, 64, 100]


def measure(L, algo):
    if algo == "metropolis":
        nm = int(f * max(40000, 800 * 600 * (L / 100) ** 2.17))
        nb = int(f * max(5000, 30 * 600 * (L / 100) ** 2.17))
    else:
        nm, nb = int(f * 20000), int(f * 1000)
    t0 = time.time()
    r = run_chain(L, TC, 0.0, n_burn=nb, n_meas=nm, algo=algo, seed=L, init="hot")
    dt = (time.time() - t0) / (nb + nm)
    out = {"L": L, "algo": algo, "n": nm, "sec_per_sweep": dt,
           "cluster_frac": r.get("cluster_size", np.nan) / L**2}
    for name, x in (("absm", np.abs(r["M"]) / L**2), ("e", r["E"] / L**2)):
        tau, W, ok = tau_int(x)
        out["tau_" + name] = tau
        out["tau_" + name + "_err"] = tau_int_error(tau, W, nm)
        out["ok_" + name] = ok
    print(out)
    return out


def main():
    with Pool() as pool:
        rows = pool.starmap(measure, [(L, a) for L in Ls[::-1] for a in ("metropolis", "wolff")],
                            chunksize=1)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    fits = {}
    for algo, c, mk in (("metropolis", COLORS[0], "o"), ("wolff", COLORS[1], "s")):
        rr = sorted([r for r in rows if r["algo"] == algo], key=lambda r: r["L"])
        L = np.array([r["L"] for r in rr], float)
        for ax, name in zip(axes, ("absm", "e")):
            y = np.array([r["tau_" + name] for r in rr])
            e = np.array([r["tau_" + name + "_err"] for r in rr])
            z, a = np.polyfit(np.log(L), np.log(y), 1, w=y / np.maximum(e, 1e-3))
            fits[f"{algo}_{name}"] = z
            ax.errorbar(L, y, yerr=e, marker=mk, ls="none", color=c,
                        label=f"{algo}: z ≈ {z:.2f}")
            ax.plot(L, np.exp(a) * L**z, lw=0.8, color=c)
    for ax, lab in zip(axes, (r"$\tau_{\rm int}(|m|)$", r"$\tau_{\rm int}(E)$")):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("L")
        ax.set_ylabel(lab + "  (sweeps / sweep-equivalents)")
        ax.set_title(r"$T = T_c$, $B = 0$")
        ax.legend()
    savefig(fig, "E3_wolff_vs_metropolis")
    print("dynamic exponents:", fits)
    save_json({"rows": rows, "z_fits": fits}, "ext_wolff.json")


if __name__ == "__main__":
    main()
