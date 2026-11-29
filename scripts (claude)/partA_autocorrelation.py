"""Problem A: Metropolis on a 100x100 lattice; burn-in and autocorrelation.

Outputs
  figures/A1_burnin.png      m(t), e(t) from hot and cold starts
  figures/A2_tau_vs_T.png    integrated autocorrelation time of m, |m|, e vs T (B=0)
  figures/A3_acf.png         autocorrelation functions rho_|m|(t) at several T
  results/partA.json
"""
import numpy as np
import matplotlib.pyplot as plt

from common import savefig, save_json, mark_tc, fast_mode, TC
from ising import run_chain, run_many, tau_int, tau_int_error, autocorr

L = 100
FAST = fast_mode()
f = 0.1 if FAST else 1.0


def main():
    # ---------------------------------------------------------------- burn-in --
    burn_cases = [(1.8, 0.0), (TC, 0.0), (3.0, 0.0)]
    jobs = []
    for k, (T, B) in enumerate(burn_cases):
        for init in ("hot", "up"):
            jobs.append(dict(L=L, T=T, B=B, n_burn=0, n_meas=int(20000 * f),
                             init=init, seed=500 + 2 * k + (init == "up")))
    burn = run_many(jobs)

    fig, axes = plt.subplots(2, 3, figsize=(11, 5.5), sharex=True)
    for c, (T, B) in enumerate(burn_cases):
        for r in burn[2 * c: 2 * c + 2]:
            lab = {"hot": "hot (random) start", "up": "cold (all +1) start"}[
                "hot" if r is burn[2 * c] else "up"]
            t = np.arange(1, len(r["M"]) + 1)
            axes[0, c].plot(t, r["M"] / L**2, lw=0.8, label=lab)
            axes[1, c].plot(t, r["E"] / L**2, lw=0.8)
        axes[0, c].set_title(f"T = {T:.3f}" + (" (= $T_c$)" if T == TC else ""))
        axes[1, c].set_xlabel("Monte Carlo sweeps")
        axes[0, c].set_xscale("log")
    axes[0, 0].set_ylabel("m")
    axes[1, 0].set_ylabel("E / N")
    axes[0, 0].legend(loc="lower right")
    savefig(fig, "A1_burnin")

    # ------------------------------------------------------ tau_int vs T, B=0 --
    Ts = np.array([1.5, 1.8, 2.0, 2.1, 2.15, 2.2, 2.24, TC, 2.3, 2.33, 2.37,
                   2.45, 2.6, 2.8, 3.0, 3.5])
    jobs = []
    for i, T in enumerate(Ts):
        near = abs(T - TC) < 0.12
        jobs.append(dict(L=L, T=float(T), B=0.0,
                         n_burn=int((20000 if near else 10000) * f),
                         n_meas=int((300000 if near else 100000) * f),
                         seed=1000 + i))
    # longest jobs first for better load balancing
    order = np.argsort([-j["n_meas"] for j in jobs])
    res = [None] * len(jobs)
    for k, r in zip(order, run_many([jobs[k] for k in order])):
        res[k] = r

    rows = []
    acfs = {}
    for T, r in zip(Ts, res):
        n = len(r["M"])
        m = r["M"] / L**2
        row = {"T": T, "n_meas": n}
        for name, x in (("m", m), ("absm", np.abs(m)), ("e", r["E"] / L**2)):
            tau, W, ok = tau_int(x)
            row[f"tau_{name}"] = tau
            row[f"tau_{name}_err"] = tau_int_error(tau, W, n)
            row[f"tau_{name}_ok"] = ok
            row[f"neff_{name}"] = n / (2 * tau)
        row["mean_m"] = m.mean()
        row["mean_absm"] = np.abs(m).mean()
        rows.append(row)
        if T in (1.8, 2.2, TC, 2.37, 3.0):
            acfs[f"{T:.3f}"] = autocorr(np.abs(m), max_lag=min(n // 4, 20000))
        print(f"T={T:.3f}  tau_m={row['tau_m']:9.1f}  tau_|m|={row['tau_absm']:8.1f}"
              f"  tau_e={row['tau_e']:7.1f}  N_eff(|m|)={row['neff_absm']:7.0f}"
              f"  window_ok={row['tau_absm_ok']}")

    save_json({"L": L, "rows": rows}, "partA.json")

    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for name, lab, mk in (("m", "$m$", "o"), ("absm", "$|m|$", "s"), ("e", "$E/N$", "^")):
        y = np.array([r[f"tau_{name}"] for r in rows])
        yerr = np.array([r[f"tau_{name}_err"] for r in rows])
        ok = np.array([r[f"tau_{name}_ok"] for r in rows])
        ax.errorbar(Ts[ok], y[ok], yerr=yerr[ok], marker=mk, ls="-", lw=1, label=lab)
        if (~ok).any():
            ax.plot(Ts[~ok], y[~ok], marker=mk, ls="none", mfc="none", color="k",
                    label=f"{lab} (lower bound)")
    mark_tc(ax)
    ax.set_yscale("log")
    ax.set_xlabel("T")
    ax.set_ylabel(r"$\tau_{\rm int}$ (sweeps)")
    ax.set_title(f"Metropolis, L = {L}, B = 0")
    ax.legend()
    savefig(fig, "A2_tau_vs_T")

    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for k, rho in acfs.items():
        t = np.arange(len(rho))
        ax.plot(t[1:], rho[1:], lw=1, label=f"T = {float(k):.3f}")
    ax.set_xscale("log")
    ax.set_ylim(-0.1, 1.02)
    ax.axhline(0, color="0.6", lw=0.7)
    ax.set_xlabel("lag t (sweeps)")
    ax.set_ylabel(r"$\rho_{|m|}(t)$")
    ax.set_title(f"Autocorrelation of |m|, L = {L}, B = 0")
    ax.legend()
    savefig(fig, "A3_acf")


if __name__ == "__main__":
    main()
