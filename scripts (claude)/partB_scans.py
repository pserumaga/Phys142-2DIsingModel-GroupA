"""Problem B: 1D scans of m on a 100x100 lattice.

  (i)  m vs T at fixed B in {-0.05, 0, +0.05}
  (ii) m vs B at fixed T in {1.8, Tc, 3.0}

Every point is an independent chain started from the configuration given by
ising.default_init (aligned with B; ordered for B=0, T<Tc; random otherwise).
Error bars: sigma = sqrt(2 tau_int var / N) using the measured tau_int.

Outputs figures/B1_m_vs_T.png, figures/B2_m_vs_B.png, results/partB.json
"""
import sys
import numpy as np
import matplotlib.pyplot as plt

from common import savefig, save_json, load_json, mark_tc, fast_mode, TC
from ising import run_many, mean_with_error, onsager_m


def main():
    L = 100
    f = 0.1 if fast_mode() else 1.0


    def lengths(T, B):
        near = abs(T - TC) < 0.15 and abs(B) < 0.06
        return (int(20000 * f), int(100000 * f)) if near else (int(5000 * f), int(30000 * f))


    def run_points(pts, seed0):
        jobs = []
        for i, (T, B) in enumerate(pts):
            nb, nm = lengths(T, B)
            jobs.append(dict(L=L, T=float(T), B=float(B), n_burn=nb, n_meas=nm,
                             seed=seed0 + i))
        order = np.argsort([-j["n_meas"] for j in jobs])
        res = [None] * len(jobs)
        for k, r in zip(order, run_many([jobs[k] for k in order])):
            m = r["M"] / L**2
            mm, me, tau = mean_with_error(m)
            am, ae, taua = mean_with_error(np.abs(m))
            res[k] = dict(T=r["T"], B=r["B"], m=mm, m_err=me, tau_m=tau,
                          absm=am, absm_err=ae, tau_absm=taua, n=len(m))
        return res


    # ------------------------------------------------------------ m vs T -------
    B_fixed = [-0.05, 0.0, 0.05]
    Ts = np.round(np.concatenate([np.linspace(1.5, 2.1, 5), np.linspace(2.15, 2.45, 11),
                                  np.linspace(2.55, 3.5, 6)]), 4)
    Ts = np.sort(np.append(Ts, TC))
    T_fixed = [1.8, TC, 3.0]
    Bs = np.round(np.concatenate([-np.logspace(-0.3, -2.3, 12), [0.0],
                                  np.logspace(-2.3, -0.3, 12)]), 5)
    if "--plot-only" in sys.argv:          # redraw figures from results/partB.json
        _d = load_json("partB.json")
        scanT = {float(k): v for k, v in _d["scanT"].items()}
        scanB = {T: _d["scanB"][f"{T:.4f}"] for T in T_fixed}
    else:
        scanT = {B: run_points([(T, B) for T in Ts], 2000 + 100 * i) for i, B in enumerate(B_fixed)}
        scanB = {T: run_points([(T, B) for B in Bs], 3000 + 100 * i) for i, T in enumerate(T_fixed)}

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    Tfine = np.linspace(1.4, TC, 300)
    ax.plot(Tfine, onsager_m(Tfine), color="0.6", lw=1.2, label="Onsager/Yang $m_0(T)$")
    ax.plot(Tfine, -onsager_m(Tfine), color="0.6", lw=1.2)
    for B, c in zip(B_fixed, ("#D55E00", "#000000", "#0072B2")):
        d = scanT[B]
        T = [p["T"] for p in d]
        if B == 0:
            # at B = 0 the sign of m is set by spontaneous symmetry breaking (or,
            # near Tc, by rare tunnelling events), so the finite-L order
            # parameter is <|m|>; signed <m> is shown hollow for comparison
            ax.errorbar(T, [p["absm"] for p in d], yerr=[p["absm_err"] for p in d],
                        marker="o", ls="-", lw=1, color=c, label=r"B = 0: $\langle|m|\rangle$")
            ax.errorbar(T, [p["m"] for p in d], yerr=[p["m_err"] for p in d], marker="o",
                        mfc="white", ls="none", color=c, label=r"B = 0: signed $\langle m\rangle$")
        else:
            ax.errorbar(T, [p["m"] for p in d], yerr=[p["m_err"] for p in d],
                        marker="o", ls="-", lw=1, color=c, label=f"B = {B:+.2f}")
    mark_tc(ax)
    ax.axhline(0, color="0.8", lw=0.7)
    ax.set_xlabel("T")
    ax.set_ylabel(r"$\langle m \rangle$")
    ax.set_title(f"m vs T at fixed B (L = {L})")
    ax.legend(loc="center left")
    savefig(fig, "B1_m_vs_T")

    # ------------------------------------------------------------ m vs B -------

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for T, c in zip(T_fixed, ("#0072B2", "#009E73", "#D55E00")):
        d = scanB[T]
        lab = f"T = {T:.3f}" + (" = $T_c$" if T == TC else (" < $T_c$" if T < TC else " > $T_c$"))
        ax.errorbar([p["B"] for p in d], [p["m"] for p in d], yerr=[p["m_err"] for p in d],
                    marker="o", ls="-", lw=1, color=c, label=lab)
    ax.axhline(0, color="0.8", lw=0.7)
    ax.axvline(0, color="0.8", lw=0.7)
    ax.set_xlabel("B")
    ax.set_ylabel(r"$\langle m \rangle$")
    ax.set_title(f"m vs B at fixed T (L = {L})")
    ax.legend(loc="lower right")
    savefig(fig, "B2_m_vs_B")

    if "--plot-only" not in sys.argv:
        save_json({"L": L, "scanT": {str(k): v for k, v in scanT.items()},
                   "scanB": {f"{k:.4f}": v for k, v in scanB.items()}}, "partB.json")


if __name__ == "__main__":
    main()
