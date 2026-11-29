"""Problem C: finite-size effects at B = 0 (plus Binder-cumulant and
gamma/nu extensions, which reuse the same chains).

Lattices L = 20, 32, 48, 64, 100. Run lengths scale with the expected
autocorrelation time tau_|m| ~ L^z (z ~ 2.17 for Metropolis, measured in
Problem A as ~600 sweeps at L = 100, T = Tc), so every point has at least
a few hundred effectively independent samples.

Error bars on chi, C, U: blocked jackknife with 50 blocks (block length is
recorded relative to tau_int as a check, `block_over_tau`).

Outputs figures/C1_observables.png, C2_why_abs_m.png, C3_peaks.png,
        E2_gamma_nu.png, results/partC.json
"""
import sys
import numpy as np
import matplotlib.pyplot as plt

from common import savefig, save_json, load_json, mark_tc, fast_mode, TC, COLORS
from ising import run_many, summarize, onsager_m


def main():
    Ls = [20, 32, 48, 64, 100]
    f = 0.1 if fast_mode() else 1.0
    Ts = np.array([2.00, 2.10, 2.15, 2.20, 2.22, 2.24, 2.25, 2.26, TC, 2.28, 2.29,
                   2.30, 2.31, 2.32, 2.34, 2.37, 2.40, 2.45, 2.50, 2.60, 2.70])


    def n_meas(L, T):
        tau_c = 600.0 * (L / 100.0) ** 2.17          # tau_|m| at Tc (Problem A)
        width = 1.5 / L                               # critical window ~ L^(-1/nu)
        tau = max(5.0, tau_c / (1.0 + (abs(T - TC) / (3 * width)) ** 2))
        return int(f * max(40000, 800 * tau)), int(f * max(5000, 30 * tau))


    if "--plot-only" in sys.argv:          # redraw from results/partC.json
        _d = load_json("partC.json")
        data = {L: _d["data"][str(L)] for L in Ls}
    else:
        jobs = []
        for L in Ls:
            for i, T in enumerate(Ts):
                nm, nb = n_meas(L, T)
                jobs.append(dict(L=L, T=float(T), B=0.0, n_burn=nb, n_meas=nm,
                                 seed=10000 * L + i))
        cost = [j["n_meas"] * j["L"] ** 2 for j in jobs]
        order = np.argsort(cost)[::-1]
        print(f"total cost: {sum(cost) / 1e4:.3g} L=100-sweep equivalents")
        raw = [None] * len(jobs)
        for k, r in zip(order, run_many([jobs[k] for k in order])):
            raw[k] = r

        data = {L: [] for L in Ls}
        for r in raw:
            s = summarize(r["E"], r["M"], r["L"], r["T"])
            s["T"] = r["T"]
            data[r["L"]].append(s)
        for L in Ls:
            data[L].sort(key=lambda s: s["T"])
            bad = [s["T"] for s in data[L] if s["block_over_tau"] < 2]
            print(f"L={L:3d}: min block/tau = {min(s['block_over_tau'] for s in data[L]):.1f}",
                  f" (T with block<2tau: {bad})" if bad else "")


    def arr(L, key):
        return np.array([s[key] for s in data[L]])


    # ------------------------------------------------ observables vs T ---------
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for L, c in zip(Ls, COLORS):
        T = arr(L, "T")
        for ax, key in zip(axes, ("absm", "chi", "C")):
            ax.errorbar(T, arr(L, key), yerr=arr(L, key + "_err"), marker="o", ms=3,
                        lw=1, color=c, label=f"L = {L}")
    Tf = np.linspace(2.0, TC, 200)
    axes[0].plot(Tf, onsager_m(Tf), color="0.5", lw=1, ls="--", label=r"$L=\infty$")
    axes[0].plot([TC, 2.7], [0, 0], color="0.5", lw=1, ls="--")
    axes[0].set_ylabel(r"$\langle |m| \rangle$")
    axes[1].set_ylabel(r"$\chi = \frac{N}{T}(\langle m^2\rangle - \langle |m|\rangle^2)$")
    axes[1].set_yscale("log")
    axes[2].set_ylabel(r"$C = \frac{1}{N T^2}(\langle E^2\rangle - \langle E\rangle^2)$")
    for ax in axes:
        mark_tc(ax)
        ax.set_xlabel("T")
    axes[0].legend()
    savefig(fig, "C1_observables")

    # ---------------------------------- why |m|: signed vs abs susceptibility --
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for L, c in zip((20, 100), (COLORS[0], COLORS[4])):
        T = arr(L, "T")
        ax.errorbar(T, arr(L, "chi_signed"), yerr=arr(L, "chi_signed_err"), marker="s",
                    mfc="none", ls="--", lw=1, color=c, label=f"L={L}, signed m")
        ax.errorbar(T, arr(L, "chi"), yerr=arr(L, "chi_err"), marker="o", lw=1,
                    color=c, label=f"L={L}, |m|")
    mark_tc(ax)
    ax.set_yscale("log")
    ax.set_xlabel("T")
    ax.set_ylabel(r"$\chi$")
    ax.set_title("Susceptibility from signed m vs |m| (B = 0)")
    ax.legend()
    savefig(fig, "C2_why_abs_m")


    # ---------------------------------------------- peak positions/heights ------
    def peak(L, key):
        """Quadratic fit to the 5 points around the maximum; error by resampling
        the points within their error bars."""
        T, y, e = arr(L, "T"), arr(L, key), arr(L, key + "_err")
        k = int(np.argmax(y))
        sl = slice(max(0, k - 2), min(len(T), k + 3))
        rng = np.random.default_rng(L)
        tp, yp = [], []
        for it in range(400):
            yy = y[sl] + (rng.normal(size=len(y[sl])) * e[sl] if it else 0)
            a, b, c = np.polyfit(T[sl], yy, 2)
            t0 = -b / (2 * a) if a < 0 else T[k]
            t0 = np.clip(t0, T[sl].min(), T[sl].max())
            tp.append(t0)
            yp.append(np.polyval([a, b, c], t0))
        return tp[0], np.std(tp[1:]), yp[0], np.std(yp[1:])


    peaks = {}
    for L in Ls:
        peaks[L] = {k: peak(L, k) for k in ("chi", "C")}
        pc, pC = peaks[L]["chi"], peaks[L]["C"]
        print(f"L={L:3d}: chi peak T={pc[0]:.4f}±{pc[1]:.4f} height={pc[2]:.2f}±{pc[3]:.2f};"
              f"  C peak T={pC[0]:.4f}±{pC[1]:.4f} height={pC[2]:.3f}±{pC[3]:.3f}")

    Larr = np.array(Ls, float)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for key, mk, lab, col in (("chi", "o", r"$\chi$ peak", COLORS[0]), ("C", "s", r"$C$ peak", COLORS[1])):
        tp = np.array([peaks[L][key][0] for L in Ls])
        te = np.array([peaks[L][key][1] for L in Ls])
        axes[0].errorbar(1 / Larr, tp, yerr=te, marker=mk, ls="none", color=col, label=lab)
        # T*(L) = Tc + a L^(-1/nu), nu = 1
        w = 1 / np.maximum(te, 1e-4) ** 2
        A = np.vstack([np.ones_like(Larr), 1 / Larr]).T
        cov = np.linalg.inv(A.T @ (A * w[:, None]))
        coef = cov @ (A.T @ (w * tp))
        peaks[key + "_Tc_extrap"] = (coef[0], np.sqrt(cov[0, 0]))
        x = np.linspace(0, 1 / Larr.min() * 1.05, 50)
        axes[0].plot(x, coef[0] + coef[1] * x, lw=0.8, color=col)
        print(f"{key}: extrapolated Tc(L->inf) = {coef[0]:.4f} ± {np.sqrt(cov[0, 0]):.4f}")
    axes[0].axhline(TC, color="0.5", ls=":", lw=1)
    axes[0].text(0.001, TC - 0.004, r"$T_c$ exact", va="top", fontsize=9, color="0.4")
    axes[0].set_xlabel("1 / L")
    axes[0].set_ylabel(r"$T^*(L)$ (peak position)")
    axes[0].legend()
    Cmax = np.array([peaks[L]["C"][2] for L in Ls])
    Cerr = np.array([peaks[L]["C"][3] for L in Ls])
    axes[1].errorbar(np.log(Larr), Cmax, yerr=Cerr, marker="s", ls="none", color=COLORS[1])
    a1, a0 = np.polyfit(np.log(Larr), Cmax, 1, w=1 / np.maximum(Cerr, 1e-4))
    axes[1].plot(np.log(Larr), a0 + a1 * np.log(Larr), lw=0.8, color=COLORS[1],
                 label=f"slope {a1:.3f}  (exact 0.4945)")
    axes[1].set_xlabel("ln L")
    axes[1].set_ylabel(r"$C_{\max}(L)$")
    axes[1].legend()
    peaks["C_logslope"] = a1
    savefig(fig, "C3_peaks")

    # Binder-cumulant crossing analysis: see ext_binder.py (reads results/partC.json)

    # --------------------------------------------- extension: gamma / nu --------
    chi_max = np.array([peaks[L]["chi"][2] for L in Ls])
    chi_max_e = np.array([peaks[L]["chi"][3] for L in Ls])
    iTc = int(np.argmin(np.abs(Ts - TC)))
    chi_tc = np.array([data[L][iTc]["chi"] for L in Ls])
    chi_tc_e = np.array([data[L][iTc]["chi_err"] for L in Ls])
    fits = {}
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    for y, e, lab, mk, c in ((chi_max, chi_max_e, r"$\chi_{\max}(L)$", "o", COLORS[0]),
                             (chi_tc, chi_tc_e, r"$\chi(T_c, L)$", "s", COLORS[1])):
        ly, le = np.log(y), e / y
        A = np.vstack([np.ones_like(Larr), np.log(Larr)]).T
        w = 1 / le**2
        cov = np.linalg.inv(A.T @ (A * w[:, None]))
        coef = cov @ (A.T @ (w * ly))
        chi2 = np.sum(w * (ly - A @ coef) ** 2) / (len(Ls) - 2)
        slope, serr = coef[1], np.sqrt(cov[1, 1]) * max(1.0, np.sqrt(chi2))
        fits[lab] = (slope, serr, chi2)
        ax.errorbar(Larr, y, yerr=e, marker=mk, ls="none", color=c,
                    label=f"{lab}: $\\gamma/\\nu$ = {slope:.3f} ± {serr:.3f}")
        xx = np.linspace(Larr.min() * 0.9, Larr.max() * 1.1, 50)
        ax.plot(xx, np.exp(coef[0]) * xx**slope, lw=0.8, color=c)
        print(f"gamma/nu from {lab}: {slope:.4f} ± {serr:.4f}  (chi2/dof={chi2:.2f}; exact 1.75)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("L")
    ax.set_ylabel(r"$\chi$")
    ax.set_title(r"Finite-size scaling $\chi \sim L^{\gamma/\nu}$ (exact 7/4)")
    ax.legend()
    savefig(fig, "E2_gamma_nu")

    save_json({"Ls": Ls, "Ts": Ts, "data": {str(L): data[L] for L in Ls},
               "peaks": {str(k): v for k, v in peaks.items()},
               "gamma_nu_fits": fits}, "partC.json")


if __name__ == "__main__":
    main()
