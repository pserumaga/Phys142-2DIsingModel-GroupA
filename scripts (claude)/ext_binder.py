"""Extension: locate Tc from the crossing of the Binder cumulant
U_L = 1 - <m^4> / (3 <m^2>^2) for different L (reuses the Problem C chains).

Close to Tc the U_L(T) curves of different L are nearly parallel, so crossing
points found from raw grid differences are dominated by noise. Instead each
U_L(T) is fitted with a cubic polynomial in a window around Tc, the crossing
of every pair of fits is solved for, and the error is estimated by refitting
with the data resampled within their jackknife error bars.

Outputs figures/E1_binder.png, results/ext_binder.json
"""
import itertools
import numpy as np
import matplotlib.pyplot as plt

from common import savefig, save_json, load_json, mark_tc, TC, COLORS


def main():
    d = load_json("partC.json")
    Ls = d["Ls"]
    WIN = (2.22, 2.32)
    rng = np.random.default_rng(1)
    N_RES = 1000


    def series(L):
        rows = [r for r in d["data"][str(L)] if WIN[0] <= r["T"] <= WIN[1]]
        return (np.array([r["T"] for r in rows]), np.array([r["U"] for r in rows]),
                np.array([r["U_err"] for r in rows]))


    fits = {}
    for L in Ls:
        T, U, e = series(L)
        fits[L] = [np.polyfit(T - TC, U + (rng.normal(size=len(U)) * e if k else 0), 3, w=1 / e)
                   for k in range(N_RES + 1)]


    def cross(p1, p2):
        r = np.roots(np.polysub(p1, p2))
        r = r[np.isreal(r)].real + TC
        r = r[(r > 2.23) & (r < 2.31)]
        return r[np.argmin(np.abs(r - TC))] if len(r) else np.nan


    rows = []
    for L1, L2 in itertools.combinations(Ls, 2):
        vals = np.array([cross(fits[L1][k], fits[L2][k]) for k in range(N_RES + 1)])
        good = np.isfinite(vals[1:])
        rows.append(dict(L1=L1, L2=L2, T_cross=vals[0], err=np.nanstd(vals[1:]),
                         frac_found=good.mean(),
                         U_cross=np.polyval(fits[L1][0], vals[0] - TC)))
        print(f"U_{L1} x U_{L2}: T = {vals[0]:.4f} ± {np.nanstd(vals[1:]):.4f}")

    # weighted average over pairs that each include one of the two largest sizes
    # (pairs are correlated, so quote the scatter as the uncertainty as well)
    sel = [r for r in rows if r["L2"] >= 64 and np.isfinite(r["T_cross"])]
    w = np.array([1 / r["err"] ** 2 for r in sel])
    t = np.array([r["T_cross"] for r in sel])
    Tc_est = np.sum(w * t) / w.sum()
    Tc_err = max(1 / np.sqrt(w.sum()), t.std(ddof=1))
    U_star = np.mean([r["U_cross"] for r in sel])
    print(f"Binder Tc = {Tc_est:.4f} ± {Tc_err:.4f}  (exact {TC:.4f});  U* = {U_star:.3f} (lit. 0.611)")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for L, c in zip(Ls, COLORS):
        rr = d["data"][str(L)]
        T = np.array([r["T"] for r in rr])
        axes[0].errorbar(T, [r["U"] for r in rr], yerr=[r["U_err"] for r in rr], marker="o",
                         ms=3, lw=1, color=c, label=f"L = {L}")
        Tw, U, e = series(L)
        axes[1].errorbar(Tw, U, yerr=e, marker="o", ms=3, ls="none", color=c, label=f"L = {L}")
        tt = np.linspace(*WIN, 200)
        axes[1].plot(tt, np.polyval(fits[L][0], tt - TC), lw=1, color=c)
    axes[1].axvspan(Tc_est - Tc_err, Tc_est + Tc_err, color="0.85", zorder=0,
                    label=f"crossing: {Tc_est:.4f} ± {Tc_err:.4f}")
    axes[1].set_xlim(*WIN)
    axes[1].set_ylim(0.5, 0.67)
    axes[1].set_title("cubic fits near $T_c$")
    for ax in axes:
        mark_tc(ax)
        ax.set_xlabel("T")
        ax.set_ylabel(r"$U_L = 1 - \langle m^4\rangle / 3\langle m^2\rangle^2$")
    axes[0].legend()
    axes[1].legend(loc="lower left")
    savefig(fig, "E1_binder")
    save_json({"window": WIN, "pairs": rows, "Tc": Tc_est, "Tc_err": Tc_err, "U_star": U_star},
              "ext_binder.json")


if __name__ == "__main__":
    main()
