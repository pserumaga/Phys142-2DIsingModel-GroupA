"""Problem D: phase diagram in the (T, B) plane, hysteresis and metastability.

  D1  equilibrium <m>(T, B) map (L = 64, independent chains on a grid) with
      the first-order line B = 0, T < Tc ending at the critical point (Tc, 0)
  D2  hysteresis loops at L = 100: B is swept +1 -> -1 -> +1 in steps of
      dB, carrying the spin configuration over between steps (no
      re-equilibration), at several T
  D3  sweep-rate dependence of the loop at T = 2.0 (metastability is
      kinetic: slower field ramps give narrower loops)

Outputs figures/D1_phase_map.png, D2_hysteresis.png, D3_rate.png,
        results/partD.json
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
from multiprocessing import Pool

from common import savefig, save_json, load_json, fast_mode, TC, COLORS
from ising import run_many, run_chain, init_lattice

f = 0.1 if fast_mode() else 1.0


def loop(args):
    """One full hysteresis loop. Returns B values and m averaged over the
    sweeps spent at each field value."""
    L, T, dB, sweeps, seed = args
    Bs = np.round(np.concatenate([np.arange(1.0, -1.0, -dB), np.arange(-1.0, 1.0 + dB / 2, dB)]), 6)
    state = init_lattice(L, "up")
    ms = []
    for k, B in enumerate(Bs):
        r = run_chain(L, T, float(B), n_burn=0, n_meas=sweeps, state=state,
                      return_state=True, seed=seed + k)
        state = r["state"]
        ms.append(r["M"].mean() / L**2)
    return T, sweeps, Bs, np.array(ms)


def main():
    # ------------------------------------------------------------ D1: map ------
    Lmap = 64
    Tg = np.round(np.linspace(1.0, 3.5, 26), 3)
    Bg = np.round(np.concatenate([-np.linspace(0.30, 0.0125, 12), np.linspace(0.0125, 0.30, 12)]), 4)
    PLOT_ONLY = "--plot-only" in sys.argv   # redraw from results/partD.json
    if PLOT_ONLY:
        _d = load_json("partD.json")
        mgrid = np.array(_d["map"]["m"])
    else:
        jobs = [dict(L=Lmap, T=float(T), B=float(B), n_burn=int(3000 * f), n_meas=int(10000 * f),
                     seed=50000 + i) for i, (T, B) in enumerate((T, B) for T in Tg for B in Bg)]
        res = run_many(jobs)
        mgrid = np.array([r["M"].mean() / Lmap**2 for r in res]).reshape(len(Tg), len(Bg))

    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    pc = ax.pcolormesh(Tg, Bg, mgrid.T, cmap="RdBu_r", vmin=-1, vmax=1, shading="nearest")
    cs = ax.contour(Tg, Bg, mgrid.T, levels=[-0.6, -0.3, 0.3, 0.6], colors="k",
                    linewidths=0.6, alpha=0.7)
    ax.clabel(cs, fontsize=7, fmt="%.1f", manual=[(2.85, 0.2), (3.3, 0.13), (3.3, -0.13), (2.85, -0.2)])
    ax.plot([Tg.min(), TC], [0, 0], color="k", lw=3, solid_capstyle="butt",
            label="first-order line (m jumps)")
    ax.plot([TC], [0], marker="o", ms=9, mfc="gold", mec="k", ls="none",
            label=f"critical point ($T_c$ = {TC:.3f}, B = 0)")
    ax.set_xlabel("T")
    ax.set_ylabel("B")
    ax.set_title(rf"Equilibrium $\langle m\rangle$ ($L = {Lmap}$)")
    cb = fig.colorbar(pc, ax=ax)
    cb.set_label(r"$\langle m\rangle$")
    ax.legend(loc="lower left", fontsize=8, frameon=True)
    savefig(fig, "D1_phase_map")


    # ------------------------------------------------------- D2/D3: loops ------


    Lh = 100
    loop_T = [1.5, 2.0, 2.2, TC, 2.6]
    rates = [10, 100, 1000]
    args = [(Lh, T, 0.02, int(max(1, 100 * f)), 7000 + i) for i, T in enumerate(loop_T)]
    args += [(Lh, 2.0, 0.02, int(max(1, s * f)), 8000 + i) for i, s in enumerate(rates)]
    if PLOT_ONLY:
        loops = [(r["T"], r["sweeps"], np.array(r["B"]), np.array(r["m"])) for r in _d["loops"]]
    else:
        with Pool() as pool:
            loops = pool.map(loop, args, chunksize=1)


    def coercive(Bs, ms):
        """Field at which m changes sign on the down- and up-going branches."""
        n = len(Bs) // 2
        out = []
        for b, m in ((Bs[:n], ms[:n]), (Bs[n:], ms[n:])):
            k = np.nonzero(np.sign(m[:-1]) != np.sign(m[1:]))[0]
            out.append(float(b[k[0]]) if len(k) else np.nan)
        return out


    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    summary = []
    for (T, sw, Bs, ms), c in zip(loops[:len(loop_T)], COLORS):
        lab = f"T = {T:.3f}" + (" = $T_c$" if T == TC else "")
        ax.plot(Bs, ms, lw=1.2, color=c, label=lab)
        hc = coercive(Bs, ms)
        summary.append(dict(T=T, sweeps_per_step=sw, B_switch_down=hc[0], B_switch_up=hc[1]))
        print(f"T={T:.3f}, {sw} sweeps/step: switching fields {hc}")
    ax.axhline(0, color="0.8", lw=0.7)
    ax.axvline(0, color="0.8", lw=0.7)
    ax.set_xlabel("B")
    ax.set_ylabel("m")
    ax.set_title(f"Hysteresis: B swept ±1, ΔB = 0.02, 100 sweeps/step (L = {Lh})")
    ax.legend(loc="lower right")
    savefig(fig, "D2_hysteresis")

    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for (T, sw, Bs, ms), c in zip(loops[len(loop_T):], COLORS):
        ax.plot(Bs, ms, lw=1.2, color=c, label=f"{sw} sweeps per ΔB step")
        hc = coercive(Bs, ms)
        summary.append(dict(T=T, sweeps_per_step=sw, B_switch_down=hc[0], B_switch_up=hc[1]))
        print(f"T={T:.3f}, {sw} sweeps/step: switching fields {hc}")
    ax.axhline(0, color="0.8", lw=0.7)
    ax.axvline(0, color="0.8", lw=0.7)
    ax.set_xlabel("B")
    ax.set_ylabel("m")
    ax.set_title(f"Ramp-rate dependence at T = 2.0 (L = {Lh})")
    ax.legend(loc="lower right")
    savefig(fig, "D3_rate")

    if not PLOT_ONLY:
        save_json({"map": {"L": Lmap, "T": Tg, "B": Bg, "m": mgrid},
                   "loops": [dict(T=T, sweeps=sw, B=Bs, m=ms) for T, sw, Bs, ms in loops],
                   "switching": summary}, "partD.json")


if __name__ == "__main__":
    main()
