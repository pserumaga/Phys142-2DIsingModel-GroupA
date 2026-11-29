"""Shared helpers for the problem scripts: paths, plotting style, I/O."""
import json
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src (claude)"))
DATA = os.path.join(ROOT, "results")
FIGS = os.path.join(ROOT, "figures")
os.makedirs(DATA, exist_ok=True)
os.makedirs(FIGS, exist_ok=True)

from ising import TC  # noqa: E402,F401

# colour-blind-safe palette (Okabe-Ito)
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000"]

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 200,
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 12,
    "legend.fontsize": 9,
    "legend.frameon": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.prop_cycle": matplotlib.cycler(color=COLORS),
    "errorbar.capsize": 2,
    "lines.markersize": 4,
})


def savefig(fig, name):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGS, f"{name}.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print("wrote figures/" + name + ".png")


def mark_tc(ax, **kw):
    ax.axvline(TC, color="0.5", ls=":", lw=1, **kw)


class _Enc(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.bool_,)):
            return bool(o)
        return super().default(o)


def save_json(obj, name):
    path = os.path.join(DATA, name)
    with open(path, "w") as f:
        json.dump(obj, f, cls=_Enc, indent=1)
    print("wrote results/" + name)


def load_json(name):
    with open(os.path.join(DATA, name)) as f:
        return json.load(f)


def fast_mode():
    """`--fast` on the command line (or FAST=1) shrinks run lengths ~10x for
    quick smoke tests. Published figures use the default lengths."""
    return "--fast" in sys.argv or os.environ.get("FAST") == "1"
