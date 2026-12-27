"""Convergence figure for the paper: mean best-so-far score over ten seeds, 2 x 4 panels, log scale.

Run from the repository root:  python paper/elsevier/figures/make_convergence.py
"""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator

ROOT = Path("results/benchmark")
DS = [("inavwhu/playground00_outages_s0", "playground00"), ("inavwhu/street00_outages_s0", "street00"),
      ("rig/carA", "carA"), ("rig/carB", "carB"), ("rig/carC", "carC"),
      ("ppc/nagoya_run1", "PPC Nagoya"), ("urbannav/odaiba", "UrbanNav Odaiba"), ("cardiffnav/seq04", "CardiffNav 04")]
OPT = {"GA": "#1f77b4", "PSO": "#ff7f0e", "DE": "#2ca02c", "GWO": "#d62728", "BO": "#9467bd"}
plt.rcParams.update({"font.size": 8, "font.family": "serif"})
fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.9), sharex=True)
for ax, (ds, name) in zip(axes.flat, DS):
    for o, c in OPT.items():
        curves = [pd.read_csv(f)["best_so_far"].to_numpy() for f in sorted((ROOT / ds / o).glob("convergence_seed*.csv"))]
        y = np.vstack(curves)
        k = np.arange(1, y.shape[1] + 1)
        ax.plot(k, y.mean(0), color=c, lw=1.0, label=o)
        ax.fill_between(k, y.min(0), y.max(0), color=c, alpha=0.10, lw=0)
    base = pd.read_csv(ROOT / ds / "baseline" / "runs.csv")["fitness"].iloc[0]
    ax.axhline(base, color="k", ls="--", lw=0.8, label=r"baseline $\theta_0$")
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_title(name, fontsize=8)
    ax.grid(alpha=0.3, which="both", lw=0.4)
for ax in axes[1]:
    ax.set_xlabel("evaluations $k$")
for ax in axes[:, 0]:
    ax.set_ylabel(r"best score $J$")
axes[0, 0].legend(fontsize=6, frameon=False, loc="upper right")
fig.tight_layout(pad=0.4)
out = Path(__file__).with_name("convergence_8.pdf")
fig.savefig(out); fig.savefig(out.with_suffix(".png"), dpi=200)
print(out)
