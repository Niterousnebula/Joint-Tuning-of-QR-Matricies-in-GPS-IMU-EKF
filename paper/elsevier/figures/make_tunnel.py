"""Tunnel figure for the paper: horizontal error through the Queen's Gate Tunnel on CardiffNav sequence 04.

Held GPS, the baseline and the best seed (lowest score) of each optimizer, rerun on the CPU reference.
Run from the repository root:  python paper/elsevier/figures/make_tunnel.py
"""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

sys.path.insert(0, str(Path.cwd()))
import ekf
from ekf.tuning import gps_hold
from plot_maps import COLORS, best_runs

DATASET = "cardiffnav/seq04"
T_PLOT = (25.0, 115.0)            # s, window shown

plt.rcParams.update({"font.size": 8, "font.family": "serif"})
data, runs = best_runs(DATASET, Path("results/benchmark"))
t, tg = data["t_true"], data["t_gps"]
k = int(np.argmax(np.diff(tg)))
tunnel = (tg[k], tg[k + 1])                          # last fix before and first fix after the tunnel
print(f"tunnel: no fixes from {tunnel[0]:.1f} s to {tunnel[1]:.1f} s ({tunnel[1] - tunnel[0]:.0f} s)")

fig, ax = plt.subplots(figsize=(3.5, 2.8))
ax.axvspan(*tunnel, color="#7570b3", alpha=0.15, lw=0)
ax.text(np.mean(tunnel), 2.2e3, "tunnel, no GPS", ha="center", va="center", fontsize=7)
p = gps_hold(data, t)
ax.plot(t, np.hypot(*(p[:, :2] - data["p_true"][:, :2]).T), color=COLORS["gps"], lw=1.6, alpha=0.7,
        label="GPS, last fix held")
for name, label, theta in runs:
    r = ekf.evaluate(data, theta)
    x = r["x_log"]
    err = ekf.horizontal_errors(data["t_imu"][:len(x)], x[:, :3], t, data["p_true"])
    i = int(np.argmin(np.abs(t - tunnel[1])))
    print(f"{label}: RMSE_h {r['rmse_h']:.2f} m, error at tunnel exit {err[i]:.1f} m, max {err.max():.0f} m")
    if name == "baseline":
        ax.plot(t, err, color="k", ls="--", lw=1.0, label=r"baseline $\theta_0$")
    else:
        ax.plot(t, err, color=COLORS[name], lw=1.0, label=label.split("EKF, ")[-1].replace(" best", ""))
ax.set_yscale("log")
ax.set_ylim(0.5, 4e3)
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
ax.set_xlim(*T_PLOT)
ax.set_xlabel("time (s)")
ax.set_ylabel("horizontal error (m)")
ax.grid(alpha=0.3, which="major", lw=0.4)
ax.legend(fontsize=6, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, handlelength=1.6, columnspacing=1.0)
fig.tight_layout(pad=0.3)
out = Path(__file__).with_name("fig4_7_tunnel.pdf")
fig.savefig(out)
fig.savefig(out.with_suffix(".png"), dpi=200)
print(f"wrote {out}")
