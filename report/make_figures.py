"""Figures for the BTP report, drawn from the committed results.

Run from the repository root:  python report/make_figures.py
Writes PNG files (300 dpi, sized for a 148 mm A4 text width) to report/figures/.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "benchmark"
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

WIDTH = 5.8  # inches, the text width
OPT = ["GA", "PSO", "DE", "GWO"]
# The same colours as the repository's own figures (plot_response.py, plot_maps.py, plot_sections.py),
# so the reused map and section panels read the same way as the new figures.
COLOR = {"GA": "#1f77b4", "PSO": "#ff7f0e", "DE": "#2ca02c", "GWO": "#d62728"}
MARKER = {"GA": "o", "PSO": "s", "DE": "^", "GWO": "D"}
BASE = "#666666"
INK = "#191919"
INK2 = "#555555"
GRID = "#e4e4e4"

DATASETS = [
    ("playground00", "inavwhu/playground00_outages_s0"),
    ("street00", "inavwhu/street00_outages_s0"),
    ("carA", "rig/carA"),
    ("carB", "rig/carB"),
    ("carC", "rig/carC"),
]
SEEDS = range(1, 11)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8,
    "axes.edgecolor": INK2,
    "axes.labelcolor": INK,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "lines.linewidth": 1.6,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
})


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", OUT / name)


def runs(ds, opt):
    return pd.read_csv(RES / ds / opt / "runs.csv")


def baseline(ds):
    return pd.read_csv(RES / ds / "baseline" / "runs.csv").iloc[0]


# ---------------------------------------------------------------- Figure 3.1
def fig_loop():
    fig, ax = plt.subplots(figsize=(WIDTH, 2.3))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.axis("off")
    boxes = [
        (2, 22, 18, 14, "Optimizer\n(GA, PSO,\nDE or GWO)"),
        (27, 22, 18, 14, "Candidate θ\n(6 or 7 log-noise\nvalues)"),
        (52, 22, 18, 14, "Build Q and R"),
        (77, 22, 21, 14, "Run the 16-state\nEKF over the\nwhole drive"),
        (77, 2, 21, 14, "Compare with\nground truth:\nRMSE$_h$ and NIS"),
        (40, 2, 26, 14, "Optimizer score J\n(equation 2.7)"),
    ]
    for x, y, w, h, text in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.5",
                                    fc="#f4f7fc", ec="#257de0", lw=1.0))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5, color=INK)
    arrow = dict(arrowstyle="-|>", color=INK2, lw=1.0, shrinkA=4, shrinkB=4)
    ax.annotate("", (27, 29), (20, 29), arrowprops=arrow)
    ax.annotate("", (52, 29), (45, 29), arrowprops=arrow)
    ax.annotate("", (77, 29), (70, 29), arrowprops=arrow)
    ax.annotate("", (87.5, 16), (87.5, 22), arrowprops=arrow)
    ax.annotate("", (66, 9), (77, 9), arrowprops=arrow)
    ax.annotate("", (11, 22), (40, 9), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.0,
                                                       shrinkA=4, shrinkB=4,
                                                       connectionstyle="angle,angleA=180,angleB=90,rad=0"))
    ax.text(22, 4.5, "repeat until 1,000\nevaluations are used", ha="center", va="center",
            fontsize=8, color=INK2, style="italic")
    save(fig, "fig3_1_tuning_loop.png")


# ---------------------------------------------------------------- Figure 3.2
def fig_gps_sections():
    src = ROOT / "processed_data" / "inavwhu" / "playground00"
    gps = pd.read_csv(ROOT / "processed_data" / "inavwhu" / "playground00_outages_s0" / "gps.csv")
    gt = pd.read_csv(src / "gt.csv")
    raw = pd.read_csv(src / "gps.csv")

    def err(df):
        e = np.interp(df.t, gt.t, gt.e)
        n = np.interp(df.t, gt.t, gt.n)
        return np.hypot(df.e - e, df.n - n)

    sections = [(331, 391, "5 m noise", "#f2a600"), (649, 701, "15 m noise", "#ec4647"),
                (950, 1004, "outage", "#6a4ce2")]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.3))
    for a, b, label, c in sections:
        ax.axvspan(a, b, color=c, alpha=0.16, lw=0)
        ax.text((a + b) / 2, 33, label, ha="center", va="bottom", fontsize=8, color=INK)
    ax.plot(raw.t, err(raw), color=BASE, lw=0.9, label="raw receiver fixes")
    ax.scatter(gps.t, err(gps), s=5, color="#257de0", lw=0, label="fixes used in the study", zorder=3)
    ax.set_xlim(0, raw.t.max())
    ax.set_ylim(0, 32)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("horizontal GPS error (m)")
    ax.legend(loc="upper left", frameon=False, ncol=2, bbox_to_anchor=(0, 1.26))
    save(fig, "fig3_2_gps_sections.png")


def five_axes(height=4.3):
    """Two iNav-WHU panels on top, three car panels below."""
    fig = plt.figure(figsize=(WIDTH, height))
    gs = fig.add_gridspec(2, 6)
    axes = [fig.add_subplot(gs[0, 0:3]), fig.add_subplot(gs[0, 3:6]),
            fig.add_subplot(gs[1, 0:2]), fig.add_subplot(gs[1, 2:4]), fig.add_subplot(gs[1, 4:6])]
    return fig, axes


def log_ticks(ax, ticks):
    from matplotlib.ticker import NullFormatter, NullLocator
    ax.set_yscale("log")
    ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_formatter(NullFormatter())


# ---------------------------------------------------------------- Figure 4.1
def fig_final_scores():
    fig, axes = five_axes(4.4)
    rng = np.random.default_rng(3)
    for k, (ax, (title, ds)) in enumerate(zip(axes, DATASETS)):
        for i, opt in enumerate(OPT):
            f = runs(ds, opt).fitness.to_numpy()
            x = i + rng.uniform(-0.15, 0.15, len(f))
            ax.scatter(x, f, s=12, color=COLOR[opt], marker=MARKER[opt], alpha=0.85, lw=0, zorder=3)
            ax.plot([i - 0.3, i + 0.3], [f.mean()] * 2, color=INK, lw=1.4, zorder=4)
        ax.set_xticks(range(len(OPT)), OPT, fontsize=7.5 if k >= 2 else 8.5)
        ax.set_title(f"{title} (baseline {baseline(ds).fitness:.3g})", color=INK)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("score J")
    axes[2].set_ylabel("score J")
    fig.tight_layout(w_pad=0.6, h_pad=1.0)
    save(fig, "fig4_1_final_scores.png")


# ---------------------------------------------------------------- Figure 4.2
def mean_curve(ds, opt):
    curves = [pd.read_csv(RES / ds / opt / f"convergence_seed{s}.csv").best_so_far.to_numpy() for s in SEEDS]
    return np.mean(curves, axis=0)


TICKS = {"playground00": [2, 3, 5, 10], "street00": [2, 3, 4, 6], "carA": [7, 10, 15],
         "carB": [6, 8, 12], "carC": [7, 10, 15, 20]}


def fig_convergence():
    fig, axes = five_axes(4.5)
    for ax, (title, ds) in zip(axes, DATASETS):
        b = baseline(ds).fitness
        for opt in OPT:
            m = mean_curve(ds, opt)
            k = np.arange(1, len(m) + 1)
            ax.plot(k, m, color=COLOR[opt], lw=1.3, label=opt, marker=MARKER[opt], markevery=[199, 499, 999], ms=3.5)
        ax.axhline(b, color=BASE, ls="--", lw=1.0, label="baseline")
        lo = min(mean_curve(ds, o)[-1] for o in OPT)
        log_ticks(ax, TICKS[title])
        ax.set_ylim(lo * 0.93, b * 1.6)
        ax.set_xlim(0, 1000)
        ax.set_xticks([0, 500, 1000])
        ax.set_title(title, color=INK)
        ax.set_xlabel("evaluations")
    axes[0].set_ylabel("best score so far")
    axes[2].set_ylabel("best score so far")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(w_pad=0.6, h_pad=1.0)
    save(fig, "fig4_2_convergence.png")


# ---------------------------------------------------------------- Figure 4.3
def fig_outage_end():
    s = pd.read_csv(RES / "summary" / "sections.csv")
    s = s[s.kind == "outage"]
    runs_order = ["baseline"] + OPT
    inav = DATASETS[:2]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.4))
    w = 0.15
    for j, (title, ds) in enumerate(inav):
        d = s[s.dataset == ds].set_index("run")
        for i, r in enumerate(runs_order):
            v = d.loc[r, "end_h"]
            x = j + (i - 2.0) * (w + 0.012)
            c = BASE if r == "baseline" else COLOR[r]
            ax.bar(x, v, width=w, color=c, edgecolor="white", lw=0.6, label=r if j == 0 else None, zorder=3)
            ax.text(x, v * 1.12, f"{v:.1f}", ha="center", va="bottom", fontsize=7, color=INK)
    log_ticks(ax, [1, 2, 5, 10, 20, 50, 100])
    ax.set_ylim(0.8, 200)
    ax.set_xticks(range(len(inav)), [t for t, _ in inav])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("error when GPS returns (m)")
    ax.legend(ncol=5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.16))
    save(fig, "fig4_3_outage_end.png")


# ---------------------------------------------------------------- Figure 4.4 and 4.5 (crops)
def fig_map_crop():
    im = Image.open(RES / "inavwhu" / "playground00_outages_s0" / "map.png")
    left = im.crop((15, 190, 900, 1790))     # THETA0 panel
    right = im.crop((905, 1790, 1790, 3390))  # GWO panel
    w, h = left.size
    out = Image.new("RGB", (2 * w + 40, h), "white")
    out.paste(left, (0, 0))
    out.paste(right.resize((w, h)), (w + 40, 0))
    out.save(OUT / "fig4_4_map_playground.png", dpi=(300, 300))
    print("wrote", OUT / "fig4_4_map_playground.png")


def fig_rig_truth():
    im = Image.open(ROOT / "processed_data" / "rig" / "carB" / "truth.png")
    im.convert("RGB").save(OUT / "fig3_3_rig_truth.png", dpi=(300, 300))
    print("wrote", OUT / "fig3_3_rig_truth.png")


if __name__ == "__main__":
    fig_loop()
    fig_gps_sections()
    fig_rig_truth()
    fig_final_scores()
    fig_convergence()
    fig_outage_end()
    fig_map_crop()
