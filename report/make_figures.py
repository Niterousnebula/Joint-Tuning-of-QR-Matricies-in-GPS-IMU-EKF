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
RES = ROOT / "results" / "outages"
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

WIDTH = 5.8  # inches, the text width
OPT = ["GA", "PSO", "DE", "GWO", "BO"]
# The same colours as the repository's own figures (plot_response.py, plot_maps.py, plot_sections.py),
# so the reused map and section panels read the same way as the new figures.
COLOR = {"GA": "#1f77b4", "PSO": "#ff7f0e", "DE": "#2ca02c", "GWO": "#d62728", "BO": "#9467bd"}
MARKER = {"GA": "o", "PSO": "s", "DE": "^", "GWO": "D", "BO": "v"}
BASE = "#666666"
INK = "#191919"
INK2 = "#555555"
GRID = "#e4e4e4"

DATASETS = [
    ("ETH flight", "eth_outages_s0"),
    ("playground00", "inavwhu/playground00_outages_s0"),
    ("street00", "inavwhu/street00_outages_s0"),
]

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
        (2, 22, 18, 14, "Optimizer\n(GA, PSO, DE,\nGWO or BO)"),
        (27, 22, 18, 14, "Candidate θ\n(7 log-noise\nvalues)"),
        (52, 22, 18, 14, "Build Q and R"),
        (77, 22, 21, 14, "Run the 16-state\nEKF over the\nwhole drive"),
        (77, 2, 21, 14, "Compare with\nground truth:\nRMSE$_h$ and NIS"),
        (40, 2, 26, 14, "Optimizer score J\n(equation 3.2)"),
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


# ---------------------------------------------------------------- Figure 4.1
def fig_final_scores():
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.6))
    rng = np.random.default_rng(3)
    for ax, (title, ds) in zip(axes, DATASETS):
        for i, opt in enumerate(OPT):
            f = runs(ds, opt).fitness.to_numpy()
            x = i + rng.uniform(-0.13, 0.13, len(f))
            ax.scatter(x, f, s=16, color=COLOR[opt], marker=MARKER[opt], alpha=0.85, lw=0, zorder=3)
            ax.plot([i - 0.28, i + 0.28], [f.mean()] * 2, color=INK, lw=1.4, zorder=4)
        ax.set_xticks(range(len(OPT)), OPT)
        ax.set_title(f"{title}\n(baseline {baseline(ds).fitness:.4g})", color=INK)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("optimizer score J (lower is better)")
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig4_1_final_scores.png")


# ---------------------------------------------------------------- Figure 4.2
def mean_curve(ds, opt):
    curves = []
    for s in range(1, 6):
        c = pd.read_csv(RES / ds / opt / f"convergence_seed{s}.csv")
        curves.append(c.best_so_far.to_numpy())
    return np.mean(curves, axis=0)


TICKS = {"ETH flight": [20, 50, 100, 200, 500, 1000], "playground00": [2, 3, 5, 10],
         "street00": [2, 3, 4, 6]}


def fig_convergence():
    from matplotlib.ticker import NullFormatter, NullLocator
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.7))
    for ax, (title, ds) in zip(axes, DATASETS):
        b = baseline(ds).fitness
        for opt in OPT:
            m = mean_curve(ds, opt)
            k = np.arange(1, len(m) + 1)
            ax.plot(k, m, color=COLOR[opt], lw=1.4, label=opt,
                    marker=MARKER[opt], markevery=[199, 499, 999], ms=4)
        ax.axhline(b, color=BASE, ls="--", lw=1.0, label="baseline")
        lo = min(mean_curve(ds, o)[-1] for o in OPT)
        ax.set_yscale("log")
        ax.set_ylim(lo * 0.9, b * 1.6)
        ax.set_xlim(0, 1000)
        ax.set_xticks([0, 500, 1000])
        ax.set_yticks(TICKS[title], [f"{t:g}" for t in TICKS[title]])
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_title(title, color=INK)
        ax.set_xlabel("evaluations")
    axes[0].set_ylabel("best score so far (mean of 5 seeds)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig4_2_convergence.png")


# ---------------------------------------------------------------- Figure 4.3
def fig_outage_end():
    s = pd.read_csv(RES / "summary" / "sections.csv")
    s = s[s.kind == "outage"]
    runs_order = ["baseline"] + OPT
    fig, ax = plt.subplots(figsize=(WIDTH, 2.6))
    w = 0.13
    for j, (title, ds) in enumerate(DATASETS):
        d = s[s.dataset == ds].set_index("run")
        for i, r in enumerate(runs_order):
            v = d.loc[r, "end_h"]
            x = j + (i - 2.5) * (w + 0.012)
            c = BASE if r == "baseline" else COLOR[r]
            ax.bar(x, v, width=w, color=c, edgecolor="white", lw=0.6,
                   label=r if j == 0 else None, zorder=3)
            if r == "baseline":
                ax.text(x, v * 1.25, f"{v:,.0f} m", ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.set_yscale("log")
    ax.set_ylim(0.5, 3e4)
    ax.set_xticks(range(3), [t for t, _ in DATASETS])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("error when GPS returns (m, log scale)")
    ax.legend(ncol=6, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.14))
    save(fig, "fig4_3_outage_end.png")


# ---------------------------------------------------------------- Figure 4.4 and 4.5 (crops)
def fig_map_crop():
    im = Image.open(RES / "inavwhu" / "playground00_outages_s0" / "map.png")
    left = im.crop((15, 190, 900, 1790))     # THETA0 panel
    right = im.crop((1798, 1790, 2683, 3390))  # BO panel
    w, h = left.size
    out = Image.new("RGB", (2 * w + 40, h), "white")
    out.paste(left, (0, 0))
    out.paste(right.resize((w, h)), (w + 40, 0))
    out.save(OUT / "fig4_4_map_playground.png", dpi=(300, 300))
    print("wrote", OUT / "fig4_4_map_playground.png")


def fig_sections_crop():
    im = Image.open(RES / "summary" / "sections.png")
    im.crop((0, 1030, im.width, im.height)).save(OUT / "fig4_5_sections_street.png", dpi=(300, 300))
    print("wrote", OUT / "fig4_5_sections_street.png")


# ---------------------------------------------------------------- Figure 4.6
# Best theta of each optimizer, re-scored on GPS noise seeds that were not used in tuning
# (REVIEW.md section 5 and BAYESIAN_OPTIMIZATION.md section 14.5). RMSE_h in metres.
HELD_OUT = {
    "ETH flight": {"GA": (19.6, [367, 211, 157]), "PSO": (16.5, [112, 163, 126]),
                   "DE": (20.3, [68, 69, 84]), "GWO": (16.6, [144, 215, 109]),
                   "BO": (20.6, [258, 100, 94]), "baseline": (609.3, [600.7, 598.4, 596.2])},
    "playground00": {"GA": (1.83, [1.77, 3.24, 2.29]), "PSO": (1.81, [1.77, 3.00, 2.32]),
                     "DE": (1.80, [2.13, 3.06, 2.37]), "GWO": (1.81, [2.14, 3.42, 2.56]),
                     "BO": (1.79, [1.99, 3.13, 2.38]), "baseline": (6.58, [24.8, 4.96, 18.1])},
    "street00": {"GA": (2.16, [2.29, 2.30, 2.64]), "PSO": (1.98, [2.40, 2.45, 2.94]),
                 "DE": (2.09, [3.04, 2.76, 3.40]), "GWO": (1.97, [2.42, 2.57, 3.39]),
                 "BO": (2.01, [2.13, 2.30, 2.52]), "baseline": (3.94, [2.79, 10.5, 38.2])},
}


HELD_TICKS = {"ETH flight": [20, 50, 100, 200, 500], "playground00": [2, 3, 5, 10, 20],
              "street00": [2, 3, 5, 10, 20, 40]}


def fig_held_out():
    from matplotlib.ticker import NullFormatter, NullLocator
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.7))
    names = OPT + ["baseline"]
    for ax, (title, d) in zip(axes, HELD_OUT.items()):
        for i, r in enumerate(names):
            c = BASE if r == "baseline" else COLOR[r]
            m = "*" if r == "baseline" else MARKER[r]
            tuned, held = d[r]
            ax.scatter([i], [tuned], s=30, color=c, marker=m, zorder=4, lw=0)
            ax.scatter([i] * 3, held, s=26, facecolor="white", edgecolor=c, marker=m, lw=1.1, zorder=3)
        ax.set_yscale("log")
        ax.set_yticks(HELD_TICKS[title], [f"{t:g}" for t in HELD_TICKS[title]])
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xticks(range(len(names)), ["GA", "PSO", "DE", "GWO", "BO", "base"], rotation=0, fontsize=7.5)
        ax.set_title(title, color=INK)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("whole-drive RMSE$_h$ (m, log scale)")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ls="", color=INK2, ms=5, label="noise draw used for tuning"),
               Line2D([], [], marker="o", ls="", mfc="white", mec=INK2, ms=5, label="three new noise draws")]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig4_6_held_out.png")


if __name__ == "__main__":
    fig_loop()
    fig_gps_sections()
    fig_final_scores()
    fig_convergence()
    fig_outage_end()
    fig_map_crop()
    fig_sections_crop()
    fig_held_out()
