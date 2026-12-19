"""Tables and graphs from main.py's results.

    python plot_response.py                         # every dataset under results/<scenario>/, then its summary/

Per dataset (results/<scenario>/<dataset>/), from runs.csv and convergence_seed<s>.csv of baseline, GA,
PSO, DE and GWO (written by ekf.save_run):
    results_table.md/.csv   mean +- std per optimizer: optimizer score, accuracy (RMSE_h), consistency (NIS),
                            convergence, compute
    convergence.png         best-so-far objective against evaluations, every seed and the median

results/<scenario>/summary/ (one panel per dataset):
    results_table.md/.csv        every dataset and optimizer in one table
    best_values.md/.csv          the best seed (lowest optimizer score) of each optimizer on each dataset, with its theta
    significance.md              pairwise two-sided Mann-Whitney tests of the final score, Holm-corrected
    convergence_table.md         mean best-so-far score after k = 100, 200, 300, 500 and 1,000 evaluations
    parameter_spread.md          how far apart the parameters of equally good runs lie (identifiability)
    convergence.png              each optimizer's median best-so-far objective, band = best to worst seed
    accuracy_vs_nis.png          the two measures: RMSE_h against mean NIS, one dot per seed, a diamond
                                 per optimizer mean, the consistent NIS (= dof) marked
    accuracy_vs_convergence.png  final RMSE_h against evaluations to converge, one dot per seed,
                                 a diamond per optimizer mean, mean NIS in the legend
The out-of-sample tables (held_out.md) come from held_out.py.
"""
import argparse
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from ekf import THETA_NAMES

OPTIMIZERS = ["GA", "PSO", "DE", "GWO", "BO"]
FIXED = {"baseline": "baseline (THETA0)", "allan": "Allan-variance EKF"}    # one run each, not searched
GROUPS = [*FIXED, *OPTIMIZERS]
COLORS = {"baseline": "#555555", "allan": "#8c564b", "GA": "#1f77b4", "PSO": "#ff7f0e", "DE": "#2ca02c", "GWO": "#d62728", "BO": "#9467bd"}

# Table columns in the fixed order: objective, accuracy, consistency, convergence, compute
TABLE = [("fitness", "Optimizer score"),
         ("rmse_h", "Whole-flight RMSE_h (m)"),
         ("delta_vs_baseline", "vs baseline EKF (m)"),
         ("delta_vs_gps", "vs raw GPS, last-fix hold (m)"),
         ("mean_nis", "Mean NIS"),
         ("mean_nis_degraded", "Mean NIS, degraded sections"),
         ("mean_nis_clean", "Mean NIS, rest of the drive"),
         ("nis_consistency", "abs(log10(NIS / dof))"),
         ("n_at_bound", "Parameters on a bound"),
         ("evals_to_converge", "Evals to 99 % of improvement after k = 100"),
         ("evals_to_best", "Evals to best"),
         ("n_evals", "N_eval"),
         ("t_total", "T_total (s)"),
         ("t_objective_per_eval", "T_objective per eval (s)")]
INTS = {"evals_to_converge", "evals_to_best", "n_evals"}
FIXED_K = (100, 200, 300, 500, 1000)       # convergence_table.md
SPREAD_WITHIN = 0.05                       # parameter_spread.md: runs within 5 % of the dataset's best score


def mwu(a, b):
    """Two-sided Mann-Whitney U p-value of two independent samples (exact for small samples without ties).

    Values are rounded to 1e-6 first, the GPU-vs-filterpy tolerance: the GPU scores the same theta with
    differences around 1e-12 depending on the batch it is in, and the ranks must not see those."""
    a, b = np.round(np.asarray(a, float), 6), np.round(np.asarray(b, float), 6)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    return float(mannwhitneyu(a, b, alternative="two-sided").pvalue)


def holm(pvalues):
    """Holm-Bonferroni adjusted p-values (same order as given)."""
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def save(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


def load_runs(out, groups=GROUPS):
    runs, curves = [], {}
    for name in groups:
        folder = out / name
        if not (folder / "runs.csv").exists():
            continue
        df = pd.read_csv(folder / "runs.csv")
        df["optimizer"] = name
        runs.append(df)
        curves[name] = {int(s): pd.read_csv(folder / f"convergence_seed{s}.csv")
                        for s in df["seed"] if (folder / f"convergence_seed{s}.csv").exists()}
    return (pd.concat(runs, ignore_index=True) if runs else pd.DataFrame()), curves


def objective(runs):
    """(column, axis label) of what the search minimised: the optimizer score, or RMSE_h for runs scored on it alone."""
    w = runs["nis_weight"].iloc[0] if "nis_weight" in runs and len(runs) else 0.0
    if "fitness" in runs and w:
        return "fitness", f"optimizer score = RMSE_h (1 + {w:g} |log10(NIS/dof)|)"
    return "rmse_h", "RMSE_h (m)"


def fmt_cell(v, s, c):
    f = "{:,.0f}" if c in INTS else "{:.3f}"
    if pd.isna(v):
        return "–"
    return f.format(v) + ("" if s is None or pd.isna(s) or s == 0 else " ± " + f.format(s))


def table(runs):
    cols = [c for c, _ in TABLE if c in runs]
    g = runs.groupby("optimizer", sort=False)[cols]
    mean, std, count = g.mean(), g.std(), g.size()
    out = mean.copy()
    out.insert(0, "runs", count)
    for c in cols:
        out[f"{c}_std"] = std[c]
    return out, cols


# ---------------------------------------------------------------------------
# One dataset
# ---------------------------------------------------------------------------
def dataset_figures(out, dataset, optimizers=OPTIMIZERS):
    out = Path(out)
    runs, curves = load_runs(out, [*FIXED, *optimizers])
    if runs.empty:
        print(f"{out}: no runs.csv yet")
        return
    tab, cols = table(runs)
    tab.to_csv(out / "results_table.csv")
    dof = int(runs["nis_dof"].iloc[0]) if "nis_dof" in runs else None
    labels = dict(TABLE)
    if dof:
        labels["mean_nis"] = f"Mean NIS (expect {dof})"
    gps = f"Raw GPS RMSE_h {runs['rmse_gps'].iloc[0]:.3f} m (last fix held, causal)"
    if "rmse_gps_interp" in runs:
        gps += f"; {runs['rmse_gps_interp'].iloc[0]:.3f} m interpolated between fixes (not causal)"
    lines = [f"Dataset `{dataset}`. {gps}.", "",
             "| Optimizer | Runs | " + " | ".join(labels[c] for c in cols) + " |",
             "|---|---:|" + "---:|" * len(cols)]
    for name, r in tab.iterrows():
        lines.append(f"| {name} | {int(r['runs'])} | " + " | ".join(fmt_cell(r[c], r[f'{c}_std'], c) for c in cols) + " |")
    (out / "results_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out / 'results_table.md'}")
    plot_convergence(out, dataset, runs, curves)


def plot_convergence(out, dataset, runs, curves):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for name, by_seed in curves.items():
        if name in FIXED or not by_seed:
            continue
        n = max(len(c) for c in by_seed.values())
        stack = np.full((len(by_seed), n), np.nan)
        for i, c in enumerate(by_seed.values()):
            stack[i, :len(c)] = c["best_so_far"].to_numpy()
            ax.plot(c["k"], c["best_so_far"], color=COLORS[name], alpha=0.25, lw=0.8)
        ax.plot(np.arange(1, n + 1), np.nanmedian(stack, axis=0), color=COLORS[name], lw=2.2,
                label=f"{name} (median of {len(by_seed)} seeds)")
    col, label = objective(runs)
    for name, label_ in FIXED.items():
        r = runs[runs["optimizer"] == name]
        if len(r):
            ax.axhline(r[col].iloc[0], color=COLORS[name], ls="--", lw=1.2, label=label_)
    base = runs[runs["optimizer"] == "baseline"]
    if len(base):
        if col == "rmse_h":
            ax.axhline(base["rmse_gps"].iloc[0], color="k", ls=":", lw=1.2, label="Raw GPS")
    ax.set_xlabel("Fitness evaluations k (full-flight EKF runs)")
    ax.set_ylabel(f"Best-so-far {label}")
    ax.set_title(f"Convergence efficiency: {dataset}")
    ax.grid(alpha=0.3)
    ax.legend()
    save(fig, out / "convergence.png")


# ---------------------------------------------------------------------------
# Summary figures: one panel per dataset
# ---------------------------------------------------------------------------
def summary_convergence(root, datasets, optimizers, out):
    """Best-so-far objective against evaluations: each optimizer's median over seeds, band = min to max."""
    fig, axes = plt.subplots(1, len(datasets), figsize=(6 * len(datasets), 4.8), squeeze=False)
    for ax, ds in zip(axes[0], datasets):
        runs, curves = load_runs(root / ds, [*FIXED, *optimizers])
        for name in optimizers:
            by_seed = curves.get(name, {})
            if not by_seed:
                continue
            n = min(len(c) for c in by_seed.values())
            stack = np.array([c["best_so_far"].to_numpy()[:n] for c in by_seed.values()])
            k = np.arange(1, n + 1)
            ax.fill_between(k, stack.min(axis=0), stack.max(axis=0), color=COLORS[name], alpha=0.15, lw=0)
            ax.plot(k, np.median(stack, axis=0), color=COLORS[name], lw=2, label=name)
        col, label = objective(runs)
        fixed = runs[runs["optimizer"].isin(FIXED)]
        for name, label_ in FIXED.items():
            r = runs[runs["optimizer"] == name]
            if len(r):
                ax.axhline(r[col].iloc[0], color=COLORS[name], ls="--", lw=1.2, label=label_)
        final = runs[~runs["optimizer"].isin(FIXED)][col]
        if len(final) and len(fixed):                # zoom on the part where the optimizers differ
            lo, hi = final.min(), max(fixed[col].max(), final.max())
            ax.set_ylim(lo - 0.15 * (hi - lo), hi + 0.25 * (hi - lo))
        ax.set_title(f"{ds}\nraw GPS RMSE_h {runs['rmse_gps'].iloc[0]:.2f} m", fontsize=10)
        ax.set_xlabel("evaluations k")
        ax.set_ylabel(f"best-so-far {label}", fontsize=9)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Convergence: median of 5 seeds, band = best to worst seed", fontsize=11)
    fig.tight_layout()
    save(fig, out / "convergence.png")


def summary_consistency(root, datasets, optimizers, out):
    """The two measures: RMSE_h against mean NIS, one dot per seed, a diamond per optimizer mean."""
    fig, axes = plt.subplots(1, len(datasets), figsize=(6 * len(datasets), 4.8), squeeze=False)
    for ax, ds in zip(axes[0], datasets):
        runs, _ = load_runs(root / ds, [*FIXED, *optimizers])
        dof = float(runs["nis_dof"].iloc[0]) if "nis_dof" in runs else np.nan
        for name in optimizers:
            r = runs[runs["optimizer"] == name]
            if not len(r):
                continue
            ax.scatter(r["mean_nis"], r["rmse_h"], s=28, color=COLORS[name], alpha=0.45)
            ax.scatter(np.exp(np.log(r["mean_nis"]).mean()), r["rmse_h"].mean(), s=150, marker="D",
                       color=COLORS[name], edgecolors="k", label=name)
        for name, label_ in FIXED.items():
            r = runs[runs["optimizer"] == name]
            if len(r):
                ax.scatter(r["mean_nis"], r["rmse_h"], s=180, marker="*", color=COLORS[name],
                           edgecolors="k", label=label_, zorder=5)
        if np.isfinite(dof):
            ax.axvline(dof, color="k", ls=":", lw=1.2, label=f"consistent: NIS = {dof:g}")
        ax.set_xscale("log")
        ax.set_title(ds, fontsize=10)
        ax.set_xlabel("mean NIS (log scale; consistent at the dotted line)")
        ax.set_ylabel("final RMSE_h (m)   ← better")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)
    fig.suptitle("Accuracy and consistency: dots = seeds, diamonds = optimizer means (geometric mean of NIS)",
                 fontsize=11)
    fig.tight_layout()
    save(fig, out / "accuracy_vs_nis.png")


def summary_tradeoff(root, datasets, optimizers, out):
    """Final accuracy against convergence speed: one dot per seed, a diamond per optimizer mean."""
    fig, axes = plt.subplots(1, len(datasets), figsize=(6 * len(datasets), 4.8), squeeze=False)
    for ax, ds in zip(axes[0], datasets):
        runs, _ = load_runs(root / ds, [*FIXED, *optimizers])
        for name in optimizers:
            r = runs[runs["optimizer"] == name]
            if not len(r):
                continue
            ax.scatter(r["rmse_h"], r["evals_to_converge"], s=28, color=COLORS[name], alpha=0.45)
            ax.scatter(r["rmse_h"].mean(), r["evals_to_converge"].mean(), s=150, marker="D", color=COLORS[name],
                       edgecolors="k", label=f"{name}  (mean NIS {r['mean_nis'].mean():.2f})")
        for name, label_ in FIXED.items():
            r = runs[runs["optimizer"] == name]
            if len(r):
                ax.axvline(r["rmse_h"].iloc[0], color=COLORS[name], ls="--", lw=1.2,
                           label=f"{label_} {r['rmse_h'].iloc[0]:.2f} m")
        dof = int(runs["nis_dof"].iloc[0]) if "nis_dof" in runs else None
        ax.set_title(f"{ds}" + (f"  (consistent filter: NIS = {dof})" if dof else ""), fontsize=10)
        ax.set_xlabel("final RMSE_h (m)   ← better")
        ax.set_ylabel("evaluations to 99 % of improvement after k = 100   ← faster")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Accuracy vs convergence speed: dots = seeds, diamonds = optimizer means", fontsize=11)
    fig.tight_layout()
    save(fig, out / "accuracy_vs_convergence.png")


# ---------------------------------------------------------------------------
# Summary over every dataset
# ---------------------------------------------------------------------------
def summary(root, datasets, optimizers=OPTIMIZERS):
    root = Path(root)
    out = root / "summary"
    out.mkdir(parents=True, exist_ok=True)
    rows, best = [], []
    for ds in datasets:
        runs, _ = load_runs(root / ds, [*FIXED, *optimizers])
        if runs.empty:
            continue
        tab, _ = table(runs)
        tab.insert(0, "dataset", ds)
        tab["rmse_gps"] = runs["rmse_gps"].iloc[0]
        tab["rmse_gps_interp"] = runs["rmse_gps_interp"].iloc[0] if "rmse_gps_interp" in runs else np.nan
        tab["nis_dof"] = runs["nis_dof"].iloc[0] if "nis_dof" in runs else np.nan
        rows.append(tab)
        for name in optimizers:
            r = runs[runs["optimizer"] == name]
            if len(r):
                b = r.loc[r[objective(runs)[0]].idxmin()]
                best.append({"dataset": ds, "optimizer": name, "seed": int(b["seed"]),
                             **{c: b.get(c, np.nan) for c in ("fitness", "rmse_h", "delta_vs_gps", "mean_nis",
                                                              "inactive_params", *THETA_NAMES)}})
    if not rows:
        print(f"{root}: nothing to summarise yet")
        return
    allt = pd.concat(rows)
    allt.to_csv(out / "results_table.csv")
    keep = ["fitness", "rmse_h", "delta_vs_baseline", "delta_vs_gps", "mean_nis", "mean_nis_degraded",
            "mean_nis_clean", "evals_to_converge", "t_total"]
    lines = ["| Dataset (raw GPS: hold / interpolated) | Method | Runs | Optimizer score | RMSE_h (m) | vs baseline (m) | "
             "vs raw GPS, hold (m) | Mean NIS (dof) | NIS, degraded sections | NIS, rest | "
             "Evals to 99 % after k = 100 | T_total (s) |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, r in allt.iterrows():
        cells = [fmt_cell(r.get(c), r.get(f"{c}_std"), c) for c in keep]
        if not pd.isna(r["nis_dof"]):
            cells[4] = f"{cells[4]} ({int(r['nis_dof'])})"
        ds_cell = r["dataset"] if name != "baseline" else (
            f"{r['dataset']} ({r['rmse_gps']:.2f} / {r.get('rmse_gps_interp', np.nan):.2f} m)")
        lines.append(f"| {ds_cell} | {name} | {int(r['runs'])} | " + " | ".join(cells) + " |")
    allan_txt = ("; allan = THETA0 with the IMU noise measured by the Allan variance at rest (allan.py, "
                 "results/allan/allan.md); one run each, not searched" if "allan" in allt.index else "")
    note = ("Mean ± std over seeds, over the whole drive with the degraded sections included. baseline = THETA0"
            + allan_txt + ". Raw GPS 'hold' "
            "keeps the last fix received (causal, what GPS alone gives in real time); 'interpolated' draws a "
            "line between fixes, through the outage too, which uses future data. The optimizer score pushes the "
            "whole-drive mean NIS to dof, so read the two NIS columns, inside and outside the degraded sections, "
            "for consistency.\n\n")
    (out / "results_table.md").write_text(note + "\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out / 'results_table.md'}")
    if best:
        b = pd.DataFrame(best)
        b.to_csv(out / "best_values.csv", index=False)
        head = ("| Dataset | Optimizer (seed) | Optimizer score | RMSE_h (m) | vs GPS, hold (m) | NIS | "
                + " | ".join(f"`{t}`" for t in THETA_NAMES) + " |")
        lines = [head, "|---|---|" + "---:|" * (4 + len(THETA_NAMES))]
        for _, r in b.iterrows():
            inactive = set(str(r.get("inactive_params", "") or "").split(";"))
            lines.append(f"| {r['dataset']} | {r['optimizer']} ({r['seed']}) | {fmt_cell(r['fitness'], None, 'fitness')} | "
                         f"{r['rmse_h']:.3f} | {r['delta_vs_gps']:+.3f} | "
                         f"{r['mean_nis']:.2f} | "
                         + " | ".join("–" if t in inactive else f"{r[t]:.2f}" for t in THETA_NAMES) + " |")
        (out / "best_values.md").write_text("– = not searched: the dataset has no channel it acts on.\n\n"
                                            + "\n".join(lines) + "\n", encoding="utf-8")
        print(f"wrote {out / 'best_values.md'}")
    significance(root, datasets, optimizers, out)
    convergence_table(root, datasets, optimizers, out)
    parameter_spread(root, datasets, optimizers, out)
    shown = [ds for ds in datasets if (root / ds / "baseline" / "runs.csv").exists()]
    summary_convergence(root, shown, optimizers, out)
    summary_tradeoff(root, shown, optimizers, out)
    summary_consistency(root, shown, optimizers, out)


def significance(root, datasets, optimizers, out):
    """Pairwise two-sided Mann-Whitney tests of the final score per dataset, Holm-corrected within a dataset.

    The runs of different optimizers draw from independent random streams (ekf.optimizer_rng), so they
    are independent samples. With n seeds per optimizer the smallest possible p is 2 / C(2n, n).
    """
    lines = ["Final optimizer score on the tuning draw: pairwise two-sided Mann-Whitney U tests. Each cell is "
             "p (Holm-adjusted p over the dataset's pairs); **bold** where the adjusted p < 0.05. The sign shows "
             "which mean is lower. Out-of-sample tests are in held_out.md.", ""]
    for ds in datasets:
        runs, _ = load_runs(Path(root) / ds, optimizers)
        names = [o for o in optimizers if o in set(runs.get("optimizer", []))]
        if len(names) < 2:
            continue
        score = {o: runs.loc[runs["optimizer"] == o, "fitness"].to_numpy() for o in names}
        pairs = list(combinations(names, 2))
        p = [mwu(score[a], score[b]) for a, b in pairs]
        adj = dict(zip(pairs, holm(np.nan_to_num(p, nan=1.0))))
        p = dict(zip(pairs, p))
        n = min(len(v) for v in score.values())
        lines += [f"**{ds}** ({n} seeds each; means: " + ", ".join(f"{o} {score[o].mean():.3f}" for o in names) + ")", "",
                  "| | " + " | ".join(names[1:]) + " |", "|---|" + "---|" * (len(names) - 1)]
        for i, a in enumerate(names[:-1]):
            cells = []
            for b in names[1:]:
                if (a, b) not in p:
                    cells.append("")
                    continue
                lower = a if score[a].mean() < score[b].mean() else b
                text = f"{p[(a, b)]:.3f} ({adj[(a, b)]:.3f}), {lower} lower"
                cells.append(f"**{text}**" if adj[(a, b)] < 0.05 else text)
            lines.append(f"| {a} | " + " | ".join(cells) + " |")
        lines.append("")
    (out / "significance.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out / 'significance.md'}")


def convergence_table(root, datasets, optimizers, out):
    """Mean ± std best-so-far score at fixed evaluation counts, and p against the lowest mean at each k."""
    lines = ["Best-so-far optimizer score after k evaluations, mean ± std over seeds. k = 100 is the end of every "
             "optimizer's first population. p: two-sided Mann-Whitney against the lowest mean at that k.", "",
             "| Dataset | k | " + " | ".join(optimizers) + " |", "|---|---:|" + "---:|" * len(optimizers)]
    for ds in datasets:
        _, curves = load_runs(Path(root) / ds, optimizers)
        for k in FIXED_K:
            vals = {o: np.array([c["best_so_far"].to_numpy()[k - 1] for c in curves.get(o, {}).values() if len(c) >= k])
                    for o in optimizers}
            vals = {o: v for o, v in vals.items() if len(v)}
            if not vals:
                continue
            best = min(vals, key=lambda o: vals[o].mean())
            cells = []
            for o in optimizers:
                if o not in vals:
                    cells.append("–")
                    continue
                cell = fmt_cell(vals[o].mean(), vals[o].std(ddof=1) if len(vals[o]) > 1 else None, "fitness")
                cells.append(f"**{cell}**" if o == best else f"{cell} (p {mwu(vals[o], vals[best]):.3f})")
            lines.append(f"| {ds} | {k:,} | " + " | ".join(cells) + " |")
    (out / "convergence_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out / 'convergence_table.md'}")


def parameter_spread(root, datasets, optimizers, out):
    """Identifiability: the range of each parameter over every run whose score is within SPREAD_WITHIN of the best.

    A parameter whose range among equally good runs spans several decades is not determined by the data;
    the tuned values are effective values for this drive, not sensor noise figures.
    """
    lines = [f"Runs of every optimizer and seed whose final score is within {SPREAD_WITHIN:.0%} of the dataset's best: "
             "min to max of each tuned log10 parameter, and how many of those runs sit on the search bound.", "",
             "| Dataset | Runs | " + " | ".join(f"`{t}`" for t in THETA_NAMES) + " |", "|---|---:|" + "---|" * len(THETA_NAMES)]
    for ds in datasets:
        runs, _ = load_runs(Path(root) / ds, optimizers)
        if runs.empty:
            continue
        good = runs[runs["fitness"] <= (1 + SPREAD_WITHIN) * runs["fitness"].min()]
        inactive = set(str(runs["inactive_params"].iloc[0] or "").split(";")) if "inactive_params" in runs else set()
        cells = []
        for t in THETA_NAMES:
            if t in inactive:
                cells.append("–")
                continue
            v = good[t]
            on = good["at_bound_params"].fillna("").str.split(";").apply(lambda x: t in x).sum() \
                if "at_bound_params" in good else 0
            cells.append(f"{v.min():.2f} to {v.max():.2f}" + (f" ({on} on bound)" if on else ""))
        lines.append(f"| {ds} | {len(good)} | " + " | ".join(cells) + " |")
    (out / "parameter_spread.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out / 'parameter_spread.md'}")


def build_all(root="results", datasets=None, optimizers=OPTIMIZERS):
    root = Path(root)
    if datasets is None:
        datasets = sorted(str(p.parent.parent.relative_to(root)).replace("\\", "/")
                          for p in root.glob("**/baseline/runs.csv"))
    for ds in datasets:
        if (root / ds).exists():
            dataset_figures(root / ds, ds, optimizers)
    summary(root, datasets, optimizers)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    import main as runner
    ap.add_argument("--root", default=str(runner.results_root(runner.SCENARIO)))
    ap.add_argument("--datasets", nargs="+", help="default: every dataset folder under --root")
    a = ap.parse_args()
    build_all(a.root, a.datasets)
