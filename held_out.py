"""Out-of-sample check: every tuned theta scored on data it was not tuned on (main.py runs it last).

    python held_out.py                      # every dataset of the outages scenario
    python held_out.py --datasets inavwhu/street00_outages_s0
    python held_out.py --scenario rig       # our own car drives

The optimizers tune on one recording with one draw of the degraded-section noise (seed 0), and their
results were reported on that same data. Here the final theta of every seed of every optimizer, and the
baseline THETA0, is scored again, by the filterpy reference on the CPU, on

    new noise     the same drive with the same three degraded sections, but new noise in the two noisy
                  sections (make_noisy_gps.make_sections, seeds HELD_OUT_SEEDS);
    other drive   the other iNav-WHU drive (same sensors, a different route), seed-0 sections.

The rig scenario has no degraded copies, so it gets only the other-drive check: a theta tuned on one car
drive is scored on the other two (same rig, different routes), and optimizers are ranked on that.

The theta is never re-tuned. The baseline row on each target is that target's own THETA0. Writes
results/<scenario>/<dataset>/held_out.csv (one row per theta and target, plus the tuning result taken
from runs.csv) and, over every dataset, summary/held_out.md, held_out.csv and held_out.png. Optimizers
are ranked on their mean score over the new-noise draws (per seed: the mean over the draws), or over the
other drives where there are no new-noise draws, with a two-sided Mann-Whitney test against the best.
"""
import argparse
import json
import os
import re
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import ekf
from make_noisy_gps import sections_id
from plot_response import COLORS, OPTIMIZERS, fmt_cell, mwu

HELD_OUT_SEEDS = (1, 2, 3)
# Drives with the same sensors, so a theta tuned on one is meaningful on the other
RIG_CARS = ["rig/carA", "rig/carB", "rig/carC"]
OTHER_DRIVES = {"inavwhu/playground00": ["inavwhu/street00"], "inavwhu/street00": ["inavwhu/playground00"],
                **{car: [c for c in RIG_CARS if c != car] for car in RIG_CARS}}
KEYS = ("fitness", "rmse_h", "mean_nis", "mean_nis_degraded", "mean_nis_clean", "ok")

_data = None


def _init(data, options, objective):
    global _data
    _data = data
    ekf.filter.OPTIONS.update(options)          # the parent's settings (spawned workers start fresh)
    ekf.tuning.OBJECTIVE.update(objective)


def _score(theta):
    r = ekf.evaluate(_data, theta)
    return tuple(r[k] for k in KEYS)


def source_of(dataset):
    """The clean dataset a degraded copy was made from (from its meta.json, else from its id)."""
    path = ekf.PROCESSED_DIR / dataset / "meta.json"
    if path.is_file():
        return json.loads(path.read_text()).get("derived_from", dataset)
    return re.sub(r"_outages_s\d+$", "", dataset)


def targets(dataset):
    """[(target dataset, kind, noise seed)] for one tuning dataset.

    A degraded copy (outages) gets new noise draws and the other drive's seed-0 copy; a clean dataset (rig)
    has nothing to redraw, so it gets the other drives as they are."""
    source = source_of(dataset)
    if source == dataset:
        return [(o, "other drive", 0) for o in OTHER_DRIVES.get(source, [])]
    out = [(sections_id(source, s), "new noise", s) for s in HELD_OUT_SEEDS]
    out += [(sections_id(o, 0), "other drive", 0) for o in OTHER_DRIVES.get(source, [])]
    return out


def rank_kind(h):
    """What the optimizers are ranked on: the new-noise draws, or the other drives if there are none."""
    return "new noise" if (h["kind"] == "new noise").any() else "other drive"


def all_targets(datasets):
    return sorted({t for ds in datasets for t, _, _ in targets(ds)})


def tuned_thetas(root, dataset, optimizers):
    """[(optimizer, seed, theta)] of every finished run, and their rows of runs.csv."""
    out, rows = [], []
    for name in optimizers:
        path = Path(root) / dataset / name / "runs.csv"
        if not path.exists():
            continue
        r = pd.read_csv(path).sort_values("seed")
        rows.append(r.assign(optimizer=name))
        out += [(name, int(s), th) for s, th in zip(r["seed"], r[ekf.THETA_NAMES].to_numpy(dtype=float))]
    return out, (pd.concat(rows, ignore_index=True) if rows else pd.DataFrame())


def _complete(path, runs, n_targets):
    """held_out.csv exists, is current and covers every run on every target."""
    if not path.exists():
        return False
    h = pd.read_csv(path)
    if "benchmark_version" not in h or (h["benchmark_version"] != ekf.BENCHMARK_VERSION).any():
        return False
    have = set(zip(h.loc[h["kind"] != "tuning", "optimizer"], h.loc[h["kind"] != "tuning", "seed"],
                   h.loc[h["kind"] != "tuning", "target"]))
    want = {(o, s) for o, s, _ in runs} | {("baseline", 0)}
    return len(have) == len(want) * n_targets and {(o, s) for o, s, _ in have} == want


def compute(root, dataset, optimizers=OPTIMIZERS, workers=None, force=False):
    """held_out.csv for one tuning dataset (skipped when already complete)."""
    root = Path(root)
    path = root / dataset / "held_out.csv"
    runs, run_rows = tuned_thetas(root, dataset, optimizers)
    tg = targets(dataset)
    if not runs:
        print(f"{dataset}: no runs to check")
        return None
    if not force and _complete(path, runs, len(tg)):
        print(f"  held-out: {path} is complete")
        return pd.read_csv(path)
    workers = workers or max(1, min(14, (os.cpu_count() or 2) - 2))
    rows = [{"optimizer": r["optimizer"], "seed": int(r["seed"]), "target": dataset, "kind": "tuning",
             "noise_seed": 0, **{k: r.get(k, np.nan) for k in KEYS if k != "ok"}, "ok": bool(r["rmse_h"] < ekf.PENALTY)}
            for _, r in run_rows.iterrows()]
    for target, kind, noise_seed in tg:
        data = ekf.load_data(target)
        thetas = [th for _, _, th in runs] + [data["theta0"]]
        labels = [(o, s) for o, s, _ in runs] + [("baseline", 0)]
        print(f"  held-out: {dataset} -> {target} ({kind}): {len(thetas)} theta on the CPU reference, "
              f"{workers} workers", flush=True)
        with Pool(min(workers, len(thetas)), initializer=_init,
                  initargs=(data, dict(ekf.filter.OPTIONS), dict(ekf.tuning.OBJECTIVE))) as pool:
            scores = pool.map(_score, thetas)
        for (o, s), sc in zip(labels, scores):
            rows.append({"optimizer": o, "seed": s, "target": target, "kind": kind, "noise_seed": noise_seed,
                         **dict(zip(KEYS, sc))})
    out = pd.DataFrame(rows)
    out["benchmark_version"] = ekf.BENCHMARK_VERSION
    out.to_csv(path, index=False)
    print(f"wrote {path}")
    return out


def per_seed(h, kind):
    """Per (optimizer, seed): the mean over that kind's targets of score and RMSE_h."""
    g = h[h["kind"] == kind].groupby(["optimizer", "seed"])[["fitness", "rmse_h"]].mean()
    return g.reset_index()


def summary(root, datasets, optimizers=OPTIMIZERS):
    root = Path(root)
    out = root / "summary"
    out.mkdir(parents=True, exist_ok=True)
    tables, lines = [], []
    for ds in datasets:
        path = root / ds / "held_out.csv"
        if not path.exists():
            continue
        h = pd.read_csv(path)
        tables.append(h.assign(dataset=ds))
        kind = rank_kind(h)
        tune, new = per_seed(h, "tuning"), per_seed(h, kind)
        other = per_seed(h, "other drive") if kind == "new noise" else pd.DataFrame()
        base = h[(h["optimizer"] == "baseline")]
        names = [o for o in optimizers if o in set(new["optimizer"])]
        means = {o: new.loc[new["optimizer"] == o, "fitness"].mean() for o in names}
        best = min(means, key=means.get) if means else None
        b_new = base[base["kind"] == kind]
        what = "new-noise draws" if kind == "new noise" else f"other drives ({', '.join(b_new['target'])})"
        Kind = kind.capitalize()
        lines += [f"**{ds}**: baseline THETA0 on the {what}: score "
                  f"{b_new['fitness'].mean():.3f}, RMSE_h {b_new['rmse_h'].mean():.3f} m "
                  f"(each {', '.join(f'{v:.2f}' for v in b_new['rmse_h'])} m)", "",
                  f"| Rank | Optimizer | Score, tuning data | Score, {kind} | RMSE_h tuning (m) | RMSE_h {kind} (m) | "
                  f"{Kind} / tuning RMSE_h | p vs best ({kind}) |" + (" RMSE_h other drive (m) |" if len(other) else ""),
                  "|---:|---|---:|---:|---:|---:|---:|---:|" + ("---:|" if len(other) else "")]
        for rank, o in enumerate(sorted(names, key=means.get), 1):
            t, n = tune[tune["optimizer"] == o], new[new["optimizer"] == o]
            p = "–" if o == best else f"{mwu(n['fitness'], new.loc[new['optimizer'] == best, 'fitness']):.3f}"
            ratio = (n.set_index("seed")["rmse_h"] / t.set_index("seed")["rmse_h"]).mean()
            row = (f"| {rank} | {o} | {fmt_cell(t['fitness'].mean(), t['fitness'].std(), 'fitness')} | "
                   f"{fmt_cell(n['fitness'].mean(), n['fitness'].std(), 'fitness')} | "
                   f"{fmt_cell(t['rmse_h'].mean(), t['rmse_h'].std(), 'rmse_h')} | "
                   f"{fmt_cell(n['rmse_h'].mean(), n['rmse_h'].std(), 'rmse_h')} | {ratio:.2f} | {p} |")
            if len(other):
                x = other[other["optimizer"] == o]
                row += f" {fmt_cell(x['rmse_h'].mean(), x['rmse_h'].std(), 'rmse_h')} |"
            lines.append(row)
        if len(other):
            b_o = base[base["kind"] == "other drive"]
            lines.append(f"\nOther drive: its own THETA0 scores RMSE_h {b_o['rmse_h'].mean():.3f} m there.")
        elif kind == "other drive":
            lines.append("\nOn each other drive the baseline is that drive's own THETA0.")
        lines.append("")
    if not tables:
        print(f"{root}: no held_out.csv yet")
        return
    pd.concat(tables, ignore_index=True).to_csv(out / "held_out.csv", index=False)
    head = ("Every tuned theta scored, without re-tuning, on data it was not tuned on (held_out.py). Mean ± std "
            "over seeds; for new noise, each seed's value is its mean over the "
            f"{len(HELD_OUT_SEEDS)} draws, and for other drives its mean over those drives. Ranked on the "
            "new-noise score, or the other-drive score where there are no new-noise draws (rig); p is a "
            "two-sided Mann-Whitney test against the best.\n\n")
    (out / "held_out.md").write_text(head + "\n".join(lines), encoding="utf-8")
    print(f"wrote {out / 'held_out.md'}")
    figure(root, [ds for ds in datasets if (root / ds / "held_out.csv").exists()], optimizers, out / "held_out.png")


def figure(root, datasets, optimizers, path):
    """RMSE_h per seed on the tuning draw (filled) and the mean over new-noise draws or other drives (hollow)."""
    fig, axes = plt.subplots(1, len(datasets), figsize=(5.5 * len(datasets), 4.4), squeeze=False)
    for ax, ds in zip(axes[0], datasets):
        h = pd.read_csv(Path(root) / ds / "held_out.csv")
        tune, new = per_seed(h, "tuning"), per_seed(h, rank_kind(h))
        names = [o for o in optimizers if o in set(new["optimizer"])] + ["baseline"]
        for i, o in enumerate(names):
            c = COLORS[o]
            t, n = tune[tune["optimizer"] == o], new[new["optimizer"] == o]
            jit = np.linspace(-0.15, 0.15, max(len(n), 1))
            if len(t):
                ax.scatter(i - 0.12 + jit[:len(t)] * 0.5, t["rmse_h"], s=18, color=c, zorder=3)
            ax.scatter(i + 0.12 + jit[:len(n)] * 0.5, n["rmse_h"], s=18, facecolor="white", edgecolor=c, zorder=3)
            if len(n):
                ax.plot([i + 0.02, i + 0.22], [n["rmse_h"].mean()] * 2, color=c, lw=2)
        ax.set_yscale("log")
        ax.set_xticks(range(len(names)), names, fontsize=8)
        ax.set_title(ds, fontsize=10)
        ax.set_ylabel("whole-drive RMSE_h (m, log)")
        ax.grid(alpha=0.3, which="both")
    fig.suptitle("Tuned theta on the data it was tuned on (filled) and on new noise draws, or the other drives "
                 "for rig (hollow: per seed, mean over them; bar = mean over seeds)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"wrote {path}")


def main(datasets, root, optimizers=OPTIMIZERS, workers=None, force=False):
    for ds in datasets:
        if (Path(root) / ds).exists():
            compute(root, ds, optimizers, workers, force)
    summary(root, datasets, optimizers)


if __name__ == "__main__":
    import main as runner
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--scenario", default="outages", choices=list(runner.SCENARIOS))
    p.add_argument("--datasets", nargs="+", help="default: the scenario's datasets")
    p.add_argument("--root", help="default: results/<scenario>")
    p.add_argument("--workers", type=int)
    p.add_argument("--force", action="store_true", help="re-score even if held_out.csv is complete")
    a = p.parse_args()
    ekf.tuning.OBJECTIVE["nis_weight"] = runner.NIS_WEIGHT[a.scenario]
    ekf.filter.OPTIONS["plausibility"] = runner.PLAUSIBILITY[a.scenario]
    ekf.filter.OPTIONS["max_speed_ms"] = runner.MAX_SPEED[a.scenario]
    main(a.datasets or runner.SCENARIOS[a.scenario], a.root or str(runner.results_root(a.scenario)),
         workers=a.workers, force=a.force)
