"""Horizontal RMSE split by GPS availability, for the baseline and every tuned run of the benchmark.

Re-runs the EKF on the CPU with each saved theta (results/<scenario>/<dataset>/<optimizer>/runs.csv) and
scores the error at each ground-truth time in four groups:

    whole   the whole drive (equals rmse_h of runs.csv)
    avail   GPS available: the last fix is at most 1.5 median fix intervals old
    gap     GPS outage: the rest
    clean   GPS available and outside the dataset's degraded sections (equals avail when it has none)

Raw GPS (last fix held) is scored the same way. No GPU search is repeated.

    python analysis/split_rmse.py --datasets ppc/nagoya_run1 urbannav/odaiba cardiffnav/seq04
    python analysis/split_rmse.py                      # all eight datasets of the benchmark
"""
import argparse
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ekf                                                    # noqa: E402
from ekf.tuning import gps_hold, position_errors, rmse, section_mask     # noqa: E402

BENCHMARK = ["inavwhu/playground00_outages_s0", "inavwhu/street00_outages_s0", "rig/carA", "rig/carB",
             "rig/carC", "ppc/nagoya_run1", "urbannav/odaiba", "cardiffnav/seq04"]
METHODS = ["baseline", "GA", "PSO", "DE", "GWO", "BO"]
GROUPS = ["whole", "avail", "gap", "clean"]
_data = {}


def masks(data):
    t, tg = data["t_true"], data["t_gps"]
    i = np.searchsorted(tg, t, side="right") - 1
    since = np.where(i >= 0, t - tg[np.clip(i, 0, None)], np.inf)
    avail = since <= 1.5 * np.median(np.diff(tg))
    clean = avail & ~section_mask(t, data.get("gps_sections", []))
    return {"whole": np.ones_like(avail), "avail": avail, "gap": ~avail, "clean": clean}


def split(err, m):
    return {g: rmse(err[m[g]]) if m[g].any() else np.nan for g in GROUPS}


def score(job):
    dataset, method, seed, theta = job
    data = _data.setdefault(dataset, ekf.load_data(dataset))
    r = ekf.evaluate(data, np.asarray(theta, float))
    if not r["ok"]:
        return {"dataset": dataset, "method": method, "seed": seed, **{g: np.nan for g in GROUPS}}
    err = position_errors(data["t_imu"][:len(r["x_log"])], r["x_log"], data["t_true"], data["p_true"])
    return {"dataset": dataset, "method": method, "seed": seed,
            **split(np.hypot(err[:, 0], err[:, 1]), masks(data))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=BENCHMARK)
    ap.add_argument("--root", default="results/benchmark", help="results folder holding the runs.csv files")
    ap.add_argument("--out", default="results/benchmark/summary", help="where split_rmse.csv/.md are written")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()

    rows, jobs = [], []
    for ds in a.datasets:
        data = ekf.load_data(ds)                       # processes raw_data/ first if needed
        m = masks(data)
        p = gps_hold(data, data["t_true"])
        g = np.hypot(p[:, 0] - data["p_true"][:, 0], p[:, 1] - data["p_true"][:, 1])
        rows.append({"dataset": ds, "method": "raw GPS (hold)", "seed": 0, **split(g, m)})
        print(f"{ds}: GPS available {m['avail'].mean():.1%} of the drive", flush=True)
        for meth in METHODS:
            f = Path(a.root) / ds / meth / "runs.csv"
            if not f.exists():
                print(f"  missing {f}, skipped", flush=True)
                continue
            for _, r in pd.read_csv(f).iterrows():
                jobs.append((ds, meth, int(r["seed"]), [r[n] for n in ekf.THETA_NAMES]))

    print(f"{len(jobs)} filter runs on {a.workers} CPU workers", flush=True)
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(score, jobs), 1):
            rows.append(r)
            if i % 10 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}", flush=True)

    df = pd.DataFrame(rows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = "" if a.datasets == BENCHMARK else "_" + "_".join(d.split("/")[0] for d in a.datasets)
    df.to_csv(out / f"split_rmse_runs{tag}.csv", index=False)

    order = {m: i for i, m in enumerate(["raw GPS (hold)", *METHODS])}
    s = df.groupby(["dataset", "method"])[GROUPS].agg(["mean", "std"])
    s = s.reindex(sorted(s.index, key=lambda k: (a.datasets.index(k[0]), order[k[1]])))
    cell = lambda mu, sd: "–" if np.isnan(mu) else (f"{mu:.2f}" if np.isnan(sd) or sd == 0 else f"{mu:.2f} ± {sd:.2f}")
    lines = ["Horizontal RMSE (m), mean ± std over seeds. avail: last GPS fix at most 1.5 fix intervals old; "
             "gap: the rest; clean: avail outside degraded sections.", "",
             "| Dataset | Method | Whole drive | GPS available | Clean | GPS outage |",
             "|---|---|---:|---:|---:|---:|"]
    for (ds, meth), r in s.iterrows():
        lines.append(f"| {ds} | {meth} | " + " | ".join(
            cell(r[(g, 'mean')], r[(g, 'std')]) for g in ["whole", "avail", "clean", "gap"]) + " |")
    (out / f"split_rmse{tag}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nwritten: {out / f'split_rmse{tag}.md'}, {out / f'split_rmse_runs{tag}.csv'}")


if __name__ == "__main__":
    main()
