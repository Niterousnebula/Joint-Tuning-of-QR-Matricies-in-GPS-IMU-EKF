"""How the filters behave by GPS quality on the city drives, which have no added degraded sections.

    python analysis/gps_quality.py                                   # the three city drives of the benchmark
    python analysis/gps_quality.py --datasets ppc/nagoya_run1

Re-runs the EKF on the CPU with each saved theta (baseline + 5 optimizers x 10 seeds, as split_rmse.py) and
reports two things:

1. Consistency by reported accuracy. The GPS updates are split at the median of RTKLIB's reported horizontal
   sigma, sqrt(std_e^2 + std_n^2), over the drive's fixes: the mean NIS of the updates with low and with high
   reported sigma, next to the fixes' own horizontal RMS error against the truth in each half. This is the city
   counterpart of the NIS inside and outside the added degraded sections of iNav-WHU.
2. Recovery after a gap. The epochs with GPS available (last fix at most 1.5 fix intervals old) are split into
   those within RECOVER_S seconds after the end of a gap of at least MIN_GAP_S seconds, and the rest: the
   horizontal RMSE in each, for held GPS, the baseline and the tuned runs.

Writes results/benchmark/summary/gps_quality.md and gps_quality_runs.csv.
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
from ekf.tuning import gps_hold, position_errors, rmse                   # noqa: E402

CITY = ["ppc/nagoya_run1", "urbannav/odaiba", "cardiffnav/seq04"]
METHODS = ["baseline", "GA", "PSO", "DE", "GWO", "BO"]
MIN_GAP_S = 10.0          # a gap this long or longer counts as an outage to recover from
RECOVER_S = 30.0          # available epochs this soon after such a gap count as "after a gap"
_data = {}


def sigma_h(dataset):
    """RTKLIB's reported horizontal sigma of every fix, in the order of data['t_gps']."""
    g = pd.read_csv(ekf.PROCESSED_DIR / dataset / "gps.csv")
    return g["t"].to_numpy(), np.hypot(g["std_e"].to_numpy(), g["std_n"].to_numpy())


def epoch_groups(data):
    """Masks over the ground-truth epochs: available just after a long gap, and available otherwise."""
    t, tg = data["t_true"], data["t_gps"]
    i = np.searchsorted(tg, t, side="right") - 1
    since = np.where(i >= 0, t - tg[np.clip(i, 0, None)], np.inf)
    avail = since <= 1.5 * np.median(np.diff(tg))
    dt = np.diff(tg)
    ends = tg[1:][dt >= MIN_GAP_S]                       # the first fix after each long gap
    after = np.zeros(len(t), bool)
    for e in ends:
        after |= (t >= e) & (t < e + RECOVER_S)
    return {"after_gap": avail & after, "steady": avail & ~after}


def score(job):
    dataset, method, seed, theta = job
    data = _data.setdefault(dataset, ekf.load_data(dataset))
    r = ekf.evaluate(data, np.asarray(theta, float))
    row = {"dataset": dataset, "method": method, "seed": seed}
    if not r["ok"]:
        return row
    err = position_errors(data["t_imu"][:len(r["x_log"])], r["x_log"], data["t_true"], data["p_true"])
    err = np.hypot(err[:, 0], err[:, 1])
    for g, m in epoch_groups(data).items():
        row[f"rmse_{g}"] = rmse(err[m]) if m.any() else np.nan
    t_fix, sig = sigma_h(dataset)
    inn = r["innovation_log"]
    k = np.searchsorted(t_fix, inn[:, 0] - 1e-6)
    k = np.clip(k, 0, len(t_fix) - 1)
    matched = np.abs(t_fix[k] - inn[:, 0]) < 1e-3
    low = sig[k] <= np.median(sig)
    for name, m in (("nis_low_sigma", matched & low), ("nis_high_sigma", matched & ~low)):
        row[name] = float(inn[m, -1].mean()) if m.any() else np.nan
    row["updates_matched"] = int(matched.sum())
    return row


def fix_errors_by_sigma(data, dataset):
    """Horizontal RMS error of the fixes against the truth, and the mean reported sigma, in each half."""
    t_fix, sig = sigma_h(dataset)
    p = data["p_gps"]
    e = np.interp(data["t_gps"], data["t_true"], data["p_true"][:, 0]) - p[:, 0]
    n = np.interp(data["t_gps"], data["t_true"], data["p_true"][:, 1]) - p[:, 1]
    inside = (data["t_gps"] >= data["t_true"][0]) & (data["t_gps"] <= data["t_true"][-1])
    err = np.hypot(e, n)
    low = sig <= np.median(sig)
    out = {}
    for name, m in (("low", low & inside), ("high", ~low & inside)):
        out[f"fix_rms_{name}_sigma"] = rmse(err[m])
        out[f"mean_sigma_{name}"] = float(sig[m].mean())
    out["median_sigma"] = float(np.median(sig))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=CITY)
    ap.add_argument("--root", default="results/benchmark")
    ap.add_argument("--out", default="results/benchmark/summary")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()

    rows, jobs, fixes = [], [], {}
    for ds in a.datasets:
        data = ekf.load_data(ds)
        fixes[ds] = fix_errors_by_sigma(data, ds)
        p = gps_hold(data, data["t_true"])
        g = np.hypot(p[:, 0] - data["p_true"][:, 0], p[:, 1] - data["p_true"][:, 1])
        rows.append({"dataset": ds, "method": "raw GPS (hold)", "seed": 0,
                     **{f"rmse_{k}": rmse(g[m]) for k, m in epoch_groups(data).items()}})
        for meth in METHODS:
            f = Path(a.root) / ds / meth / "runs.csv"
            if f.exists():
                for _, r in pd.read_csv(f).iterrows():
                    jobs.append((ds, meth, int(r["seed"]), [r[n] for n in ekf.THETA_NAMES]))
    print(f"{len(jobs)} filter runs on {a.workers} CPU workers", flush=True)
    with Pool(a.workers) as pool:
        rows += list(pool.imap_unordered(score, jobs))

    df = pd.DataFrame(rows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "gps_quality_runs.csv", index=False)

    cols = ["rmse_after_gap", "rmse_steady", "nis_low_sigma", "nis_high_sigma"]
    s = df.groupby(["dataset", "method"])[cols].mean()
    order = {m: i for i, m in enumerate(["raw GPS (hold)", *METHODS])}
    s = s.reindex(sorted(s.index, key=lambda k: (a.datasets.index(k[0]), order[k[1]])))
    lines = [f"GPS quality on the city drives (gps_quality.py). RMSE_h (m) with GPS available, within {RECOVER_S:g} s "
             f"after a gap of at least {MIN_GAP_S:g} s and otherwise; mean NIS of the updates whose RTKLIB-reported "
             "horizontal sigma is below and above the drive's median. Mean over seeds.", ""]
    for ds in a.datasets:
        f = fixes[ds]
        lines.append(f"- {ds}: median reported sigma {f['median_sigma']:.2f} m; fixes below it: mean sigma "
                     f"{f['mean_sigma_low']:.2f} m, RMS error {f['fix_rms_low_sigma']:.2f} m; above it: mean sigma "
                     f"{f['mean_sigma_high']:.2f} m, RMS error {f['fix_rms_high_sigma']:.2f} m")
    lines += ["", "| Dataset | Method | RMSE after gap | RMSE steady | NIS, low sigma | NIS, high sigma |",
              "|---|---|---:|---:|---:|---:|"]
    fmt = lambda v: "–" if pd.isna(v) else f"{v:.2f}"
    for (ds, meth), r in s.iterrows():
        lines.append(f"| {ds} | {meth} | " + " | ".join(fmt(r[c]) for c in cols) + " |")
    (out / "gps_quality.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
