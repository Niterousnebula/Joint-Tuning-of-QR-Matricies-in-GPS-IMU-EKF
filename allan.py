"""Allan variance of every dataset's IMU, from its static stretches, against the noise the optimizers tuned.

    python allan.py                     # main.ALLAN_DATASETS into results/allan/
    python allan.py --datasets rig/carA
    python allan.py --check             # self-check on synthetic white noise
    python allan.py --score             # the Allan-variance EKF on the benchmark drives (after the line above)

The EKF's process noise Q starts from white-noise densities q_acc and q_gyro (THETA0: the variance of the
first 10 s at rest x the sample interval, ekf.data.dataset_theta0), and the optimizers then tune them.
The Allan deviation sigma(tau) of a sensor at rest separates its noise by time scale: white noise falls as
1/sqrt(tau), so its density N is sigma at tau = 1 s (and q = N^2, the unit of THETA: (m/s^2)^2 s for the
accelerometer, (rad/s)^2 s for the gyro); bias instability is where sigma stops falling (B = min sigma /
0.664). The bias random walks (log_q_ba, log_q_bg) need a rising +1/2 slope, hours of static data: none of
the datasets has that, so they are not estimated.

Static stretches: ground-truth speed below STATIC_SPEED_MS, and the IMU agreeing: the 1 s mean of the gyro
within GYRO_STILL of its median at rest, and the magnitude of the 1 s mean specific force within ACCEL_STILL of
its median at rest (not of 9.81: our rig's accelerometer reads 9.52 m/s^2 at rest); EDGE_S trimmed off each end,
at least MIN_STATIC_S left, no IMU gap inside, inside the truth's time span. The IMU tests use 1 s means so that they do not select
quiet noise. All stretches of a dataset are pooled (overlapping Allan variance, the sums of every stretch
together); the longest one limits the largest tau.

Writes results/allan/allan.csv and allan.md (per dataset and sensor: static time, N, log10 N^2 next to
THETA0 and the tuned values, the slope at 1 s, bias instability), allan_curves.csv and allan.png.
Tuned values: the median (and range) over every optimizer and seed of the dataset or its tuning copy
(<id>_outages_s0), from the first scenario of main.SCENARIOS whose results/<scenario>/ has current
(ekf.BENCHMARK_VERSION) runs of it; scenarios are not pooled.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import ekf

STATIC_SPEED_MS = 0.1
GYRO_STILL = 0.05          # rad/s
ACCEL_STILL = 0.2          # m/s^2
EDGE_S = 1.0
MIN_STATIC_S = 5.0
SENSORS = {"accel": ("accel", 0), "gyro": ("gyro", 1)}       # data key, THETA index (log_q_acc, log_q_gyro)
OUT = Path("results") / "allan"
# CardiffNav's own Allan analysis of its MicroStrain 3DM-GX5 (imu_utils output in the dataset,
# raw_data/cardiffnav/seq04/gx5_imu_param.yaml, avg-axis acc_n, gyr_n, acc_w, gyr_w): seq04 never stands still.
PUBLISHED = {"cardiffnav/seq04": {"log_q_acc": 2 * np.log10(4.2875191305e-3), "log_q_gyro": 2 * np.log10(1.4832481665e-3),
                                  "log_q_ba": 2 * np.log10(2.0318567421e-5), "log_q_bg": 2 * np.log10(3.4674482637e-5)}}


def static_stretches(data, gt):
    """[(start, stop)] IMU index ranges at rest (see the module docstring) and the sample interval."""
    t, acc, gyr = data["t_imu"], data["accel"], data["gyro"]
    dt = float(np.median(np.diff(t)))
    v = gt[["ve", "vn"]].to_numpy()
    if not np.isfinite(v).all():
        v = np.gradient(gt[["e", "n"]].to_numpy(), gt["t"].to_numpy(), axis=0)
    still = (np.interp(t, gt["t"], np.hypot(v[:, 0], v[:, 1])) < STATIC_SPEED_MS) \
        & (t >= gt["t"].iloc[0]) & (t <= gt["t"].iloc[-1])                  # no truth, no test
    if not still.any():
        return [], dt
    w = max(1, int(round(1.0 / dt)))
    gyr_1s, acc_1s = (pd.DataFrame(x).rolling(w, center=True, min_periods=1).mean().to_numpy() for x in (gyr, acc))
    f_1s = np.linalg.norm(acc_1s, axis=1)
    still &= (np.linalg.norm(gyr_1s - np.median(gyr[still], axis=0), axis=1) < GYRO_STILL) \
        & (np.abs(f_1s - np.median(f_1s[still])) < ACCEL_STILL)
    still[1:] &= np.diff(t) < 1.5 * dt                      # a gap ends a stretch
    edges = np.flatnonzero(np.diff(np.r_[0, still.astype(np.int8), 0]))
    trim = int(round(EDGE_S / dt))
    return [(a + trim, b - trim) for a, b in zip(edges[::2], edges[1::2])
            if (b - a - 2 * trim) * dt >= MIN_STATIC_S], dt


def allan_variance(segments, dt, ms):
    """Overlapping Allan variance (n_tau x 3) of rate samples, pooled over segments, for clusters of ms
    samples (tau = ms * dt). NaN where no segment holds 2 clusters."""
    num, cnt = np.zeros((len(ms), 3)), np.zeros(len(ms))
    for x in segments:
        theta = np.vstack([np.zeros(3), np.cumsum(x, axis=0)]) * dt
        for i, m in enumerate(ms):
            if len(theta) > 2 * m:
                d = theta[2 * m:] - 2 * theta[m:-m] + theta[:-2 * m]
                num[i] += (d ** 2).sum(axis=0)
                cnt[i] += len(d)
    tau = np.asarray(ms) * dt
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / (2 * tau[:, None] ** 2 * cnt[:, None])


def tuned(dataset, roots):
    """log_q_acc and log_q_gyro of every optimizer run on the dataset (or its tuning copy <id>_outages_s0), from
    the first results root that has current runs of it (a dataset tuned in two scenarios is not pooled), or None."""
    from make_noisy_gps import sections_id
    from plot_response import OPTIMIZERS
    for root in roots:
        rows = []
        for ds in (dataset, sections_id(dataset)):
            for name in OPTIMIZERS:
                path = Path(root) / ds / name / "runs.csv"
                r = pd.read_csv(path) if path.is_file() else pd.DataFrame()
                if "benchmark_version" in r:
                    rows.append(r[r["benchmark_version"] == ekf.BENCHMARK_VERSION][list(ekf.THETA_NAMES[:2])])
        rows = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
        if len(rows):
            return rows
    return None


def analyse(dataset, roots=()):
    """Rows of the table (one per sensor) and the curves (tau, adev per sensor) for one dataset."""
    data = ekf.load_data(dataset)
    gt = pd.read_csv(ekf.PROCESSED_DIR / dataset / "gt.csv")
    spans, dt = static_stretches(data, gt)
    longest = max((b - a for a, b in spans), default=0)
    m1 = int(round(1.0 / dt))
    ms = np.unique(np.r_[np.round(np.logspace(0, np.log10(max(longest / 3, 1)), 40)), m1]).astype(int)
    tau = ms * dt
    runs = tuned(dataset, roots)
    rows, curves = [], {"tau_s": tau}
    for sensor, (key, k) in SENSORS.items():
        adev = np.sqrt(np.nanmean(allan_variance([data[key][a:b] for a, b in spans], dt, ms), axis=1)) \
            if spans else np.full(len(ms), np.nan)
        curves[sensor] = adev
        i1 = int(np.flatnonzero(ms == m1)[0])
        lo, hi = max(i1 - 3, 0), min(i1 + 3, len(ms) - 1)
        ok = np.isfinite(adev)
        imin = int(np.nanargmin(adev)) if ok.any() else -1
        # sigma clearly rises again (10 %) before the largest tau: a minimum, not the end of the data
        interior = ok.any() and imin < np.flatnonzero(ok)[-1] - 2 and adev[ok][-1] > 1.1 * adev[imin]
        rows.append({
            "dataset": dataset, "sensor": sensor, "static_s": sum(b - a for a, b in spans) * dt,
            "stretches": len(spans), "longest_s": longest * dt, "max_tau_s": float(tau[ok][-1]) if ok.any() else np.nan,
            "N": float(adev[i1]),                                  # sigma(1 s) * sqrt(1 s)
            "log10_q_allan": float(np.log10(adev[i1] ** 2)),
            "log10_q_theta0": float(data["theta0"][k]),
            "log10_q_tuned_median": float(runs.iloc[:, k].median()) if runs is not None else np.nan,
            "log10_q_tuned_min": float(runs.iloc[:, k].min()) if runs is not None else np.nan,
            "log10_q_tuned_max": float(runs.iloc[:, k].max()) if runs is not None else np.nan,
            "tuned_runs": 0 if runs is None else len(runs),
            "slope_at_1s": float(np.polyfit(np.log10(tau[lo:hi + 1]), np.log10(adev[lo:hi + 1]), 1)[0])
            if np.isfinite(adev[lo:hi + 1]).all() else np.nan,
            "bias_instability": float(adev[imin] / 0.664) if interior else np.nan,
            "bias_instability_tau_s": float(tau[imin]) if interior else np.nan,
        })
    return rows, pd.DataFrame(curves).assign(dataset=dataset)


def allan_q(table):
    """{dataset: {THETA name: log10 q}} for the Allan-variance EKF (main.py): the white noise of the drive's own
    static stretches; for a drive with none, its IMU's published values (PUBLISHED), else the mean of the other
    drives of the same source (the same IMU), else nothing."""
    own = {ds: {"log_q_acc": r.loc["accel", "log10_q_allan"], "log_q_gyro": r.loc["gyro", "log10_q_allan"]}
           for ds, r in ((ds, r.set_index("sensor")) for ds, r in table.groupby("dataset", sort=False))
           if r["stretches"].iloc[0]}
    q = {}
    for ds in table["dataset"].unique():
        same = [v for d, v in own.items() if d.split("/")[0] == ds.split("/")[0] and d != ds]
        q[ds] = own.get(ds) or PUBLISHED.get(ds) or (
            {k: float(np.mean([v[k] for v in same])) for k in same[0]} if same else None)
    return {ds: v for ds, v in q.items() if v}


def theta(dataset, data, q):
    """THETA0 of the dataset with the Allan-variance values of its source in place (q from allan_q), or None."""
    values = q.get(dataset.split("_outages_s")[0])
    if not values:
        return None
    out = data["theta0"].copy()
    for name, v in values.items():
        out[ekf.THETA_NAMES.index(name)] = v
    return out


def q_of(out):
    """allan_q of the allan.csv in out (main.py: results/allan/), or {} if there is none."""
    path = Path(out) / "allan.csv"
    return allan_q(pd.read_csv(path)) if path.is_file() else {}


def markdown(table):
    unit = {"accel": "m/s/sqrt(s)", "gyro": "rad/sqrt(s)"}
    lines = ["| dataset | sensor | static s (stretches, longest) | N (tau = 1 s) | slope at 1 s | log10 q: Allan | "
             "THETA0 | tuned median [min, max] (runs) | bias instability (tau) |",
             "|---|---|---|---:|---:|---:|---:|---|---|"]
    for r in table.itertuples():
        if not r.stretches:
            lines.append(f"| {r.dataset} | {r.sensor} | no static stretch of {MIN_STATIC_S:g} s | | | | "
                         f"{r.log10_q_theta0:.2f} | | |")
            continue
        tuned_txt = (f"{r.log10_q_tuned_median:.2f} [{r.log10_q_tuned_min:.2f}, {r.log10_q_tuned_max:.2f}] ({r.tuned_runs})"
                     if r.tuned_runs else "not tuned yet")
        bias = (f"{r.bias_instability:.2e} ({r.bias_instability_tau_s:.1f} s)" if np.isfinite(r.bias_instability)
                else f"not reached by {r.max_tau_s:.0f} s")
        lines.append(f"| {r.dataset} | {r.sensor} | {r.static_s:.0f} ({r.stretches}, {r.longest_s:.0f}) | "
                     f"{r.N:.2e} {unit[r.sensor]} | {r.slope_at_1s:+.2f} | {r.log10_q_allan:.2f} | "
                     f"{r.log10_q_theta0:.2f} | {tuned_txt} | {bias} |")
    q = allan_q(table)
    used = [f"- {ds}: " + ", ".join(f"{k} {v:.2f}" for k, v in q[ds].items())
            + ("" if (table[table.dataset == ds]["stretches"] > 0).all() else
               " (published values)" if ds in PUBLISHED else " (mean of the other drives of this IMU)")
            for ds in table["dataset"].unique() if ds in q]
    return ("Allan variance of the IMU at rest (allan.py). White noise has slope -0.50; log10 q is the white-noise "
            "density in THETA's units ((m/s^2)^2 s, (rad/s)^2 s).\n\n" + "\n".join(lines) + "\n\n"
            "The Allan-variance EKF of main.py: THETA0 of the dataset with these values in place:\n\n"
            + "\n".join(used) + "\n")


def figure(curves, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, sensor, unit in zip(axes, SENSORS, ("m/s^2", "rad/s")):
        for ds, c in curves.groupby("dataset", sort=False):
            ax.loglog(c["tau_s"], c[sensor], marker=".", ms=3, label=ds)
        ax.set(xlabel="tau (s)", ylabel=f"Allan deviation ({unit})", title=f"{sensor}, at rest")
        ax.grid(True, which="both", alpha=0.3)
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(datasets, roots=(), out=OUT):
    """roots: the results folders to take tuned values from, in order of preference (main.py: every scenario's)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    import data_pipeline
    raw = {c.id for c in data_pipeline.discover()}
    missing = [ds for ds in datasets if ds not in raw and not (ekf.PROCESSED_DIR / ds / "meta.json").is_file()]
    if missing:
        print(f"  allan: skipping {', '.join(missing)} (not in raw_data/ or processed_data/ on this machine)")
    rows, curves = [], []
    for ds in [d for d in datasets if d not in missing]:
        r, c = analyse(ds, roots)
        rows += r
        curves.append(c)
        print(f"  allan {ds}: {r[0]['static_s']:.0f} s at rest in {r[0]['stretches']} stretches; "
              f"log10 q_acc {r[0]['log10_q_allan']:.2f} (THETA0 {r[0]['log10_q_theta0']:.2f}), "
              f"log10 q_gyro {r[1]['log10_q_allan']:.2f} (THETA0 {r[1]['log10_q_theta0']:.2f})", flush=True)
    table, curves = pd.DataFrame(rows), pd.concat(curves, ignore_index=True)
    table.to_csv(out / "allan.csv", index=False)
    curves.to_csv(out / "allan_curves.csv", index=False)
    (out / "allan.md").write_text(markdown(table), encoding="utf-8")
    figure(curves, out / "allan.png")
    print(f"  wrote {out / 'allan.md'}")
    return table


SCORE_DATASETS = ["inavwhu/playground00_outages_s0", "inavwhu/street00_outages_s0", "rig/carA", "rig/carB",
                  "rig/carC", "ppc/nagoya_run1", "urbannav/odaiba", "cardiffnav/seq04"]
OPTIMIZERS = ["GA", "PSO", "DE", "GWO", "BO"]


def score(datasets=SCORE_DATASETS, out=OUT, root=Path("results") / "benchmark"):
    """The Allan-variance EKF on each benchmark drive, next to the baseline and the tuned runs.

    THETA0 of the drive with the Allan-variance q in place (allan_q of out/allan.csv: the drive's own static
    stretches, its IMU's published values, or the mean of the other drives of the same IMU), scored by the same
    CPU filter and objective as the benchmark. Writes out/allan_ekf.csv and allan_ekf.md.
    """
    out = Path(out)
    q = q_of(out)
    if not q:
        raise SystemExit(f"no {out / 'allan.csv'}: run `python allan.py` first")
    rows = []
    for ds in datasets:
        data = ekf.load_data(ds)
        th = theta(ds, data, q)
        if th is None:
            print(f"  allan score {ds}: no Allan-variance values, skipped")
            continue
        r = ekf.evaluate(data, th)
        base = pd.read_csv(root / ds / "baseline" / "runs.csv").iloc[0]
        tuned = [pd.read_csv(root / ds / o / "runs.csv") for o in OPTIMIZERS if (root / ds / o / "runs.csv").is_file()]
        means = [t["rmse_h"].mean() for t in tuned]
        rows.append({"dataset": ds, "fitness": float(r["fitness"]), "rmse_h": float(r["rmse_h"]),
                     "mean_nis": float(r["mean_nis"]), "nis_dof": ekf.filter.nis_dof(data),
                     **{f"allan_{k}": float(th[ekf.THETA_NAMES.index(k)]) for k in q[ds.split("_outages_s")[0]]},
                     "baseline_fitness": base["fitness"], "baseline_rmse_h": base["rmse_h"],
                     "tuned_rmse_h_min": min(means) if means else np.nan,
                     "tuned_rmse_h_max": max(means) if means else np.nan})
        print(f"  allan score {ds}: J {r['fitness']:.2f}, RMSE_h {r['rmse_h']:.2f} m, NIS {r['mean_nis']:.2f} "
              f"(baseline J {base['fitness']:.2f}, RMSE_h {base['rmse_h']:.2f} m)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "allan_ekf.csv", index=False)
    lines = ["The Allan-variance EKF (THETA0 with the IMU white noise measured at rest, allan.py --score) against the "
             "baseline THETA0 and the tuned runs (range of the five optimizers' mean RMSE_h over ten seeds).", "",
             "| dataset | Allan J | Allan RMSE_h (m) | Allan NIS (dof) | baseline J | baseline RMSE_h (m) | tuned RMSE_h (m) |",
             "|---|---:|---:|---:|---:|---:|---|"]
    for _, r in df.iterrows():
        lines.append(f"| {r['dataset']} | {r['fitness']:.2f} | {r['rmse_h']:.2f} | {r['mean_nis']:.2f} ({r['nis_dof']}) | "
                     f"{r['baseline_fitness']:.2f} | {r['baseline_rmse_h']:.2f} | "
                     f"{r['tuned_rmse_h_min']:.2f}–{r['tuned_rmse_h_max']:.2f} |")
    (out / "allan_ekf.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return df


def check():
    """White noise of density N gives sigma(tau) = N / sqrt(tau), across two pooled segments."""
    rng, dt, n = np.random.default_rng(0), 0.01, 0.003
    segs = [n / np.sqrt(dt) * rng.standard_normal((k, 3)) for k in (20000, 7000)]
    ms = np.array([1, 10, 100, 1000])
    adev = np.sqrt(allan_variance(segs, dt, ms).mean(axis=1))
    assert np.allclose(adev * np.sqrt(ms * dt), n, rtol=0.1), adev * np.sqrt(ms * dt)
    print("allan check passed:", np.round(adev * np.sqrt(ms * dt) / n, 3))


if __name__ == "__main__":
    import main as runner
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--datasets", nargs="+", default=runner.ALLAN_DATASETS)
    p.add_argument("--out", default=str(OUT))
    p.add_argument("--check", action="store_true")
    p.add_argument("--score", action="store_true", help="score the Allan-variance EKF on the benchmark drives")
    a = p.parse_args()
    if a.check:
        check()
    elif a.score:
        score(out=a.out)
    else:
        main(a.datasets, runner.ALLAN_ROOTS, a.out)
