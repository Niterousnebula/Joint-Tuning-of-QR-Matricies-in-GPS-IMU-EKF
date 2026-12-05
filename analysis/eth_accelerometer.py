"""Issue 10: does ETH's low specific force (about 9.0-9.3 m/s^2 instead of 9.81) explain its outage drift?

    python analysis/eth_accelerometer.py            # from the repository root, needs the GPU

Three measurements, printed:
  1. The specific force: at the start, over the whole flight, and by motion phase (ground-truth labels).
  2. The same 200 candidates (THETA0 and 199 uniform in the current search box), and THETA0 itself, scored
     with the raw accelerometer and with it scaled by g / |whole-flight mean specific force| (a one-number
     scale-factor correction), on eth_outages_s0. If the scale error drove the drift, the scaled data would
     give a clearly lower best score and baseline error.
  3. The drift the accelerometer's white noise alone predicts over the 82 s outage, for a double integration:
     sigma_p = sigma_a sqrt(dt) T^1.5 / sqrt(3) per axis (1 sigma).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ekf                                    # noqa: E402
from ekf.gpu import GpuEvaluator              # noqa: E402

DATASET = "eth_outages_s0"
N_RANDOM = 199


def main():
    ekf.filter.OPTIONS["plausibility"] = True
    data = ekf.load_data(DATASET)
    a, t = data["accel"], data["t_imu"]
    norm = np.linalg.norm(a, axis=1)

    print("1. Specific force (m/s^2; g = 9.807)")
    for lo, hi in ((0, 1), (0, 10)):
        m = (t >= t[0] + lo) & (t < t[0] + hi)
        print(f"   first {hi:>2} s: |mean f| {np.linalg.norm(a[m].mean(0)):.3f}, mean |f| {norm[m].mean():.3f}")
    print(f"   whole flight: |mean f| {np.linalg.norm(a.mean(0)):.3f}, mean |f| {norm.mean():.3f} "
          f"(vibration inflates the mean of |f|; the mean vector is what a scale error shows in)")
    for label in ("hover", "cruise", "turn"):
        sel = data["motion"] == label
        idx = np.searchsorted(t, data["t_true"][sel])
        idx = idx[idx < len(t)]
        print(f"   {label:<6} ({sel.sum():>4} truth samples): |mean f| {np.linalg.norm(a[idx].mean(0)):.3f}")

    scale = ekf.filter.GRAVITY / np.linalg.norm(a.mean(axis=0))
    rng = np.random.default_rng(0)
    cands = np.vstack([data["theta0"], rng.uniform(ekf.LOWER, ekf.UPPER, (N_RANDOM, len(ekf.THETA_NAMES)))])
    print(f"\n2. Raw accelerometer against accelerometer x {scale:.4f}: THETA0 and {N_RANDOM} random candidates "
          f"in THETA0 +- {ekf.tuning.HALF_WIDTH.tolist()}")
    for name, d in (("raw", data), ("scaled", {**data, "accel": a * scale})):
        o = GpuEvaluator(d).evaluate(cands)
        f, r, nis = o["fitness"], o["rmse_h"], o["mean_nis"]
        i = int(np.argmin(f))
        ok = o["ok"]
        print(f"   {name:<6}: THETA0 RMSE_h {r[0]:7.1f} m | best score {f[i]:7.1f} (RMSE_h {r[i]:6.1f} m, NIS {nis[i]:.2f}) | "
              f"median RMSE_h of the working candidates {np.median(r[ok]):7.1f} m | failed {int((~ok).sum())}")

    sec = [s for s in data["gps_sections"] if s["kind"] == "outage"][0]
    T, dt = sec["t_end_s"] - sec["t_start_s"], float(np.median(np.diff(t)))
    sa = a[t < t[0] + 5.0].std(axis=0).mean()
    print(f"\n3. Accelerometer noise over the first 5 s: {sa:.2f} m/s^2 per axis at {1 / dt:.0f} Hz. Over the "
          f"{T:.0f} s outage its double integral alone drifts {sa * np.sqrt(dt) * T ** 1.5 / np.sqrt(3):.0f} m "
          f"(1 sigma, per axis).")


if __name__ == "__main__":
    main()
