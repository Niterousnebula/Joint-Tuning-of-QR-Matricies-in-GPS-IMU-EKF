"""Bayesian Optimization (BO) for whole-flight joint GPS-IMU EKF Q/R tuning.

A Gaussian-process surrogate of the optimizer score is fitted to every candidate scored so far, and
the next batch is the set of candidates with the highest expected improvement under that surrogate
(batch selection by the Kriging believer). The math is in docs/BAYESIAN_OPTIMIZATION.md.

Run from the repository root, e.g.:
    python -m optimizers.BO --dataset eth_outages_s0
    python -m optimizers.BO --max-evals 40 --population-size 8 --seeds 0 --out results/BO_smoke
    python -m optimizers.BO --backend cpu        # filterpy reference instead of the GPU batch

Only BO.py and BO_config.py are optimizer-specific. The shared EKF, bounds, budget and fitness
are imported from `ekf` and are not modified. The GP is written here with numpy and scipy only.
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.optimize import minimize
from scipy.special import erfcx
from scipy.stats import norm, qmc

import ekf
from optimizers import BO_config as cfg

SQRT5 = np.sqrt(5.0)


# ---------------------------------------------------------------------------
# Gaussian process: Matern-5/2 ARD kernel, constant (zero after standardising) mean, Gaussian noise
# ---------------------------------------------------------------------------
def matern52(A, B, ell, sf2):
    """k(a, b) = sf2 (1 + sqrt5 r + 5/3 r^2) exp(-sqrt5 r), r = |(a - b) / ell|. A: n x d, B: m x d."""
    diff = (A[:, None, :] - B[None, :, :]) / ell
    r = np.sqrt(np.maximum(np.sum(diff * diff, axis=-1), 0.0))
    return sf2 * (1.0 + SQRT5 * r + (5.0 / 3.0) * r * r) * np.exp(-SQRT5 * r)


class GaussianProcess:
    """GP regression on inputs in [0, 1]^d and standardised targets.

    Hyperparameters p = [log ell_1..d, log sf2, log sn2] maximise the log marginal likelihood
        log p(y | X, p) = -1/2 y' K^-1 y - 1/2 log|K| - n/2 log 2 pi,   K = K_f + sn2 I,
    with its analytic gradient d/dp_i = 1/2 tr((alpha alpha' - K^-1) dK/dp_i), alpha = K^-1 y.
    """

    def __init__(self, X, y, rng, warm=None, restarts=cfg.GP_RESTARTS):
        self.X = np.asarray(X, float)
        self.y_mean, self.y_std = float(np.mean(y)), float(np.std(y)) or 1.0
        self.y = (np.asarray(y, float) - self.y_mean) / self.y_std
        n, d = self.X.shape
        self.d = d
        # pairwise squared differences per dimension, reused by every likelihood evaluation
        self._D2 = (self.X[:, None, :] - self.X[None, :, :]) ** 2            # n x n x d
        lo = np.r_[np.full(d, np.log(cfg.LENGTH_SCALE_BOUNDS[0])), np.log(cfg.SIGNAL_VAR_BOUNDS[0]),
                   np.log(cfg.NOISE_VAR_BOUNDS[0])]
        hi = np.r_[np.full(d, np.log(cfg.LENGTH_SCALE_BOUNDS[1])), np.log(cfg.SIGNAL_VAR_BOUNDS[1]),
                   np.log(cfg.NOISE_VAR_BOUNDS[1])]
        starts = [np.r_[np.full(d, np.log(0.3)), 0.0, np.log(1e-2)]]
        if warm is not None:
            starts.insert(0, np.clip(warm, lo, hi))
        starts += [rng.uniform(lo, hi) for _ in range(restarts)]
        best = None
        for p0 in starts:
            try:
                res = minimize(self._nll, p0, jac=True, method="L-BFGS-B", bounds=list(zip(lo, hi)),
                               options={"maxiter": 200})
            except np.linalg.LinAlgError:
                continue
            if best is None or res.fun < best.fun:
                best = res
        if best is None:
            raise RuntimeError("GP hyperparameter fit failed from every start")
        self.params = best.x
        self.nll = float(best.fun)
        self._factor(self.params)

    def _unpack(self, p):
        return np.exp(p[:self.d]), np.exp(p[self.d]), np.exp(p[self.d + 1])

    def _nll(self, p):
        """Negative log marginal likelihood and its gradient."""
        ell, sf2, sn2 = self._unpack(p)
        n = len(self.y)
        S = self._D2 / ell ** 2                                   # (dx_i / ell_i)^2, n x n x d
        r = np.sqrt(np.maximum(S.sum(-1), 0.0))
        e = np.exp(-SQRT5 * r)
        Kf = sf2 * (1.0 + SQRT5 * r + (5.0 / 3.0) * r * r) * e
        K = Kf + (sn2 + 1e-10) * np.eye(n)
        L = cholesky(K, lower=True)
        alpha = cho_solve((L, True), self.y)
        nll = 0.5 * self.y @ alpha + np.log(np.diag(L)).sum() + 0.5 * n * np.log(2 * np.pi)
        W = cho_solve((L, True), np.eye(n)) - np.outer(alpha, alpha)  # K^-1 - alpha alpha'
        g = np.empty_like(p)
        dk_common = sf2 * (5.0 / 3.0) * (1.0 + SQRT5 * r) * e         # dK/dlog ell_i = this * S_i
        for i in range(self.d):
            g[i] = 0.5 * np.sum(W * (dk_common * S[:, :, i]))
        g[self.d] = 0.5 * np.sum(W * Kf)                              # dK/dlog sf2 = K_f
        g[self.d + 1] = 0.5 * sn2 * np.trace(W)                       # dK/dlog sn2 = sn2 I
        return nll, g

    def _factor(self, p):
        self.ell, self.sf2, self.sn2 = self._unpack(p)
        K = matern52(self.X, self.X, self.ell, self.sf2) + (self.sn2 + 1e-10) * np.eye(len(self.y))
        self.L = cholesky(K, lower=True)
        self.alpha = cho_solve((self.L, True), self.y)

    def posterior(self, C):
        """Latent mean and variance at C (standardised units), and V = L^-1 k(X, C) for covariances."""
        Ks = matern52(C, self.X, self.ell, self.sf2)                  # M x n
        mu = Ks @ self.alpha
        V = solve_triangular(self.L, Ks.T, lower=True)               # n x M
        var = np.maximum(self.sf2 - np.sum(V * V, axis=0), 1e-12)
        return mu, var, V


def expected_improvement(mu, var, y_best, xi):
    """EI for minimisation: E[max(y_best - xi - f, 0)], f ~ N(mu, var)."""
    s = np.sqrt(var)
    imp = y_best - xi - mu
    z = imp / s
    return imp * norm.cdf(z) + s * norm.pdf(z)


def log_expected_improvement(mu, var, y_best, xi):
    """log EI, accurate where EI itself underflows to 0.

    EI = s h(z) with h(z) = phi(z) + z Phi(z), z = (y_best - xi - mu) / s. For z < -1 write
    h(z) = phi(z) (1 + z m(z)), m(z) = Phi(z) / phi(z) = sqrt(pi/2) erfcx(-z / sqrt 2), which keeps the
    ratio finite; for z < -1e3, h(z) ~ phi(z) / z^2 (the leading term of the asymptotic series).
    """
    s = np.sqrt(var)
    z = (y_best - xi - mu) / s
    out = np.empty_like(z)
    a, b = z >= -1.0, (z < -1.0) & (z >= -1e3)
    c = z < -1e3
    out[a] = np.log(norm.pdf(z[a]) + z[a] * norm.cdf(z[a]))
    out[b] = norm.logpdf(z[b]) + np.log1p(z[b] * np.sqrt(np.pi / 2) * erfcx(-z[b] / np.sqrt(2)))
    out[c] = norm.logpdf(z[c]) - 2.0 * np.log(-z[c])
    return out + np.log(s)


def select_batch(gp, C, q, y_best, xi):
    """q points of the pool C by sequential EI with the Kriging believer, exactly.

    Believing f(c_j) = mu(c_j) leaves the posterior mean unchanged everywhere, and conditions the
    posterior covariance on f(c_j): Sigma <- Sigma - Sigma[:, j] Sigma[j, :] / Sigma[j, j]. Applied q
    times this is a pivoted Cholesky factorisation of the posterior covariance over C, so only one
    column per pick is ever formed:
        Sigma_0[:, j] = k(C, c_j) - V' V[:, j],   u_t = (Sigma_0[:, j] - sum_{s<t} u_s u_s[j]) / sqrt(var_{t-1}[j]),
        var_t = var_{t-1} - u_t^2.
    """
    mu, var, V = gp.posterior(C)
    U = np.zeros((q, len(C)))
    chosen = []
    for t in range(q):
        score = log_expected_improvement(mu, var, y_best, xi)   # same ranking as EI, no underflow
        score[chosen] = -np.inf
        j = int(np.argmax(score))
        chosen.append(j)
        col = matern52(C, C[j:j + 1], gp.ell, gp.sf2)[:, 0] - V.T @ V[:, j]   # Sigma_0[:, j]
        col -= U[:t].T @ U[:t, j]                                             # Sigma_t[:, j]
        U[t] = col / np.sqrt(max(var[j], 1e-12))
        var = np.maximum(var - U[t] ** 2, 1e-12)
    return np.array(chosen)


# ---------------------------------------------------------------------------
# BO loop on the shared FitnessTracker
# ---------------------------------------------------------------------------
def to_targets(costs):
    """y = log(score); a failed run (PENALTY or not finite) gets the worst working value + FAILED_PENALTY_LOG."""
    costs = np.asarray(costs, float)
    bad = ~np.isfinite(costs) | (costs >= ekf.PENALTY)
    y = np.log(np.where(bad, 1.0, costs))
    worst = y[~bad].max() if (~bad).any() else 0.0
    y[bad] = worst + cfg.FAILED_PENALTY_LOG
    return y


def candidate_pool(U_obs, y, rng, d):
    """Global scrambled Sobol points plus Gaussian perturbations of the LOCAL_TOP_K best points, in [0, 1]^d."""
    sob = qmc.Sobol(d, scramble=True, seed=rng).random(cfg.POOL_GLOBAL)
    top = U_obs[np.argsort(y)[:cfg.LOCAL_TOP_K]]
    per = cfg.POOL_LOCAL // (len(top) * len(cfg.LOCAL_SIGMAS))
    local = [np.clip(c + rng.normal(0.0, s, (per, d)), 0.0, 1.0) for c in top for s in cfg.LOCAL_SIGMAS]
    return np.vstack([sob, *local])


def _append_log(log_path, tracker, start, seed, batch, gp_info):
    if log_path is None:
        return
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    # one length-scale column per parameter; a parameter the dataset does not search stays empty
    fields = ["seed", "evaluation", "batch", "candidate", "fitness", "best_so_far", "elapsed", *ekf.THETA_NAMES,
              "gp_nll", "gp_noise_var", "gp_signal_var", *[f"gp_ell_{n}" for n in ekf.THETA_NAMES], "t_surrogate"]
    header = not log_path.exists() or log_path.stat().st_size == 0
    with log_path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if header:
            w.writeheader()
        for i, item in enumerate(tracker.history[start:]):
            w.writerow({"seed": seed, "evaluation": item["k"], "batch": batch, "candidate": i,
                        **{k: item[k] for k in ("fitness", "best_so_far", "elapsed", *ekf.THETA_NAMES)}, **gp_info})


def run_bo(tracker, seed=0, population_size=None, log_path=None, verbose=True):
    """Batch BO under the tracker's evaluation budget. Returns the tracker."""
    q = int(cfg.POPULATION_SIZE if population_size is None else population_size)
    if q < 2:
        raise ValueError("BO batch size must be at least 2")
    lower = np.asarray(tracker.lower, float)
    upper = np.asarray(tracker.upper, float)
    if lower.shape != upper.shape or lower.ndim != 1 or np.any(lower >= upper):
        raise ValueError("Invalid parameter bounds in FitnessTracker")
    span, d = upper - lower, lower.size
    rng = ekf.optimizer_rng("BO", seed)

    # Initial design: THETA0 (as GA, PSO, DE and GWO) and a Latin hypercube of q - 1 points
    U = np.vstack([np.clip((tracker.theta0 - lower) / span, 0.0, 1.0),
                   qmc.LatinHypercube(d, seed=rng).random(q - 1)])
    start = tracker.n_evals
    costs = tracker.evaluate_many(lower + U * span)
    U, costs = U[:len(costs)], np.asarray(costs, float)
    _append_log(log_path, tracker, start, seed, 0, {})

    warm, batch = None, 0
    while not tracker.exhausted:
        batch += 1
        t0 = time.perf_counter()
        y = to_targets(costs)
        gp = GaussianProcess(U, y, rng, warm=warm)
        warm = gp.params
        # Incumbent: the lowest posterior mean at a scored point (the plug-in incumbent of noisy BO). The
        # lowest raw score is biased low when the GP sees the score as noisy, which inflates EI everywhere.
        y_best = float(gp.posterior(U)[0].min())
        C = candidate_pool(U, y, rng, d)
        n_next = int(min(q, tracker.remaining))
        U_next = C[select_batch(gp, C, n_next, y_best, cfg.EI_XI)]
        t_sur = time.perf_counter() - t0
        start = tracker.n_evals
        new = tracker.evaluate_many(lower + U_next * span)
        if len(new) == 0:
            break
        U = np.vstack([U, U_next[:len(new)]])
        costs = np.r_[costs, new]
        info = {"gp_nll": gp.nll, "gp_noise_var": gp.sn2, "gp_signal_var": gp.sf2, "t_surrogate": t_sur,
                **{f"gp_ell_{n}": v for n, v in zip(tracker.names, gp.ell)}}
        _append_log(log_path, tracker, start, seed, batch, info)
        if verbose:
            print(f"seed {seed}  batch {batch:2d}  k {tracker.n_evals:5d}  best score {tracker.best_cost:.4f}  "
                  f"batch best {np.min(new):.4f}  GP noise {gp.sn2:.2g}  surrogate {t_sur:.1f} s", flush=True)
    return tracker


def run_experiment(max_evals=None, seeds=None, out_dir=None, population_size=None, n_workers=None,
                   backend=None, data=None, dataset=None):
    """Run every seed and save benchmark-compatible outputs (same interface as GA, PSO, DE, GWO)."""
    max_evals = int(cfg.MAX_EVALS if max_evals is None else max_evals)
    seeds = tuple(cfg.SEEDS if seeds is None else seeds)
    population_size = int(cfg.POPULATION_SIZE if population_size is None else population_size)
    n_workers = int(cfg.N_WORKERS if n_workers is None else n_workers)
    backend = cfg.BACKEND if backend is None else backend
    if max_evals < 1 or not seeds or n_workers < 1:
        raise ValueError("Require max_evals >= 1, at least one seed, and n_workers >= 1")

    data, dataset, out_dir = ekf.prepare_run(data, dataset, out_dir, Path(cfg.OUTPUT_DIR).name)
    print(f"Dataset: {dataset}; results -> {out_dir}")
    rmse_baseline = ekf.evaluate(data, ekf.THETA0)["rmse_h"]
    rmse_gps = ekf.gps_rmse(data)
    print(f"Baseline EKF (THETA0): {rmse_baseline:.4f} m;  raw GPS: {rmse_gps:.4f} m")

    for seed in seeds:
        print(f"\n=== BO | seed={seed} | budget={max_evals} | batch={population_size} | backend={backend} ===")
        tracker = ekf.make_cost_fn(data, max_evals=max_evals, n_workers=n_workers, backend=backend)
        try:
            run_bo(tracker, seed=seed, population_size=population_size, log_path=Path(out_dir) / cfg.LOG_FILE)
            if tracker.best_theta is None:
                raise RuntimeError("BO completed without evaluating a candidate")
            row, _ = ekf.run_summary(data, tracker, "BO", seed, rmse_gps=rmse_gps,
                                     rmse_baseline=rmse_baseline, population_size=population_size)
            ekf.save_run(out_dir, row, tracker)
            print(f"seed {seed}: score {row['fitness']:.4f}, RMSE_h {row['rmse_h']:.4f} m "
                  f"(vs baseline {row['delta_vs_baseline']:+.4f} m), mean NIS {row['mean_nis']:.2f}, "
                  f"N_eval {row['n_evals']}, T_total {row['t_total']:.0f} s (objective {row['t_objective']:.0f} s)")
        finally:
            tracker.close()
    print(f"\nSaved BO run files to: {Path(out_dir).resolve()}")


def main():
    p = argparse.ArgumentParser(description="Bayesian Optimization for whole-flight EKF Q/R tuning")
    p.add_argument("--max-evals", type=int, default=cfg.MAX_EVALS)
    p.add_argument("--seeds", type=int, nargs="+", default=list(cfg.SEEDS))
    p.add_argument("--population-size", type=int, default=cfg.POPULATION_SIZE, help="batch size q")
    p.add_argument("--workers", type=int, default=cfg.N_WORKERS)
    p.add_argument("--backend", choices=ekf.BACKENDS, default=cfg.BACKEND)
    p.add_argument("--dataset", help="processed dataset id; asked for on a terminal if omitted")
    p.add_argument("--out", help="output folder (default: results/[<dataset>/]BO)")
    a = p.parse_args()
    run_experiment(a.max_evals, a.seeds, a.out, a.population_size, a.workers, a.backend, dataset=a.dataset)


if __name__ == "__main__":
    main()
