"""Decision vector, the canonical fitness function, and the benchmark metrics.

Q/R calibration is offline and uses the complete flight. Every candidate is scored by
one full-flight EKF run on two measures, accuracy (whole-flight horizontal RMSE) and
consistency (mean NIS against its expected value), combined into one number by
`objective_value` (`fitness`). The baseline and every optimizer call this same function,
through `FitnessTracker`, which also counts evaluations, records the best-so-far curve and
times the run.
"""
import time
import zlib
from contextlib import contextmanager
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from .data import PERTURBATIONS, perturb
from .filter import OPTIONS, init_state, measurement_channels, nis_dof, run_ekf

# Written into every results row. main.py re-runs any seed, baseline or validation whose row carries a
# different version, so results from older code are never mistaken for current ones.
#   1 (no column): the November 2026 runs.
#   2: causal GPS reference, NIS split, active parameters only, wider bounds, independent random stream
#      per optimizer, PSO starts from THETA0, GWO keeps its best-so-far leaders, GA does not re-score its
#      elites, convergence measured from the end of the first population.
BENCHMARK_VERSION = 2

# log10 of the continuous noise densities and GPS variances
THETA_NAMES = ["log_q_acc", "log_q_gyro", "log_q_ba", "log_q_bg",
               "log_r_xy", "log_r_z", "log_r_vel"]
THETA0 = np.array([0.2, -3.0, -5.0, -8.0, 1.0, 1.5, 0.0])
THETA0_ETH = THETA0.copy()      # hand-set from the ETH sensor; ekf.load_data re-centres THETA0 per dataset
# Search box: THETA0 +- 4 decades for Q and +- 3 for R. It was +- 3 / +- 2 until benchmark version 2, and
# 31 of the 75 best theta of version 1 had an active parameter on a bound (log_q_gyro on the upper bound
# in 7 of 25 street00 runs, log_r_xy in 6). One more decade each way.
HALF_WIDTH = np.array([4.0, 4.0, 4.0, 4.0, 3.0, 3.0, 3.0])
LOWER = THETA0 - HALF_WIDTH
UPPER = THETA0 + HALF_WIDTH
LOWER_TIGHT = THETA0 - HALF_WIDTH / 2
UPPER_TIGHT = THETA0 + HALF_WIDTH / 2


def set_search_space(theta0):
    """Centre THETA0 and the bounds on one dataset (called by ekf.load_data).

    In place, so every reference to ekf.THETA0, LOWER and UPPER (including function defaults
    and FitnessTracker) follows the dataset loaded last.
    """
    THETA0[:] = theta0
    LOWER[:] = THETA0 - HALF_WIDTH
    UPPER[:] = THETA0 + HALF_WIDTH
    LOWER_TIGHT[:] = THETA0 - HALF_WIDTH / 2
    UPPER_TIGHT[:] = THETA0 + HALF_WIDTH / 2

PENALTY = 1e6           # fitness of a run that fails; above any run that does not (|position| < MAX_POSITION = 1e6 m)
# The objective J = RMSE_h * (1 + nis_weight * |log10(mean NIS / dof)|): a consistent filter (mean NIS =
# dof) scores its RMSE_h, one whose NIS is 10x too high or too low counts as nis_weight + 1 times worse.
# nis_weight = 0 is RMSE_h alone. main.py sets it per scenario.
OBJECTIVE = {"nis_weight": 1.0}
CONVERGENCE_FRACTION = 0.99


def active_parameters(data):
    """Indices into THETA_NAMES of the parameters that change the filter on this dataset.

    The four Q densities and log_r_xy always act. log_r_z acts only if the GPS gives altitude and
    log_r_vel only if it gives velocity (ekf.measurement_channels); otherwise that block of R is never
    used, every value scores the same, and searching it only dilutes the optimizer's budget.
    """
    ch = set(measurement_channels(data).tolist())
    active = [0, 1, 2, 3, 4]
    if 2 in ch:
        active.append(5)
    if ch & {3, 4, 5}:
        active.append(6)
    return np.array(active)


def optimizer_rng(name, seed):
    """The random stream of one optimizer's run: independent across optimizers and seeds, reproducible.

    Until benchmark version 2 GA, PSO, DE and GWO all used default_rng(seed) and so drew the same initial
    population for a given seed, which made their results dependent (GA and DE seed 2 ended on the same
    theta on ETH). Mixing the optimizer's name into the seed gives every run its own stream, so the runs
    of different optimizers are independent samples and a Mann-Whitney test between them is valid.
    """
    return np.random.default_rng([int(seed), zlib.crc32(name.encode())])


def theta_to_QR(theta):
    """Continuous noise densities Q_c (12) and the GPS R (6 x 6) from a candidate."""
    var = 10.0 ** np.asarray(theta, dtype=float)
    Q_c = np.r_[np.full(3, var[0]), np.full(3, var[1]), np.full(3, var[2]), np.full(3, var[3])]
    R = np.diag([var[4], var[4], var[5], var[6], var[6], var[6]])
    return Q_c, R


def objective_value(rmse_h, mean_nis, dof, ok=True):
    """The optimizer score J from the two measures, element-wise for arrays; PENALTY for a failed run."""
    rmse_h, mean_nis = np.asarray(rmse_h, dtype=float), np.asarray(mean_nis, dtype=float)
    w = OBJECTIVE["nis_weight"]
    with np.errstate(divide="ignore", invalid="ignore"):
        j = rmse_h * (1.0 + w * np.abs(np.log10(mean_nis / dof))) if w else rmse_h.copy()
    j = np.where(np.asarray(ok) & np.isfinite(j), j, PENALTY)
    return float(j) if j.ndim == 0 else j


def nis_consistency(mean_nis, dof):
    """|log10(mean NIS / dof)|: 0 for a consistent filter, 1 for NIS 10x off either way."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.abs(np.log10(np.asarray(mean_nis, dtype=float) / dof))


def clip_theta(theta, lower=LOWER, upper=UPPER):
    return np.clip(np.asarray(theta, dtype=float), lower, upper)


# ---------------------------------------------------------------------------
# Errors against ground truth
# ---------------------------------------------------------------------------
def position_errors(t_est, p_est, t_true, p_true):
    """ENU error (estimate minus truth) at each ground-truth time, estimate interpolated onto t_true."""
    return np.column_stack([np.interp(t_true, t_est, p_est[:, i]) - p_true[:, i] for i in range(3)])


def horizontal_errors(t_est, p_est, t_true, p_true):
    err = position_errors(t_est, p_est, t_true, p_true)
    return np.hypot(err[:, 0], err[:, 1])


def rmse(err):
    return float(np.sqrt(np.mean(np.square(err))))


def position_error(t_est, p_est, t_true, p_true):
    """Horizontal RMSE against ground truth."""
    return rmse(horizontal_errors(t_est, p_est, t_true, p_true))


def gps_hold(data, t):
    """GPS position at times t as a receiver alone gives it: the last fix received at or before t.

    Before the first fix there is nothing yet, and the first fix is used (the filter starts from it too).
    """
    t_gps = data["t_gps"]
    idx = np.clip(np.searchsorted(t_gps, t, side="right") - 1, 0, len(t_gps) - 1)
    return data["p_gps"][idx]


def gps_errors_hold(data):
    """Horizontal error of the held GPS position at every ground-truth time."""
    p = gps_hold(data, data["t_true"])
    return np.hypot(p[:, 0] - data["p_true"][:, 0], p[:, 1] - data["p_true"][:, 1])


def gps_rmse(data):
    """Raw GPS reference, causal: whole-flight horizontal RMSE of the last fix received (zero-order hold).

    This is what GPS alone delivers in real time: through an outage it keeps reporting its last fix. It
    is the reference every "vs raw GPS" comparison uses since benchmark version 2.
    """
    return rmse(gps_errors_hold(data))


def gps_rmse_interp(data):
    """Raw GPS, interpolated between fixes: the reference used until benchmark version 2.

    Not causal. Across an outage it draws a straight line from the last fix before the gap to the first
    fix after it, which uses future data and needs no IMU, so no real-time system can reach it. Kept only
    for comparison with the earlier results.
    """
    return position_error(data["t_gps"], data["p_gps"], data["t_true"], data["p_true"])


def section_mask(t, sections):
    """True where t lies inside any degraded GPS section (both ends included)."""
    inside = np.zeros(len(t), bool)
    for s in sections:
        inside |= (t >= s["t_start_s"]) & (t <= s["t_end_s"])
    return inside


def nis_split(innovation_log, sections):
    """Mean NIS of the GPS updates inside the degraded sections and outside them (NaN where there are none).

    The optimizer score drives the whole-drive mean NIS to dof, so that mean says little about
    consistency: a filter that is overconfident in the degraded sections and underconfident elsewhere can
    average out. The split shows both. An outage has no updates, so only the noisy sections contribute.
    """
    if not len(innovation_log):
        return float("nan"), float("nan")
    t, nis = innovation_log[:, 0], innovation_log[:, -1]
    inside = section_mask(t, sections)
    degraded = float(nis[inside].mean()) if inside.any() else float("nan")
    clean = float(nis[~inside].mean()) if (~inside).any() else float("nan")
    return degraded, clean


# ---------------------------------------------------------------------------
# Canonical fitness
# ---------------------------------------------------------------------------
_REUSE = None           # [(data, key, result)] of recent canonical runs, while reuse_evaluations() is active


@contextmanager
def reuse_evaluations():
    """Inside, a canonical evaluate (no bias0, no x0) of a theta just run on the same data object, with the
    same OPTIONS and OBJECTIVE, returns the earlier result instead of running the filter again. main.py
    uses it while the seeds of an optimizer run side by side: each seed's run_experiment scores THETA0 on
    the CPU for its baseline column, and that is one run, not ten."""
    global _REUSE
    _REUSE, saved = [], _REUSE
    try:
        yield
    finally:
        _REUSE = saved


def evaluate(data, theta, bias0=None, x0=None):
    """One complete EKF run for theta, with the fitness and the secondary diagnostics.

    Returns a dict: fitness (J, objective_value), rmse_h (PENALTY on failure), rmse_v, rmse_3d,
    mean_nis, mean_nis_degraded and mean_nis_clean (inside and outside the dataset's degraded GPS
    sections, nis_split), ok, x_log, innovation_log and n_rejected (GPS fixes skipped by the gate).

    bias0 (optional, 6 values [b_a, b_g]) sets the initial bias states, which the filter
    then keeps estimating; x0 (optional) replaces the initial state from init_state.
    Without them the run is the canonical one (and may be reused inside reuse_evaluations()).
    """
    if _REUSE is not None and bias0 is None and x0 is None:
        key = (np.asarray(theta, dtype=float).tobytes(), tuple(sorted(OPTIONS.items())),
               tuple(sorted(OBJECTIVE.items())))
        for d, k, result in _REUSE:
            if d is data and k == key:
                return result
        result = _evaluate(data, theta)
        _REUSE.append((data, key, result))
        del _REUSE[:-2]
        return result
    return _evaluate(data, theta, bias0, x0)


def _evaluate(data, theta, bias0=None, x0=None):
    """The filter run behind evaluate."""
    Q_c, R = theta_to_QR(theta)
    x_init, P0 = init_state(data)
    x0 = x_init if x0 is None else np.array(x0, dtype=float)
    if bias0 is not None:
        x0 = x0.copy()
        x0[10:16] = bias0
    x_log, innovation_log, mean_nis, ok, n_rejected = run_ekf(data, Q_c, R, x0, P0)
    nis_degraded, nis_clean = nis_split(innovation_log, data.get("gps_sections", []))
    out = {"ok": ok, "mean_nis": mean_nis, "mean_nis_degraded": nis_degraded, "mean_nis_clean": nis_clean,
           "x_log": x_log, "innovation_log": innovation_log, "n_rejected": n_rejected,
           "rmse_h": PENALTY, "rmse_v": np.nan, "rmse_3d": np.nan}
    if ok:
        err = position_errors(data["t_imu"][:len(x_log)], x_log, data["t_true"], data["p_true"])
        rmse_h = rmse(np.hypot(err[:, 0], err[:, 1]))
        if np.isfinite(rmse_h):
            out.update(rmse_h=rmse_h, rmse_v=rmse(err[:, 2]), rmse_3d=rmse(np.linalg.norm(err, axis=1)))
        else:
            out["ok"] = False
    out["fitness"] = objective_value(out["rmse_h"], mean_nis, nis_dof(data), out["ok"])
    return out


def fitness(data, theta):
    """The optimizer score J(theta): whole-flight RMSE_h weighted by NIS consistency."""
    return evaluate(data, theta)["fitness"]


METRIC_KEYS = ("rmse_h", "rmse_v", "rmse_3d", "mean_nis", "ok", "fitness")


def _metrics(data, theta, shift_m=0.0):
    """METRIC_KEYS for theta; shift_m moves the initial east position (the rounding-sensitivity test)."""
    x0 = None
    if shift_m:
        x0 = init_state(data)[0].copy()
        x0[0] += shift_m
    result = evaluate(data, theta, x0=x0)
    return tuple(result[k] for k in METRIC_KEYS)


class BudgetExhausted(Exception):
    """Raised when a FitnessTracker is called after max_evals evaluations."""


_worker_data = None

# Processes for the perturbed runs of ekf.robustness (not part of main.py's results).
RESCORE_WORKERS = 1


def _init_worker(data, options=None, objective=None):
    """Pool initializer: the dataset, and the parent's filter OPTIONS and OBJECTIVE (spawned workers start fresh)."""
    global _worker_data
    _worker_data = data
    if options:
        OPTIONS.update(options)
    if objective:
        OBJECTIVE.update(objective)


def _worker_perturbed_rmse(args):
    kwargs, theta, bias0 = args
    return evaluate(perturb(_worker_data, **kwargs), theta, bias0=bias0)["rmse_h"]


def _worker_fitness(theta):
    return fitness(_worker_data, theta)


def _worker_metrics(args):
    theta, shift_m = args
    return _metrics(_worker_data, theta, shift_m)


def cpu_metrics_many(data, thetas, n_workers=1, shift_m=0.0):
    """Reference (filterpy) metrics for many candidates: dict of arrays, METRIC_KEYS.

    shift_m (default 0) starts every run with the initial east position moved by that many metres."""
    thetas = list(np.atleast_2d(np.asarray(thetas, dtype=float)))
    if n_workers > 1:
        with Pool(n_workers, initializer=_init_worker, initargs=(data, dict(OPTIONS), dict(OBJECTIVE))) as pool:
            rows = pool.map(_worker_metrics, [(t, shift_m) for t in thetas])
    else:
        rows = [_metrics(data, t, shift_m) for t in thetas]
    cols = list(zip(*rows))
    return {k: np.array(c, dtype=bool if k == "ok" else float) for k, c in zip(METRIC_KEYS, cols)}


BACKENDS = ("cpu", "gpu")


class FitnessTracker:
    """The one cost function every optimizer calls, with budget, history and timing.

    tracker(theta) scores one candidate; tracker.evaluate_many(pop) scores a population
    and records results in population order. One candidate is one complete full-flight
    EKF run and counts as one evaluation. Once n_evals reaches max_evals,
    tracker(theta) raises BudgetExhausted and evaluate_many scores only the candidates
    that still fit in the budget.

    backend="cpu" runs the filterpy reference, in parallel processes when n_workers > 1.
    backend="gpu" runs the whole population as one batched EKF on the GPU (ekf.gpu);
    the objective is the same, only the execution differs.

    Each call (one evaluate_many or one single evaluation) is one generation and is
    numbered in the history. t_objective is the wall-clock time spent inside the
    objective; t_total also includes the optimizer's own work between calls.

    Search space: only the dataset's active parameters (active_parameters), so an optimizer sees
    lower/upper/theta0 of length n_active and proposes candidates of that length. A parameter that is
    not active is held at the dataset's THETA0 value. Everything recorded (history, best_theta, the
    convergence files) holds the full 7-value theta in THETA_NAMES order. A full-length theta is also
    accepted as input and reduced to its active values.
    """

    def __init__(self, data, max_evals=None, n_workers=1, lower=LOWER, upper=UPPER, backend="cpu"):
        if backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}")
        self.data = data
        self.max_evals = max_evals
        self.active = active_parameters(data)
        self.names = [THETA_NAMES[i] for i in self.active]
        self.theta_fixed = np.array(THETA0, dtype=float)      # the dataset's THETA0 (load_data set it)
        self.full_lower, self.full_upper = np.asarray(lower, float).copy(), np.asarray(upper, float).copy()
        self.lower, self.upper = self.full_lower[self.active], self.full_upper[self.active]
        self.theta0 = np.clip(self.theta_fixed[self.active], self.lower, self.upper)
        self.n_workers = n_workers
        self.backend = backend
        self._pool = None
        self._gpu = None
        self.seeds_batched = 1
        if backend == "gpu":
            from .gpu import gpu_evaluator
            self._gpu = gpu_evaluator(data)
            self.seeds_batched = getattr(self._gpu, "n_members", 1)
        self.history = []                   # one dict per evaluation
        self.best_theta, self.best_cost = None, np.inf
        self.evals_to_best = 0
        self.n_generations = 0              # objective calls (one per population)
        self.n_objective_evals = 0          # candidates actually scored by the backend
        self.t_objective = 0.0              # s spent inside the objective
        self._t_start = None
        self._t_last = None

    # -- budget ---------------------------------------------------------------
    @property
    def n_evals(self):
        return len(self.history)

    @property
    def remaining(self):
        return np.inf if self.max_evals is None else self.max_evals - self.n_evals

    @property
    def exhausted(self):
        return self.remaining <= 0

    # -- search space ---------------------------------------------------------
    def to_active(self, theta):
        """Clipped active values of a candidate given either as its active values or as a full theta."""
        theta = np.asarray(theta, dtype=float)
        if theta.size == len(THETA_NAMES) and theta.size != len(self.active):
            theta = theta[self.active]
        if theta.size != len(self.active):
            raise ValueError(f"candidate has {theta.size} values; this dataset searches {len(self.active)} "
                             f"({', '.join(self.names)})")
        return clip_theta(theta, self.lower, self.upper)

    def full(self, theta_active):
        """The full theta: the active values in place, THETA0 for the parameters that do not act."""
        theta = self.theta_fixed.copy()
        theta[self.active] = theta_active
        return theta

    # -- evaluation -----------------------------------------------------------
    def _record(self, theta, cost):
        now = time.perf_counter()
        if self._t_start is None:
            self._t_start = now
        self._t_last = now
        if cost < self.best_cost:
            self.best_cost, self.best_theta = float(cost), np.array(theta, dtype=float)
            self.evals_to_best = self.n_evals + 1
        self.history.append({"k": self.n_evals + 1, "generation": self.n_generations,
                             "fitness": float(cost),
                             "best_so_far": self.best_cost, "elapsed": now - self._t_start,
                             **dict(zip(THETA_NAMES, np.asarray(theta, dtype=float)))})

    def _objective(self, thetas):
        """Score a list of clipped candidates with the configured backend."""
        t0 = time.perf_counter()
        if self.backend == "gpu":
            costs = list(self._gpu.fitness(np.asarray(thetas)))
        elif self.n_workers > 1 and len(thetas) > 1:
            if self._pool is None:
                self._pool = Pool(self.n_workers, initializer=_init_worker, initargs=(self.data, dict(OPTIONS), dict(OBJECTIVE)))
            costs = self._pool.map(_worker_fitness, thetas)
        else:
            costs = [fitness(self.data, t) for t in thetas]
        self.t_objective += time.perf_counter() - t0
        self.n_objective_evals += len(thetas)
        self.n_generations += 1
        return costs

    def __call__(self, theta):
        if self.exhausted:
            raise BudgetExhausted(f"max_evals = {self.max_evals} reached")
        if self._t_start is None:
            self._t_start = time.perf_counter()
        theta = self.full(self.to_active(theta))
        cost = self._objective([theta])[0]
        self._record(theta, cost)
        return cost

    def evaluate_many(self, thetas):
        """Score a population. Returns costs for the candidates scored, in order."""
        thetas = [self.full(self.to_active(t)) for t in np.atleast_2d(thetas)]
        n = int(min(len(thetas), self.remaining))
        thetas = thetas[:n]
        if n == 0:
            return np.array([])
        if self._t_start is None:
            self._t_start = time.perf_counter()
        costs = self._objective(thetas)
        for theta, cost in zip(thetas, costs):
            self._record(theta, cost)
        return np.array(costs)

    def close(self):
        if self._pool is not None:
            self._pool.close()
            self._pool.join()
            self._pool = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # -- results --------------------------------------------------------------
    @property
    def t_total(self):
        """Wall-clock seconds from the first evaluation starting to the last one ending."""
        return 0.0 if self._t_start is None else self._t_last - self._t_start

    @property
    def t_eval(self):
        return self.t_total / self.n_evals if self.n_evals else np.nan

    def convergence(self):
        """Best-so-far curve J*(k) as a DataFrame, one row per evaluation."""
        return pd.DataFrame(self.history)


def make_cost_fn(data, max_evals=None, n_workers=1, lower=LOWER, upper=UPPER, backend="cpu"):
    """The canonical cost function for optimizers: a FitnessTracker on the clean flight."""
    return FitnessTracker(data, max_evals=max_evals, n_workers=n_workers, lower=lower, upper=upper,
                          backend=backend)


def evals_to_converge(best_so_far, fraction=CONVERGENCE_FRACTION, start=1):
    """First evaluation k >= start at which the run has made `fraction` of its improvement after k = start.

    Improvement is measured from J*(start) to the final J*(N). start is the end of the optimizer's first
    population (main.py passes the population size, 100), the same point for every optimizer: before it,
    each has only scored its initial population, and measuring from J*(1) made the result depend on
    whether the first candidate happened to be THETA0 (docs/REVIEW.md I4). A run that does not improve after
    k = start converges at k = start.
    """
    best = np.asarray(best_so_far, dtype=float)
    if best.size == 0:
        return 0
    s = int(np.clip(start, 1, best.size))
    target = best[-1] + (1.0 - fraction) * (best[s - 1] - best[-1])
    return int(np.argmax(best[s - 1:] <= target + 1e-12)) + s


# ---------------------------------------------------------------------------
# Robustness: whole-flight RMSE degradation under predefined perturbations
# ---------------------------------------------------------------------------
def robustness(data, theta, rmse_clean=None, perturbations=PERTURBATIONS, bias0=None, n_workers=None):
    """Degradation of a fixed theta under each perturbation of the flight.

    theta (and bias0, the optional initial bias states) is never re-tuned here.
    For each perturbation:
        delta     = RMSE_h,perturbed - RMSE_h,clean          (m, lower is better)
        delta_pct = 100 * delta / RMSE_h,clean
    Returns {"rmse_clean", "per_perturbation": {name: {rmse, delta, delta_pct}},
             "delta_mean", "delta_max"}.
    The perturbed runs are independent; with n_workers > 1 (default RESCORE_WORKERS) they run
    in parallel CPU processes, with identical results.
    """
    if rmse_clean is None:
        rmse_clean = evaluate(data, theta, bias0=bias0)["rmse_h"]
    n_workers = RESCORE_WORKERS if n_workers is None else n_workers
    tasks = [(kwargs, theta, bias0) for kwargs in perturbations.values()]
    if n_workers > 1:
        with Pool(min(n_workers, len(tasks)), initializer=_init_worker, initargs=(data, dict(OPTIONS), dict(OBJECTIVE))) as pool:
            values = pool.map(_worker_perturbed_rmse, tasks)
    else:
        values = [evaluate(perturb(data, **kw), t, bias0=b)["rmse_h"] for kw, t, b in tasks]
    per = {}
    for name, value in zip(perturbations, values):
        delta = value - rmse_clean
        per[name] = {"rmse": value, "delta": delta, "delta_pct": 100.0 * delta / rmse_clean}
    deltas = np.array([p["delta"] for p in per.values()])
    return {"rmse_clean": rmse_clean, "per_perturbation": per,
            "delta_mean": float(deltas.mean()), "delta_max": float(deltas.max())}


# ---------------------------------------------------------------------------
# One row of results per run, same schema for the baseline and every optimizer
# ---------------------------------------------------------------------------
def run_summary(data, tracker, optimizer, seed, rmse_gps=None, rmse_baseline=None,
                population_size=None):
    """Score the tracker's best theta: the objective (fitness), accuracy (rmse_h), consistency
    (mean_nis, nis_consistency), convergence
    (evals_to_converge, evals_to_best) and compute (n_evals, t_total, t_eval, t_objective).
    Also reports the comparison with the baseline EKF and with raw GPS separately.
    Robustness is not part of the row; call ekf.robustness for it.

    The final theta is always re-scored with the filterpy reference on the CPU, so
    rmse_h comes from the reference filter whichever backend
    drove the search. rmse_baseline is the baseline's RMSE_h (not its J). best_fitness_search is the J the search saw;
    search_vs_final_diff is their difference (rounding only, for the GPU backend).

    GPS references: rmse_gps / delta_vs_gps use the causal last-fix hold (gps_rmse); rmse_gps_interp is
    the earlier, non-causal interpolated reference, kept for comparison only. mean_nis_degraded and
    mean_nis_clean split the mean NIS between the degraded GPS sections and the rest of the drive.
    inactive_params lists the parameters held at THETA0 because they cannot act on this dataset;
    n_at_bound counts the active ones within 1e-6 of the search box. evals_to_converge is measured from
    the end of the first population (population_size), the same point for every optimizer.
    """
    theta = tracker.best_theta
    result = evaluate(data, theta)
    rmse_gps = gps_rmse(data) if rmse_gps is None else rmse_gps
    active = tracker.active
    on_bound = ((np.abs(theta[active] - tracker.lower) < 1e-6) | (np.abs(theta[active] - tracker.upper) < 1e-6))
    row = {"optimizer": optimizer, "seed": seed, "benchmark_version": BENCHMARK_VERSION,
           **dict(zip(THETA_NAMES, theta)),
           "fitness": result["fitness"], "nis_weight": OBJECTIVE["nis_weight"],
           "rmse_h": result["rmse_h"], "rmse_v": result["rmse_v"], "rmse_3d": result["rmse_3d"],
           "mean_nis": result["mean_nis"], "nis_dof": nis_dof(data),
           "nis_consistency": float(nis_consistency(result["mean_nis"], nis_dof(data))),
           "mean_nis_degraded": result["mean_nis_degraded"], "mean_nis_clean": result["mean_nis_clean"],
           "rmse_gps": rmse_gps, "delta_vs_gps": result["rmse_h"] - rmse_gps,
           "rmse_gps_interp": gps_rmse_interp(data),
           "inactive_params": ";".join(n for i, n in enumerate(THETA_NAMES) if i not in set(active.tolist())),
           "n_at_bound": int(on_bound.sum()),
           "at_bound_params": ";".join(n for n, b in zip(tracker.names, on_bound) if b),
           # which filter behaviour produced the row (ekf.filter.OPTIONS)
           "gate_enabled": bool(OPTIONS["gate"]), "init_heading": bool(OPTIONS["init_heading"]),
           "plausibility": bool(OPTIONS["plausibility"]),
           "max_speed_ms": float(OPTIONS["max_speed_ms"]),
           "n_gate_rejected": result["n_rejected"],
           # seeds whose populations shared each GPU pass (ekf.gpu.SeedBatch); above 1, t_total and
           # t_objective are wall-clock times of the shared passes, not of this seed alone
           "seeds_batched": int(getattr(tracker, "seeds_batched", 1))}
    if rmse_baseline is not None:
        row["delta_vs_baseline"] = result["rmse_h"] - rmse_baseline
        row["improvement_vs_baseline_pct"] = 100.0 * (rmse_baseline - result["rmse_h"]) / rmse_baseline
    row.update({f"theta0_{n}": v for n, v in zip(THETA_NAMES, tracker.theta_fixed)})   # the dataset's starting point
    best = tracker.convergence()["best_so_far"].to_numpy()
    start = int(population_size) if population_size else 1
    row.update({"evals_to_converge": evals_to_converge(best, start=start), "converge_from_k": start,
                "evals_to_best": tracker.evals_to_best,
                "n_evals": tracker.n_evals, "max_evals": tracker.max_evals,
                "t_total": tracker.t_total, "t_eval": tracker.t_eval,
                "backend": tracker.backend, "population_size": population_size,
                "n_generations": tracker.n_generations,
                "n_objective_evals": tracker.n_objective_evals,
                "t_objective": tracker.t_objective,
                "t_objective_per_eval": (tracker.t_objective / tracker.n_objective_evals
                                         if tracker.n_objective_evals else np.nan),
                "best_fitness_search": tracker.best_cost,
                "search_vs_final_diff": result["fitness"] - tracker.best_cost})
    return row, result


def save_run(out_dir, row, tracker):
    """Append one run to <out_dir>/runs.csv and write its convergence curve."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tracker.convergence().to_csv(out_dir / f"convergence_seed{row['seed']}.csv", index=False)
    runs_path = out_dir / "runs.csv"
    runs = pd.DataFrame([row])
    if runs_path.exists():
        old = pd.read_csv(runs_path)
        old = old[old["seed"] != row["seed"]]
        runs = pd.concat([old, runs], ignore_index=True)
    runs.to_csv(runs_path, index=False)
