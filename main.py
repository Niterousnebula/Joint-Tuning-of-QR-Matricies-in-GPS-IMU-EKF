"""Everything in one command: prepare the datasets, run every optimizer on each, build the
tables and graphs.

    python main.py                 # the default scenario, benchmark (GPU), resumable
    python main.py --plan          # prepare the datasets, print the plan and a time estimate
    python main.py --plots-only    # rebuild tables and figures from results/<scenario>/
    python main.py --smoke         # tiny budget into results_smoke/<scenario>/, checks the pipeline

ALLAN (off): the Allan variance of each dataset's IMU (allan.py) into results/allan/, before and after the
optimizers, and the Allan-variance EKF of step 3. Kept in the code; set ALLAN = True to bring them back.

Scenarios (SCENARIOS below), results in results/<scenario>/:
    benchmark (default) eight drives: the two public iNav-WHU drives of "outages", our three car drives
              of "rig", and three public car drives in cities (URBAN), whose GPS comes from the receiver's
              raw observations (RTKLIB single point, data_pipeline/rtklib.py), as it is, no added
              sections: PPC-Dataset Nagoya run 1, UrbanNav Tokyo Odaiba and CardiffNav sequence 04
              (tunnel-bridge). The five datasets run before are reused (resumable, below).
              ETH is left out: any GPS outage long enough to matter (65-130 s for 76.2 m of its slow
              flight) drifts by hundreds of metres to kilometres wherever it is placed.
    outages   eth, inavwhu/playground00 and inavwhu/street00 with the raw GPS, except three
              sections of 250 ft (76.2 m) of travel at 25, 50 and 75 % of the path: about 5 m added
              error, about 15 m, and a complete outage. Also writes
              sections.md/png (plot_sections.py): how each filter behaves in those sections.
    rig       our own car drives carA, carB and carC (raw_data/rig/): raw GPS at 0.5 Hz, 100 Hz IMU,
              truth = the centre line of the OpenStreetMap road followed (data_pipeline/osm_truth.py).
Optimizer score (NIS_WEIGHT): accuracy and consistency together, score = RMSE_h * (1 + |log10(mean
NIS / dof)|) (ekf.tuning.objective_value). GPS plausibility rule (PLAUSIBILITY): discard any fix the
platform could not have reached at its top speed (ekf.data.MAX_SPEED_MS: 6 m/s on foot, 35 m/s by car).
Preparing the datasets processes raw_data/ if needed and writes the degraded copies
(make_noisy_gps.py): the tuning copy (noise seed 0) and the held-out copies (seeds held_out.HELD_OUT_SEEDS);
both steps are skipped when the files exist. Optimizers, one after another so the GPU serves one at a
time: GA, PSO, DE, GWO and BO, each with its own config (population 100, 1,000 evaluations per seed,
seeds 1-10, BACKEND = "gpu"), each run on its own random stream (ekf.optimizer_rng). The seeds of one
optimizer run side by side and share each GPU pass (ekf.gpu.SeedBatch: 10 x 100 = 1,000 candidates per
pass, about 2.7x faster than one seed at a time); --no-seed-batch runs them one after another. Per dataset:

    1. validation   the first candidates GA scores for seed 1 are scored again by the filterpy
                    reference on the CPU; the run stops if any difference (score, RMSE, NIS) exceeds the
                    tolerance. Candidates that filterpy itself scores differently when started 1e-9 m away
                    (numerically chaotic) are reported and left out; at least half must be checked.
    2. baseline     THETA0 through the same fitness
    3. allan        (ALLAN only) the Allan-variance EKF: THETA0 with the IMU white noise measured at rest (allan.theta),
                    through the same fitness, not searched
    4. GA, PSO, DE, GWO, BO: every seed, then the accounting check (n_evals = n_objective_evals =
                    convergence rows = MAX_EVALS), a warning if a best theta scores differently in the
                    search and in filterpy, and the mean NIS of every incumbent on the GPU
                    (ekf.response), kept as data
    5. the dataset's table and convergence figure

and finally results/<scenario>/summary/: the table over all datasets, the significance, fixed-k convergence and
parameter-spread tables and the summary figures (one panel per dataset); an OpenStreetMap map per dataset
(plot_maps.py); the per-section metrics (plot_sections.py, outages only); and the out-of-sample check
(held_out.py): every tuned theta scored by the CPU reference on new noise draws and on the other iNav-WHU
drive (iNav-WHU) or on the other two car drives (rig); the city drives have no held-out target (raw
GPS, nothing to redraw, and no other drive of the same car); the baseline is scored there with each target's own THETA0 (and the
Allan-variance EKF with its own Allan values, when ALLAN is on).

Resumable: a seed whose runs.csv row, convergence curve and incumbents file are complete and carry
the current ekf.BENCHMARK_VERSION is skipped, so the command can be stopped and started again;
results written by older code are re-run, never reused. Every session is appended to
results/<scenario>/main_manifest.json and everything printed goes to results/<scenario>/main.log.
"""
import argparse
import importlib
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import allan
import ekf
import held_out
import plot_maps
import plot_response
import plot_sections
from make_noisy_gps import SECTION_M, SECTIONS, make_sections, sections_id

SOURCES = ["eth", "inavwhu/playground00", "inavwhu/street00"]
# Scenario outages: raw GPS with the make_noisy_gps.SECTIONS degraded (5 m, 15 m, outage), seed 0.
# Scenario rig: our own car drives (raw_data/rig/, data_pipeline/adapters/rig.py), raw GPS, truth = the
# centre line of the OpenStreetMap road followed (data_pipeline/osm_truth.py).
RIG = ["rig/carA", "rig/carB", "rig/carC"]
# Public car drives in cities, GPS = RTKLIB single point from the raw RINEX, as it is (no added sections:
# the city already degrades it, with gaps up to 111 s and CardiffNav's 35 s tunnel).
URBAN = ["ppc/nagoya_run1", "urbannav/odaiba", "cardiffnav/seq04"]
SCENARIOS = {
    "benchmark": [sections_id(source) for source in SOURCES if source != "eth"] + RIG + URBAN,
    "outages": [sections_id(source) for source in SOURCES],
    "rig": RIG,
}
SCENARIO = "benchmark"
ALLAN_DATASETS = [s for s in SOURCES if s != "eth"] + RIG + URBAN     # the drives of "benchmark"
ALLAN_ROOTS = [Path("results") / s for s in SCENARIOS]                # where allan.py looks for tuned values
ALLAN = False              # run allan.py and the Allan-variance EKF (off: the code is kept, nothing is written)
DATASETS = SCENARIOS[SCENARIO]
# Weight of NIS consistency in the objective per scenario (ekf.tuning.OBJECTIVE): 0 = RMSE_h alone.
NIS_WEIGHT = {"benchmark": 1.0, "outages": 1.0, "rig": 1.0}
# GPS plausibility rule per scenario (ekf.filter.OPTIONS["plausibility"]: discard a fix the platform could
# not have reached since the last accepted one; the top speed is per dataset, ekf.data.MAX_SPEED_MS).
PLAUSIBILITY = {"benchmark": True, "outages": True, "rig": True}
OPTIMIZERS = ["GA", "PSO", "DE", "GWO", "BO"]
LIVE_LOGS = {"PSO": "pso_log.csv", "DE": "de_log.csv", "GWO": "gwo_log.csv", "BO": "bo_log.csv"}   # GA keeps no live log
SMOKE = {"population_size": 4, "max_evals": 8, "seeds": (1, 2), "validate": 4}
SEED_BATCH = True          # run the seeds of an optimizer side by side, sharing each GPU pass (ekf.gpu.SeedBatch)
# GPU s per candidate per EKF step against candidates per pass (RTX 4060 Laptop, 100 s of rig/carB; see ekf.gpu)
STEP_SECONDS = {100: 2.9e-6, 200: 1.9e-6, 500: 1.25e-6, 1000: 1.08e-6}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
class Tee:
    """Copy everything printed into the run log."""

    def __init__(self, path):
        self.file = open(path, "a", encoding="utf-8")
        self.stdout = sys.stdout

    def write(self, text):
        self.stdout.write(text)
        self.file.write(text)
        self.file.flush()

    def flush(self):
        self.stdout.flush()
        self.file.flush()


def git(*args):
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def say(text=""):
    print(text, flush=True)


def config(name):
    return importlib.import_module(f"optimizers.{name}_config")


def population_of(cfg):
    return getattr(cfg, "POPULATION_SIZE", getattr(cfg, "SWARM_SIZE", None))


def budget_of(name, smoke):
    cfg = config(name)
    if smoke:
        return SMOKE["population_size"], SMOKE["max_evals"], SMOKE["seeds"]
    return population_of(cfg), cfg.MAX_EVALS, tuple(cfg.SEEDS)


def check_configs():
    """Same budget and backend for every optimizer, or the comparison is not fair."""
    got = {name: (*budget_of(name, False), getattr(config(name), "BACKEND", None)) for name in OPTIMIZERS}
    if len(set(got.values())) != 1:
        raise SystemExit("The optimizer configs differ (population, max_evals, seeds, backend):\n  "
                         + "\n  ".join(f"{k}: {v}" for k, v in got.items()))
    if next(iter(got.values()))[3] != "gpu":
        raise SystemExit("main.py needs BACKEND = 'gpu' in every config")


def run_allan(smoke):
    """allan.py into results/allan/, and the Allan-variance q per source dataset (allan.allan_q); an error in
    it is printed and the run goes on without the Allan-variance EKF."""
    try:
        return allan.allan_q(allan.main(ALLAN_DATASETS, ALLAN_ROOTS, results_root("allan", smoke)))
    except Exception:
        traceback.print_exc(file=sys.stdout)
        say("  allan.py failed (above); the optimizers are not affected. Rerun it with `python allan.py`.")
        return {}


def results_root(scenario, smoke=False):
    return Path("results_smoke" if smoke else "results") / scenario


def _meta(dataset):
    path = ekf.PROCESSED_DIR / dataset / "meta.json"
    return json.loads(path.read_text()) if path.is_file() else {}


def prepare(datasets):
    """Make sure every dataset is processed: raw_data/ -> processed_data/, then the degraded copies.

    For each source in the scenario: the tuning copy (noise seed 0) and the held-out copies
    (held_out.HELD_OUT_SEEDS), all with the same sections; only the noise in the noisy sections differs.
    A copy is written again when its recorded settings differ from the ones here (the folder name does
    not show them all). Making a copy processes its source from raw_data/ first if needed."""
    for source in SOURCES:
        if sections_id(source) in datasets:
            for seed in (0, *held_out.HELD_OUT_SEEDS):
                got = _meta(sections_id(source, seed)).get("gps_sections", {})
                have = [{k: s.get(k) for k in want} for s, want in zip(got.get("sections", []), SECTIONS)]
                if (got.get("length_m"), got.get("seed"), have) != (SECTION_M, seed, list(SECTIONS)):
                    make_sections(source, seed=seed)
    for ds in datasets:
        if not (ekf.PROCESSED_DIR / ds / "meta.json").is_file():
            ekf.load_data(ds)                           # a clean dataset: processed from raw_data/


def dataset_steps(dataset):
    """IMU predictions and GPS updates per candidate, from the processed files (no EKF run)."""
    folder = ekf.PROCESSED_DIR / dataset
    meta = json.loads((folder / "meta.json").read_text())
    return int(meta["imu_samples"]) - 1, int(meta["gps_samples"]) - 1


def current(row):
    """A results row written by the current code (ekf.BENCHMARK_VERSION); older rows are never reused."""
    v = row.get("benchmark_version", np.nan)
    return not pd.isna(v) and int(v) == ekf.BENCHMARK_VERSION


def seed_state(out, seed, max_evals, population):
    """'done', 'needs_incumbents' or 'run' for one seed of one optimizer."""
    runs = out / "runs.csv"
    conv = out / f"convergence_seed{seed}.csv"
    if not runs.exists() or not conv.exists():
        return "run"
    r = pd.read_csv(runs)
    r = r[r["seed"] == seed]
    if len(r) != 1:
        return "run"
    r = r.iloc[0]
    complete = (current(r) and int(r["n_evals"]) == max_evals and int(r.get("n_objective_evals", -1)) == max_evals
                and int(r.get("population_size", -1)) == population
                and sum(1 for _ in open(conv, encoding="utf-8")) - 1 == max_evals)
    if not complete:
        return "run"
    return "done" if (out / f"incumbents_seed{seed}.csv").exists() else "needs_incumbents"


def drop_log_rows(path, seeds):
    """Remove a seed's rows from an append-only live log before that seed is run again."""
    if path.exists() and path.stat().st_size:
        log = pd.read_csv(path)
        log[~log["seed"].isin(seeds)].to_csv(path, index=False)


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------
def validate(data, out, population, n_candidates, n_workers):
    """GA seed 1, first n_candidates of generation 1: optimizer -> tracker -> GPU vs filterpy."""
    from ekf.gpu import TOL_RMSE, compare_with_cpu
    from optimizers import GA

    summary_path = out / "validation_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        if (summary.get("passed") and summary.get("benchmark_version") == ekf.BENCHMARK_VERSION
                and "n_checked" in summary):            # written with the shifted-start chaos test
            say(f"  validation: already passed (largest difference {summary['max_scaled_diff']:.2e}, "
                f"{summary['n_checked']} of {summary['n_candidates']} candidates checked)")
            return summary
    out.mkdir(parents=True, exist_ok=True)
    n = min(n_candidates, population)
    say(f"  validation: GA seed 1, the first {n} candidates of generation 1, GPU vs filterpy ({n_workers} CPU workers)")
    with ekf.make_cost_fn(data, max_evals=n, backend="gpu") as tracker:
        GA.run_ga(data, tracker, seed=1, population_size=n)   # the same first n draws as the full population
        hist = tracker.convergence()
    thetas = hist[ekf.THETA_NAMES].to_numpy()
    table, summary = compare_with_cpu(data, thetas, n_workers=n_workers)
    table.insert(0, "tracker_fitness", hist["fitness"].to_numpy())
    table["diff_tracker_vs_cpu"] = np.abs(table["tracker_fitness"] - table["cpu_fitness"])
    scaled = table["diff_tracker_vs_cpu"] / np.maximum(1.0, table["cpu_fitness"].abs())
    summary["max_diff_tracker_vs_cpu"] = float(scaled[table["stable"]].max())
    summary["passed"] = bool(summary["passed"] and summary["max_diff_tracker_vs_cpu"] <= TOL_RMSE)
    summary.update(optimizer="GA", seed=1, generation=1, benchmark_version=ekf.BENCHMARK_VERSION)
    table.to_csv(out / "validation_table.csv", index=False)
    summary_path.write_text(json.dumps(summary, indent=2))
    if summary["n_unstable_excluded"]:
        say(f"  validation: {summary['n_unstable_excluded']} numerically chaotic candidate(s) left out of the "
            f"tolerance check: started {summary['chaos_shift_m']:g} m away, filterpy itself moves their score by up "
            f"to {summary['max_shift_scaled_diff_unstable']:.2g} (relative), as rounding decides them on any backend "
            f"(|GPU - CPU| up to {summary['max_diff_fitness_unstable']:.3g})")
    say(f"  validation: largest |GPU - CPU| of the score and RMSEs {summary['max_scaled_diff']:.2e} (m up to 1 m, "
        f"relative above), {summary['n_checked']} of {summary['n_candidates']} candidates checked -> "
        f"{'PASSED' if summary['passed'] else 'FAILED'} (tolerance {TOL_RMSE:g})")
    return summary


def fixed(data, out, name, theta, rmse_base=None):
    """One EKF run of a fixed theta through the same fitness: baseline (THETA0, rmse_base None) or allan
    (THETA0 with the Allan-variance q). Not searched, so not held to the search box."""
    if (out / "runs.csv").exists():
        r = pd.read_csv(out / "runs.csv").iloc[0]
        if current(r) and np.allclose(r[list(ekf.THETA_NAMES)].to_numpy(float), theta):
            say(f"  {name}: already done (RMSE_h {r['rmse_h']:.4f} m, raw GPS {r['rmse_gps']:.4f} m)")
            return {"rmse_h": float(r["rmse_h"]), "rmse_gps": float(r["rmse_gps"])}
        (out / "runs.csv").unlink()                     # older code or another theta: score it again
    rmse_gps = ekf.gps_rmse(data)
    with ekf.make_cost_fn(data, max_evals=1, lower=np.minimum(ekf.LOWER, theta),
                          upper=np.maximum(ekf.UPPER, theta)) as tracker:
        tracker(theta)
        row, _ = ekf.run_summary(data, tracker, name, 0, rmse_gps=rmse_gps, rmse_baseline=rmse_base,
                                 population_size=1)
        rmse_base = row["rmse_h"] if rmse_base is None else rmse_base
        if name == "baseline":
            row.update(delta_vs_baseline=0.0, improvement_vs_baseline_pct=0.0)
        ekf.save_run(out, row, tracker)
    say(f"  {name}: score {row['fitness']:.4f}, RMSE_h {row['rmse_h']:.4f} m, mean NIS {row['mean_nis']:.2f} "
        f"(consistent: {row['nis_dof']}; degraded sections {row['mean_nis_degraded']:.2f}, rest {row['mean_nis_clean']:.2f}), "
        f"raw GPS {rmse_gps:.4f} m last fix held ({row['rmse_gps_interp']:.4f} m interpolated)")
    return {"rmse_h": row["rmse_h"], "rmse_gps": rmse_gps}


def step_seconds(per_pass):
    """GPU seconds per candidate and EKF step for a pass of per_pass candidates (from STEP_SECONDS)."""
    sizes = sorted(STEP_SECONDS)
    return float(np.interp(np.log(per_pass), np.log(sizes), [STEP_SECONDS[k] for k in sizes]))


def run_optimizer(name, data, out, smoke, seed_batch=SEED_BATCH):
    population, max_evals, seeds = budget_of(name, smoke)
    states = {s: seed_state(out, s, max_evals, population) for s in seeds}
    to_run = [s for s, st in states.items() if st == "run"]
    say(f"\n  ---- {name}: population {population}, {max_evals} evaluations x seeds {list(seeds)} ----")
    say("  seeds: " + ", ".join(f"{s} {st}" for s, st in states.items()))
    t0 = time.perf_counter()
    if to_run:
        if name in LIVE_LOGS:
            drop_log_rows(out / LIVE_LOGS[name], to_run)
        for s in to_run:                                # an incumbents file belongs to the run it was made from
            (out / f"incumbents_seed{s}.csv").unlink(missing_ok=True)
        module = importlib.import_module(f"optimizers.{name}")
        kwargs = dict(max_evals=max_evals, out_dir=out, population_size=population, n_workers=1, backend="gpu",
                      data=data)
        if seed_batch and len(to_run) > 1:
            from ekf.gpu import SeedBatch
            say(f"  seeds {to_run} side by side: {population} x {len(to_run)} candidates per GPU pass")
            batch = SeedBatch()
            with ekf.reuse_evaluations():               # one THETA0 baseline run for all the seeds
                batch.run({s: (lambda s=s: module.run_experiment(seeds=(s,), **kwargs)) for s in to_run})
            say(f"  {len(batch.passes)} GPU passes, {min(batch.passes)}-{max(batch.passes)} candidates each")
        else:
            module.run_experiment(seeds=tuple(to_run), **kwargs)
    t_search = time.perf_counter() - t0

    from ekf.gpu import TOL_RMSE
    checks = []
    runs = pd.read_csv(out / "runs.csv")
    for s in seeds:
        r = runs[runs["seed"] == s].iloc[0]
        n_curve = sum(1 for _ in open(out / f"convergence_seed{s}.csv", encoding="utf-8")) - 1
        ok = int(r["n_evals"]) == int(r["n_objective_evals"]) == n_curve == max_evals
        # the reported score is filterpy's; the search saw the GPU's. They differ by more than rounding only
        # if the best theta is numerically chaotic, and then the search may have picked it on a lucky draw.
        gap = abs(float(r["search_vs_final_diff"])) / max(1.0, abs(float(r["fitness"])))
        checks.append({"seed": s, "n_evals": int(r["n_evals"]), "n_objective_evals": int(r["n_objective_evals"]),
                       "convergence_rows": n_curve, "ok": bool(ok),
                       "search_vs_final_scaled": gap, "best_reproducible": bool(gap <= TOL_RMSE)})
        if not ok:
            raise SystemExit(f"{name} seed {s}: evaluation accounting failed ({checks[-1]})")
    loose = [c["seed"] for c in checks if not c["best_reproducible"]]
    if loose:
        say(f"  WARNING {name}: the best theta of seed(s) {loose} scores differently on the GPU and in filterpy "
            f"(more than {TOL_RMSE:g}, relative): it is numerically chaotic, see search_vs_final_diff in runs.csv")

    need = [s for s in seeds if not (out / f"incumbents_seed{s}.csv").exists()]
    t1 = time.perf_counter()
    if need:
        curves = {s: pd.read_csv(out / f"convergence_seed{s}.csv") for s in need}
        from ekf import response
        n_inc = sum(len(response.incumbents(c)) for c in curves.values())
        say(f"  mean NIS of {n_inc} incumbents (seeds {need}) on the GPU")
        for s, table in response.incumbent_nis(data, curves).items():
            table.to_csv(out / f"incumbents_seed{s}.csv", index=False)
    t_inc = time.perf_counter() - t1
    best = runs.loc[runs["fitness"].idxmin()]
    say(f"  {name} done: best seed {int(best['seed'])} score {best['fitness']:.4f}, RMSE_h {best['rmse_h']:.4f} m, "
        f"mean NIS {best['mean_nis']:.2f}; "
        f"search {t_search / 60:.1f} min, incumbents {t_inc / 60:.1f} min")
    return {"seeds_run": to_run, "search_s": t_search, "incumbents_s": t_inc, "checks": checks}


def plan(datasets, root, smoke, seed_batch=SEED_BATCH):
    population, max_evals, seeds = budget_of("GA", smoke)
    per_pass = population * (len(seeds) if seed_batch else 1)
    say(f"Plan (estimate from the dataset sizes; GPU time scales with EKF steps per candidate; {per_pass} "
        f"candidates per GPU pass{', seeds side by side' if seed_batch else ''}):")
    total = 0.0
    for ds in datasets:
        n_pred, n_upd = dataset_steps(ds)
        per_cand = (n_pred + n_upd) * step_seconds(per_pass)
        evals = max_evals * sum(seed_state(root / ds / o, s, max_evals, population) != "done"
                                for o in OPTIMIZERS for s in seeds)     # finished seeds are reused
        search = evals * per_cand
        extra = 0.05 * search                       # baseline, validation, re-scoring, incumbents' NIS
        total += search + extra
        say(f"  {ds:<22} {n_pred:>7,} predictions + {n_upd:>6,} GPS updates per candidate "
            f"(~{per_cand:.2f} s on the GPU); {evals:,} evaluations -> ~{(search + extra) / 3600:.1f} h")
    say(f"  total ~{total / 3600:.1f} h (an estimate, not a measurement)")


# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--scenario", default=SCENARIO, choices=list(SCENARIOS),
                   help=f"which datasets and results/<scenario>/ (default {SCENARIO})")
    p.add_argument("--datasets", nargs="+", help="default: the scenario's datasets")
    p.add_argument("--optimizers", nargs="+", default=OPTIMIZERS, choices=OPTIMIZERS)
    p.add_argument("--plan", action="store_true", help="print the plan and a time estimate, run nothing")
    p.add_argument("--plots-only", action="store_true", help="only rebuild tables and figures from the results")
    p.add_argument("--smoke", action="store_true", help="tiny budget into results_smoke/")
    p.add_argument("--validate-candidates", type=int, default=24,
                   help="candidates in each dataset's GPU vs filterpy check")
    p.add_argument("--validate-workers", type=int, default=max(1, min(12, (os.cpu_count() or 2) - 2)))
    p.add_argument("--no-seed-batch", dest="seed_batch", action="store_false", default=SEED_BATCH,
                   help="run the seeds of an optimizer one after another (one population per GPU pass)")
    p.add_argument("--allow-any-branch", action="store_true")
    a = p.parse_args()
    a.datasets = a.datasets or SCENARIOS[a.scenario]
    ekf.tuning.OBJECTIVE["nis_weight"] = NIS_WEIGHT[a.scenario]
    ekf.filter.OPTIONS["plausibility"] = PLAUSIBILITY[a.scenario]

    if not a.smoke:
        check_configs()
    if not a.plots_only:
        prepare(a.datasets)
    if a.plan:
        plan(a.datasets, results_root(a.scenario, a.smoke), a.smoke, a.seed_batch)
        return
    root = results_root(a.scenario, a.smoke)
    if a.plots_only:
        plot_response.build_all(root, a.datasets, a.optimizers)
        plot_maps.main(a.datasets, root)
        plot_sections.main(a.datasets, root)
        held_out.main(a.datasets, root, a.optimizers)    # scores only what held_out.csv is missing
        if ALLAN:
            run_allan(a.smoke)
        return

    branch = git("rev-parse", "--abbrev-ref", "HEAD")
    if branch != "main" and not a.allow_any_branch:
        raise SystemExit(f"main.py runs from the main branch (it needs the data, the filter and all five optimizers); "
                         f"current branch is {branch!r}. Check out main or pass --allow-any-branch.")
    import torch
    from ekf import gpu
    if not torch.cuda.is_available():
        raise SystemExit("No CUDA GPU visible to PyTorch; main.py uses the GPU backend.")

    root.mkdir(parents=True, exist_ok=True)
    lock = root / ".main.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit(f"{lock} exists: another main.py is running (delete it if none is).")
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)

    sys.stdout = Tee(root / "main.log")
    session = {"started": datetime.now().isoformat(timespec="seconds"), "scenario": a.scenario, "smoke": a.smoke,
               "datasets": a.datasets, "optimizers": a.optimizers,
               "git": {"branch": branch, "commit": git("rev-parse", "HEAD"),
                       "dirty": bool(git("status", "--porcelain", "--untracked-files=no"))},
               "environment": {"python": platform.python_version(), "numpy": np.__version__,
                               "torch": torch.__version__, "cuda": torch.version.cuda,
                               "gpu": torch.cuda.get_device_name(0)},
               "filter_options": dict(ekf.filter.OPTIONS), "objective": dict(ekf.tuning.OBJECTIVE),
               "configs": {o: {k: getattr(config(o), k) for k in dir(config(o)) if k.isupper()} for o in a.optimizers},
               "budget_override": SMOKE if a.smoke else None, "seed_batch": a.seed_batch, "datasets_done": {}}
    manifest_path = root / "main_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"sessions": []}
    manifest["sessions"].append(session)

    def save_manifest():
        manifest_path.write_text(json.dumps(manifest, indent=2, default=str))

    save_manifest()
    t_all = time.perf_counter()
    try:
        say(f"\n######## main.py {session['started']} | {a.scenario}: {', '.join(a.datasets)} | {', '.join(a.optimizers)} | "
            f"GPU {session['environment']['gpu']} ########")
        allan_q = {}
        if ALLAN:
            say("\n==================== Allan variance of the IMU at rest (allan.py) ====================")
            allan_q = run_allan(a.smoke)
        for ds in a.datasets:
            t_ds = time.perf_counter()
            n_pred, n_upd = dataset_steps(ds)
            say(f"\n==================== {ds}: {n_pred:,} predictions + {n_upd:,} GPS updates per candidate "
                f"====================")
            data = ekf.load_data(ds)
            out = root / ds
            val = validate(data, out / "validation", budget_of("GA", a.smoke)[0],
                           SMOKE["validate"] if a.smoke else a.validate_candidates, a.validate_workers)
            if not val["passed"]:
                raise SystemExit(f"{ds}: GPU vs filterpy validation failed; see {out / 'validation'}")
            info = {"theta0": dict(zip(ekf.THETA_NAMES, data["theta0"].tolist())),
                    "max_speed_ms": ekf.filter.OPTIONS["max_speed_ms"],
                    "validation": val, "baseline": fixed(data, out / "baseline", "baseline", ekf.THETA0),
                    "optimizers": {}}
            theta_allan = allan.theta(ds, data, allan_q)
            if theta_allan is None and ALLAN:
                say("  allan: no Allan-variance values for this IMU (see results/allan/allan.md); skipped")
            elif theta_allan is not None:
                info["allan"] = fixed(data, out / "allan", "allan", theta_allan, info["baseline"]["rmse_h"])
                info["theta_allan"] = dict(zip(ekf.THETA_NAMES, theta_allan.tolist()))
            for name in a.optimizers:
                info["optimizers"][name] = run_optimizer(name, data, out / name, a.smoke, a.seed_batch)
                session["datasets_done"][ds] = info
                save_manifest()
            plot_response.dataset_figures(out, ds, a.optimizers)
            info["wall_clock_s"] = time.perf_counter() - t_ds
            save_manifest()
            gpu.clear_cache()
            say(f"  {ds} finished in {info['wall_clock_s'] / 3600:.2f} h")
        plot_response.summary(root, a.datasets, a.optimizers)
        plot_maps.main(a.datasets, root)
        plot_sections.main(a.datasets, root)
        t_ho = time.perf_counter()
        say("\n==================== out-of-sample check (held_out.py, CPU reference) ====================")
        held_out.main(a.datasets, root, a.optimizers)
        session["held_out_s"] = time.perf_counter() - t_ho
        if ALLAN:
            say("\n==================== Allan variance, with the tuned values (allan.py) ====================")
            run_allan(a.smoke)
        session["finished"] = datetime.now().isoformat(timespec="seconds")
        session["wall_clock_s"] = time.perf_counter() - t_all
        save_manifest()
        say(f"\nAll done in {session['wall_clock_s'] / 3600:.2f} h. Summary: {root / 'summary'}")
    finally:
        if isinstance(sys.stdout, Tee):
            sys.stdout.file.close()
            sys.stdout = sys.stdout.stdout
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
