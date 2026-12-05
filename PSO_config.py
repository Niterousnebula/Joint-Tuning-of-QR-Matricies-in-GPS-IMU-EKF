"""Configuration for Particle Swarm Optimization (PSO).

These settings apply only to PSO.py. The shared EKF, data loader and fitness function
remain in the existing `ekf` package and are not modified by this file.
"""

# Experiment budget (same as GA, DE, GWO and BO: 1,000 evaluations per seed, 10 seeds)
SWARM_SIZE = 100            # 100 particles x 10 iterations = 1,000 evaluations
MAX_EVALS = 1000
SEEDS = tuple(range(1, 11))   # 10 seeds; each run draws from ekf.optimizer_rng(name, seed)
N_WORKERS = 1               # CPU backend only
BACKEND = "gpu"             # "gpu": each iteration is one batched EKF pass; "cpu": filterpy reference

# PSO coefficients (global-best topology, linearly decreasing inertia)
INERTIA_START = 0.90        # w at the first iteration
INERTIA_END = 0.40          # w at the last iteration
COGNITIVE = 1.49445         # c1, pull toward each particle's personal best
SOCIAL = 1.49445            # c2, pull toward the swarm's global best
VELOCITY_CLAMP_FRACTION = 0.20   # |v| limit as a fraction of each parameter's bound range

# Output
OUTPUT_DIR = "results/PSO"     # standalone runs: results/[<dataset>/]PSO
LOG_FILE = "pso_log.csv"    # in OUTPUT_DIR; one row per evaluation, written live
