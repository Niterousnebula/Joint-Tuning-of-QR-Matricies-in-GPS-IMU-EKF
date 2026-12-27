"""Configuration for Differential Evolution (DE). Shared EKF files are untouched."""

# 100 candidates: initial population + 9 trial generations = 1,000 evaluations per seed
POPULATION_SIZE = 100
MAX_EVALS = 1000
SEEDS = tuple(range(1, 11))   # 10 seeds; each run draws from ekf.optimizer_rng(name, seed)
N_WORKERS = 1              # CPU backend only
BACKEND = "gpu"            # "gpu": each generation is one batched EKF pass; "cpu": filterpy reference

# Canonical DE/rand/1/bin controls
DIFFERENTIAL_WEIGHT = 0.7  # mutation scale F
CROSSOVER_RATE = 0.9       # binomial crossover probability CR

OUTPUT_DIR = "results/DE"     # standalone runs: results/[<dataset>/]DE
