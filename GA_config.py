"""Configuration for the Genetic Algorithm (GA).

These settings apply only to GA.py. The shared EKF, data loader and fitness function
remain in the existing `ekf` package and are not modified by this file.
"""

# Experiment budget: 1,000 evaluations per seed: the initial 100, then 98 new children per
# generation (the 2 elites keep their scores and are not re-scored)
POPULATION_SIZE = 100
MAX_EVALS = 1000
SEEDS = tuple(range(1, 11))   # 10 seeds; each run draws from ekf.optimizer_rng(name, seed)
N_WORKERS = 1             # CPU backend only
BACKEND = "gpu"           # "gpu": each generation is one batched EKF pass; "cpu": filterpy reference

# GA operators
TOURNAMENT_SIZE = 3
ELITE_COUNT = 2
CROSSOVER_PROBABILITY = 0.90
BLX_ALPHA = 0.50
MUTATION_PROBABILITY = 0.20       # probability of mutating each gene
MUTATION_SIGMA_FRACTION = 0.10    # sigma as a fraction of each parameter's bound range

# Output
OUTPUT_DIR = "results/GA"     # standalone runs: results/[<dataset>/]GA
