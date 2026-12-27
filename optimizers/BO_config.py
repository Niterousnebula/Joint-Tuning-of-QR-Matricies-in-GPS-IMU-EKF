"""Configuration for Bayesian Optimization (BO). Shared EKF files are untouched.

Theory and equations: docs/BAYESIAN_OPTIMIZATION.md.
"""

# Same budget as GA, PSO, DE and GWO: an initial design of 100 plus 9 batches of 100 = 1,000 evaluations
# per seed. Each batch is one batched EKF pass on the GPU, exactly like one generation of the others.
POPULATION_SIZE = 100       # batch size q (and the size of the initial design)
MAX_EVALS = 1000
SEEDS = tuple(range(1, 11))   # 10 seeds; each run draws from ekf.optimizer_rng(name, seed)
N_WORKERS = 1               # CPU backend only
BACKEND = "gpu"             # "gpu": each batch is one batched EKF pass; "cpu": filterpy reference

# Surrogate: Gaussian process, Matern-5/2 kernel with one length scale per parameter (ARD), fitted on
# y = log(score). Hyperparameters by maximum marginal likelihood (L-BFGS-B, analytic gradient).
GP_RESTARTS = 3             # random restarts of the hyperparameter fit (plus a warm start from the last fit)
LENGTH_SCALE_BOUNDS = (0.01, 20.0)      # in the unit cube the parameters are mapped into
SIGNAL_VAR_BOUNDS = (1e-2, 1e2)         # on standardised y
NOISE_VAR_BOUNDS = (1e-6, 1.0)          # on standardised y; absorbs the roughness of the score surface
FAILED_PENALTY_LOG = 1.0    # a failed EKF run enters the GP as max(log score of the runs that worked) + this

# Acquisition: expected improvement (EI) with a small exploration margin, maximised over a candidate
# pool. The batch of q points is picked one at a time with the Kriging believer: each pick is added to
# the GP as if it had returned its posterior mean, which leaves the mean unchanged and removes the
# variance it explains, so the next pick goes elsewhere.
EI_XI = 0.01                # exploration margin, in standard deviations of y
POOL_GLOBAL = 2048          # scrambled Sobol points over the whole box
POOL_LOCAL = 3072           # Gaussian perturbations around the best points found so far
LOCAL_TOP_K = 10            # ... around this many of the best points
LOCAL_SIGMAS = (0.01, 0.03, 0.1)   # perturbation scales, as a fraction of each parameter's range

OUTPUT_DIR = "results/BO"   # standalone runs: results/[<dataset>/]BO
LOG_FILE = "bo_log.csv"     # in OUTPUT_DIR; one row per evaluation, written live
