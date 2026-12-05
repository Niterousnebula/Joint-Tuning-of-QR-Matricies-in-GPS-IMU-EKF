# Bayesian Optimization for joint Q/R tuning

`BO.py` and `BO_config.py` implement Bayesian Optimization (BO), the third optimizer family in the project scope (`btp_scope.pdf`, slides 8, 12 and 23; refs [9]–[12]). It tunes the same 7 parameters of the same 16-state GPS–IMU EKF as GA, PSO, DE and GWO. It uses the same objective, bounds, budget, seeds and GPU evaluator, so its results go into the same tables.

## 1. Why BO for this problem

One evaluation of the objective is a complete EKF run over a whole drive. That is 27,000 IMU steps on ETH and about 265,000 on iNav-WHU, or 0.1–0.7 s of GPU time per candidate in a batch of 100. The objective has no gradient, it is not convex, and it is rough. The evolutionary methods use each score only to rank one population; once a generation has been selected, the scores are discarded.

BO keeps **every** score. It fits a probabilistic model (a *surrogate*) of the objective over the whole search box to all candidates scored so far. It then spends each new evaluation where the model says an improvement is most likely or largest. The scope slides put it this way: "uses previous trials to select promising Q/R values"; "fewer trials may be needed" [9, 10]; "sensitive to the objective/search setup" [10, 11].

## 2. The optimization problem

The decision vector holds the log10 noise parameters (`ekf.THETA_NAMES`):

$$
\theta = [\log_{10} q_{acc},\ \log_{10} q_{gyro},\ \log_{10} q_{b_a},\ \log_{10} q_{b_g},\ \log_{10} r_{xy},\ \log_{10} r_z,\ \log_{10} r_{vel}] \in \Theta = [\ell, u] \subset \mathbb{R}^7
$$

The box is $\Theta = \theta_0 \pm [4,4,4,4,3,3,3]$ (± [3,3,3,3,2,2,2] in benchmark version 1), centred on the dataset's `THETA0`, restricted to the parameters that act on the dataset: all 7 on ETH, 6 on iNav-WHU (no GPS velocity, so no `log_r_vel`; `ekf.active_parameters`). BO works in that space, so its GP has one length scale per searched parameter. From θ the filter builds

$$
Q_c = \mathrm{diag}(q_{acc} I_3,\ q_{gyro} I_3,\ q_{b_a} I_3,\ q_{b_g} I_3),\qquad Q_k = G\,Q_c\,G^\top \Delta t_k,\qquad
R = \mathrm{diag}(r_{xy}, r_{xy}, r_z, r_{vel}, r_{vel}, r_{vel}).
$$

BO minimises the same score as every other optimizer (`ekf.tuning.objective_value`):

$$
J(\theta) = \mathrm{RMSE}_h(\theta)\,\Bigl(1 + w\,\Bigl|\log_{10}\frac{\overline{\mathrm{NIS}}(\theta)}{\mathrm{dof}}\Bigr|\Bigr),\qquad w = 1,
$$

with $J = 10^6$ (`PENALTY`) for a run that diverges. $J$ is a black box: the only access is a full EKF run.

## 3. The algorithm

```
U ← [THETA0] ∪ LatinHypercube(q − 1)                   initial design, in the unit cube
y ← log J(ℓ + U·(u − ℓ))                               one batched EKF pass (q candidates)
repeat until the budget of 1,000 evaluations is used:
    fit a GP to (U, y)                                  §5, §6
    C ← candidate pool (global Sobol + local around the best points)   §8
    pick q points of C by expected improvement, one at a time, with the Kriging believer   §7, §9
    score the q points in one batched EKF pass; append them to (U, y)
return the best θ scored (it is re-scored on the CPU filterpy reference, as for every optimizer)
```

With q = 100 this is 1 + 9 batches = 1,000 evaluations, the same "population 100 × 10" budget as the others. Each batch is one `FitnessTracker.evaluate_many` call, which is one GPU pass.

## 4. Transformations

- **Inputs.** The GP works in the unit cube, $x = (\theta - \ell) \oslash (u - \ell) \in [0,1]^7$. One length-scale scale then fits all parameters.
- **Output.** The GP models $y = \ln J$. J spans several orders of magnitude (on ETH, 16 m for the best candidates and 7,000+ m when the outage drift explodes). A Gaussian model of J itself would spend all its flexibility on the bad region. The log also matches the multiplicative structure of J.
- **Failed runs.** A diverged run has no finite score. It enters as $y = \max(y_{\text{working}}) + 1$, one e-fold worse than the worst run that worked (`FAILED_PENALTY_LOG`). Putting $\ln 10^6$ there would distort the model.
- **Standardisation.** $\tilde y = (y - \bar y)/s_y$ before every fit, so the hyperparameter bounds mean the same thing on every dataset.

## 5. Gaussian-process surrogate

The prior is $f \sim \mathcal{GP}(0, k)$ on standardised y, with observations $\tilde y_i = f(x_i) + \varepsilon_i$, $\varepsilon_i \sim \mathcal N(0, \sigma_n^2)$.

**Kernel:** Matérn 5/2 with automatic relevance determination (one length scale $\ell_j$ per parameter):

$$
k(x, x') = \sigma_f^2\Bigl(1 + \sqrt5\,r + \tfrac53 r^2\Bigr)e^{-\sqrt5\,r},\qquad r = \sqrt{\sum_{j=1}^{7}\frac{(x_j - x'_j)^2}{\ell_j^2}}.
$$

Why these choices:
- **Matérn 5/2:** its sample paths are twice differentiable. That is smooth enough to extrapolate, but not as smooth as the squared-exponential kernel, which is known to be over-confident on real objectives.
- **ARD:** gives each parameter its own length scale. A large $\ell_j$ means the score hardly depends on $\theta_j$. On iNav-WHU `log_r_vel` has no effect at all (no GPS velocity), and ARD learns that rather than wasting samples on it.
- **The noise term $\sigma_n^2$:** the EKF is deterministic, but the score surface is rough. On ETH, tiny changes in θ move the outage drift by tens of metres, which `REVIEW.md` §I3 calls chaotic. The noise term lets the GP treat that roughness as noise rather than interpolating every wiggle.

**Posterior.** With $X = \{x_i\}_{i=1}^n$, $K = k(X,X) + \sigma_n^2 I = LL^\top$ (Cholesky) and $\alpha = K^{-1}\tilde y$, the latent posterior at a point $x$ is

$$
\mu(x) = k(x, X)\,\alpha,\qquad
\sigma^2(x) = k(x,x) - v^\top v,\quad v = L^{-1}k(X, x),
$$

and between two points

$$
\Sigma(x, x') = k(x, x') - v(x)^\top v(x').
$$

`GaussianProcess.posterior` returns μ, σ² and $V = L^{-1}k(X, C)$ for a whole pool $C$ at once.

## 6. Hyperparameters by maximum marginal likelihood

The hyperparameters $p = [\ln \ell_1, \dots, \ln \ell_7, \ln\sigma_f^2, \ln\sigma_n^2]$ minimise the negative log marginal likelihood

$$
\mathcal L(p) = \tfrac12\,\tilde y^\top K^{-1}\tilde y + \sum_i \ln L_{ii} + \tfrac n2 \ln 2\pi,
$$

whose gradient is

$$
\frac{\partial\mathcal L}{\partial p_m} = \tfrac12\,\mathrm{tr}\Bigl((K^{-1} - \alpha\alpha^\top)\,\frac{\partial K}{\partial p_m}\Bigr),
$$

with, for the Matérn 5/2 kernel ($s_j = (x_j - x'_j)^2/\ell_j^2$, so $r^2 = \sum_j s_j$),

$$
\frac{\partial K}{\partial \ln \ell_j} = \tfrac53\,\sigma_f^2\,(1 + \sqrt5\,r)\,e^{-\sqrt5 r}\,s_j,\qquad
\frac{\partial K}{\partial \ln\sigma_f^2} = K_f,\qquad
\frac{\partial K}{\partial \ln\sigma_n^2} = \sigma_n^2 I.
$$

(From $dk/dr = -\tfrac53\sigma_f^2\, r(1+\sqrt5 r)e^{-\sqrt5 r}$ and $\partial r/\partial\ln\ell_j = -s_j/r$; the $r$ cancels, so there is no singularity at $r = 0$.)

The fit uses L-BFGS-B in log space within these bounds:
- $\ell_j \in [0.01, 20]$
- $\sigma_f^2 \in [10^{-2}, 10^2]$
- $\sigma_n^2 \in [10^{-6}, 1]$

It starts from the previous batch's optimum (warm start), from a default, and from `GP_RESTARTS` = 3 random points, and keeps the best. The analytic gradient agrees with finite differences to 3 × 10⁻⁶ (relative).

## 7. Acquisition: expected improvement

The incumbent is $\tilde y^\* = \min_i \mu(x_i)$, the lowest *posterior mean* at a scored point. For a candidate with $f(x) \sim \mathcal N(\mu, \sigma^2)$, the improvement over it (with a small margin ξ) is $I(x) = \max(\tilde y^\* - \xi - f(x),\, 0)$. Its expectation has the closed form

$$
\mathrm{EI}(x) = (\tilde y^\* - \xi - \mu)\,\Phi(z) + \sigma\,\varphi(z) = \sigma\,h(z),\qquad
z = \frac{\tilde y^\* - \xi - \mu}{\sigma},\quad h(z) = \varphi(z) + z\,\Phi(z).
$$

EI is large where the predicted mean is low (exploitation) or the uncertainty is high (exploration). It needs no tuning beyond ξ = 0.01 standard deviations (`EI_XI`).

**Why the posterior-mean incumbent.** With a noise term in the GP, the lowest *observed* $\tilde y$ is biased low: it is the luckiest draw, and the model itself does not believe it. Using it as $\tilde y^\*$ makes every point look like a weak candidate, so EI collapses to pure variance-seeking. On ETH, the first version of `BO.py` used $\min \tilde y$ and scored 62.4 on seed 1. With the plug-in incumbent $\min_i \mu(x_i)$, which is standard for noisy BO, it scores 30.4. This was the only change made after looking at a benchmark result. It is a textbook choice, not a fit to ETH.

**Numerically stable log EI.** Late in a run, EI underflows to 0 almost everywhere (values of 10⁻⁶⁰ occur), and argmax EI becomes arbitrary. BO maximises $\ln\mathrm{EI} = \ln\sigma + \ln h(z)$, which ranks candidates in the same order, using

$$
\ln h(z) =
\begin{cases}
\ln(\varphi(z) + z\Phi(z)) & z \ge -1\\[2pt]
\ln\varphi(z) + \mathrm{log1p}\bigl(z\sqrt{\pi/2}\;\mathrm{erfcx}(-z/\sqrt2)\bigr) & -10^3 \le z < -1\\[2pt]
\ln\varphi(z) - 2\ln|z| & z < -10^3
\end{cases}
$$

The middle line uses $\Phi(z)/\varphi(z) = \sqrt{\pi/2}\,\mathrm{erfcx}(-z/\sqrt2)$, the Mills ratio, to avoid computing $\Phi(z)$ when it underflows. The last line is the leading term of the asymptotic series. Checked against 50-digit arithmetic for z from 3 to −5,000, the maximum relative error is 10⁻¹⁴.

## 8. Candidate pool

The acquisition is maximised over a finite pool $C$ that is redrawn every batch (5,120 points):
- **Global:** 2,048 scrambled Sobol points over the whole cube (low-discrepancy, so no region is left out).
- **Local:** 3,072 Gaussian perturbations of the 10 best points scored so far, at three scales σ = 0.01, 0.03 and 0.1 of each parameter's range, clipped to the box.

A pool replaces gradient-based maximisation of EI. EI is highly multimodal, and the pool makes the batch selection of §9 exact and cheap. The local points give the resolution that 2,048 global points cannot give in 7-D.

## 9. Selecting a batch of q points: the Kriging believer

The GPU scores 100 candidates for nearly the same cost as one, so BO must propose q = 100 points per round. Taking the 100 best EI values of one model would cluster them at one peak. The **Kriging believer** picks them one at a time. After each pick, it pretends that the point has already been scored and returned its posterior mean, then recomputes EI.

**The mean does not move.** Conditioning on the "observation" $f(c_j) = \mu(c_j)$ adds $\Sigma(\cdot, c_j)\,\Sigma(c_j,c_j)^{-1}(\mu(c_j) - \mu(c_j)) = 0$ to the mean. The posterior mean is unchanged everywhere.

**The covariance is conditioned** on the noise-free value $f(c_j)$:

$$
\Sigma_t(x, x') = \Sigma_{t-1}(x, x') - \frac{\Sigma_{t-1}(x, c_j)\,\Sigma_{t-1}(c_j, x')}{\Sigma_{t-1}(c_j, c_j)}.
$$

Restricted to the pool, this is one step of a **pivoted Cholesky factorisation** of the posterior covariance over C. Only one column per pick is ever formed:

$$
\Sigma_0(C, c_j) = k(C, c_j) - V^\top V_{:,j},\qquad
u_t = \frac{\Sigma_0(C, c_j) - \sum_{s<t} u_s\,u_s[j]}{\sqrt{\sigma^2_{t-1}(c_j)}},\qquad
\sigma^2_t = \sigma^2_{t-1} - u_t^2 .
$$

After a point is picked its variance is 0, so its EI is 0 and it cannot be picked twice. Points close to it lose variance in proportion to their correlation with it, which pushes the next pick elsewhere. Each pick costs $O(nM + tM)$ for n observations and M pool points. `select_batch` gives exactly the same batch as refitting the GP with the fantasy points appended (verified on a 400-point pool).

## 10. Fair-comparison alignment with GA, PSO, DE and GWO

| | GA / PSO / DE / GWO | BO |
|---|---|---|
| Decision vector, bounds | log10 of the active parameters (7 on ETH, 6 on iNav-WHU), THETA0 ± (4, 4, 4, 4, 3, 3, 3) | same |
| Objective | `ekf.fitness` through `FitnessTracker` | same |
| Budget per seed | 1,000 evaluations, 100 per GPU pass | 1,000: initial design 100 + 9 batches of 100 |
| Seeds | 1–10, each optimizer on its own stream (`ekf.optimizer_rng`) | same |
| THETA0 in the first population | yes (PSO since version 2) | yes |
| Final θ | best scored, re-scored on the CPU reference | same |
| Compute counted | T_total includes the optimizer's own work between GPU calls | same; this includes the GP fits (about 1–30 s per batch) |

`main.py` checks that every config has the same population, budget, seeds and backend (`check_configs`). BO passes that check, so it runs in the same benchmark (`OPTIMIZERS` in `main.py`, colour purple in the figures).

## 11. Cost of the surrogate

| Step | Cost | Measured (ETH, 7-D) |
|---|---|---|
| Likelihood and gradient | $O(n^3 + d\,n^2)$ per evaluation | grows with n |
| GP fit with restarts | a few hundred likelihood evaluations | about 1 s at n = 100, about 20–30 s at n = 900 |
| Posterior over the pool | $O(n^2 M)$ | under 1 s |
| Batch of q picks | $O(q(nM + qM))$ | under 1 s |

Measured over the full benchmark (§14.3): 59–85 s per seed in total, against 106 s of GPU time per seed on ETH (+72 %) and 732–772 s on iNav-WHU (+9 %).

## 12. Verification

| Check | Result |
|---|---|
| Analytic likelihood gradient vs finite differences | max relative difference 2.9 × 10⁻⁶ |
| GP accuracy on a known 7-D function (300 training points, 500 test points) | R² = 0.995 |
| `select_batch` vs brute-force Kriging believer (GP refitted with the fantasies) | identical batch |
| log EI vs 50-digit arithmetic, z ∈ [−5000, 3] | max relative error 9.7 × 10⁻¹⁵ |
| Full loop on a known 7-D bowl (optimum 1.0), 300 evaluations | BO 1.003, uniform random search 2.70 |
| Budget accounting in `main.py` (n_evals = n_objective_evals = convergence rows = 1,000) | checked by `main.py` for every seed |

## 13. Running it

```bash
python BO.py --dataset eth_outages_s0                       # 5 seeds, GPU, results/eth_outages_s0/BO/
python BO.py --dataset inavwhu/street00_outages_s0 --seeds 1
python BO.py --max-evals 40 --population-size 8 --seeds 0 --backend cpu --out results/BO_smoke
python main.py --optimizers BO                              # BO in the full benchmark (resumable)
python main.py --plots-only                                 # tables and figures with all five optimizers
```

Outputs, as for every optimizer:
- `runs.csv`: one row per seed.
- `convergence_seed<s>.csv`: best-so-far at every evaluation.
- `incumbents_seed<s>.csv` (from `main.py`).
- `bo_log.csv`: one row per evaluation with its batch, the GP hyperparameters used to propose it (`gp_noise_var`, `gp_signal_var`, `gp_ell_<parameter>`, `gp_nll`) and the surrogate time.

The learned length scales say which parameters the score depends on. They are a by-product the evolutionary methods do not give.

## 14. Results

> These are the results of benchmark version 1 (5 seeds, the version-1 bounds, 7 parameters everywhere, BO on a different GPU from the others). They will be replaced by the version-2 run; see [`ISSUES.md`](ISSUES.md#resolution).

Full benchmark: `python main.py --optimizers BO`, scenario `outages`, seeds 1–5, 1,000 evaluations per seed, on 29–30 November 2026 (3.85 h). Every final θ was re-scored by the filterpy reference, as for the other optimizers. GA, PSO, DE and GWO are the committed results of 22 November. Full tables: `results/outages/summary/results_table.md`, `best_values.md` and `sections.md`. Lower is better throughout.

### 14.1 Final scores

| Dataset | Optimizer | Score, mean ± std | Best seed | RMSE_h (m) | Mean NIS (dof) | Mann-Whitney p, BO vs this |
|---|---|---:|---:|---:|---:|---:|
| ETH | GA | 29.38 ± 6.50 | 19.70 | 25.44 ± 6.94 | 9.45 (6) | 0.31 |
| | PSO | 28.86 ± 7.84 | 22.30 | 24.00 ± 6.62 | 8.00 | 1.00 |
| | DE | 45.83 ± 15.01 | 27.37 | 39.90 ± 15.67 | 7.10 | **0.032** |
| | GWO | 28.62 ± 12.11 | **17.20** | 26.06 ± 7.68 | 5.24 | 1.00 |
| | **BO** | **27.01 ± 2.79** | 22.76 | **22.75 ± 2.55** | 5.24 | – |
| `playground00` | GA | 1.853 ± 0.011 | 1.838 | 1.836 ± 0.029 | 3.05 (3) | 0.095 |
| | PSO | 1.848 ± 0.024 | 1.821 | 1.844 ± 0.024 | 2.99 | 0.056 |
| | DE | 1.922 ± 0.022 | 1.886 | 1.847 ± 0.037 | 3.17 | **0.008** |
| | GWO | 1.845 ± 0.025 | 1.810 | 1.834 ± 0.028 | 2.98 | 0.151 |
| | **BO** | **1.814 ± 0.028** | **1.792** | **1.812 ± 0.029** | 3.00 | – |
| `street00` | GA | 2.265 ± 0.098 | 2.181 | 2.222 ± 0.109 | 2.95 (3) | **0.008** |
| | PSO | 2.063 ± 0.055 | 1.982 | 2.059 ± 0.056 | 3.01 | 1.00 |
| | DE | 2.347 ± 0.152 | 2.144 | 2.287 ± 0.144 | 3.11 | **0.008** |
| | **GWO** | **2.041 ± 0.112** | **1.980** | **2.037 ± 0.110** | 3.00 | 0.151 (GWO lower) |
| | BO | 2.073 ± 0.040 | 2.015 | 2.066 ± 0.040 | 3.00 | – |

Per seed, BO scored 30.39, 26.90, 26.71, 28.29, 22.76 on ETH; 1.799, 1.792, 1.862, 1.803, 1.816 on `playground00`; and 2.098, 2.059, 2.015, 2.071, 2.121 on `street00`. With 5 seeds against 5, the smallest possible p is 0.008.

- **ETH:** BO has the lowest mean and by far the smallest spread (± 2.8 against ± 6.5 to ± 15.0). Its worst seed (30.4) is better than the worst seed of every other optimizer, but its best seed (22.8) is not the best overall. Only the difference from DE is significant.
- **`playground00`:** BO has the lowest mean, best seed and RMSE_h. The difference is significant against DE, and close to it against PSO (0.056) and GA (0.095).
- **`street00`:** BO is third, 0.03 behind GWO and 0.01 behind PSO, which is not significant. It is significantly better than GA and DE, and has the smallest spread of the five.

### 14.2 Convergence

Mean over 5 seeds of the best score found after k evaluations:

| Dataset | k | GA | PSO | DE | GWO | BO |
|---|---:|---:|---:|---:|---:|---:|
| ETH | 100 | 142.7 | 142.7 | 142.7 | 142.7 | 77.6 |
| | 300 | 70.8 | 45.0 | 87.4 | 51.7 | **39.3** |
| | 500 | 41.3 | 35.2 | 57.5 | 38.0 | **29.0** |
| | 1,000 | 29.4 | 28.9 | 45.8 | 28.6 | **27.0** |
| `playground00` | 100 | 2.277 | 2.277 | 2.277 | 2.277 | 2.198 |
| | 300 | 2.015 | 1.950 | 2.122 | 2.010 | **1.858** |
| | 500 | 1.912 | 1.879 | 2.055 | 1.903 | **1.823** |
| | 1,000 | 1.853 | 1.848 | 1.922 | 1.845 | **1.814** |
| `street00` | 100 | 3.265 | 3.265 | 3.265 | 3.265 | 2.932 |
| | 300 | 2.657 | 2.274 | 2.725 | 2.402 | 2.296 |
| | 500 | 2.338 | 2.192 | 2.475 | 2.208 | **2.159** |
| | 1,000 | 2.265 | 2.063 | 2.347 | **2.041** | 2.073 |

The four evolutionary methods share the same first 100 points for a given seed, so they are identical at k = 100. BO's initial design (`THETA0` plus a Latin hypercube) is not significantly better at k = 100 (p ≥ 0.15 on every dataset). Its lead appears once the GP starts choosing the points:

- **At 300 evaluations**, BO is ahead of all four on `playground00` (p = 0.008–0.016) and ahead of GA and DE on `street00` (p = 0.008).
- **At 500 evaluations**, it is ahead of all four on `playground00` (p ≤ 0.016) and on ETH (p = 0.056 against each).
- **By 1,000 evaluations** the evolutionary methods have mostly caught up (§14.1).

BO's mean at 300 evaluations on `playground00` (1.858) matches what GA, PSO and GWO reach at 1,000 (1.845–1.853). On ETH, BO's mean at 500 (29.0) matches theirs at 1,000 (28.6–29.4). This is the "fewer trials" property claimed in the project scope [9, 10]: here, about 2–3× fewer evaluations for the same score on two of the three datasets.

The repository's `evals_to_converge` (99 % of the improvement from the first evaluation) gives BO 283 ± 153, 163 ± 68 and 573 ± 155 evaluations. Measured from a common point (k = 100, as `REVIEW.md` §I4 recommends) BO needs 566, 777 and 840, against 463–906 for the others. BO is still improving at the end of the budget: on iNav-WHU its best point came at evaluation 826–995 in 9 of 10 seeds. Like the other four, it has not converged by 1,000 evaluations.

### 14.3 Compute

The GA, PSO, DE and GWO benchmark ran on an RTX 4060 Laptop GPU; BO ran on an RTX 3050 Laptop GPU. The objective is float64 and deterministic, so accuracy is unaffected: GA seed 1, re-run on the 3050, finds the same best score to at least 10 digits on ETH (37.40040294) and on `playground00`. The 3050 is 1.35–1.39× slower per batch. Wall-clock time is affected:

| | ETH | `playground00` |
|---|---:|---:|
| GA seed 1, GPU time per generation of 100, RTX 4060 (committed) | 10.6 s | 73.2 s |
| GA seed 1, GPU time per generation of 100, RTX 3050 (re-run) | 14.7 s | 98.5 s |
| BO, first batch of 100 (before any GP fit), RTX 3050 | 23.2–23.4 s (seeds 1–4), 21.8 s (seed 5) | 97.8–97.9 s (all seeds) |
| BO, batch 2 of seed 5 (surrogate 0.6 s included), RTX 3050 | 15.1 s | – |

The GPU pass for a batch of 100 costs the same whichever optimizer chose the candidates; GA's time per generation is flat to ± 0.1 s. On `playground00` BO's first batch took the same time as a GA generation on the same GPU. On ETH, seeds 1–4 ran about 1.6× slower throughout. Seed 5 dropped to GA's speed from its second batch, and the `street00` log shows slow stretches of +50–70 s per batch in seeds 2 and 3. The machine was also running the review's analysis scripts during those periods. BO's measured `T_total` (293, 1,050 and 1,230 s per seed) therefore mixes a slower GPU and a busy machine, and cannot be compared with the others' (`ISSUES.md` #19).

The fair comparison counts the same GPU work as the others plus BO's own surrogate work, which `bo_log.csv` times separately:

| Dataset | GPU time per seed, others (RTX 4060) | BO surrogate per seed | BO estimate on the RTX 4060 | Overhead |
|---|---:|---:|---:|---:|
| ETH | 106 s | 68–85 s | about 182 s | +72 % |
| `playground00` | 732 s | 59–74 s | about 801 s | +9 % |
| `street00` | 772 s | 63–78 s | about 840 s | +9 % |

Some surrogate times were measured while the machine was busy, so they are upper bounds. The surrogate grows from about 0.5 s per batch at n = 100 to 19–24 s at n = 900 (median over seeds). On ETH it is a large share, because a GPU batch takes only 10.6 s. On iNav-WHU it is small. The overhead does not grow with the cost of the EKF, so the more expensive the filter, the cheaper BO's model is in relative terms.

### 14.4 What the GP learned

Length scales of the last fit (batch 9), in units of the unit cube (1 = the whole search range), median over 5 seeds. A short length scale means the score is sensitive to that parameter; a long one means it hardly matters.

| Parameter | ETH | `playground00` | `street00` |
|---|---:|---:|---:|
| `log_q_acc` | 0.52 | 5.05 | 1.54 |
| `log_q_gyro` | **0.29** | 1.38 | 1.92 |
| `log_q_ba` | 0.86 | 1.00 | 0.74 |
| `log_q_bg` | 0.66 | 0.50 | **0.31** |
| `log_r_xy` | 0.60 | **0.33** | 0.46 |
| `log_r_z` | 1.42 | 0.44 | 0.38 |
| `log_r_vel` | 0.62 | 20.0 (upper bound) | 20.0 (upper bound) |
| Noise variance σ_n² (of standardised log score) | 0.05–0.22 | < 10⁻⁵ | < 10⁻⁵ |

- **`log_r_vel` has no effect on iNav-WHU.** Its length scale reached the upper bound on every seed of both drives. This matches the code: iNav-WHU has no GPS velocity, so R_vel is never used (`ISSUES.md` #7). The GP found this from the scores alone.
- **The iNav-WHU score depends mainly on R (`log_r_xy`, `log_r_z`) and the gyro bias walk (`log_q_bg`).** `log_q_acc` barely matters on `playground00` (length scale 5, five times the search range), which is why the five optimizers' best `log_q_acc` values span −8.4 to −4.7 at equal accuracy (`ISSUES.md` #9).
- **On ETH every parameter matters, and the surface is rough.** The GP needs a noise term of 5–22 % of the variance, while on iNav-WHU it interpolates exactly (σ_n² at the lower bound). This is the outage-drift sensitivity of `REVIEW.md` §I3. It is also why BO's advantage is clearest on `playground00`, where the surface is smooth, and least clear on ETH.

### 14.5 Out-of-sample checks

The same checks as `REVIEW.md` §5, applied to BO's best θ (seed 5 on ETH, 2 on `playground00`, 3 on `street00`). RMSE_h in metres.

| Best θ → scored on | GA | PSO | DE | GWO | BO |
|---|---:|---:|---:|---:|---:|
| ETH, seed 0 (tuned on) | 19.6 | 16.5 | 20.3 | 16.6 | 20.6 |
| ETH, section seeds 1 / 2 / 3 | 367 / 211 / 157 | 112 / 163 / 126 | 68 / 69 / 84 | 144 / 215 / 109 | 258 / 100 / 94 |
| `playground00`, seed 0 (tuned on) | 1.83 | 1.81 | 1.80 | 1.81 | 1.79 |
| `playground00`, seeds 1 / 2 / 3 | 1.77 / 3.24 / 2.29 | 1.77 / 3.00 / 2.32 | 2.13 / 3.06 / 2.37 | 2.14 / 3.42 / 2.56 | 1.99 / 3.13 / 2.38 |
| `street00`, seed 0 (tuned on) | 2.16 | 1.98 | 2.09 | 1.97 | 2.01 |
| `street00`, seeds 1 / 2 / 3 | 2.29 / 2.30 / 2.64 | 2.40 / 2.45 / 2.94 | 3.04 / 2.76 / 3.40 | 2.42 / 2.57 / 3.39 | **2.13 / 2.30 / 2.52** |
| `playground00` θ → `street00` | 3.12 | 4.20 | 4.59 | 3.84 | 3.56 |
| `street00` θ → `playground00` | 1.84 | 2.07 | 2.05 | 1.98 | 2.40 |

NIS of BO's best θ, split as in `REVIEW.md` §I2: inside sections 1–2 / outside the sections:

| Dataset | GA, PSO, DE, GWO | BO |
|---|---|---|
| ETH | 52–122 / 0.55–2.9 | 27.9 / 2.26 |
| `playground00` | 30–34 / 0.07–0.10 | 33.8 / 0.08 |
| `street00` | 33–36 / 0.04–0.07 | 33.9 / 0.08 |

- **ETH:** BO's θ fails out of sample like the others' (94–258 m against 20.6 m on the tuning seed). No optimizer can fix this; the cause is the 82 s outage and ETH's IMU (`REVIEW.md` §I3).
- **iNav-WHU:** BO's θ beats `THETA0` on all six held-out (drive, seed) pairs. On `street00` it is the best of the five θ on every held-out seed, although it was third on the tuning seed. On `playground00` it is mid-pack. Its cross-drive transfer is no better than the others'. Each cell is a single θ, so this ranks five parameter sets, not five optimizers.
- **NIS:** BO meets the same mean NIS target and is inconsistent in the same way on iNav-WHU (about 10× over-confident in the noisy sections and 40× under-confident elsewhere). That comes from the constant-R model, not from the optimizer.

### 14.6 Conclusions

1. **Under the same budget, objective and GPU evaluator, BO is the best or level-best of the five optimizers on the tuning realisation.** It has the lowest mean score on ETH and `playground00`, is within the seed spread of the best on `street00`, and has the smallest spread on ETH and `street00`. At 1,000 evaluations it is significantly better than DE (all datasets) and GA (`street00`), and not distinguishable from PSO and GWO.
2. **BO's main advantage is sample efficiency.** It reaches the others' final scores in roughly 300–500 evaluations on `playground00` and ETH, with significance on `playground00`. When each evaluation is expensive, a smaller budget would favour BO more strongly.
3. **The cost is modest when the EKF is expensive.** About 70 s of surrogate work per seed adds 9 % on iNav-WHU and about 70 % on ETH, whose filter runs are cheap.
4. **The GP model is useful in itself.** It found, without being told, that `log_r_vel` does not affect the iNav-WHU score and that `log_q_acc` barely affects `playground00`. Its noise estimate measures how rough each dataset's score surface is.
5. **BO does not change the review's conclusions about the problem** (`REVIEW.md` §6). ETH results do not generalise, mean NIS ≈ dof is not consistency, and tuned θ sit on the search bounds (BO: `log_r_xy` on 3 of 5 `street00` seeds, `log_q_ba` on 2 of 5 ETH seeds). Those come from the scenario, the objective and the filter model, not from the optimizer.

## 15. Limitations

1. **A rough objective weakens the surrogate.** On ETH the score is dominated by the 82 s outage drift, which is extremely sensitive to θ (`REVIEW.md` §I3). The GP absorbs this as noise ($\sigma_n^2$ ≈ 0.05–0.22 of the variance at the last batch, against < 10⁻⁵ on iNav-WHU; §14.4), and the model's predictions are correspondingly vague. BO cannot do better than the information the score carries.
2. **Large batches dilute BO's advantage.** BO is most efficient when every evaluation is chosen with all previous results in hand. With q = 100 and 10 rounds, it adapts only 9 times, the same number of rounds as the evolutionary methods. A smaller batch would adapt more often but would cost more GPU passes per evaluation, which the shared budget does not allow.
3. **Stationary kernel.** One set of length scales applies everywhere. The score is smoother in some regions (the iNav optimum) than others (the edge of filter divergence).
4. **Discrete acquisition maximisation.** EI is maximised over 5,120 pool points, not continuously. The local part of the pool limits the loss near the best points.
5. **The tuned θ is still in-sample.** BO tunes the same single noise realisation as the other optimizers. On ETH its best θ scores 94–258 m on held-out section seeds (§14.5).

## References (from the project scope)

- [9] Bertipaglia et al. (2022). A Two-Stage Bayesian Optimisation for Automatic Tuning of an Unscented Kalman Filter for Vehicle Sideslip Angle Estimation.
- [10] Chen et al. (2021). Kalman Filter Auto-Tuning with Consistent and Robust Bayesian Optimization.
- [11] Nitsch, Stenger & Abel (2023). Automated Tuning of Nonlinear Kalman Filters for Optimal Trajectory Tracking Performance of AUVs.
- [12] Stenger & Abel (2022). Benchmark of Bayesian Optimization and Metaheuristics for Control Engineering Tuning Problems with Crash Constraint.

Standard background for the methods used: Rasmussen & Williams, *Gaussian Processes for Machine Learning* (2006), ch. 2 and 5 (GP posterior, Matérn kernel, marginal likelihood); Jones, Schonlau & Welch (1998), *Efficient Global Optimization of Expensive Black-Box Functions* (expected improvement); Ginsbourger, Le Riche & Carraro (2010), *Kriging is well-suited to parallelize optimization* (Kriging believer); Ament et al. (2023), *Unexpected Improvements to Expected Improvement* (log EI).
