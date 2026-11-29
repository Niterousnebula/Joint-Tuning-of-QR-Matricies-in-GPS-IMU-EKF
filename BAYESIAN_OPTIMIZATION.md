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

The box is $\Theta = \theta_0 \pm [3,3,3,3,2,2,2]$, centred on the dataset's `THETA0`. From θ the filter builds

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
| Decision vector, bounds | 7-D log10, THETA0 ± (3, 3, 3, 3, 2, 2, 2) | same |
| Objective | `ekf.fitness` through `FitnessTracker` | same |
| Budget per seed | 1,000 evaluations, 100 per GPU pass | 1,000: initial design 100 + 9 batches of 100 |
| Seeds | 1–5 | 1–5 |
| THETA0 in the first population | GA, DE, GWO yes; PSO no | yes |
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

On ETH (10 s of GPU per batch) the surrogate takes about a third of the wall-clock time. On iNav-WHU (73 s per batch) it takes about a fifth.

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

<!-- BO_RESULTS -->
Pending the benchmark run (`python main.py --optimizers BO`).

## 15. Limitations

1. **A rough objective weakens the surrogate.** On ETH the score is dominated by the 82 s outage drift, which is extremely sensitive to θ (`REVIEW.md` §I3). The GP absorbs this as noise ($\sigma_n^2$ ≈ 0.05–0.4 of the variance), and the model's predictions are correspondingly vague. BO cannot do better than the information the score carries.
2. **Large batches dilute BO's advantage.** BO is most efficient when every evaluation is chosen with all previous results in hand. With q = 100 and 10 rounds, it adapts only 9 times, the same number of rounds as the evolutionary methods. A smaller batch would adapt more often but would cost more GPU passes per evaluation, which the shared budget does not allow.
3. **Stationary kernel.** One set of length scales applies everywhere. The score is smoother in some regions (the iNav optimum) than others (the edge of filter divergence).
4. **Discrete acquisition maximisation.** EI is maximised over 5,120 pool points, not continuously. The local part of the pool limits the loss near the best points.
5. **The tuned θ is still in-sample.** BO tunes the same single noise realisation as the other optimizers. `REVIEW.md` §5 shows why it should be checked on held-out section seeds.

## References (from the project scope)

- [9] Bertipaglia et al. (2022). A Two-Stage Bayesian Optimisation for Automatic Tuning of an Unscented Kalman Filter for Vehicle Sideslip Angle Estimation.
- [10] Chen et al. (2021). Kalman Filter Auto-Tuning with Consistent and Robust Bayesian Optimization.
- [11] Nitsch, Stenger & Abel (2023). Automated Tuning of Nonlinear Kalman Filters for Optimal Trajectory Tracking Performance of AUVs.
- [12] Stenger & Abel (2022). Benchmark of Bayesian Optimization and Metaheuristics for Control Engineering Tuning Problems with Crash Constraint.

Standard background for the methods used: Rasmussen & Williams, *Gaussian Processes for Machine Learning* (2006), ch. 2 and 5 (GP posterior, Matérn kernel, marginal likelihood); Jones, Schonlau & Welch (1998), *Efficient Global Optimization of Expensive Black-Box Functions* (expected improvement); Ginsbourger, Le Riche & Carraro (2010), *Kriging is well-suited to parallelize optimization* (Kriging believer); Ament et al. (2023), *Unexpected Improvements to Expected Improvement* (log EI).
