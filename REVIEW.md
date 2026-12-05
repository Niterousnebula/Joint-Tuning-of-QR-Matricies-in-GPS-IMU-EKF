# Review: code, logic, assumptions and conclusions

Reviewed at commit `13ffe18` (scenario `outages`, results in `results/outages/`), 2026-11-29. Updated on 2026-11-30 with Bayesian Optimization (BO, commit `35ee02d`) as a fifth optimizer: §4 I2, I3 and I5, §5 and §6. BO was checked the same way as the other four (CPU re-score, held-out seeds, cross-drive, NIS split).

> **2026-12-03:** this review describes benchmark version 1. Every issue it raised is addressed in the code (benchmark version 2); [`ISSUES.md`](ISSUES.md#resolution) lists what changed for each one and how it was checked. The checks of §5 (held-out seeds, cross-drive) and the NIS split of §4 I2 are now part of every run (`held_out.py`, `mean_nis_degraded` / `mean_nis_clean`). The numbers below stay as they were measured on version 1.

## 1. What was checked

| Check | How | Outcome |
|---|---|---|
| EKF equations | Read `ekf/filter.py` line by line against standard strapdown / quaternion EKF algebra | Correct (details in §3) |
| Transition Jacobian `F` | Central finite differences of `predict_x` on 50 random states, dt ∈ {0.005, 0.1, 1.1} s | Max relative error 1.5 × 10⁻⁹ |
| GPU vs CPU filter | Read `ekf/gpu.py` against `run_ekf` + filterpy; committed `validation_summary.json` | Same algorithm; validation max scaled diff ≤ 7 × 10⁻⁹, all passed |
| Committed results | Re-ran the baseline and each optimizer's best seed per dataset on the CPU filterpy reference | **All 15 reproduce exactly** (RMSE_h, mean NIS, score to 4 d.p.) |
| Raw-GPS reference | Recomputed with a causal (last-fix-hold) reference | Committed reference is non-causal (§4, I1) |
| NIS consistency | Split each best run's NIS into inside / outside the degraded sections | Mean NIS ≈ dof hides 30–40× inconsistency (§4, I2) |
| Generalisation | Scored the committed best θ on section-noise seeds 1–3 (not used in tuning) and across the two iNav drives | ETH does not generalise at all; iNav partly (§5) |
| Optimizer comparison | Mann-Whitney U on the 5 seeds; convergence metric re-measured from a common start | "PSO converges fastest" is an artifact; most rankings not significant (§4, I4–I5) |

Every number below comes from the committed results or from the re-runs above. The held-out data were generated in a scratch directory outside the repo.

## 2. Assumptions

### 2.1 Filter model (`ekf/filter.py`)

1. **State:** 16 states `[p, v, q, b_a, b_g]` in a local, flat ENU frame. The quaternion is Hamilton, scalar-first, body→nav, and carried as a 4-state block (non-minimal; the norm direction of P is removed by projection after every step).
2. **Kinematics:** constant gravity `[0, 0, −9.80665]`. No Earth rotation, Coriolis, transport rate or gravity model. IMU samples are held constant over each step (zero-order hold of sample k−1), and the attitude step is exact for constant rate.
3. **Sensors:** no IMU scale factor, misalignment or lever arm. GPS measures the IMU position and velocity directly.
4. **Noise:** white accelerometer and gyro noise plus random-walk biases. Each sensor gets one density, the same on all three axes. Q is discretised to first order (`Q = G Q_c Gᵀ dt`, no noise on position).
5. **GPS noise:** white, independent between fixes, with constant diagonal R (`r_xy` shared by E and N, `r_z`, and `r_vel` shared by all velocity axes). **Q and R are constant for the whole run**, and the filter is not told when GPS degrades.
6. **Timing:** a fix is applied at the first IMU epoch at or after its timestamp. Latency is up to 5 ms on iNav-WHU (200 Hz IMU) and up to 0.1 s on ETH (10 Hz IMU, gaps up to 1.1 s).
7. **Initialisation:** position and velocity from the first fix. Roll and pitch come from the mean specific force over the first second (so the platform must start at rest). Yaw starts east; on position-only datasets it is turned to the GNSS course of the first leg, which assumes the vehicle moves along its body x axis (true for a ground vehicle). P0 is fixed.
8. **Plausibility rule (on):** a fix farther than `25 m + 6 m/s × (t − t_accepted)` from the filter's position at the last accepted fix is discarded. This assumes a platform no faster than 6 m/s.

### 2.2 Data and scenario

9. **Ground truth is the reference.** It is sampled at 1 Hz on ETH and 10 Hz on iNav-WHU, and RMSE_h is taken at the ground-truth timestamps.
10. **`outages` scenario:** the raw GPS, plus three 76.2 m sections at 25 / 50 / 75 % of the path. The first two get white noise of about 5 m and about 15 m horizontal RMS (ETH velocity also gets 0.5 / 1.5 m/s); the third is a full outage. **One noise realisation (seed 0)** is used for all tuning.
11. **THETA0 per dataset:**
    - ETH keeps the hand-set values.
    - iNav-WHU takes `q_acc` and `q_gyro` from its first 10 s at rest and `r_xy` / `r_z` from the receiver's reported σ.
    - The bias random walks and `r_vel` keep the ETH values on every dataset.
    - The search box is THETA0 ± 3 decades (Q) and ± 2 decades (R).

### 2.3 Tuning and evaluation

12. **Objective:** `J = RMSE_h · (1 + |log10(mean NIS / dof)|)` over the whole drive. dof = 6 on ETH and 3 on iNav-WHU (position only).
13. **Offline and in-sample:** the same recorded drive, the same noise realisation and the same ground truth are used both to tune and to report.
14. **Budget:** 1,000 evaluations per seed (100 × 10), with seeds 1–5 for each optimizer.

## 3. What is correct

- **EKF math:**
  - `quat_to_rot` is the standard Hamilton rotation.
  - `omega_matrix`, `xi_matrix` and `left_matrix` match q⊗[0,ω] and q⊗p.
  - `quat_step_matrix` is the exact exp(½Ω dt), and `d_quat_step_dw` and `d_rot_times_a_dq` are exact.
  - The sign of gravity and specific force is right for ENU.
  - The `G` noise mapping is right, the normalisation Jacobian `(I − q̄q̄ᵀ)/|q|` is right, and the update uses the Joseph form.
  - The finite-difference check confirms `F` to 1.5 × 10⁻⁹.
- **The initialisation geometry is right:**
  - `R0 = [east; north; up]` (rows = nav axes in the body frame) is a valid body→nav matrix.
  - `_heading` = atan2(R00, R10) is the heading from north, clockwise.
  - The "heading change δ is a rotation of −δ about up" step is correct.
- **The GPU batch matches filterpy:** same schedule, the same plausibility and gate masks, the same NIS bookkeeping and the same np.interp scoring.
- **Budget accounting is right:** `FitnessTracker` enforces exactly 1,000 evaluations, and the final θ is always re-scored on the CPU (`search_vs_final_diff` = 0 everywhere).
- **Every committed number reproduces:**

| Dataset | Run (seed) | RMSE_h table / re-run (m) | Mean NIS table / re-run |
|---|---|---:|---:|
| ETH | baseline | 609.294 / 609.294 | 2.550 / 2.550 |
| ETH | PSO (2), GWO (1) | 16.491 / 16.491, 16.634 / 16.634 | 13.494 / 13.494, 5.549 / 5.549 |
| playground00 | GA (3), PSO (2), DE (3), GWO (5) | 1.828, 1.813, 1.802, 1.810 (identical) | 2.966, 2.968, 2.692, 3.003 (identical) |
| street00 | GA (4), PSO (3), DE (1), GWO (4) | 2.161, 1.981, 2.094, 1.974 (identical) | 2.936, 2.996, 3.169, 3.018 (identical) |

**Within assumptions 1–14, the reported numbers are correct.** The problems below are about what the numbers are compared with and what is concluded from them, not about arithmetic.

## 4. Inconsistencies found

Ordered by how much they change the conclusions.

### I1. The "raw GPS" reference is non-causal through the outage (important)

`ekf.gps_rmse` puts the fixes onto the ground-truth times with `np.interp`. Across the outage it draws a straight line from the last fix before the gap to the **first fix after it**. That uses future data and needs no IMU at all. A causal receiver can only hold its last fix:

| Dataset | Raw GPS, interpolated (reported) | Raw GPS, last-fix hold | In the outage: interp / hold | Outside the sections |
|---|---:|---:|---:|---:|
| ETH | 4.61 m | 9.30 m | 2.91 / 45.25 m | 3.72 m |
| playground00 | 3.09 m | 9.74 m | 2.65 / 43.27 m | 1.19 m |
| street00 | 3.20 m | 10.16 m | 1.30 / 43.77 m | 1.05 m |

The `rmse_gps`, `delta_vs_gps` and "vs raw GPS" columns, and the README's "41 % and 36 % below the raw GPS", all use the interpolated value. This **understates** what the EKF achieves on iNav-WHU, and it is not a reference anything real could reach.

### I2. "NIS is consistent now" is not supported (important)

The objective drives the **whole-drive mean** NIS to dof, so a mean NIS ≈ dof is the optimizer meeting its target, not independent evidence of consistency. Splitting the best runs:

| Dataset | Mean NIS (dof) | NIS of updates inside sections 1–2 | NIS outside the sections |
|---|---:|---:|---:|
| playground00, tuned | 2.69–3.00 (3) | 30–34 | **0.07–0.10** |
| street00, tuned | 2.94–3.17 (3) | 33–36 | **0.04–0.08** |
| ETH, tuned | 4.7–13.5 (6) | 28–122 | 0.55–2.9 |

The ranges include BO's best seeds. BO's split is the same as the others' on iNav-WHU (34 inside, 0.08 outside). On ETH it is the least inconsistent inside the sections (28 against 52–122 for the others).

Outside the degraded sections the tuned iNav filters are 30–75× under-confident; inside them they are about 10× over-confident. The README calls this "slightly underconfident elsewhere", which the numbers contradict. A constant R cannot be consistent in both regimes (assumption 5), so the honest conclusion is that **NIS consistency is not achievable with this filter structure in this scenario**.

### I3. ETH results are one lucky noise draw (important)

On ETH the outage covers 3 % of the ground-truth samples but nearly all of the error. √(0.03·92² + 0.97·3.9²) ≈ 16.4 m, which matches PSO's 16.49 m. So ETH tuning is really minimising the drift over 82 samples. Re-scoring the best θ on section seeds 1–3 (same outage; only the noise in sections 1–2 differs):

| ETH best θ | Seed 0 (tuned on) | Seed 1 | Seed 2 | Seed 3 |
|---|---:|---:|---:|---:|
| baseline | 609.3 | 600.7 | 598.4 | 596.2 |
| GA | 19.6 | 366.9 | 211.2 | 157.1 |
| PSO | 16.5 | 112.2 | 162.7 | 126.0 |
| DE | 20.3 | 68.3 | 69.5 | 83.9 |
| GWO | 16.6 | 144.3 | 214.7 | 109.3 |
| BO | 20.6 | 257.9 | 100.2 | 93.8 |

A different realisation of the earlier noise changes the filter's bias and attitude at the outage start enough to move the drift by roughly 5–20×. **The ETH RMSE_h values of 16–40 m, and every optimizer ranking on ETH, describe seed 0 only.** Even on seed 0, the tuned ETH filter (16.5 m at best) is worse than holding the last GPS fix (9.30 m). Outside the sections it is no better than raw GPS (3.82–3.93 m against 3.72 m).

There are two likely physical causes, both outside the model:
- ETH's IMU is 10 Hz with gaps up to 1.1 s.
- Its specific force at rest is **9.03 m/s²** against 9.81 (an 8 % scale or bias error, assumption 3). README item 4 ("local gravity does not matter") was measured on iNav-WHU (9.79 m/s²) and does not carry over to ETH.

### I4. "PSO converges fastest" is an artifact of the metric (moderate)

`evals_to_converge` measures 99 % of the improvement from J*(1). GA, DE and GWO put THETA0 first, so J*(1) is 835.7, 11.6 and 6.5. PSO's first candidate is random, so its J*(1) is 698–2,291, 16–127 and 15–117. A larger initial gap makes the 1 % target looser in absolute terms. Measured from a common point (the end of the 100-candidate initial population), PSO needs 682–939 evaluations on playground00 and 601–978 on street00, the same range as the others.

The same artifact gives "converged at k = 3" for all four optimizers on ETH seed 2. More generally, most runs are still improving after evaluation 800, so **no optimizer has converged within 1,000 evaluations**.

### I5. Optimizer rankings are mostly not significant, and they do not hold out of sample (moderate)

Mann-Whitney U on the 5 final scores (the smallest p possible with 5 vs 5 is 0.008):

- **playground00:** DE is worse than GA, PSO and GWO (p = 0.008). GA, PSO and GWO cannot be told apart.
- **street00:** PSO and GWO beat GA and DE (p = 0.008–0.056).
- **ETH:** only DE vs GWO is below 0.05 (p = 0.03).

BO against the other four, at the end of the budget (1,000 evaluations):

| Dataset | BO mean score | vs GA | vs PSO | vs DE | vs GWO |
|---|---:|---:|---:|---:|---:|
| ETH | 27.01 ± 2.79 | 0.31 | 1.00 | **0.032** | 1.00 |
| playground00 | 1.814 ± 0.028 | 0.095 | 0.056 | **0.008** | 0.151 |
| street00 | 2.073 ± 0.040 | **0.008** | 1.00 | **0.008** | 0.151 (GWO lower) |

BO has the lowest mean on ETH and playground00, but at 1,000 evaluations it is significantly better only than DE everywhere and GA on street00. Earlier in the run the difference is clearer. At 300 evaluations BO is ahead of all four on playground00 (p = 0.008–0.016), and ahead of GA and DE on street00 (p = 0.008). At 100 evaluations, after the initial design only, there is no difference (p ≥ 0.15). So the lead comes from the model-guided batches, not from the Latin hypercube start.

On held-out seeds 1–3 the street00 order flips. Among the original four, the GA θ is best (2.29 / 2.30 / 2.64 m) and PSO/GWO follow (2.40–2.94 m); BO's θ is better still (2.13 / 2.30 / 2.52 m), although it was third of five on the tuning seed. The README's "GWO and PSO lead" holds only for the tuning realisation. Each held-out number comes from one θ per optimizer (its best seed), so it ranks those five θ, not the optimizers.

### I6. Search-space issues (moderate)

- **`log_r_vel` does nothing on iNav-WHU** (no GPS velocity, so channels are [0, 1, 2]). The optimizers search 7-D where only 6 dimensions matter, and the reported `log_r_vel` values (−2.00 to +1.39) carry no meaning.
- **Best θ sit on the bounds:**
  - ETH GA `log_q_ba` (lower)
  - playground GA `log_q_acc` (lower)
  - playground GWO `log_q_ba` (lower)
  - street GA and PSO `log_q_gyro` (upper, which is 1,000× the static gyro density)
  - street DE `log_r_xy` (upper)

  The optimum lies outside the box in some directions.
- **The tuned parameters are weakly identifiable.** Runs with equal RMSE_h (±0.03 m) on playground00 have `log_q_acc` from −8.4 to −5.4 and `log_r_z` from 0.53 to 2.17. **The tuned θ are effective values that absorb unmodelled errors** (correlated GNSS error, the degraded sections, IMU errors). They are not sensor noise specifications.

### I7. Smaller code-level inconsistencies

- **Start population differs:** GA, DE and GWO include THETA0; PSO does not (documented, but it causes I4).
- **GA, DE and GWO draw the same initial population for the same seed**, so their results are not independent across optimizers. GA seed 2 and DE seed 2 end on the identical θ.
- **GWO's α/β/δ are the best of the current pack only**, not the best found so far (canonical GWO keeps them). The pack can lose its best wolf; the tracker still records it.
- **GA re-evaluates its 2 elites every generation**, which spends 18 of the 1,000 evaluations on repeats (the objective is deterministic).
- **`make_noisy_gps.py`'s docstring recommends checking the tuned θ on other seeds**, but `main.py` never does.
- **`tuning.NIS_DOF = 6`** is fixed while the objective uses `nis_dof(data)` (3 on iNav-WHU). It is harmless but misleading.

### I8. README text that no longer matches the code or the results

- **"Before tuning":**
  - The README says the outage drifts to 62 m / 21 m and gives ETH 611 m and iNav 5.4 / 3.0 m.
  - The tables give 71.43 / 34.74 m, 609.29 m and 6.58 / 3.94 m.
- **"Why the EKF cannot do much better than GNSS", item 2:**
  - It says THETA0 and the bounds are ETH's and stop at −2.8 / −6.
  - `dataset_theta0` now recentres THETA0 per dataset (iNav `log_q_acc` −5.40 / −5.57, `log_q_gyro` −8.32 / −8.84).
- **"Limitations", item 1** still describes a single ETH flight.
- **"What the results show":** item 3 (NIS consistent) and item 5 (PSO fastest, GWO leads) are contradicted by I2, I4 and I5.

## 5. Generalisation checks (not in the repo's results)

| Best θ from → scored on | GA | PSO | DE | GWO | BO | Baseline |
|---|---:|---:|---:|---:|---:|---:|
| playground00, seed 0 (tuned on) | 1.83 | 1.81 | 1.80 | 1.81 | 1.79 | 6.58 |
| playground00, seeds 1 / 2 / 3 | 1.77 / 3.24 / 2.29 | 1.77 / 3.00 / 2.32 | 2.13 / 3.06 / 2.37 | 2.14 / 3.42 / 2.56 | 1.99 / 3.13 / 2.38 | 24.8 / 4.96 / 18.1 |
| street00, seed 0 (tuned on) | 2.16 | 1.98 | 2.09 | 1.97 | 2.01 | 3.94 |
| street00, seeds 1 / 2 / 3 | 2.29 / 2.30 / 2.64 | 2.40 / 2.45 / 2.94 | 3.04 / 2.76 / 3.40 | 2.42 / 2.57 / 3.39 | 2.13 / 2.30 / 2.52 | 2.79 / 10.5 / 38.2 |
| playground θ → street00 s0 | 3.12 | 4.20 | 4.59 | 3.84 | 3.56 | 5.64 |
| street θ → playground00 s0 | 1.84 | 2.07 | 2.05 | 1.98 | 2.40 | 2.98 |

RMSE_h in metres. On iNav-WHU the tuned θ beat THETA0 in 29 of 30 held-out (θ, seed) pairs; the exception is DE on street00 seed 1 (3.04 against 2.79 m). Their RMSE_h still rises by up to 90 % against seed 0 (playground00 GWO: 1.81 → 3.42 m). They do not transfer reliably between the two drives.

## 6. Conclusions

### Supported by the work

1. **The filter is implemented correctly** for the stated model (assumptions 1–8), and the GPU batch is equivalent to the filterpy reference. All committed numbers reproduce exactly.
2. **On iNav-WHU (200 Hz tactical-grade IMU), tuning Q/R is what lets the filter bridge a 54–61 s outage.** The outage-end error falls from 71 / 35 m (THETA0) to 0.9–3.8 / 3.5–11.6 m, and whole-drive RMSE_h falls from 6.58 to about 1.83 m and from 3.94 to about 2.04 m. The improvement over THETA0 holds in 29 of 30 held-out (θ, seed) pairs (the baseline itself varies from 2.8 to 38 m between draws).
3. **On iNav-WHU the tuned EKF beats any causal use of the GPS** (about 10 m with last-fix hold), because the GPS has no answer during the outage. It also smooths the 15 m section (5.7–7.3 m against about 17 m of GPS error).
4. **Outside the degraded sections, no filter beats raw GPS** (ETH 3.82–3.93 against 3.72 m; iNav 1.16–1.29 against 1.05–1.19 m). This is consistent with the README's finding that the GNSS error is almost all slow bias that a GPS-IMU filter cannot observe.
5. **ETH's 10 Hz IMU cannot bridge an 82 s outage under this model.** Even the luckiest tuned θ drifts 50–290 m, and the filter is worse than holding the last GPS fix.
6. **DE (F = 0.7, CR = 0.9) is the weakest of the five at this budget** on both iNav datasets (p = 0.008 on playground00, against BO as well).
7. **The tuned θ are effective, drive-specific parameters.** They are often on the search bounds and poorly identified, and they should not be read as the sensors' noise densities.
8. **BO gets there sooner.** BO reaches at 300–500 evaluations the scores the other four reach at 1,000 (playground00: 1.858 at 300 against 1.845–1.922 at 1,000; ETH: 29.0 at 500 against 28.6–45.8). On playground00 the lead at 300–500 evaluations is significant against all four (p ≤ 0.016). This is the "fewer trials" claim in the project scope, and it holds for the tuning realisation.

### Not supported (or only for the single tuning realisation)

- **Any whole-drive RMSE_h on ETH, and any ranking of optimizers on ETH.** These move by 5–20× with a new noise draw (I3).
- **"NIS is consistent."** The mean NIS is consistent by construction; the filter is not (I2).
- **"PSO converges fastest"** (I4), and **"GWO/PSO lead"** beyond the tuning realisation (I5).
- **"BO is the best optimizer" at the full budget.** Its mean is lowest on two of three datasets, but at 1,000 evaluations it is significantly better only than DE everywhere and GA on street00. On ETH its best θ fails out of sample like the others' (94–258 m).
- **Percentage gains "vs raw GPS"** that rely on interpolating GPS through the outage (I1).
- **Convergence claims of any kind.** The runs are still improving at the budget.
- **Generalisation to other drives.** This was not tested by the repo, and the cross-drive check above shows it is weak.

## 7. Recommended fixes (in order of value)

1. **Report a causal GPS reference** (last-fix hold, or exclude the outage) next to, or instead of, the interpolated one.
2. **Report NIS inside and outside the sections** (or a NIS time series), and drop the claim that mean NIS ≈ dof means consistency. Alternatives: make R time-varying (for example from receiver σ or innovation-adaptive), or score NIS only on fixes outside the sections.
3. **Evaluate every final θ on held-out section seeds** (and ideally on the other drive), as `make_noisy_gps.py` already recommends. Rank optimizers on that.
4. **Compute `evals_to_converge` from a common reference** (for example J at k = 100), or give PSO THETA0 as well.
5. **Remove `log_r_vel` from the search when the dataset has no GPS velocity**, and widen the bounds that best solutions hit.
6. **For ETH, add an accelerometer scale factor** (or check the 9.03 m/s² rest reading) before drawing conclusions about outage bridging.
7. **Fix the stale README passages listed in I8.**
