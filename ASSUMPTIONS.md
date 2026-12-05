# Assumptions and workflow

## Assumptions

### The filter

1. **The world is flat and still.** Positions are in a local east–north–up frame. Gravity is a fixed 9.80665 m/s² straight down, and the Earth's rotation is ignored.
2. **The sensors are perfect apart from noise and bias.** There are no scale-factor errors and no misaligned axes. GPS is assumed to measure the IMU's own position, so the antenna offset is ignored.
3. **Noise is simple.** Each sensor has one noise level, the same on all three axes. The two biases drift as random walks.
4. **GPS errors are independent from fix to fix.** In reality they drift slowly, and that slow drift is most of the GPS error.
5. **Q and R never change during a run.** The filter is not told when GPS gets worse.
6. **IMU readings hold steady between samples.** A GPS fix is applied at the next IMU step, up to 5 ms late on iNav-WHU and 0.1 s late on ETH.
7. **The vehicle starts at rest and drives forward.** Roll and pitch come from the first second of data. On iNav-WHU, heading comes from the first 8 m of GPS track.
8. **The vehicle is no faster than 6 m/s.** Any GPS fix it could not have reached is thrown away.

### The data

9. **Ground truth is exact.** All errors are measured against it.
10. **One random draw of GPS noise is used for tuning.** Every optimizer tunes on the same degraded GPS (seed 0). Three more draws (seeds 1–3) are kept back and used only to test the tuned values.
11. **θ₀ is a fair starting point.** It is hand-set on ETH and measured from the sensors on iNav-WHU. The bias noise and GPS velocity noise borrow ETH's values on every dataset.

### The tuning

12. **One number can judge a filter.** The score combines position error with honest confidence (NIS).
13. **Tuning is done on one drive at a time.** The main results measure how well each optimizer fits one drive. Since version 2 the tuned values are also scored, without re-tuning, on the held-out noise draws and on the other iNav-WHU drive.
14. **Equal budgets make a fair race.** Every optimizer gets 1,000 filter runs per trial and 10 trials, searches the same bounds (θ₀ ± 4 decades for Q, ± 3 for R) over only the parameters that act on the dataset, starts from θ₀, and draws from its own random stream.

Assumptions 4, 5, 10 and 13 caused the high-severity issues in [`ISSUES.md`](ISSUES.md): they made the version-1 results look better or surer than they were. Version 2 keeps assumptions 4 and 5 (they define the filter under study), reports their cost (NIS inside and outside the degraded sections, and a causal GPS reference), and tests 10 and 13 with the out-of-sample check.

## Workflow

```
┌──────────────────────────────┐
│ Raw datasets (93 recordings) │
└──────────────┬───────────────┘
               ▼
┌──────────────────────────────┐
│ Data pipeline: one format,   │
│ keep those with IMU + GPS +  │
│ ground truth (3 usable)      │
└──────────────┬───────────────┘
               ▼
┌──────────────────────────────┐
│ Degrade GPS in 3 stretches:  │
│ 5 m noise, 15 m noise, outage│
│ (tuning draw + 3 held-out)   │
└──────────────┬───────────────┘
               ▼
┌──────────────────────────────┐
│ Set θ₀ and search range per  │
│ dataset (θ₀ ± 4 for Q, ± 3   │
│ for R; active parameters)    │
└──────────────┬───────────────┘
               ▼
┌──────────────────────────────┐
│ Check GPU filter against CPU │
│ filter (difference < 1e-6;   │
│ chaotic candidates left out) │
└──────────────┬───────────────┘
               ▼
┌──────────────────────────────┐
│ Score baseline θ₀            │
└──────────────┬───────────────┘
               ▼
   For each optimizer (GA, PSO, DE, GWO, BO)
   and each seed (1–10):
┌──────────────────────────────┐
│ Optimizer proposes 100 θ     │◄───────────┐
└──────────────┬───────────────┘            │
               ▼                            │
┌──────────────────────────────┐            │
│ Build Q and R from each θ    │            │
└──────────────┬───────────────┘            │
               ▼                            │
┌──────────────────────────────┐            │
│ Run 16-state EKF over whole  │            │
│ drive (100 at once on GPU)   │            │
└──────────────┬───────────────┘            │
               ▼                            │
┌──────────────────────────────┐            │
│ Score: RMSE_h × (1 + |log    │            │
│ (mean NIS / dof)|)           │            │
└──────────────┬───────────────┘            │
               ▼                            │
        ◇ 1,000 runs used? ◇── no ──────────┘
               │ yes
               ▼
┌──────────────────────────────┐
│ Re-score best θ on CPU       │
│ reference filter             │
└──────────────┬───────────────┘
               ▼
┌──────────────────────────────┐
│ Write tables, convergence    │
│ plots, maps, section results │
└──────────────┬───────────────┘
               ▼
┌──────────────────────────────┐
│ Out-of-sample check: score   │
│ every tuned θ on new noise   │
│ draws and the other drive    │
└──────────────────────────────┘
```
