Every tuned theta scored, without re-tuning, on data it was not tuned on (held_out.py). Mean ± std over seeds; for new noise, each seed's value is its mean over the 3 draws, and for other drives its mean over those drives. Ranked on the new-noise score, or the other-drive score where there are no new-noise draws (rig); p is a two-sided Mann-Whitney test against the best.

**inavwhu/playground00_outages_s0**: baseline THETA0 on the new-noise draws: score 28.214, RMSE_h 15.930 m (each 24.78, 4.96, 18.06 m)

| Rank | Optimizer | Score, tuning data | Score, new noise | RMSE_h tuning (m) | RMSE_h new noise (m) | New noise / tuning RMSE_h | p vs best (new noise) | RMSE_h other drive (m) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | DE | 1.932 ± 0.058 | 2.705 ± 0.237 | 1.875 ± 0.044 | 2.480 ± 0.208 | 1.32 | – | 4.236 ± 1.463 |
| 2 | PSO | 1.840 ± 0.024 | 2.760 ± 0.239 | 1.830 ± 0.028 | 2.482 ± 0.189 | 1.36 | 0.521 | 4.799 ± 1.021 |
| 3 | GA | 1.869 ± 0.024 | 2.786 ± 0.225 | 1.856 ± 0.021 | 2.546 ± 0.219 | 1.37 | 0.345 | 4.285 ± 1.407 |
| 4 | BO | 1.812 ± 0.030 | 2.838 ± 0.306 | 1.805 ± 0.032 | 2.506 ± 0.259 | 1.39 | 0.307 | 4.008 ± 1.200 |
| 5 | GWO | 1.823 ± 0.035 | 2.919 ± 0.470 | 1.818 ± 0.034 | 2.628 ± 0.358 | 1.45 | 0.345 | 3.982 ± 1.294 |

Other drive: its own THETA0 scores RMSE_h 3.940 m there.

**inavwhu/street00_outages_s0**: baseline THETA0 on the new-noise draws: score 28.849, RMSE_h 17.181 m (each 2.78, 10.55, 38.21 m)

| Rank | Optimizer | Score, tuning data | Score, new noise | RMSE_h tuning (m) | RMSE_h new noise (m) | New noise / tuning RMSE_h | p vs best (new noise) | RMSE_h other drive (m) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | GWO | 2.225 ± 0.135 | 3.066 ± 0.525 | 2.217 ± 0.136 | 2.837 ± 0.471 | 1.29 | – | 2.611 ± 0.743 |
| 2 | GA | 2.202 ± 0.084 | 3.380 ± 0.448 | 2.170 ± 0.089 | 3.096 ± 0.406 | 1.43 | 0.076 | 2.546 ± 0.430 |
| 3 | BO | 2.077 ± 0.070 | 3.526 ± 0.624 | 2.050 ± 0.039 | 3.206 ± 0.546 | 1.57 | 0.186 | 2.403 ± 0.450 |
| 4 | PSO | 2.093 ± 0.057 | 3.619 ± 0.726 | 2.066 ± 0.049 | 3.299 ± 0.630 | 1.60 | 0.011 | 2.604 ± 0.604 |
| 5 | DE | 2.366 ± 0.164 | 7.988 ± 5.175 | 2.274 ± 0.184 | 7.332 ± 4.851 | 3.13 | 0.001 | 2.765 ± 0.968 |

Other drive: its own THETA0 scores RMSE_h 6.582 m there.

**rig/carA**: baseline THETA0 on the other drives (rig/carB, rig/carC): score 11.205, RMSE_h 7.640 m (each 6.35, 8.93 m)

| Rank | Optimizer | Score, tuning data | Score, other drive | RMSE_h tuning (m) | RMSE_h other drive (m) | Other drive / tuning RMSE_h | p vs best (other drive) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | GA | 6.668 ± 0.015 | 9.128 ± 1.413 | 6.658 ± 0.015 | 6.335 ± 0.111 | 0.95 | – |
| 2 | PSO | 6.660 ± 0.012 | 9.162 ± 1.814 | 6.652 ± 0.009 | 6.312 ± 0.141 | 0.95 | 0.521 |
| 3 | BO | 6.656 ± 0.013 | 9.600 ± 2.120 | 6.645 ± 0.010 | 6.285 ± 0.156 | 0.95 | 0.970 |
| 4 | GWO | 6.653 ± 0.008 | 10.538 ± 1.462 | 6.649 ± 0.009 | 6.351 ± 0.091 | 0.96 | 0.064 |
| 5 | DE | 6.712 ± 0.036 | 11.795 ± 2.762 | 6.675 ± 0.018 | 6.612 ± 0.307 | 0.99 | 0.021 |

On each other drive the baseline is that drive's own THETA0.

**rig/carB**: baseline THETA0 on the other drives (rig/carA, rig/carC): score 11.967, RMSE_h 8.437 m (each 7.95, 8.93 m)

| Rank | Optimizer | Score, tuning data | Score, other drive | RMSE_h tuning (m) | RMSE_h other drive (m) | Other drive / tuning RMSE_h | p vs best (other drive) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | GA | 5.461 ± 0.018 | 8.834 ± 0.468 | 5.449 ± 0.020 | 6.844 ± 0.059 | 1.26 | – |
| 2 | PSO | 5.459 ± 0.035 | 8.876 ± 0.548 | 5.452 ± 0.035 | 6.840 ± 0.063 | 1.25 | 0.678 |
| 3 | BO | 5.462 ± 0.034 | 9.294 ± 0.686 | 5.454 ± 0.032 | 6.875 ± 0.107 | 1.26 | 0.064 |
| 4 | DE | 5.528 ± 0.050 | 9.482 ± 0.790 | 5.478 ± 0.036 | 6.897 ± 0.088 | 1.26 | 0.031 |
| 5 | GWO | 5.463 ± 0.039 | 9.947 ± 1.268 | 5.453 ± 0.027 | 6.946 ± 0.223 | 1.27 | 0.014 |

On each other drive the baseline is that drive's own THETA0.

**rig/carC**: baseline THETA0 on the other drives (rig/carA, rig/carB): score 9.638, RMSE_h 7.152 m (each 7.95, 6.35 m)

| Rank | Optimizer | Score, tuning data | Score, other drive | RMSE_h tuning (m) | RMSE_h other drive (m) | Other drive / tuning RMSE_h | p vs best (other drive) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | GA | 6.846 ± 0.045 | 7.897 ± 0.521 | 6.819 ± 0.042 | 6.199 ± 0.086 | 0.91 | – |
| 2 | BO | 6.831 ± 0.051 | 7.935 ± 0.437 | 6.810 ± 0.050 | 6.152 ± 0.050 | 0.90 | 0.791 |
| 3 | PSO | 6.821 ± 0.045 | 8.013 ± 0.319 | 6.804 ± 0.047 | 6.177 ± 0.098 | 0.91 | 0.241 |
| 4 | GWO | 6.839 ± 0.028 | 8.211 ± 0.930 | 6.834 ± 0.031 | 6.178 ± 0.159 | 0.90 | 0.521 |
| 5 | DE | 6.911 ± 0.034 | 9.027 ± 1.454 | 6.873 ± 0.033 | 6.154 ± 0.086 | 0.90 | 0.162 |

On each other drive the baseline is that drive's own THETA0.
