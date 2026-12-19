Runs of every optimizer and seed whose final score is within 5% of the dataset's best: min to max of each tuned log10 parameter, and how many of those runs sit on the search bound.

| Dataset | Runs | `log_q_acc` | `log_q_gyro` | `log_q_ba` | `log_q_bg` | `log_r_xy` | `log_r_z` | `log_r_vel` |
|---|---:|---|---|---|---|---|---|---|
| inavwhu/playground00_outages_s0 | 25 | -9.40 to -1.40 (2 on bound) | -11.86 to -5.47 | -8.55 to -4.32 | -10.27 to -7.13 | 0.50 to 2.78 (4 on bound) | 0.34 to 2.02 | – |
| inavwhu/street00_outages_s0 | 19 | -8.54 to -1.57 (1 on bound) | -12.84 to -4.84 (2 on bound) | -8.98 to -4.45 | -9.76 to -7.25 | 1.28 to 2.93 | 0.42 to 0.55 | – |
| rig/carA | 50 | -5.59 to -0.75 (6 on bound) | -6.97 to -2.78 (4 on bound) | -9.00 to -1.41 | -12.00 to -5.17 (4 on bound) | -2.00 to -0.71 (10 on bound) | -1.37 to 4.50 (2 on bound) | -0.19 to 3.00 (1 on bound) |
| rig/carB | 50 | -6.34 to -0.44 (1 on bound) | -7.51 to -2.92 (2 on bound) | -9.00 to -1.46 (1 on bound) | -12.00 to -4.00 (2 on bound) | -2.00 to -0.39 (9 on bound) | -1.50 to 4.50 (4 on bound) | -0.47 to 1.63 |
| rig/carC | 50 | -6.55 to 0.23 | -8.71 to -1.72 (4 on bound) | -9.00 to -1.00 (5 on bound) | -11.51 to -4.00 (3 on bound) | -1.91 to 0.27 | -1.50 to 4.50 (5 on bound) | -0.63 to 3.00 (1 on bound) |
| ppc/nagoya_run1 | 9 | -9.59 to -4.85 | -10.37 to -7.70 | -7.38 to -5.12 | -10.09 to -9.57 | 2.59 to 3.53 | 0.90 to 1.12 | 0.87 to 1.33 |
| urbannav/odaiba | 13 | -0.72 to -0.30 | -9.77 to -6.11 (1 on bound) | -8.49 to -3.07 | -9.72 to -7.99 | 0.05 to 0.21 | 1.56 to 4.50 | -0.47 to -0.17 |
| cardiffnav/seq04 | 4 | -4.13 to -0.61 | -7.97 to -4.59 | -5.04 to -2.27 | -11.18 to -7.47 | 3.74 to 3.97 (3 on bound) | -1.28 to -0.97 (1 on bound) | 1.72 to 1.81 |
