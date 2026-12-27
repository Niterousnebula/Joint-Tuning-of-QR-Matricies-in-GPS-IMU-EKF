The Allan-variance EKF (THETA0 with the IMU white noise measured at rest, allan.py --score) against the baseline THETA0 and the tuned runs (range of the five optimizers' mean RMSE_h over ten seeds).

| dataset | Allan J | Allan RMSE_h (m) | Allan NIS (dof) | baseline J | baseline RMSE_h (m) | tuned RMSE_h (m) |
|---|---:|---:|---:|---:|---:|---|
| inavwhu/playground00_outages_s0 | 11.54 | 6.55 | 17.37 (3) | 11.60 | 6.58 | 1.80–1.88 |
| inavwhu/street00_outages_s0 | 6.48 | 3.94 | 13.20 (3) | 6.48 | 3.94 | 2.05–2.27 |
| rig/carA | 8.95 | 8.08 | 3.90 (5) | 10.40 | 7.95 | 6.65–6.67 |
| rig/carB | 8.12 | 6.37 | 2.66 (5) | 8.88 | 6.35 | 5.45–5.48 |
| rig/carC | 9.28 | 7.74 | 7.91 (5) | 13.53 | 8.93 | 6.80–6.87 |
| ppc/nagoya_run1 | 214.34 | 192.46 | 4.62 (6) | 214.45 | 192.55 | 31.75–37.85 |
| urbannav/odaiba | 167.09 | 129.59 | 11.68 (6) | 97.79 | 92.20 | 18.78–27.57 |
| cardiffnav/seq04 | 596.83 | 308.27 | 51.78 (6) | 534.67 | 322.79 | 22.47–59.40 |
