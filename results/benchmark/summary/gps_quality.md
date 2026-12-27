GPS quality on the city drives (gps_quality.py). RMSE_h (m) with GPS available, within 30 s after a gap of at least 10 s and otherwise; mean NIS of the updates whose RTKLIB-reported horizontal sigma is below and above the drive's median. Mean over seeds.

- ppc/nagoya_run1: median reported sigma 3.92 m; fixes below it: mean sigma 3.64 m, RMS error 2.62 m; above it: mean sigma 4.74 m, RMS error 7.16 m
- urbannav/odaiba: median reported sigma 3.49 m; fixes below it: mean sigma 3.34 m, RMS error 3.09 m; above it: mean sigma 3.91 m, RMS error 6.22 m
- cardiffnav/seq04: median reported sigma 2.87 m; fixes below it: mean sigma 2.80 m, RMS error 2.02 m; above it: mean sigma 3.72 m, RMS error 3.72 m

| Dataset | Method | RMSE after gap | RMSE steady | NIS, low sigma | NIS, high sigma |
|---|---|---:|---:|---:|---:|
| ppc/nagoya_run1 | raw GPS (hold) | 11.29 | 5.25 | – | – |
| ppc/nagoya_run1 | baseline | 9.36 | 5.04 | 0.97 | 8.26 |
| ppc/nagoya_run1 | GA | 10.30 | 10.40 | 1.83 | 10.99 |
| ppc/nagoya_run1 | PSO | 10.09 | 7.67 | 1.80 | 10.25 |
| ppc/nagoya_run1 | DE | 10.69 | 12.95 | 1.30 | 9.63 |
| ppc/nagoya_run1 | GWO | 10.68 | 11.92 | 1.57 | 10.29 |
| ppc/nagoya_run1 | BO | 9.95 | 9.91 | 1.49 | 10.85 |
| urbannav/odaiba | raw GPS (hold) | 9.53 | 6.02 | – | – |
| urbannav/odaiba | baseline | 11.94 | 4.06 | 4.64 | 9.15 |
| urbannav/odaiba | GA | 8.18 | 3.65 | 2.08 | 9.80 |
| urbannav/odaiba | PSO | 8.16 | 3.66 | 2.17 | 10.20 |
| urbannav/odaiba | DE | 8.68 | 3.80 | 1.97 | 8.92 |
| urbannav/odaiba | GWO | 8.28 | 3.75 | 2.12 | 9.96 |
| urbannav/odaiba | BO | 8.26 | 3.71 | 2.14 | 10.00 |
| cardiffnav/seq04 | raw GPS (hold) | 2.61 | 3.98 | – | – |
| cardiffnav/seq04 | baseline | 140.96 | 5.26 | 26.67 | 27.74 |
| cardiffnav/seq04 | GA | 22.99 | 6.62 | 4.81 | 17.15 |
| cardiffnav/seq04 | PSO | 24.08 | 5.82 | 3.25 | 8.46 |
| cardiffnav/seq04 | DE | 26.31 | 5.25 | 2.72 | 10.10 |
| cardiffnav/seq04 | GWO | 10.62 | 6.17 | 4.39 | 17.38 |
| cardiffnav/seq04 | BO | 16.88 | 4.84 | 2.12 | 7.57 |
