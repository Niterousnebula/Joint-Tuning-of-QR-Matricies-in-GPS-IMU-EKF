**inavwhu/playground00_outages_s0, section 1: 5 m GPS noise (76.2 m, 61 s), GPS fix error 4.87 m; GPS alone in real time (last fix held) 4.93 m in the section, 1.39 m outside the sections**

| Run | RMSE_h in section (m) | Max (m) | At end (m) | Next 30 s (m) | Recovers in (s) | Mean NIS in section | RMSE_h outside sections (m) | RMSE_h whole drive (m) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| THETA0 (baseline) | 2.81 | 6.74 | 4.70 | 1.37 | 5 | 47.44 | 1.12 | 6.582 |
| GA best (seed 1) | 1.93 | 4.69 | 2.92 | 1.38 | 10 | 8.37 | 1.19 | 1.811 |
| PSO best (seed 6) | 1.86 | 4.41 | 2.65 | 1.36 | 11 | 8.83 | 1.24 | 1.793 |
| DE best (seed 6) | 1.87 | 4.38 | 2.60 | 1.40 | 11 | 8.65 | 1.24 | 1.834 |
| GWO best (seed 4) | 1.92 | 4.65 | 2.95 | 1.39 | 10 | 9.12 | 1.20 | 1.765 |
| BO best (seed 4) | 1.87 | 4.49 | 2.72 | 1.38 | 10 | 9.16 | 1.23 | 1.770 |

**inavwhu/playground00_outages_s0, section 2: 15 m GPS noise (76.2 m, 52 s), GPS fix error 17.19 m; GPS alone in real time (last fix held) 16.97 m in the section, 1.39 m outside the sections**

| Run | RMSE_h in section (m) | Max (m) | At end (m) | Next 30 s (m) | Recovers in (s) | Mean NIS in section | RMSE_h outside sections (m) | RMSE_h whole drive (m) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| THETA0 (baseline) | 9.97 | 21.23 | 6.66 | 3.75 | 7 | 392.39 | 1.12 | 6.582 |
| GA best (seed 1) | 6.18 | 12.32 | 8.28 | 3.38 | 12 | 65.59 | 1.19 | 1.811 |
| PSO best (seed 6) | 5.81 | 11.75 | 8.70 | 3.38 | 10 | 65.43 | 1.24 | 1.793 |
| DE best (seed 6) | 5.90 | 11.65 | 8.74 | 3.60 | 12 | 66.55 | 1.24 | 1.834 |
| GWO best (seed 4) | 6.01 | 12.57 | 8.16 | 2.99 | 8 | 65.87 | 1.20 | 1.765 |
| BO best (seed 4) | 5.88 | 11.74 | 8.45 | 3.25 | 10 | 66.39 | 1.23 | 1.770 |

**inavwhu/playground00_outages_s0, section 3: GPS outage (76.2 m, 54 s), no fixes; GPS alone in real time (last fix held) 43.27 m in the section, 1.39 m outside the sections**

| Run | RMSE_h in section (m) | Max (m) | At end (m) | Next 30 s (m) | Recovers in (s) | Mean NIS in section | RMSE_h outside sections (m) | RMSE_h whole drive (m) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| THETA0 (baseline) | 28.75 | 71.43 | 71.43 | 13.49 | 70 | – | 1.12 | 6.582 |
| GA best (seed 1) | 1.46 | 3.47 | 3.47 | 1.74 | 74 | – | 1.19 | 1.811 |
| PSO best (seed 6) | 1.76 | 2.51 | 2.51 | 1.71 | 74 | – | 1.24 | 1.793 |
| DE best (seed 6) | 2.14 | 4.28 | 4.28 | 1.79 | 74 | – | 1.24 | 1.834 |
| GWO best (seed 4) | 1.22 | 1.50 | 1.30 | 1.62 | 73 | – | 1.20 | 1.765 |
| BO best (seed 4) | 1.13 | 1.33 | 1.22 | 1.69 | 0 | – | 1.23 | 1.770 |
