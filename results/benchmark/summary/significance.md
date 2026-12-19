Final optimizer score on the tuning draw: pairwise two-sided Mann-Whitney U tests. Each cell is p (Holm-adjusted p over the dataset's pairs); **bold** where the adjusted p < 0.05. The sign shows which mean is lower. Out-of-sample tests are in held_out.md.

**inavwhu/playground00_outages_s0** (10 seeds each; means: GA 1.869, PSO 1.840, DE 1.932, GWO 1.823, BO 1.812)

| | PSO | DE | GWO | BO |
|---|---|---|---|---|
| GA | 0.017 (0.069), PSO lower | **0.004 (0.022), GA lower** | **0.004 (0.022), GWO lower** | **0.001 (0.007), BO lower** |
| PSO |  | **0.001 (0.005), PSO lower** | 0.345 (0.689), GWO lower | 0.045 (0.135), BO lower |
| DE |  |  | **0.000 (0.003), GWO lower** | **0.000 (0.002), BO lower** |
| GWO |  |  |  | 0.521 (0.689), BO lower |

**inavwhu/street00_outages_s0** (10 seeds each; means: GA 2.202, PSO 2.093, DE 2.366, GWO 2.225, BO 2.077)

| | PSO | DE | GWO | BO |
|---|---|---|---|---|
| GA | 0.007 (0.051), PSO lower | 0.031 (0.156), GA lower | 0.473 (0.769), GA lower | **0.002 (0.018), BO lower** |
| PSO |  | **0.001 (0.008), PSO lower** | 0.054 (0.216), PSO lower | 0.385 (0.769), BO lower |
| DE |  |  | 0.089 (0.267), GWO lower | **0.001 (0.012), BO lower** |
| GWO |  |  |  | 0.021 (0.127), BO lower |

**rig/carA** (10 seeds each; means: GA 6.668, PSO 6.660, DE 6.712, GWO 6.653, BO 6.656)

| | PSO | DE | GWO | BO |
|---|---|---|---|---|
| GA | 0.273 (0.849), PSO lower | **0.005 (0.032), GA lower** | 0.014 (0.084), GWO lower | 0.054 (0.270), BO lower |
| PSO |  | **0.001 (0.008), PSO lower** | 0.212 (0.849), GWO lower | 0.571 (1.000), BO lower |
| DE |  |  | **0.000 (0.004), GWO lower** | **0.001 (0.007), BO lower** |
| GWO |  |  |  | 0.521 (1.000), GWO lower |

**rig/carB** (10 seeds each; means: GA 5.461, PSO 5.459, DE 5.528, GWO 5.463, BO 5.462)

| | PSO | DE | GWO | BO |
|---|---|---|---|---|
| GA | 0.521 (1.000), PSO lower | **0.002 (0.022), GA lower** | 0.678 (1.000), GA lower | 0.678 (1.000), GA lower |
| PSO |  | **0.004 (0.032), PSO lower** | 0.910 (1.000), PSO lower | 0.791 (1.000), PSO lower |
| DE |  |  | **0.005 (0.032), GWO lower** | **0.004 (0.032), BO lower** |
| GWO |  |  |  | 0.970 (1.000), BO lower |

**rig/carC** (10 seeds each; means: GA 6.846, PSO 6.821, DE 6.911, GWO 6.839, BO 6.831)

| | PSO | DE | GWO | BO |
|---|---|---|---|---|
| GA | 0.186 (1.000), PSO lower | **0.004 (0.029), GA lower** | 0.473 (1.000), GWO lower | 0.623 (1.000), BO lower |
| PSO |  | **0.000 (0.003), PSO lower** | 0.307 (1.000), PSO lower | 0.850 (1.000), PSO lower |
| DE |  |  | **0.001 (0.007), GWO lower** | **0.004 (0.029), BO lower** |
| GWO |  |  |  | 0.678 (1.000), BO lower |

**ppc/nagoya_run1** (10 seeds each; means: GA 35.398, PSO 32.126, DE 40.460, GWO 35.686, BO 32.884)

| | PSO | DE | GWO | BO |
|---|---|---|---|---|
| GA | **0.006 (0.035), PSO lower** | **0.000 (0.003), GA lower** | 1.000 (1.000), GA lower | 0.021 (0.063), BO lower |
| PSO |  | **0.000 (0.002), PSO lower** | **0.011 (0.046), PSO lower** | 0.427 (0.855), PSO lower |
| DE |  |  | **0.000 (0.003), GWO lower** | **0.000 (0.002), BO lower** |
| GWO |  |  |  | **0.009 (0.046), BO lower** |

**urbannav/odaiba** (10 seeds each; means: GA 20.693, PSO 19.104, DE 31.534, GWO 19.069, BO 19.343)

| | PSO | DE | GWO | BO |
|---|---|---|---|---|
| GA | 0.031 (0.156), PSO lower | **0.001 (0.004), GA lower** | 0.089 (0.356), GWO lower | 0.021 (0.127), BO lower |
| PSO |  | **0.000 (0.002), PSO lower** | 0.623 (0.689), GWO lower | 0.089 (0.356), PSO lower |
| DE |  |  | **0.000 (0.002), GWO lower** | **0.000 (0.004), BO lower** |
| GWO |  |  |  | 0.345 (0.689), GWO lower |

**cardiffnav/seq04** (10 seeds each; means: GA 52.362, PSO 67.427, DE 59.617, GWO 26.147, BO 52.352)

| | PSO | DE | GWO | BO |
|---|---|---|---|---|
| GA | 0.345 (1.000), GA lower | 0.571 (1.000), GA lower | 0.011 (0.091), GWO lower | 0.791 (1.000), BO lower |
| PSO |  | 0.427 (1.000), DE lower | 0.007 (0.066), GWO lower | 0.307 (1.000), BO lower |
| DE |  |  | **0.005 (0.046), GWO lower** | 0.678 (1.000), BO lower |
| GWO |  |  |  | 0.038 (0.263), GWO lower |
