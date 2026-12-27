# Joint Tuning of Q and R in a GPS–IMU EKF

BTP I (MEMEC702), Netaji Subhas University of Technology, Mechanical Engineering.
Team: Anish Verma, Raghav Anthwal, Adrishikhar Deka, Sanvi Shokeen. Supervisor: Dr Vijayant Agarwal.

We tune the process noise **Q** and the measurement noise **R** together, offline, for one fixed 16-state GPS–IMU Extended Kalman Filter. Q and R are set once at the start of a run and stay constant. Five optimizers are benchmarked under identical conditions against the hand-set starting values (`THETA0`):

- Genetic Algorithm (GA)
- Particle Swarm Optimization (PSO)
- Differential Evolution (DE)
- Grey Wolf Optimizer (GWO)
- Bayesian Optimization (BO), with the math in [`BAYESIAN_OPTIMIZATION.md`](docs/BAYESIAN_OPTIMIZATION.md)

**Methodology.** Q/R optimization is performed offline using the complete recorded flight. The optimizer score combines whole-flight horizontal position RMSE with the filter's consistency (NIS).

The experiment evaluates the ability of the optimization algorithms to identify Q/R parameters for each of three recorded runs, separately: the ETH Zurich flight and the iNav-WHU `playground00` and `street00` drives, each with its raw GPS degraded in three sections, about 5 m of added error, about 15 m and a complete outage (see [Scenario `outages`](#scenario-outages-raw-gps-with-degraded-sections)), under a fixed budget of 1,000 evaluations per seed (population 100 × 10 generations) and 10 seeds per optimizer. Each dataset's filter starts from its own `THETA0`. Every tuned θ is then scored, without re-tuning, on three new draws of the section noise and on the other iNav-WHU drive ([Out-of-sample check](#out-of-sample-check)), and the optimizers are ranked on that as well as on the data they were tuned on.

> **Status, 3 December 2026.** The code now carries the fixes for every issue in [`ISSUES.md`](docs/ISSUES.md) (benchmark version 2, `ekf.BENCHMARK_VERSION`). The [Results](#results) below are still those of version 1, the November 2026 runs with 5 seeds, until the version-2 benchmark is run (`python reset.py`, then `python main.py`, about 32 h on the RTX 3050 Laptop GPU). Claims of version 1 that the review showed to be wrong are marked where they appear.

**Other datasets.** The EKF reads one processed dataset at a time, chosen with `--dataset` (ETH Zurich by default). A data pipeline turns the raw files of several other sources into the same format, and marks which ones can drive a GPS-aided EKF tuned against ground truth. Of the 93 datasets processed so far, ETH and the two iNav-WHU sequences can; see [Other datasets and the data pipeline](#other-datasets-and-the-data-pipeline) and [Results on other datasets](#results-on-other-datasets).

## Branches

| Branch | Holds |
|---|---|
| `main` | Everything needed to run the benchmark: the data (`data/`, `raw_data/`, `processed_data/`), the data pipeline, the EKF and fitness (`ekf/`), the five optimizers and their configs, `main.py`, the plotting scripts, this README and the results |
| `ga`, `pso`, `de`, `gwo`, `hisa` | One optimizer each: its code and its config file only |
| `bo` | Where Bayesian Optimization (`BO.py`) and benchmark version 2 were developed; merged into `main` |
| `data` | The datasets (`data/`, `raw_data/`, `processed_data/` for ETH, iNav-WHU, our rig's car drives, PPC-Dataset Nagoya run 1, UrbanNav Odaiba and CardiffNav sequence 04) and the data pipeline only. CardiffNav's IMU is the `imu.csv` read from its ROS bag; the bag itself (25.7 GB) is not included |
| `results` | The graphs and per-run files from `main.py` only |

Shared code (filter, fitness, pipeline) changes on `main`. An optimizer is edited on `main` and copied to its branch, so the two stay identical.

## Running everything

One command prepares the datasets, runs GA, PSO, DE, GWO and BO on each of them, one optimizer at a time on the GPU, and builds every table and graph:

```bash
python main.py                      # scenario "benchmark" (the default)
```

Every dataset is filtered three ways, and the tables put them side by side:

| Row | What it is |
|---|---|
| raw GPS | the fixes alone, the last one held until the next (column "raw GPS" of every table) |
| `baseline` | the EKF with the dataset's `THETA0` |
| GA, PSO, DE, GWO, BO | the EKF with the θ each optimizer tuned, 10 seeds each |

A scenario is a set of datasets with its own results folder, `results/<scenario>/` (`SCENARIOS` in `main.py`):

| Scenario | GPS | Results |
|---|---|---|
| `benchmark` (default) | 8 datasets: the two public iNav-WHU drives of `outages` (`playground00`, `street00`), our three car drives of `rig` (`carA`, `carB`, `carC`) and three public car drives in cities: PPC-Dataset Nagoya run 1, UrbanNav Tokyo Odaiba and CardiffNav sequence 04, GPS = RTKLIB single point from the receiver's raw observations, as it is, with no added sections ([below](#the-city-drives-three-public-drives-with-gps-from-raw-observations)). ETH is left out ([why](#why-eth-is-left-out)). The runs of the first five, finished on 6 December 2026, are reused: only the city drives are searched (`--plan`: about 4.7 h) | `results/benchmark/`, [Results: benchmark](#results-benchmark-version-2) (first five) |
| `outages` | Raw GPS, except three sections of 250 ft (76.2 m) of travel: about 5 m added error, about 15 m, and a complete outage ([below](#scenario-outages-raw-gps-with-degraded-sections)) | `results/outages/`, [Results](#results) |
| `rig` | Our own car drives `rig/carA`, `rig/carB`, `rig/carC`, raw GPS; truth = the centre line of the OpenStreetMap road followed ([below](#scenario-rig-our-own-car-drives)) | `results/rig/` (not run on its own; the cars are in `benchmark`) |

| Option | Does |
|---|---|
| `--plan` | Prepares the datasets, then prints what would run and a time estimate |
| `--smoke` | Tiny budget (population 4, 8 evaluations, seeds 1 and 2) into `results_smoke/<scenario>/`, to check the pipeline end to end |
| `--scenario` | A scenario of `SCENARIOS` (default `benchmark`) |
| `--plots-only` | Rebuilds the tables and figures from `results/<scenario>/` (and scores whatever the out-of-sample check is missing) |
| `--datasets`, `--optimizers` | A subset, e.g. `--datasets eth_outages_s0 --optimizers PSO GWO` |
| `--no-seed-batch` | Run the seeds of an optimizer one after another instead of side by side ([Batching](#batching-seeds-share-each-gpu-pass)) |
| `--allow-any-branch` | Run from a branch other than `main` |

It runs from `main` with a CUDA build of PyTorch and refuses to start on another branch unless given `--allow-any-branch`. It is resumable: a seed whose `runs.csv` row, convergence curve and incumbents file are complete is skipped, so it can be stopped (Ctrl+C) and started again. A row, baseline or validation written by older code (a different `benchmark_version`) is never reused: it is run again. A lock file (`results/<scenario>/.main.lock`) stops two runs from sharing the GPU. Everything printed goes to `results/<scenario>/main.log`, and every session is recorded in `results/<scenario>/main_manifest.json` (settings, versions, GPU, git commit, each dataset's `THETA0`, timings, checks).

It first prepares the datasets: a source missing from `processed_data/` is processed from `raw_data/`, and its degraded copies are written by `make_noisy_gps.py` (`SECTIONS` there): the tuning copy (noise seed 0) and three held-out copies (seeds 1–3, same sections, new noise); all steps are skipped when the files are already there. Then, for each dataset, it:

1. centres `THETA0` and the bounds on that dataset (`ekf.load_data`, see below);
2. checks the GPU objective: the first 24 candidates GA scores for seed 1 are scored again by the filterpy reference on the CPU; the run stops if any difference in the optimizer score, RMSE or NIS exceeds `TOL_RMSE = 1e-6` (absolute up to 1, relative above). Some candidates are numerically chaotic: rounding decides their result on any backend. To find them, filterpy scores every candidate a second time with the initial position moved by 10⁻⁹ m (`CHAOS_SHIFT_M`). A candidate whose score or mean NIS then moves by more than a tenth of the tolerance is reported but not held to it, and at least half the candidates must be held to it. In the version-2 bounds this leaves out 3 of the 24 candidates on ETH, 5 on `playground00` and 4 on `street00`; filterpy's two runs of them differ by up to 96 %. Their mean NIS runs from 20 to 12,000, overlapping that of well-behaved candidates, so version 1's rule (mean NIS above 1,000) would have missed 8 of the 12. The other 60 agree to 4.7 × 10⁻⁸ or better;
3. scores the baseline `THETA0`;
4. runs GA, PSO, DE, GWO and BO, ten seeds each, then checks that every seed used exactly 1,000 evaluations (`n_evals`, `n_objective_evals` and the convergence-curve rows), and scores the mean NIS of every incumbent (each best-so-far θ) of every seed on the GPU (`ekf/response.py`), kept as data in `incumbents_seed<s>.csv`;
5. writes the dataset's table and convergence figure.

Then it writes `results/<scenario>/summary/`: one table over all datasets, the best values, the significance, fixed-k convergence and parameter-spread tables, a convergence figure and an accuracy-vs-convergence figure, one panel per dataset; the maps (`plot_maps.py`); for `outages`, the per-section metrics and figure (`plot_sections.py`); and last the [out-of-sample check](#out-of-sample-check) (`held_out.py`, on the CPU reference; for `rig`, each car's θ on the other two cars).

**Time.** Version 1 (5 seeds) took 9.75 h on an RTX 4060 Laptop GPU for GA, PSO, DE and GWO, and 3.85 h for BO on an RTX 3050 Laptop GPU. Running several processes on one GPU gives no speedup (measured on the RTX 3050: two processes take twice as long per batch). Version 2 (10 seeds, every optimizer on the RTX 3050): about 36 min per optimizer and seed for the three datasets (ETH 2.5 min, each iNav-WHU drive 16–18 min), so about 31 h for the search and about 30 min for the out-of-sample check, about 32 h in all. Leave the machine idle: the wall-clock times are part of the results (`t_total`).

**Batching: seeds share each GPU pass.** One pass of the batched EKF costs nearly the same for 100 candidates as for several hundred, because at 100 the GPU mostly waits on the per-step launches. Measured on an RTX 4060 Laptop GPU (100 s of `rig/carB`): 2.9 µs per candidate and EKF step at 100 candidates, 1.9 at 200, 1.25 at 500 and 1.08 at 1,000. So `main.py` runs the 10 seeds of an optimizer side by side (`ekf.gpu.SeedBatch`): each seed keeps its own tracker, random stream and files, and their populations are scored together, 10 × 100 = 1,000 candidates per pass. Only one seed's own code runs at a time, so a seed's results are the ones it gets alone (checked: identical convergence histories for GA, PSO, DE, GWO and BO, side by side and one at a time). The GPU evaluator keeps only the positions it needs for the errors (about 2 per truth sample instead of one per IMU step), so 1,000 candidates fit in the 8 GB of a laptop GPU even on the iNav-WHU drives. `runs.csv` records `seeds_batched`; with seeds side by side `t_total` and `t_objective` are the times of the shared passes, not of one seed alone. `--plan` estimated the `benchmark` scenario at about 11 h with batching and 29 h without (5 optimizers × 10 seeds × 1,000 evaluations on 5 datasets, RTX 4060 Laptop); it ran in 14.1 h.

**Why ETH is left out.** ETH is a slow flight (1.87 km in 45 min), so 76.2 m of travel without GPS lasts 65–130 s, and its 10 Hz IMU cannot bridge that. Moving the outage was tried, on the filterpy reference with `THETA0` and the five version-1 best θ, at 21 positions from 55 % to 95 % of the path: the error at the end of the outage is hundreds of metres to tens of kilometres at every one of them, not only at the 75 % turn. The 50 m that the best version-1 run reached at 75 % was luck: the same θ gives 2.2 km when only the earlier noisy sections are removed. Shortening the outage brings the error down roughly with its square (at 10 s, about 50–140 m with the tuned θ), but no placement makes a 76.2 m outage meaningful there. The `outages` scenario still has ETH, for the version-1 results.

## Per-dataset THETA0

`THETA0` and its bounds used to come from the ETH sensor for every dataset, which put the iNav-WHU sensor's own noise outside the search. Now `ekf.load_data` gives each dataset its own `THETA0` (`ekf.data.dataset_theta0`) and re-centres the bounds on it (`THETA0` ± 4 decades for Q, ± 3 for R; `ekf.tuning.set_search_space`; ± 3 and ± 2 in version 1, where 31 of the 75 best θ had a searched parameter on a bound), so each dataset's filter starts from, and searches around, its own sensors:

- ETH keeps the hand-set `THETA0` (built from the same statistics, see [Decision vector](#decision-vector)).
- Other sources: `q_acc` and `q_gyro` from the IMU's first 10 s at rest (variance × sample interval); `r_xy` and `r_z` from the receiver's reported σ (`std_e`, `std_n`, `std_u`) when the GPS file has them.
- The bias random walks and `r_vel` keep the ETH values.
- Noise added by `make_noisy_gps.py` is added to R.

| Dataset | `log_q_acc` | `log_q_gyro` | `log_q_ba` | `log_q_bg` | `log_r_xy` | `log_r_z` | `log_r_vel` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `eth_outages_s0` | 0.20 | −3.00 | −5.00 | −8.00 | 1.00 | 1.50 | 0.00 |
| `playground00_outages_s0` | −5.40 | −8.32 | −5.00 | −8.00 | −0.22 | 0.30 | 0.00 (not searched: no velocity) |
| `street00_outages_s0` | −5.57 | −8.84 | −5.00 | −8.00 | −0.01 | 0.47 | 0.00 (not searched: no velocity) |

Every `runs.csv` row records the dataset's `THETA0` (`theta0_<name>` columns).

**Only the parameters that act are searched** (`ekf.active_parameters`). The iNav-WHU receivers give no velocity, so `log_r_vel` never enters the filter there: every value scores the same (checked: changing it by 2.5 decades leaves the score identical to the last digit). Since version 2 the optimizers search 6 parameters on iNav-WHU and 7 on ETH; the unused one is held at `THETA0` and reported as "–" (`inactive_params` in `runs.csv`). Version 1 searched all 7 everywhere, and BO's GP found the dead dimension by itself (length scale at its upper bound).

## Scenario `outages`: raw GPS with degraded sections

The benchmark keeps each receiver's own GPS and degrades it only where a real receiver would struggle, three times per drive, so the filter's accuracy with good GPS and its behaviour when GPS goes bad are both measured. `make_noisy_gps.py --sections` (`SECTIONS`, `SECTION_M`) writes `processed_data/<source>_outages_s0/`:

- three sections of **250 ft (76.2 m) of travel each**, centred at 25 %, 50 % and 75 % of the ground-truth path length;
- section 1: **about 5 m** of added horizontal error (white, σ = 5/√2 m per axis, vertical 1.5 times that per axis);
- section 2: **about 15 m** (σ = 15/√2 m per axis);
- section 3: **complete outage**: the fixes are removed, and the filter runs on the IMU alone;
- ETH's GPS velocity is kept (it is raw GPS) and gets 0.5 and 1.5 m/s of white noise in sections 1 and 2; iNav-WHU has no GPS velocity;
- seed 0, so every optimizer sees the same fixes. `THETA0` is the raw dataset's (no added noise in R): the filter is tuned for the receiver it normally has and is not told when the GPS degrades;
- held-out copies `<source>_outages_s1`, `_s2`, `_s3`: the same three sections, with new noise in the two noisy ones. They are never tuned on; the [out-of-sample check](#out-of-sample-check) scores the tuned θ on them.

The sections, as written (GPS error = horizontal RMS error of the fixes against the truth at each fix's time):

| Dataset | Raw GPS (whole drive) | Section 1, 5 m | Section 2, 15 m | Section 3, outage |
|---|---:|---|---|---|
| `eth_outages_s0` | 3.60 m | t 752–890 s (138 s), 689 fixes, 2.80 → 5.61 m | t 1576–1694 s (118 s), 589 fixes, 3.18 → 15.17 m | t 2145–2227 s (82 s), 411 fixes removed |
| `playground00_outages_s0` | 1.12 m | t 331–391 s (61 s), 61 fixes, 0.28 → 4.87 m | t 649–701 s (52 s), 53 fixes, 1.26 → 17.19 m | t 950–1004 s (54 s), 54 fixes removed |
| `street00_outages_s0` | 1.03 m | t 311–368 s (56 s), 56 fixes, 1.28 → 4.93 m | t 654–719 s (65 s), 64 fixes, 0.44 → 16.91 m | t 993–1055 s (61 s), 61 fixes removed |

The vehicles are slow (about 1.3 m/s on iNav-WHU, 0.6–0.9 m/s on ETH in these places), so 76.2 m of travel lasts 52–138 s.

**GPS plausibility rule.** In this scenario the filter discards any fix the platform could not have reached since the last accepted one, and keeps its IMU prediction instead ([GPS plausibility rule](#gps-plausibility-rule)).

**Objective: accuracy and consistency.** Minimising RMSE_h alone can pick a filter whose confidence is far off (an example follows). This scenario tunes on one **optimizer score** that combines both measures, over the whole drive with the sections included:

$$\text{optimizer score}(\theta) = \text{RMSE}_h \cdot \left(1 + w \left|\log_{10}\frac{\overline{\text{NIS}}}{\text{dof}}\right|\right), \qquad w = 1$$

so a filter whose mean NIS equals the number of GPS channels used (dof: 6 on ETH, with velocity; 3 on iNav-WHU) scores its RMSE_h, and one that is 10 times over- or underconfident counts double ([The optimizer score](#the-optimizer-score) explains it with an example). On 200 random candidates per dataset (`THETA0` and 199 uniform in the version-1 bounds, on the GPU), the lowest RMSE_h on `playground00` is 1.82 m at mean NIS 94.5, and the lowest optimizer score is 2.03 m at NIS 3.23. On `street00` the score picks 2.39 m at NIS 3.06, rather than 2.26 m at NIS 4.19. On ETH both pick the same candidate, 53.1 m at NIS 2.15.

**A mean NIS of dof is not evidence of consistency.** The score drives the whole-drive mean NIS to dof, so meeting it is the optimizer hitting its target. With one constant R, the filter cannot be honest about both the receiver's normal ~1 m fixes and the 15 m section: in version 1 the tuned iNav-WHU filters were about 10 times overconfident inside the noisy sections (NIS 30–36) and 30–75 times underconfident outside them (NIS 0.04–0.10), which averages to about 3. Every run therefore reports the two halves separately: `mean_nis_degraded` (GPS updates inside the noisy sections) and `mean_nis_clean` (the rest). A time-varying or adaptive R would address this, but it changes the filter under study (constant Q and R), so it is left as future work; see [Known limits](#known-limits).

**Raw GPS reference.** "Raw GPS" means what the receiver alone delivers in real time: at each ground-truth time, the last fix received (`ekf.gps_rmse`, zero-order hold). Through the outage it keeps reporting the last fix before it. Version 1 interpolated between fixes instead, which across the outage draws a line to the first fix *after* it, using future data; that value is kept as `rmse_gps_interp` for comparison only. On the tuning copies the causal reference is 9.30 m (ETH), 9.74 m (`playground00`) and 10.16 m (`street00`) over the whole drive, against 4.61, 3.09 and 3.20 m interpolated.

**What `plot_sections.py` reports.** For the baseline and the best seed of each optimizer, rerun on the filterpy reference, per section: the GPS fixes' error and the held GPS's error in the section, the filter's RMSE_h and largest error in the section, its error when the section ends (for the outage, the drift on the IMU alone), RMSE_h over the next 30 s, the seconds until the error is back within the filter's own RMSE_h outside the sections, and the mean NIS of the updates in the section (how far the filter's confidence is from the degraded GPS); plus each run's RMSE_h outside the sections (next to held GPS's) and over the whole drive. Files: `sections.md`/`.csv`/`.png` per dataset and in `summary/`; the maps also mark the three sections on the ground truth.

**Before tuning.** At `THETA0` the outage costs very different amounts on the two sensors. The iNav-WHU ADIS16465 (200 Hz) is 71.4 m (`playground00`) and 34.7 m (`street00`) off when the GPS returns after its 54–61 s outage. ETH's IMU (10 Hz) drifts to 7.4 km in 82 s, so ETH's whole-drive RMSE_h at `THETA0` is 609.3 m, against 6.58 and 3.94 m on iNav-WHU. ETH's tuning will therefore be mostly about the outage drift; its RMSE_h outside the sections (3.9 m at `THETA0`) is in the section tables. With the drift this large the GPU still matches filterpy to 10⁻¹¹ m (`THETA0` and 5 random candidates).

## Scenario `rig`: our own car drives

```bash
python main.py --scenario rig       # the car drives alone; they are also in the scenario "benchmark"
```

Three drives of our own sensor rig in a car, recorded on 5 December 2026 with `laptop_logger`. Each has a 100 Hz IMU with no magnetometer, and GNSS position, speed and course every 2 s. There is no reference system, so the ground truth is traced from the map.

**Data.** The raw recordings are in `raw_data/rig/carA…carC/`, renamed in the order they were taken (`raw_data/rig/README.md`). `python -m data_pipeline --select rig/carA` writes `processed_data/rig/carA/` (adapter `data_pipeline/adapters/rig.py`), which does the following:
- puts every sample on the sensor board's clock, which agrees with the laptop's within about 10 ppm;
- shifts that clock onto GPS time using the fastest 5 % of the GGA arrival delays, so each fix is timed by its own UTC stamp;
- converts the gyro from °/s to rad/s;
- builds GPS velocity from RMC speed and course, so the filter uses 5 channels;
- drops fixes with no fix, HDOP above 5 or no speed (only the first fix of each drive).

**Ground truth: the road centre line** (`data_pipeline/osm_truth.py`):
1. The drivable OSM ways around the drive are fetched once and cached in `raw_data/rig/<car>/osm_roads.json`.
2. The GPS fixes are map-matched to them with a hidden Markov model (distance, GPS course against road direction, road distance against the Doppler distance, one-way streets).
3. The matched roads give the centre line that was followed, exactly as OSM draws it.
4. Each fix's distance along it is fused with the Doppler distance between fixes and interpolated in time to 10 Hz.

Across the road the truth comes from the map and is independent of the GPS. Along the road it follows the GPS, smoothed by the Doppler speed. Height is not a factor: the optimizer score uses horizontal error only, and the truth's `u` is simply the smoothed GPS altitude. `python plot_rig_truth.py` draws `processed_data/rig/<car>/truth.png`.

Raw GPS against that truth (`n` fixes, horizontal error at each fix):

| Drive | Distance, duration | Fixes | RMSE_h | Median | 95 % | Max | Along / across the road (RMS) | Within 5 m / 10 m |
|---|---|---:|---:|---:|---:|---:|---|---|
| `rig/carA` | 6.73 km, 552 s | 275 | 6.56 m | 4.11 m | 13.2 m | 27.0 m | 1.02 / 6.47 m | 64 % / 92 % |
| `rig/carB` | 4.18 km, 450 s | 224 | 5.33 m | 3.55 m | 10.2 m | 13.5 m | 1.62 / 5.08 m | 65 % / 94 % |
| `rig/carC` | 3.74 km, 414 s | 206 | 6.78 m | 5.09 m | 12.5 m | 20.1 m | 2.44 / 6.33 m | 50 % / 86 % |

**Settings.** The optimizer score is as in `outages` (w = 1, dof = 5). The plausibility rule is on with `max_speed_ms` = 35 m/s (`ekf.data.MAX_SPEED_MS`, set by `ekf.load_data` for each dataset): the cars reach 24 m/s, and at 6 m/s the rule rejects almost every fix. `THETA0` comes from the first 10 s of IMU data, as for any non-ETH source. carA is already moving then, so its `q_acc` and `q_gyro` start high; the ± 4 decade bounds still cover the other cars' values. The receivers report no σ, so R starts at the ETH values. The GPS gives altitude and horizontal velocity, so all 7 parameters are searched. There is no degraded copy to redraw, so the [out-of-sample check](#out-of-sample-check) scores each car's tuned θ on the other two cars (same rig, different routes) and ranks the optimizers on that.

| Dataset | `log_q_acc` | `log_q_gyro` | `log_q_ba` | `log_q_bg` | `log_r_xy` | `log_r_z` | `log_r_vel` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `rig/carA` | −1.59 | −2.97 | −5.00 | −8.00 | 1.00 | 1.50 | 0.00 |
| `rig/carB` | −2.34 | −3.51 | −5.00 | −8.00 | 1.00 | 1.50 | 0.00 |
| `rig/carC` | −3.15 | −4.71 | −5.00 | −8.00 | 1.00 | 1.50 | 0.00 |

## The city drives: three public drives with GPS from raw observations

Part of scenario `benchmark` (`URBAN` in `main.py`):

```bash
python main.py --datasets ppc/nagoya_run1 urbannav/odaiba cardiffnav/seq04   # these alone
```

Three public car drives in city centres, each with a navigation-grade reference (RTK GNSS/INS) as ground truth and the receiver's raw observations instead of a position solution:

| Dataset | Source | IMU | GNSS receiver | Ground truth |
|---|---|---|---|---|
| `ppc/nagoya_run1` | [PPC-Dataset](https://github.com/taroz/PPC-Dataset) (Nagoya, August 2024; MIT licence) | ADIS16505-2, 100 Hz | Septentrio mosaic-X5 | Applanix POS LV 220, 5 Hz |
| `urbannav/odaiba` | [UrbanNav](https://github.com/IPNL-POLYU/UrbanNavDataset) Tokyo (Odaiba, December 2018; MIT licence) | Tamagawa-seiki TAG264, 50 Hz | u-blox F9P | Applanix POS LV620, 10 Hz |
| `cardiffnav/seq04` | [CardiffNav](https://github.com/Erika1kuta/CardiffNav) sequence 04, tunnel–bridge (Cardiff, July 2025) | Microstrain 3DM-GX5-AHRS, 500 Hz | u-blox F9P | NovAtel SPAN-CPT7, 1 Hz |

**GPS from raw observations.** None of the three publishes a position per epoch, only the receiver's raw measurements in RINEX, the standard text format for them. `data_pipeline/rtklib.py` runs RTKLIB's `rnx2rtkp` (2.4.3 b34, `tools/rtklib/rnx2rtkp.exe`) on them and computes each position from the satellite ranges alone, as a standalone receiver does (single-point positioning, SPP), and each velocity from the Doppler shifts. It uses GPS, GLONASS, Galileo, QZSS and BeiDou above 15° elevation with the broadcast orbits, the broadcast ionosphere model and a standard troposphere model, one fix per second (RTKLIB switches both models off by default; without them PPC's heights come out 17–29 m high). RAIM is on: when a solution fails RTKLIB's consistency check, the worst satellite is dropped and the solution is computed again. On PPC that gives 1,073 fixes instead of 818 and shortens the longest gap from 292 s to 111 s, at 5.4 m RMS error instead of 4.8 m. RTK, which corrects the receiver with a nearby base station and reaches centimetres, is not used, so the fixes have the metre-level error of a normal receiver. The filter gets all six channels (dof = 6). `THETA0`'s `log_r_xy` and `log_r_z` come from RTKLIB's reported σ (`std_e`, `std_n`, `std_u`); `log_r_vel` keeps the ETH value. The solution is saved next to the observations (`spp.pos`) and computed again only when the options in `rtklib.py` change. The processed dataset is not rebuilt by itself: after changing them, delete `processed_data/<dataset>/`.

**No added sections.** The three drives run on their GPS as it is: the city already degrades it (multipath, blocked satellites, gaps of up to 111 s, and CardiffNav's 35 s drive through the 715 m Queen's Gate Tunnel on the A4232 in Cardiff Bay, 42.9–77.9 s). They come from three different cars and IMUs, and raw GPS has no noise to redraw, so the [out-of-sample check](#out-of-sample-check) has no target for them; their results are on the tuning data only.

**What dominates the error.** While fixes arrive, the `THETA0` filter stays within 1–5 m of the truth. The RMSE is set by the drives' own GPS gaps. On CardiffNav the car crosses a 35 s tunnel at 22 m/s: the `THETA0` filter leaves it 1.3 km off, and raw GPS (last fix held) is up to 0.75 km off. PPC has gaps of 111, 101, 57 and 49 s in the city centre, Odaiba of 79, 61, 46 and 36 s. Raw GPS with the last fix held scores RMSE_h 34 m on PPC, 18 m on Odaiba and 197 m on CardiffNav for the same reason.

**Why raw GPS wins on Odaiba.** On Odaiba, raw GPS with the last fix held scores slightly better than the tuned filters, and the best optimizers are close behind it. This is the nature of the data: each of the drive's four longest GPS gaps (46, 36, 61 and 79 s) falls on a stop of the car, at 201–277, 377–477, 742–798 and 857–923 s. A fix held while the car stands still stays almost exactly right, while the EKF has nothing to tell it the car is still and drifts on the IMU until the fixes return.

Raw GPS against the ground truth (horizontal error at each fix):

| Dataset | Distance, duration | IMU rate | Fixes (share of seconds) | RMSE_h | Median | 95 % | Max | Longest gap | Speed, time at rest |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `ppc/nagoya_run1` | 4.46 km, 1,530 s | 100 Hz | 1,073 (70 %) | 5.39 m | 1.58 m | 10.6 m | 44 m | 111 s | up to 12.4 m/s; at rest 702 s in all, the first 48 s |
| `urbannav/odaiba` | 6.48 km, 1,241 s | 50 Hz | 900 (73 %) | 4.92 m | 2.36 m | 9.3 m | 49 m | 79 s | up to 16.7 m/s; at rest 421 s, the first 7.9 s |
| `cardiffnav/seq04` | 2.48 km, 160 s (truth for 142 s) | 500 Hz | 108 (77 %) | 3.01 m | 2.01 m | 3.7 m | 19 m | 35 s (the 715 m tunnel) | up to 22.2 m/s; the first 1.9 s only |

**Reading the data** (`data_pipeline/adapters/ppc.py`, `urbannav.py`, `cardiffnav.py`; every choice is also in each `meta.json`):
- Time is GPS time everywhere. CardiffNav's ground truth and IMU are stamped in UNIX UTC; GPS time is that plus 18 s, which the fixes confirm (median error 2.8 m against the truth at 18 s, 21 m at 17 s, 16 m at 19 s).
- The IMU is kept as logged; all three frames are right-handed, which is all the filter needs. How the axes were checked: at rest, az shows the sign of g; the correlation of gyro z with the truth's heading rate (clockwise) shows the sign of z; that of ax with the change of speed shows the sign of x. PPC: x forward, y left, z up (az = +g, −0.999, +0.97), although its README says y right, z down. UrbanNav: x forward, y right, z down (az = −g, +0.99, +0.94). CardiffNav: x backward, y left, z down (az = −g, +0.996, −0.84).
- CardiffNav's gyro correlation is highest with no time shift (0.996, against 0.98 at ±0.5 s), so its IMU and its truth share a clock.
- CardiffNav's IMU is only in its 25.7 GB ROS bag. The first run reads `/imu/data` with the `rosbags` package (in `requirements.txt`) and saves it as `imu.csv` next to the bag, so later runs do not read the bag.
- Ground truth: PPC and UrbanNav as published (position and ENU velocity); CardiffNav's 1 Hz ECEF converted to ENU, with velocity from the position differences. CardiffNav's bag starts 17 s after its truth and runs 18 s past its end, so 142 s of its 160 s are scored.
- The car leaves 7.9 s into UrbanNav Odaiba and 1.9 s into CardiffNav sequence 04, so the 10 s "at rest" window of `THETA0` holds about 2 s and 8 s of driving; their `q_acc` and `q_gyro` start higher than their sensors'.

**Time.** `python main.py --plan` estimates about 4.7 h of GPU search on an RTX 4060 Laptop (PPC 2.4 h, Odaiba 1.0 h, CardiffNav 1.3 h); the CPU validation, maps, sections and the out-of-sample check come on top.

**Settings.** As in `rig`: w = 1, dof = 6 here, plausibility rule on with `max_speed_ms` = 35 m/s (`ekf.data.MAX_SPEED_MS`), all 7 parameters searched.

**Getting the raw data** (not in git, about 30 GB). Each folder holds the files directly, without subfolders:
- `raw_data/ppc/nagoya_run1/`: `imu.csv`, `reference.csv`, `rover.obs` and `base.nav` from `nagoya/run1/` of the PPC-Dataset zip (155 MB; OneDrive link in its README, which needs a browser).
- `raw_data/urbannav/odaiba/`: `imu.csv`, `reference.csv`, `rover_ublox.obs` and `base.nav` from `Odaiba/` of `Tokyo_Data.zip` (4.1 GB; Dropbox link in the UrbanNav README). The LiDAR bag is not needed.
- `raw_data/cardiffnav/seq04/`: the sequence 04 bag, any name ending in `.bag` (25.7 GB; Google Drive link in the CardiffNav README), plus `cardiff4_ecef.tum` from `GroundTruth/` and `cardiff4.obs` and `cardiff.nav` from `RINEX/` of the CardiffNav GitHub repo.
- RTKLIB is not installed by pip: download the RTKLIB 2.4.3 b34 release from github.com/tomojitakasu/RTKLIB/releases and copy `bin/rnx2rtkp.exe` to `tools/rtklib/`. The binary runs on Windows.

## Optimizers

All five use the same budget, the same decision vector and bounds, the same fitness and the GPU backend. Settings are in each `optimizers/<NAME>_config.py`.

| | GA | PSO | DE | GWO | BO |
|---|---|---|---|---|---|
| Population × generations | 100, then 98 new children per generation (+ the 2 elites) | 100 × 10 | 100 × (1 + 9) | 100 × 10 | initial design 100 + 9 batches of 100 |
| Evaluations per seed | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 |
| Seeds | 1–10 | 1–10 | 1–10 | 1–10 | 1–10 |
| Operators | tournament 3, 2 elites (kept with their scores, not re-scored), BLX-0.5 crossover (0.9), Gaussian mutation (0.2, σ = 10 % of range) | global best, inertia 0.9 → 0.4, c1 = c2 = 1.49445, velocity clamp 20 %, absorbing walls | DE/rand/1/bin, F = 0.7, CR = 0.9, greedy selection | α/β/δ = the three best wolves found so far, a from 2 to 0 | Gaussian process (Matérn-5/2, one length scale per parameter) on log score; log expected improvement; batch by Kriging believer over 5,120 candidates |
| Starting population | uniform in bounds, `THETA0` as one individual | uniform in bounds, `THETA0` as one particle | uniform in bounds, `THETA0` as one individual | uniform in bounds, `THETA0` as one wolf | Latin hypercube, `THETA0` as one point |

Every run draws from its own random stream, `ekf.optimizer_rng(name, seed)`, so the runs of different optimizers are independent samples and can be compared with a Mann-Whitney test.

Changed in version 2 (`ISSUES.md` #5, #12–14): PSO now starts from `THETA0` like the others; GA, PSO, DE and GWO no longer share the same initial population for a given seed; GWO keeps the best wolves found so far as leaders (canonical GWO; before, the leaders were the best of the current pack only, so the pack could lose its best wolf); GA no longer spends 18 of its 1,000 evaluations re-scoring its elites.

HISA, on the `hisa` branch, searches a different decision vector (initial biases and R) at its own budget, so it is not part of `main.py`.

## Layout

| Path | Purpose |
|---|---|
| `data/` | The cleaned ETH Zurich flight. Do not clean it again |
| `raw_data/` | Raw files of every other dataset (not in git, large) |
| `data_pipeline/` | Adapters that turn `raw_data/` into one canonical format, with an `ekf_ready` verdict per dataset; `osm_truth.py` traces the rig drives' ground truth on OpenStreetMap; `rtklib.py` computes the GPS fixes of the urban drives from their raw observations |
| `tools/rtklib/` | `rnx2rtkp.exe` of RTKLIB 2.4.3 b34, used by `data_pipeline/rtklib.py` |
| `processed_data/` | The pipeline's output, one folder per dataset (generated, ignored by git). The EKF reads only this |
| `ekf/data.py` | `load_data(dataset)` from `processed_data/` (a derived dataset reads IMU and truth from its source), the per-dataset `THETA0`, dataset selection, `degrade_gps`, and `perturb`/`PERTURBATIONS` for `ekf.robustness` |
| `ekf/filter.py` | The EKF, built on `filterpy.kalman.ExtendedKalmanFilter` |
| `ekf/tuning.py` | Decision vector, bounds, `theta_to_QR`, the canonical `fitness`, `FitnessTracker`, `robustness` and the result helpers |
| `ekf/gpu.py` | The same EKF batched over candidates on the GPU (PyTorch, float64), used by `FitnessTracker(backend="gpu")`, and `compare_with_cpu` |
| `ekf/response.py` | Mean NIS of every incumbent of a run (on the GPU), and the accuracy-NIS-compute path of a seed |
| `optimizers/` | The optimizers `GA.py`, `PSO.py`, `DE.py`, `GWO.py`, `BO.py`; settings in `<NAME>_config.py` |
| `main.py` | Prepares the datasets, runs every optimizer on each and builds all outputs |
| `reset.py` | Removes one scenario's generated data (`results/<scenario>/` and its degraded datasets) so its next run starts from scratch; `--all` removes everything generated |
| `make_noisy_gps.py` | Writes a derived dataset with white (and optionally Gauss-Markov) noise on its GPS, or (`--sections`) raw GPS with the three degraded sections |
| `plot_response.py` | Tables, convergence figures and the accuracy-vs-convergence figure, from the results |
| `plot_maps.py` | OpenStreetMap maps per dataset: ground truth, GPS, baseline EKF and each optimizer's best run (`map.png`, `map.html`) |
| `plot_rig_truth.py` | Scenario `rig`: each drive's GPS fixes and OSM-traced truth on the map, with the GPS error along and across the road (`processed_data/rig/<car>/truth.png`) |
| `plot_sections.py` | Scenario `outages`: each filter's error and consistency in and after each degraded GPS section (`sections.md`, `sections.png`) |
| `held_out.py` | The [out-of-sample check](#out-of-sample-check): every tuned θ scored on new noise draws and on the other iNav-WHU drive (`held_out.csv`, `summary/held_out.md`) |
| `allan.py` | Allan variance of each drive's IMU at rest (`results/allan/allan.md`); `--score` runs the EKF with those values on every benchmark drive (`results/allan/allan_ekf.md`) |
| `analysis/split_rmse.py` | RMSE_h of every benchmark run split by GPS availability: whole drive, GPS available, clean, outage (`summary/split_rmse*.md`; how-to in [`docs/SPLIT_RMSE.md`](docs/SPLIT_RMSE.md)) |
| `analysis/gps_quality.py` | The city drives: mean NIS split by RTKLIB's reported σ, and RMSE_h just after a GPS gap and away from gaps (`summary/gps_quality.md`) |
| `analysis/eth_accelerometer.py` | The check behind `ISSUES.md` #10: whether ETH's low specific force explains its outage drift |
| `run_baseline.py` | Evaluates `THETA0` through the same fitness and writes `results/baseline/` (`results/<dataset>/baseline/` for other datasets) |
| `plot_trajectories.py` | Map of ground truth, GNSS and EKF trajectories in local ENU, with the error over time |
| `paper/` | The paper: `elsevier/` (Elsevier CAS double column) and `acm/` (ACM `acmsmall`), the same text; `ieee/` is an earlier, shorter IEEE conference draft. See [`paper/README.md`](paper/README.md) |
| `report/` | The B.Tech project report (`build_report.py` writes `BTP_Report.docx`) and its figures |
| `docs/` | Design notes and reviews (`ASSUMPTIONS.md`, `BAYESIAN_OPTIMIZATION.md`, `ISSUES.md`, `REVIEW.md`, `SPLIT_RMSE.md`) and reference papers (`docs/references/`) |

## Quick start

```bash
pip install -r requirements.txt
python main.py --plan                           # prepare the datasets; what the benchmark will do, and how long
python main.py                                  # the default scenario (benchmark), reusing finished runs
# python reset.py                               # only to start over: removes results/benchmark/ (asks first)

# single pieces
python run_baseline.py                          # ETH Zurich flight
python -m optimizers.GA --dataset inavwhu/playground00     # one optimizer on one dataset

# any other dataset: process it, then run on it
python -m data_pipeline --list                  # datasets and their EKF status
python -m data_pipeline --select inavwhu/street00
python run_baseline.py --dataset inavwhu/street00     # asks on a terminal if --dataset is omitted
python -m optimizers.PSO --dataset inavwhu/street00
python plot_trajectories.py --dataset inavwhu/street00
```

```python
import numpy as np
import ekf

data = ekf.load_data()
score = ekf.fitness(data, ekf.THETA0)             # optimizer score: RMSE_h weighted by NIS consistency
rmse = ekf.evaluate(data, ekf.THETA0)["rmse_h"]   # whole-flight horizontal RMSE, metres

# What every optimizer calls: same fitness, plus budget, best-so-far history and timing
seed = 1
cost_fn = ekf.make_cost_fn(data, max_evals=1000, n_workers=8)
rng = ekf.optimizer_rng("MyOptimizer", seed)      # its own random stream
# the search space is the dataset's active parameters: cost_fn.lower, .upper, .theta0, .names
population = rng.uniform(cost_fn.lower, cost_fn.upper, (20, cost_fn.lower.size))
costs = cost_fn.evaluate_many(population)         # or cost_fn(theta) for one candidate
# ... the optimizer's own loop, until cost_fn.exhausted ...
row, _ = ekf.run_summary(data, cost_fn, "GA", seed, rmse_baseline=rmse)
ekf.save_run("results/GA", row, cost_fn)          # runs.csv + convergence_seed<seed>.csv
cost_fn.close()
```

With `n_workers > 1` the script must run its optimizer under `if __name__ == "__main__":`, which Windows multiprocessing requires.

To score each population as one batch on the GPU instead, pass `backend="gpu"` (needs a CUDA build of PyTorch, see `requirements.txt`):

```python
cost_fn = ekf.make_cost_fn(data, max_evals=2000, backend="gpu")
costs = cost_fn.evaluate_many(population)         # 200 candidates -> one batched EKF pass
```

## Results: benchmark (version 2)

`python main.py --scenario benchmark` on an RTX 4060 Laptop GPU, 6 December 2026: GA, PSO, DE, GWO and BO, population 100, 1,000 evaluations × seeds 1–10, seeds side by side (1,000 candidates per GPU pass), on the two iNav-WHU drives with degraded sections and our three car drives. 14.1 h in all. The GPU-vs-filterpy check passed on all five datasets (largest difference 5.7 × 10⁻⁷; 1–4 numerically chaotic candidates left out per dataset). Full tables in [`results/benchmark/summary/`](results/benchmark/summary/).

**Whole-drive RMSE_h (m), mean over 10 seeds** (± std in `results_table.md`). Raw GPS "hold" keeps the last fix (what GPS alone gives in real time); "interp." draws a line between fixes, which uses future data.

| Dataset | Raw GPS hold / interp. | Baseline `THETA0` | GA | PSO | DE | GWO | BO |
|---|---:|---:|---:|---:|---:|---:|---:|
| `playground00` | 9.74 / 3.09 | 6.58 | 1.86 | 1.83 | 1.88 | 1.82 | **1.81** |
| `street00` | 10.16 / 3.20 | 3.94 | 2.17 | 2.07 | 2.27 | 2.22 | **2.05** |
| `rig/carA` | 17.18 / 6.54 | 7.95 | 6.66 | 6.65 | 6.68 | 6.65 | **6.65** |
| `rig/carB` | 14.11 / 5.31 | 6.36 | **5.45** | 5.45 | 5.48 | 5.45 | 5.45 |
| `rig/carC` | 14.04 / 6.83 | 8.93 | 6.82 | **6.80** | 6.87 | 6.83 | 6.81 |

What they show:

1. **Tuning pays on every dataset.** iNav-WHU: 6.58 → 1.8 m and 3.94 → 2.1 m. Cars: 7.9 → 6.6 m, 6.4 → 5.5 m and 8.9 → 6.8 m. Against GPS alone in real time (last fix held), the tuned EKF is 7.9–8.1 m better on iNav-WHU and 7.2–10.5 m better on the cars, where fixes come only every 2 s.
2. **DE is the weakest optimizer**: its final score is significantly worse than at least two of the others on every dataset (Holm-adjusted p < 0.05, `significance.md`). On iNav-WHU, BO has the lowest mean and is significantly better than GA and DE. On the cars, GA, PSO, GWO and BO end within 0.03 of each other in score, with no significant difference.
3. **BO gets there first.** Its best-so-far score is the lowest at k = 200 on all five datasets and at k = 300 on four (`convergence_table.md`). It costs more time: its Gaussian-process fits run on the CPU, 60–64 min per 10 seeds on iNav-WHU against 51–55 min for the others, and 21–24 min against 8–11 min on the cars.
4. **On the cars the truth sets the floor.** The tuned filter ends at the error of the interpolated GPS (6.65 against 6.54 m on carA). The truth is the road's centre line, so a car in its lane is several metres off it across the road, and no filter can remove that. In 19 of the 150 best car runs (carA and carB) `log_r_xy` sits on its lower bound: the filter is told to follow the GPS. The cars' result is the IMU bridging the 2 s between fixes, not a better position than the GPS.
5. **Out of sample** (`held_out.md`): on new noise draws of iNav-WHU the tuned θ lose 30–60 % (DE on `street00`: 2.3 → 7.3 m), and the ranking there is not significant, except against DE and, on `street00`, PSO (p = 0.011 against GWO). A θ tuned on one car scores 6.2–6.9 m on the other two cars, better than those cars' own `THETA0` (6.4–8.9 m). GA ranks first on all three cars by score, but the RMSE_h differences are under 0.3 m.
6. **NIS**: the whole-drive mean NIS is at dof (3 on iNav-WHU, 5 on the cars) for every optimizer, because the score aims for it. On iNav-WHU it is still about 34 inside the degraded sections and 0.05–0.1 outside, so a constant R cannot be consistent in both (`docs/ISSUES.md` #2, #11).
7. **Time**: seeds side by side took 51–55 min per optimizer for 10 seeds on iNav-WHU, against 63.6 min for 5 seeds one at a time in version 1 on the same GPU, about 2.4 times faster per seed. GWO on `street00` took 88.7 min, with the machine busy for part of it.

## Results

> **These are the results of benchmark version 1**, from the code before the fixes in [`ISSUES.md`](docs/ISSUES.md): 5 seeds, bounds ± 3 / ± 2, 7 parameters on every dataset, an interpolated (non-causal) raw-GPS reference, PSO without `THETA0`, GWO without elitism, and GA, PSO, DE and GWO sharing their initial populations. They will be replaced by the version-2 run. Until then, read them with [`REVIEW.md`](docs/REVIEW.md): the ETH numbers describe one noise draw, "vs raw GPS" uses the interpolated reference, and items 3 and 5 of [What the results show](#what-the-results-show) are not supported.

`python main.py` (scenario `outages`) on an RTX 4060 Laptop GPU, 22 November 2026: GA, PSO, DE and GWO, population 100 × 10 generations = 1,000 evaluations × seeds 1–5, on `eth_outages_s0`, `playground00_outages_s0` and `street00_outages_s0`, each from its own `THETA0`. Setup:
- the raw GPS of each receiver, with three sections of 76.2 m (250 ft) of travel: about 5 m added error, about 15 m, and an outage ([scenario](#scenario-outages-raw-gps-with-degraded-sections));
- the optimizer score, which weighs RMSE_h by NIS consistency ([below](#the-optimizer-score));
- the GPS plausibility rule on ([GPS plausibility rule](#gps-plausibility-rule)).

Total 9.75 h: ETH 0.65 h, `playground00` 4.40 h, `street00` 4.64 h. BO was added on 29–30 November 2026 with `python main.py --optimizers BO` on an RTX 3050 Laptop GPU (3.85 h), under the same `check_configs` rules; see [`BAYESIAN_OPTIMIZATION.md`](docs/BAYESIAN_OPTIMIZATION.md) §14. The GPU-vs-filterpy check of the optimizer score passed on all three datasets (largest scaled difference 7.1 × 10⁻⁹, no chaotic candidates), and every seed used exactly 1,000 evaluations. All numbers are re-scored by the filterpy reference. Full tables:
- [`results/outages/summary/results_table.md`](results/outages/summary/results_table.md)
- [`best_values.md`](results/outages/summary/best_values.md)
- [`sections.md`](results/outages/summary/sections.md)

### The optimizer score

The five optimizers each minimise one number, so the two measures, accuracy (RMSE_h) and consistency (NIS), are combined into one **optimizer score**:

$$\text{optimizer score} = \text{RMSE}_h \times \left(1 + \left|\log_{10}\frac{\text{mean NIS}}{\text{dof}}\right|\right)$$

- **RMSE_h** is the horizontal position error over the whole drive, in metres.
- **mean NIS / dof** says how honest the filter's confidence is. `dof` is the mean NIS of a consistent filter: 6 on ETH (GPS position and velocity), 3 on iNav-WHU (position only).
- **The multiplier** is 1 when NIS = dof, so a consistent filter scores exactly its RMSE_h. The further NIS is from dof, too high (overconfident) or too low (underconfident), the larger the multiplier. A filter 10× off either way scores twice its RMSE_h.

The score has no physical unit; it only ranks candidates. Read accuracy from the RMSE_h column and consistency from the NIS column.

**Example, from the ETH rows below:**

| | RMSE_h | Mean NIS (dof 6) | Multiplier | Optimizer score |
|---|---:|---:|---:|---:|
| Baseline (`THETA0`) | 609.29 m | 2.55 | 1 + \|log₁₀(2.55 / 6)\| = 1.37 | 835.7 |
| GWO, best seed | 16.63 m | 5.55 | 1 + \|log₁₀(5.55 / 6)\| = 1.03 | 17.20 |

The baseline's score is 37 % above its RMSE_h because its NIS is less than half of 6; GWO's best seed is nearly consistent, so its score is close to its RMSE_h. On iNav-WHU the tuned filters end at NIS ≈ 3, so their score and RMSE_h nearly coincide (1.845 against 1.834 for GWO on `playground00`).

**Why the log.** NIS is wrong by a factor, not by an amount, and the log measures factors:

| Mean NIS (dof 3) | Plain difference \|NIS − 3\| | \|log₁₀(NIS / 3)\| |
|---:|---:|---:|
| 6 (2× overconfident) | 3.0 | 0.30 |
| 1.5 (2× underconfident) | 1.5 | 0.30 |
| 30 (10× overconfident) | 27 | 1.0 |
| 0.3 (10× underconfident) | 2.7 | 1.0 |

1. **Over- and underconfidence count the same.** A plain difference would punish the overconfident filter up to 10× harder, since NIS can grow without limit but cannot fall below 0.
2. **NIS cannot swamp accuracy.** NIS reaches the hundreds: 94.5 for the most accurate random candidate on `playground00`, 392 for `THETA0` inside its 15 m section. On the log scale a NIS of 100 (dof 3) is a multiplier of 2.5, a strong push toward consistency that still leaves RMSE_h in charge.
3. **It matches the search variables.** θ holds log₁₀ of the noise variances, and NIS scales roughly with how wrong R is (R 10× too small gives NIS about 10× too large). One unit of `log_r_xy` moves the penalty by about one unit, and dividing by `dof` makes it the same on ETH and iNav-WHU.

The weight in front of the log (1 here, `NIS_WEIGHT` in `main.py`) is a choice: at 0.5 the score would lean toward accuracy, at 2 harder toward consistency. Code: `ekf.tuning.objective_value`; details in [Canonical fitness](#canonical-fitness).

### Headline numbers

Mean ± std over 5 seeds, over the whole drive with the sections included. Raw GPS is the error of the degraded fixes. A consistent filter has mean NIS = dof: 6 on ETH (position and velocity), 3 on iNav-WHU.

| Dataset (raw GPS) | Method | Optimizer score | RMSE_h (m) | Mean NIS (dof) | Evals to 99 % | Time per seed |
|---|---|---:|---:|---:|---:|---:|
| ETH (4.61 m) | Baseline (`THETA0`) | 835.7 | 609.29 | 2.55 (6) | – | – |
| | GA | 29.38 ± 6.50 | 25.44 ± 6.94 | 9.45 | 491 ± 366 | 1.8 min |
| | PSO | 28.86 ± 7.84 | 24.00 ± 6.62 | 8.00 | 294 ± 225 | 1.8 min |
| | DE | 45.83 ± 15.01 | 39.90 ± 15.67 | 7.10 | 444 ± 358 | 1.8 min |
| | GWO | 28.62 ± 12.11 | 26.06 ± 7.68 | 5.24 | 429 ± 296 | 1.8 min |
| | **BO** | **27.01 ± 2.79** | **22.75 ± 2.55** | 5.24 | 283 ± 153 | 3.0 min † |
| `playground00` (3.09 m) | Baseline (`THETA0`) | 11.60 | 6.582 | 17.37 (3) | – | – |
| | GA | 1.853 ± 0.011 | 1.836 ± 0.029 | 3.05 | 366 ± 159 | 12.2 min |
| | PSO | 1.848 ± 0.024 | 1.844 ± 0.024 | 2.99 | 156 ± 92 | 12.2 min |
| | DE | 1.922 ± 0.022 | 1.847 ± 0.037 | 3.17 | 425 ± 208 | 12.2 min |
| | GWO | 1.845 ± 0.025 | 1.834 ± 0.028 | 2.98 | 365 ± 48 | 12.2 min |
| | **BO** | **1.814 ± 0.028** | **1.812 ± 0.029** | 3.00 | 163 ± 68 | 13.4 min † |
| `street00` (3.20 m) | Baseline (`THETA0`) | 6.475 | 3.940 | 13.20 (3) | – | – |
| | GA | 2.265 ± 0.098 | 2.222 ± 0.109 | 2.95 | 593 ± 221 | 12.9 min |
| | PSO | 2.063 ± 0.055 | 2.059 ± 0.056 | 3.01 | 183 ± 230 | 12.9 min |
| | DE | 2.347 ± 0.152 | 2.287 ± 0.144 | 3.11 | 609 ± 231 | 12.9 min |
| | **GWO** | **2.041 ± 0.112** | **2.037 ± 0.110** | 3.00 | 673 ± 198 | 12.9 min |
| | BO | 2.073 ± 0.040 | 2.066 ± 0.040 | 3.00 | 573 ± 155 | 14.0 min † |

† BO ran on a slower GPU (RTX 3050 against RTX 4060) and the machine was not idle for the whole run, so its measured times (4.9, 17.5 and 20.5 min per seed) cannot be compared with the others'. The GPU pass for a batch of 100 costs the same whichever optimizer picks the candidates, so the time shown is the others' time plus BO's own surrogate time (59–85 s per seed). See [`BAYESIAN_OPTIMIZATION.md`](docs/BAYESIAN_OPTIMIZATION.md) §14.

### In the sections

The best seed of each optimizer against the baseline (`plot_sections.py`, all numbers in [`sections.md`](results/outages/summary/sections.md)). RMSE_h in metres. "Outage end" is the error when the GPS comes back, which is the drift on the IMU alone.

| Dataset | Filter | 5 m section | 15 m section | Outage: RMSE_h | Outage end | Outside the sections |
|---|---|---:|---:|---:|---:|---:|
| ETH | Baseline | 3.11 | 4.06 | 3,489 | 7,403 | 3.91 |
| | GA / PSO / DE / GWO | 3.06–3.11 | 3.89–5.41 | 92–114 | 50–292 | 3.82–3.93 |
| | BO | 3.36 | 3.46 | 116 | 299 | 4.08 |
| `playground00` | Baseline | 2.81 | 9.97 | 28.75 | 71.43 | 1.12 |
| | GA / PSO / DE / GWO | 1.85–1.96 | 5.74–6.36 | 0.99–1.75 | 0.88–3.80 | 1.16–1.29 |
| | BO | 1.86 | 5.85 | 1.02 | 0.77 | 1.25 |
| `street00` | Baseline | 2.81 | 9.13 | 14.71 | 34.74 | 1.12 |
| | GA / PSO / DE / GWO | 2.12–2.18 | 6.56–7.30 | 1.64–3.54 | 3.52–11.59 | 1.19–1.28 |
| | BO | 2.07 | 6.71 | 1.92 | 6.28 | 1.29 |

### What the results show

1. **Tuning makes the iNav-WHU filter bridge the outage.** At `THETA0` the 54–61 s outage ends 71 m (`playground00`) and 35 m (`street00`) off. The tuned filters end it 0.9–3.8 m and 3.5–11.6 m off, so the whole-drive RMSE_h falls from 6.58 to 1.83 m and from 3.94 to 2.04 m. Holding the last GPS fix, which is all GPS alone can do in real time, gives 9.74 and 10.16 m; the 3.09 and 3.20 m first quoted here interpolated through the outage with future data (`ISSUES.md` #1). The price is small: outside the sections the tuned filters are 0.04–0.17 m worse than `THETA0` (1.16–1.29 against 1.12 m), which trusts the receiver's ~1 m fixes more.
2. **The noisy sections are smoothed.** In the 15 m section (GPS error about 17 m) the tuned iNav-WHU filters stay at 5.7–7.3 m, against 9.1–10.0 m at `THETA0`; in the 5 m section 1.9–2.2 m against 2.8 m. On ETH, GPS velocity keeps every filter at 3–5 m in both noisy sections, tuned or not.
3. **~~NIS is consistent now.~~ Not supported** (`ISSUES.md` #2). Every iNav-WHU optimizer ends at mean NIS 2.95–3.17 for 3, and ETH at 5.2–9.5 for 6, but that mean is what the score aims for. Split, the tuned iNav-WHU filters are about 10 times overconfident inside the noisy sections (NIS 30–36) and 30–75 times underconfident outside them (NIS 0.04–0.10). A constant R cannot be right for both.
4. **ETH's IMU cannot bridge 82 s.** Tuning cuts the outage drift from 7.4 km to 50–292 m and the whole-drive RMSE_h from 609 m to 16.5–53.5 m, but that is still worse than holding the last GPS fix (9.30 m). The result depends on the seed (± 7–16 m), and on new noise draws the same θ give 68–367 m (`ISSUES.md` #3), so the ETH numbers describe one draw. GA and DE seed 2 end on the identical θ: both start from the same initial population for the same seed (fixed in version 2), found their best at evaluation 3, and never improved on it in the other 997. On ETH, the score is dominated by how the outage drift happens to fall, which the optimizers cannot steer well.
5. **~~GWO and PSO lead the four evolutionary methods.~~ Only partly supported** (`ISSUES.md` #5, #6). GWO has the lowest mean score of the four on all three datasets, but with 5 seeds only DE's last place on `playground00` and PSO and GWO beating GA and DE on `street00` are significant, and the `street00` order changes on new noise draws. "PSO converges fastest" came from the metric: PSO's first candidate was random while the others started at `THETA0`; measured from the end of the first population, PSO is in the same range as the others.
6. **The plausibility rule.** It discarded 4–5 fixes in each iNav-WHU run and 20–60 of ETH's 13,118.
7. **Compute.** A seed takes 1.8 min on ETH and 12.2–12.9 min on iNav-WHU; the run took 9.75 h (`--plan` estimated 6.0 h). BO adds 59–85 s of surrogate work per seed, which is about +70 % on ETH and +9–10 % on iNav-WHU.
8. **BO has the best mean on ETH and `playground00` and gets there sooner.** Its mean score is lowest on ETH (27.01, with less than half the others' spread) and on `playground00` (1.814); on `street00` it is third (2.073, behind GWO and PSO). At 1,000 evaluations it is significantly better than DE on every dataset and GA on `street00` (Mann-Whitney p ≤ 0.032), and not distinguishable from the rest. It gets to good scores sooner: at 300 evaluations its mean on `playground00` (1.858) is already about what the others reach at 1,000, significantly ahead of all four (p ≤ 0.016). Its fitted model also shows that `log_r_vel` does not affect the iNav-WHU score (length scale at its upper bound), as expected without GPS velocity. Held-out noise seeds and the review's caveats apply to BO as to the others ([`REVIEW.md`](docs/REVIEW.md)).

### Graphs

**Convergence: best-so-far optimizer score against evaluations, median of 5 seeds; band = best to worst seed**

![Convergence](results/outages/summary/convergence.png)

**The two measures: final RMSE_h against mean NIS, dots per seed, diamonds per optimizer; dotted line = consistent**

![Accuracy vs NIS](results/outages/summary/accuracy_vs_nis.png)

**Horizontal error around each degraded section: baseline and the best seed of each optimizer**

![Sections](results/outages/summary/sections.png)

**Accuracy vs convergence speed**

![Accuracy vs convergence](results/outages/summary/accuracy_vs_convergence.png)

Per-dataset convergence with every seed: [`eth_outages_s0`](results/outages/eth_outages_s0/convergence.png), [`playground00_outages_s0`](results/outages/inavwhu/playground00_outages_s0/convergence.png), [`street00_outages_s0`](results/outages/inavwhu/street00_outages_s0/convergence.png).

### Maps

One map per filter, with the three sections marked on the ground truth; `map.html` in each dataset folder has every track in one interactive map.

**ETH**

![ETH map](results/outages/eth_outages_s0/map.png)

**`playground00`**

![playground00 map](results/outages/inavwhu/playground00_outages_s0/map.png)

**`street00`**

![street00 map](results/outages/inavwhu/street00_outages_s0/map.png)

## Reference results

Whole-flight horizontal RMSE against ground truth (`python run_baseline.py`), on the clean ETH flight (no degraded sections), measured before version 2; raw GPS here is interpolated between fixes, which with no outage differs from the held value only by the lag between fixes:

| Source | RMSE_h | vs raw GPS | RMSE_v | RMSE_3D | Mean NIS (expected 6) |
|---|---|---|---|---|---|
| Raw GPS, no filter | 3.604 m | – | – | – | – |
| EKF, `THETA0` | 3.775 m | +0.171 m | 5.802 m | 6.922 m | 0.97 |

The baseline EKF is **worse than raw GPS** on whole-flight horizontal RMSE. Most of the GPS error against ground truth is a slowly varying bias that a GPS–IMU filter cannot see, so an optimizer can improve on the baseline EKF and still not beat raw GPS. Results always report both comparisons. A mean NIS of 0.97 against the expected 6 means the baseline is underconfident: Q or R is larger than the innovations support.

Robustness of `THETA0`, $\Delta\text{RMSE}_h$ against its clean 3.775 m:

| Perturbation | RMSE_h | ΔRMSE_h | ΔRMSE_h % |
|---|---|---|---|
| `gps_noise_1m` | 3.781 m | +0.006 m | +0.16 % |
| `gps_noise_2m` | 3.824 m | +0.049 m | +1.30 % |
| `gps_vel_noise` | 3.782 m | +0.007 m | +0.19 % |
| `imu_noise` | 3.776 m | +0.000 m | +0.01 % |
| `gps_drop_50` | 3.822 m | +0.047 m | +1.24 % |
| Mean / max | | +0.022 m / +0.049 m | |

One fitness evaluation, a full-flight run, takes about 6–8 s on one core of the machine used here.

## The EKF

The filter is `GpsImuEKF` in `ekf/filter.py`, a subclass of filterpy's `ExtendedKalmanFilter`. filterpy runs the covariance algebra: `predict()` forms $P^- = F P F^\top + Q$, and `update()` forms $S$, $K$, the state correction and the Joseph-form covariance. The subclass supplies the nonlinear motion model, its Jacobian and the per-step $Q$ by overriding `predict_x`.

### Changes from the earlier filter

| Earlier filter | Now | Why |
|---|---|---|
| Hand-written predict and update | filterpy `ExtendedKalmanFilter` | One tested implementation of the Kalman equations |
| Q added per IMU step, with no `dt` | Continuous noise densities, discretised every step as $G Q_c G^\top \Delta t$ | A 1.1 s IMU gap now gets 11 times the noise of a 0.1 s step. Tuned values no longer depend on the IMU rate |
| Additive noise on all four quaternion components | Gyro noise mapped into $q$ through $\tfrac{1}{2}\Xi(q)$ | Noise stays in the tangent space of the unit quaternion, instead of also inflating its norm |
| Euler quaternion step | Exact step for constant body rate | Keeps $q$ close to unit norm at 10 Hz, where rates reach 1 rad/s |
| Position step $p + v\,\Delta t$ | $p + v\,\Delta t + \tfrac{1}{2} a_n \Delta t^2$ | Consistent with the velocity step |
| GPS position only | GPS position **and velocity** | Velocity makes yaw and accelerometer bias observable. The earlier bias drifted to 5.8 m/s² |
| `THETA0` from order-of-magnitude guesses | `THETA0` from the flight's own sensor statistics | See [Decision vector](#decision-vector) |
| Always a 6-D GPS update | The update uses the GPS channels the dataset has (NaN marks a missing one) | An F9P `.pos` file has no velocity and a phone has no altitude. ETH keeps all six and is unchanged |
| Yaw always starts facing east | For datasets with no GPS velocity, yaw starts along the GNSS course of the first leg | With position-only GPS yaw is barely observable; see [Results on other datasets](#results-on-other-datasets) |
| Every GPS fix accepted | An optional chi-square gate, **off by default** | Measured to hurt ETH; see [Known limits](#known-limits) |

### State (16)

| Symbol | Indices | Meaning | Units |
|---|---|---|---|
| $p$ | `x[0:3]` | Position, ENU | m |
| $v$ | `x[3:6]` | Velocity, ENU | m/s |
| $q$ | `x[6:10]` | Attitude quaternion, body to navigation, Hamilton, scalar first | – |
| $b_a$ | `x[10:13]` | Accelerometer bias | m/s² |
| $b_g$ | `x[13:16]` | Gyroscope bias | rad/s |

Conventions: ENU navigation frame centred on the first GPS fix; body frame x forward, y right, z down (`az` reads about −1 g); gravity $g = [0, 0, -9.80665]$; $R(q)$ maps body vectors into the navigation frame.

### 1. Initialise (`init_state`)

| State | `x0` | `P0` diagonal |
|---|---|---|
| $p$ | First GPS fix | 25 (5 m) |
| $v$ | GPS velocity at that fix | 2.25 (1.5 m/s) |
| $q$ | Roll and pitch from the mean specific force over the first 1 s, yaw 0 | 0.07 (about 30°) |
| $b_a$ | 0 | 0.25 (0.5 m/s²) |
| $b_g$ | 0 | 0.0027 (about 3 °/s) |

Yaw 0 means the body x axis points east. There is no magnetometer, so yaw is corrected from GPS velocity once the vehicle moves.

**Without GPS velocity** (the iNav-WHU F9P data) that correction is weak, so when `ekf.filter.OPTIONS["init_heading"]` is set (the default) the initial yaw is turned to the GNSS course of the first leg (`initial_heading_correction`). The course is the direction from the last fix near the start to the first fix 8 m away, which cancels the slow GNSS offset and is good to about 8°. The attitude is propagated with the gyro (bias taken from the stationary start) to the middle of that leg, and the yaw offset that makes body x point along the course there is applied to the initial quaternion. It assumes the vehicle moves along body x, and it does nothing for datasets with GPS velocity (ETH) or if the vehicle never moves 8 m. A missing velocity channel starts at 0, so the start is assumed to be at rest.

### 2. Predict (every IMU sample, `predict_x` then filterpy's `predict`)

With the IMU sample at $k-1$ held over $\Delta t$:

$$a = a_m - b_a, \qquad \omega = \omega_m - b_g, \qquad a_n = R(q)\,a + g$$

$$
\begin{aligned}
p_k &= p + v\,\Delta t + \tfrac{1}{2}\,a_n\,\Delta t^2 \\
v_k &= v + a_n\,\Delta t \\
q_k &= \Phi_q(\omega)\,q, \qquad \Phi_q = \cos\tfrac{\lVert\omega\rVert\Delta t}{2}\,I_4 + \frac{\sin(\lVert\omega\rVert\Delta t/2)}{\lVert\omega\rVert}\,\Omega(\omega) \\
b_{a,k} &= b_a, \qquad b_{g,k} = b_g
\end{aligned}
$$

**Jacobian $F$**, taken at the previous state (rows and columns in the order $p, v, q, b_a, b_g$):

$$
F =
\begin{bmatrix}
I & I\Delta t & \tfrac{1}{2}\Delta t^2\,\dfrac{\partial (R a)}{\partial q} & -\tfrac{1}{2}\Delta t^2 R & 0 \\
0 & I & \Delta t\,\dfrac{\partial (R a)}{\partial q} & -\Delta t\,R & 0 \\
0 & 0 & \Phi_q & 0 & -\dfrac{\partial (\Phi_q q)}{\partial \omega} \\
0 & 0 & 0 & I & 0 \\
0 & 0 & 0 & 0 & I
\end{bmatrix}
$$

$\partial(\Phi_q q)/\partial\omega$ is exact (`d_quat_step_dw`). Every block of $F$ matches central finite differences on random states to better than $10^{-7}$.

**Process noise.** Four white-noise inputs drive the model: accelerometer noise $n_a$, gyroscope noise $n_g$, and the random walks of the two biases, $n_{ba}$ and $n_{bg}$. With

$$
G =
\begin{bmatrix}
0 & 0 & 0 & 0 \\
-R(q) & 0 & 0 & 0 \\
0 & -\tfrac{1}{2}\Xi(q) & 0 & 0 \\
0 & 0 & I & 0 \\
0 & 0 & 0 & I
\end{bmatrix},
\qquad
Q_c = \mathrm{diag}(q_{acc} I_3,\; q_{gyro} I_3,\; q_{ba} I_3,\; q_{bg} I_3)
$$

the per-step noise is $Q = G\,Q_c\,G^\top\,\Delta t$, and filterpy forms $P^- = F P F^\top + Q$.

**Normalise.** $q \leftarrow q/\lVert q\rVert$, and $P$ is projected with $J = (I_4 - \bar q \bar q^\top)/\lVert q\rVert$ on its quaternion rows and columns, so it loses the same part of $q$ that normalising removes.

### 3. Update (each GPS fix, filterpy's `update`)

$$
z = \begin{bmatrix} p_{gps} \\ v_{gps} \end{bmatrix}, \qquad
h(x) = \begin{bmatrix} p \\ v \end{bmatrix}, \qquad
H = \begin{bmatrix} I_6 & 0_{6\times 10} \end{bmatrix}, \qquad
R = \mathrm{diag}(r_{xy}, r_{xy}, r_z, r_{vel}, r_{vel}, r_{vel})
$$

filterpy computes $y = z - h(\hat x^-)$, $S = H P^- H^\top + R$, $K = P^- H^\top S^{-1}$, $\hat x = \hat x^- + K y$ and $P = (I-KH)P^-(I-KH)^\top + K R K^\top$. Then $q$ is normalised as above. NIS is $y^\top S^{-1} y$; a consistent filter averages 6, the size of $z$.

That is the ETH case, with all six channels. A dataset with fewer channels (`ekf.measurement_channels`: those finite at every fix) uses the matching rows of $H$, entries of $z$ and block of $R$, and NIS then averages the number of channels: 3 for position-only GNSS. The CPU filter and the batched GPU evaluator apply the same mask.

### 4. Score

Estimated positions are interpolated onto the ground-truth times over the **complete flight**, and

$$\text{RMSE}_h = \sqrt{\frac{1}{N}\sum_{i=1}^{N} \big[(e_i - \hat e_i)^2 + (n_i - \hat n_i)^2\big]}$$

where $N$ is every ground-truth sample in the flight. Vertical RMSE, 3D RMSE and mean NIS are reported as secondary diagnostics.

## Q/R tuning

### Decision vector

Seven values, each $\log_{10}$ of a variance or noise density (the `THETA0` column is ETH's; every dataset has its own, see [Per-dataset THETA0](#per-dataset-theta0)):

| Index | Name | Fills | `THETA0` (ETH) | Bounds | Units of the variance |
|---|---|---|---|---|---|
| 0 | `log_q_acc` | $q_{acc}$, accelerometer white noise | 0.2 | ±4 | (m/s²)²·s |
| 1 | `log_q_gyro` | $q_{gyro}$, gyroscope white noise | −3 | ±4 | (rad/s)²·s |
| 2 | `log_q_ba` | $q_{ba}$, accelerometer bias random walk | −5 | ±4 | (m/s²)²/s |
| 3 | `log_q_bg` | $q_{bg}$, gyroscope bias random walk | −8 | ±4 | (rad/s)²/s |
| 4 | `log_r_xy` | GPS horizontal position | 1.0 | ±3 | m² |
| 5 | `log_r_z` | GPS vertical position (searched only if the GPS gives altitude) | 1.5 | ±3 | m² |
| 6 | `log_r_vel` | GPS velocity (searched only if the GPS gives velocity: ETH yes, iNav-WHU no) | 0.0 | ±3 | (m/s)² |

Where `THETA0` comes from: the accelerometer norm has a standard deviation of 4.1 m/s² at 10 Hz (vibration and aliasing), giving $4.1^2 \times 0.1 \approx 1.6$; gyroscope noise of about 0.1 rad/s gives $10^{-3}$; GPS position noise of 3 m and 6 m; GPS velocity variance of about 1 (m/s)², as logged in `s_variance`. The two bias values are order-of-magnitude choices. `LOWER_TIGHT` and `UPPER_TIGHT` halve the bounds. In 48 random points inside the version-1 bounds (± 3 / ± 2), no run diverged; a diverged run scores `PENALTY` and is simply never chosen.

**The tuned values are effective values, not sensor noise figures** (`ISSUES.md` #9). In version 1, runs with equal RMSE_h (± 0.03 m) on `playground00` had `log_q_acc` from −8.4 to −4.7 and `log_r_z` from 0.53 to 2.17, and BO's GP gave `log_q_acc` a length scale of 5 there, wider than the whole search range: the score barely depends on it. The tuned Q and R absorb what the model leaves out (time-correlated GNSS error, the degraded sections, IMU errors). `summary/parameter_spread.md` shows, for every dataset, how far apart the parameters of all runs within 5 % of the best score lie, and how many sit on a bound.

### Canonical fitness

There is one fitness function, `ekf.fitness(data, theta)` in `ekf/tuning.py`. It scores two measures of one run, accuracy and consistency:

```text
candidate theta
      ↓
theta_to_QR(theta)  →  Q_c, R
      ↓
complete 16-state EKF over the whole flight
      ↓
complete estimated trajectory vs complete ground truth
      ↓
whole-flight horizontal RMSE  +  mean NIS of the GPS updates
      ↓
optimizer score  (ekf.tuning.objective_value)
```

$$\text{optimizer score}(\theta) = \text{RMSE}_{h,\text{whole}} \cdot \left(1 + w \left|\log_{10}\frac{\overline{\text{NIS}}}{\text{dof}}\right|\right)$$

`dof` is the number of GPS channels the filter uses (`ekf.nis_dof`), the mean NIS of a consistent filter. The log treats over- and underconfidence alike: NIS = dof × 10 and dof / 10 both multiply RMSE_h by 1 + w. `w` is `ekf.tuning.OBJECTIVE["nis_weight"]`, set by `main.py` per scenario (`NIS_WEIGHT`): 1 for `outages`; 0 would make the score RMSE_h alone. Every run records both measures apart (`rmse_h`, `mean_nis`, `nis_consistency` = |log10(NIS/dof)|) next to the score (`fitness`) and `nis_weight` in `runs.csv`, and the mean NIS split between the GPS updates inside the degraded sections and the rest of the drive (`mean_nis_degraded`, `mean_nis_clean`, `ekf.nis_split`; the sections come from the dataset's `meta.json`, and the filter itself is never told about them). [The optimizer score](#the-optimizer-score) works through an example.

A run that diverges scores `PENALTY = 10⁶`, above any run that does not: a run counts as diverged when a position passes `MAX_POSITION = 10⁶` m. The old penalty, 1000 m, ranked a diverged run above a long ETH outage drift. The baseline `THETA0` and every optimizer (GA, PSO, DE, GWO and any later one) are scored by this function. Optimizers do not reimplement it; they call it through `FitnessTracker` (`ekf.make_cost_fn`), which:

- counts evaluations and stops at `max_evals` (`BudgetExhausted` for single calls; `evaluate_many` scores only what still fits),
- exposes only the dataset's active parameters (`lower`, `upper`, `theta0`, `names`), holds the others at `THETA0`, and records the full 7-value θ,
- clips candidates to the bounds,
- records each evaluation's score $S_k$, the best-so-far $S^*(k)$ and elapsed time after every evaluation,
- can score a population in parallel (`n_workers`), recording results in population order, so the count and the curve are the same as in a serial run,
- or, with `backend="gpu"`, score the whole population as one batched EKF on the GPU (next section),
- numbers each objective call as a generation and records `generation` with every evaluation.

The perturbed copies of the flight are never used inside the fitness.

### GPU batched evaluation (`ekf/gpu.py`)

```text
CPU reference:   candidate 1 -> EKF, candidate 2 -> EKF, ..., candidate 200 -> EKF
GPU backend:     [200 candidates] -> batched EKF -> [200 fitness values]
```

Only the candidate dimension is batched. The time recursion is the reference loop unchanged: the same IMU predictions, the same GPS updates in the same order, quaternion normalisation after each, and the same divergence checks. Each candidate keeps its own state, covariance, $Q_c$ and $R$. All arithmetic is float64. The small quaternion matrices come from constant matrices built from the reference helpers in `filter.py`, so both backends use the same functions. Each IMU step (prediction plus 0, 1 or 2 GPS updates) is recorded once as a CUDA graph and replayed, which removes Python overhead from the 27 048-step loop.

**Equivalence.** `ekf.gpu.compare_with_cpu(data, thetas)` scores the same candidates with both backends; the accepted tolerance is `TOL_RMSE = 1e-6` (on the optimizer score and every RMSE; absolute up to 1, relative above) and `TOL_NIS_REL = 1e-6`. On the RTX 4060, for GA seed 1's first generation on ETH (200 candidates, in an earlier run), 195 candidates agreed to better than $10^{-12}$ m. The largest fitness difference was $7.4 \times 10^{-8}$ m, for a strongly overconfident candidate (mean NIS 110) whose ill-conditioned updates amplify rounding. The largest relative difference in mean NIS was $7.6 \times 10^{-9}$. A candidate that diverges fails on both backends and scores `PENALTY`. `main.py` repeats this check on every dataset before any optimizer runs (`results/<dataset>/validation/`), leaving out candidates that the shifted-start test finds chaotic (step 2 of [Running everything](#running-everything)); the wider version-2 bounds contain more of them.

**Reported values always come from the reference.** `run_summary` re-scores the final best theta with the filterpy filter on the CPU. The GPU only drives the search. `best_fitness_search` is the value the search saw and `search_vs_final_diff` shows the (rounding-level) difference. If it exceeds the tolerance, the best θ is chaotic and the search may have picked it on a lucky draw: `main.py` prints a warning and records `best_reproducible: false` for that seed in the manifest. In version 1 the largest difference was 5 × 10⁻⁸.

**Speed.** One batch of 200 candidates takes about 15 s on an RTX 4060 Laptop GPU, about 0.07 s per evaluation against about 7 s for one CPU evaluation.

### Experimental structure

```text
Recorded run (IMU, GPS, ground truth)
        │
        ├── GPS degraded with white noise (make_noisy_gps.py)
        ├── THETA0 and bounds centred on the dataset's own sensors
        │
        └── Q/R optimization ── whole-flight horizontal RMSE (fitness)
```

### Rules for a fair comparison

- Same parameterization (`THETA_NAMES`, the dataset's active parameters), same bounds (`LOWER`, `UPPER`, centred on the dataset's `THETA0`), same fitness (`make_cost_fn`) and same budget (`max_evals`) for every optimizer.
- Starting population: uniform in the bounds from the run's own stream, `ekf.optimizer_rng(name, seed)`, with `THETA0` as one member of the first population for every optimizer (BO: `THETA0` plus a Latin hypercube of 99 points). The streams are independent across optimizers, so their runs are independent samples.
- Budget: every fitness call counts, including the first population. Stop as soon as `n_evals` reaches `max_evals`.
- Seeds are fixed and recorded, so every run can be reproduced. Every row records `benchmark_version`.
- Each run is written with `run_summary` and `save_run`, so every optimizer produces the same files: `runs.csv` (one row per seed) and `convergence_seed<seed>.csv` in `results/<dataset>/<NAME>/`.
- Each optimizer branch puts its settings (population size, budget, seeds and algorithm-specific values) in its own config file.

## Evaluation framework

Optimizers are compared on three dimensions, always in this order:

**Accuracy → Convergence efficiency → Computational cost**

| # | Dimension | Question | Primary metric | Column in `runs.csv` |
|---|---|---|---|---|
| 1 | Accuracy | Is the final solution good? | $\text{RMSE}_{h,\text{whole}}$ of the best theta | `rmse_h` |
| 2 | Convergence efficiency | How quickly was a good solution found? | $S^*(k)$ against $k$ | `convergence_seed<seed>.csv`; summary `evals_to_converge` |
| 3 | Computational cost | What effort was needed? | $N_{eval}$ | `n_evals`; secondary `t_total`, `t_eval` |

### 1. Accuracy

$\text{RMSE}_{h,\text{whole}}$ is the primary metric. Two comparisons are always reported separately:

$$\Delta\text{RMSE}_{EKF} = \text{RMSE}_{optimized} - \text{RMSE}_{baseline}$$

reported as `delta_vs_baseline` and `improvement_vs_baseline_pct`, and

$$\Delta\text{RMSE}_{GPS} = \text{RMSE}_{optimized} - \text{RMSE}_{GPS}$$

reported as `delta_vs_gps`, where $\text{RMSE}_{GPS}$ holds the last fix received (`ekf.gps_rmse`, causal). The interpolated value of version 1 is kept as `rmse_gps_interp`; it is not a reference a real system could reach.

An optimizer that improves on the baseline EKF but has $\Delta\text{RMSE}_{GPS} > 0$ is still worse than raw GPS and is not described as improving overall navigation. Secondary diagnostics: `rmse_v`, `rmse_3d`, `mean_nis`, `mean_nis_degraded`, `mean_nis_clean`.

**NIS.** On ETH the GPS measurement is $z = [p_x, p_y, p_z, v_x, v_y, v_z]^\top$, so $m = 6$; on iNav-WHU it is position only, $m = 3$ (`ekf.nis_dof(data)`). A correctly specified filter has $E[\text{NIS}] \approx m$. Values well below $m$ mean the filter is underconfident and values well above $m$ mean it is overconfident. A filter that copies GPS can have low RMSE with NIS far from $m$, so NIS is read alongside RMSE, and split inside and outside the degraded sections, because the score itself pushes the whole-drive mean to $m$.

### Robustness (not part of the results)

`ekf.robustness` measures how a fixed, tuned theta degrades on perturbed copies of the run. It is no longer part of `main.py`'s results; it stays available for separate analysis. The tuned theta is held fixed. For each perturbation in `PERTURBATIONS` the complete flight is run again, and

$$\Delta\text{RMSE}_h = \text{RMSE}_{h,\text{perturbed}} - \text{RMSE}_{h,\text{clean}}$$

and, in percent (`delta_pct_<perturbation>`),

$$\Delta\text{RMSE}_{h,\text{rel}} = 100\,\frac{\text{RMSE}_{h,\text{perturbed}} - \text{RMSE}_{h,\text{clean}}}{\text{RMSE}_{h,\text{clean}}}$$

Smaller is better; $\approx 0$ means little degradation. Both RMSE values cover the entire flight. `delta_rmse_mean` (mean over the perturbations) is the summary score and `delta_rmse_max` is the worst case.

| Name | Change |
|---|---|
| `gps_noise_1m`, `gps_noise_2m` | White noise of 1 m and 2 m added to GPS position |
| `gps_vel_noise` | White noise of 0.3 m/s added to GPS velocity |
| `imu_noise` | 0.5 m/s² added to the accelerometer and 1 °/s to the gyroscope |
| `gps_drop_50` | Half the GPS fixes removed at random |

Each perturbation uses its own fixed seed, so every optimizer sees the same noise. These are stress tests of one flight, not validation on an independent flight.

### 2. Convergence efficiency

For each run, the best-so-far fitness after every evaluation is recorded:

$$S^*(k) = \min_{i \le k} S_i$$

The convergence curve, the best-so-far optimizer score against evaluation count $k$, is the primary representation and is plotted for every optimizer and seed. `summary/convergence_table.md` samples it at $k$ = 100, 200, 300, 500 and 1,000, with a Mann-Whitney test against the lowest mean at each $k$. As a single number, `evals_to_converge` is the first $k \ge 100$ at which the run has made 99 % of its improvement from $S^*(100)$ to $S^*(N)$; $k = 100$ is the end of every optimizer's first population (`converge_from_k`). Version 1 measured from $S^*(1)$, which made the result depend on whether the first candidate happened to be `THETA0` ("PSO converges fastest", `ISSUES.md` #5). `evals_to_best` is the $k$ of the final best; a run whose best comes in the last fifth of the budget is still improving.

### 3. Computational cost

The primary, hardware-independent measure is $N_{eval}$:

> One evaluation = one complete execution of the 16-state EKF over the full flight for one candidate Q/R parameter set, followed by calculation of the fitness.

Every optimizer gets the same `max_evals`, so $N_{eval}$ is the same for all of them by design. `n_evals` (evaluations recorded) and `n_objective_evals` (candidates the backend actually scored) are counted independently, and both must equal `max_evals`. `n_generations` is the number of objective calls and `population_size` the configured population.

Secondary, hardware-dependent measures: $T_{total}$ (`t_total`, wall-clock seconds for the run), $T_{eval} = T_{total}/N_{eval}$ (`t_eval`), and $T_{obj}$ (`t_objective`, time inside the objective only; `t_objective_per_eval`). Wall-clock values are only comparable when measured on one machine with the same `backend` and `n_workers`.

### Out-of-sample check

The optimizers tune on one recording with one draw of the section noise, so a result on that same data says how well they fit it, not how well the tuned values work. `held_out.py` (run last by `main.py`) takes the final θ of every seed of every optimizer, and the baseline, and scores it, without re-tuning and on the filterpy reference, on:

- **new noise:** the same drive with the same three sections and new noise in the two noisy ones (`<source>_outages_s1`, `_s2`, `_s3`);
- **the other drive** (iNav-WHU only): `playground00`'s θ on `street00` and the reverse, same sensors, a different route.

Scenario `rig` has no degraded copies, so it gets only the other-drive check: each car's θ on the other two cars, and the optimizers are ranked on the mean over those two (`python held_out.py --scenario rig` re-scores it on its own).

For each seed the score is averaged over the three new draws; the optimizers are ranked on that mean, with a two-sided Mann-Whitney test against the best (`summary/held_out.md`). In version 1 (checked by hand in `REVIEW.md` §5), ETH's best θ went from 16–21 m on the tuning draw to 68–367 m on new draws, the `street00` ranking changed, and θ tuned on one iNav-WHU drive scored 3.1–4.6 m on the other against about 2.0 m for that drive's own tuning.

### Statistics

Every comparison between optimizers is a two-sided Mann-Whitney U test on the per-seed values (10 seeds each, independent streams), which assumes neither normality nor equal spread. `summary/significance.md` gives every pair per dataset, with Holm-adjusted p-values over the 10 pairs of a dataset. With 10 against 10 the smallest possible p is $1.1 \times 10^{-5}$ (with 5 against 5 it was 0.008).

### Result table

Every run produces a row with these values, so the comparison can be laid out as:

| Optimizer | Whole-flight RMSE_h | vs baseline | vs GPS | Mean NIS | Evals to converge | N_eval | T_total | T_eval |
|---|---|---|---|---|---|---|---|---|
| Baseline | from `results/<dataset>/baseline/runs.csv` | – | | | – | 1 | – | – |
| GA, PSO, DE, GWO, BO | from `results/<dataset>/<NAME>/runs.csv` | | | | | | | |

## Results layout

`main.py` writes:

| Path | Holds |
|---|---|
| `results/<scenario>/<dataset>/validation/` | GPU vs filterpy check: `validation_table.csv`, `validation_summary.json` |
| `results/<scenario>/<dataset>/baseline/` | `THETA0` through the same fitness: `runs.csv`, `convergence_seed0.csv` |
| `results/<scenario>/<dataset>/<OPT>/` | `runs.csv` (one row per seed), `convergence_seed<s>.csv` (every evaluation: k, generation, fitness, best-so-far, time, θ), `incumbents_seed<s>.csv` (mean NIS of every best-so-far θ), and the PSO, DE and GWO live logs |
| `results/<scenario>/<dataset>/` | `results_table.md`/`.csv`, `convergence.png`, `map.png`, `map.html` |
| `results/<scenario>/<dataset>/` (`outages`) | `sections.md`/`.csv`/`.png`: the filters in each degraded GPS section; `held_out.csv`: every tuned θ on new noise and the other drive |
| `results/<scenario>/summary/` | `results_table.md`/`.csv` (all datasets), `best_values.md`/`.csv` (best seed, lowest optimizer score, per optimizer and dataset, with θ), `significance.md` (pairwise Mann-Whitney, Holm-corrected), `convergence_table.md` (score at fixed $k$), `parameter_spread.md` (identifiability), `held_out.md`/`.csv`/`.png` (out-of-sample ranking), `convergence.png`, `accuracy_vs_convergence.png`, `accuracy_vs_nis.png` |
| `results/<scenario>/main.log`, `results/<scenario>/main_manifest.json` | Console output and per-session record |

`<scenario>` is `outages` or `rig`. `<dataset>` is `eth_outages_s0`, `inavwhu/playground00_outages_s0` or `inavwhu/street00_outages_s0` in `outages`, and `rig/carA`, `rig/carB` or `rig/carC` in `rig`. The `summary/` folder of `outages` also has `sections.md`/`.csv`/`.png` over every dataset.

**Summary figures (one panel per dataset).** `convergence.png` shows each optimizer's median best-so-far optimizer score against evaluations, with a band from its best to its worst seed. `accuracy_vs_nis.png` shows the two measures together: final RMSE_h against mean NIS (log scale, the consistent value marked), one dot per seed, one diamond per optimizer. `accuracy_vs_convergence.png` puts final RMSE_h against evaluations to 99 % of improvement: one dot per seed, one diamond per optimizer mean, mean NIS in the legend.

**Committing the results.** Per the branch split, `main` keeps the results and `results` keeps the graphs:

```bash
git add results README.md && git commit -m "Add main.py results"          # on main
```

```bash
git switch results
git checkout main -- results
git commit -m "Add main.py results"
git switch main
```

The largest files are the convergence curves (1,000 rows per seed) and the PSO, DE, GWO and BO live logs (5,000 rows per optimizer and dataset), all well under GitHub's 50 MB recommendation.

## Data

Files hold one ETH Zurich flight of about 2,714 s. They keep the original dataset's names but **hold cleaned values**: SI units, a local ENU frame, repeated GPS rows removed, sensors starting together and ground-truth timestamps corrected. Unusual samples are kept and flagged, because handling them is the filter's job.

| File | Rows | Rate | Columns |
|---|---|---|---|
| `RawAccel ETH` | 27,048 | 10 Hz | `t, ax, ay, az, is_gap` |
| `RawGyro ETH` | 27,048 | 10 Hz, same timestamps | `t, wx, wy, wz, gyro_gap` |
| `OnboardGPS ETH` | 13,530 | About 5 Hz | `t, imgid, lat, lon, alt, e, n, u, vel_e, vel_n, vel_u, s_variance, c_variance, is_jump` |
| `GroundTruth ETH` | 2,689 | About 1 Hz | `t, stretch, imgid, e, n, u, omega, phi, kappa, motion` |

| Column | Meaning |
|---|---|
| `t` | Time in seconds on the sensor clock, shared by all four files |
| `ax, ay, az` | Specific force, m/s², body frame |
| `wx, wy, wz` | Angular rate, rad/s, body frame, interpolated onto the accelerometer timestamps |
| `is_gap` | The next IMU sample is more than 0.5 s away |
| `gyro_gap` | Width in seconds of the gyro interval this sample was interpolated across |
| `imgid` | Camera frame number |
| `lat, lon, alt` | Original GPS position, degrees and metres |
| `e, n, u` | Local ENU position in metres; the first GPS fix is the origin |
| `vel_e, vel_n, vel_u` | GPS velocity, m/s, ENU |
| `s_variance, c_variance` | GPS speed and course variance, as logged |
| `is_jump` | Position jumped by more than 10 m/s from the previous fix |
| `stretch` | Part of the flight this ground-truth sample belongs to, 0 to 3 |
| `omega, phi, kappa` | Ground-truth attitude in degrees. These wrap at ±180° and `phi` nears ±90° |
| `motion` | `turn`, `hover` or `cruise` (159, 256 and 2,274 samples) |

## Other datasets and the data pipeline

`python -m data_pipeline` turns the raw files in `raw_data/` into `processed_data/<id>/` (`imu.csv`, `gps.csv`, `gt.csv` where present, and `meta.json`). The EKF reads only that folder, so a new source needs an adapter in `data_pipeline/adapters/` and no change to the filter. A new file in a known table layout is one `TableSpec` entry; a new layout is a new module that calls `@register`.

| Canonical format | |
|---|---|
| Time | Seconds, rebased to the first IMU sample |
| IMU | `ax, ay, az` in m/s², `wx, wy, wz` in rad/s, in the sensor frame as logged |
| GPS and ground truth | `e, n, u` in metres and `ve, vn, vu` in m/s, ENU. A channel the source lacks is NaN |
| Cleaning | A timeline with gaps is split at a declared gap (5 s for the land-vehicle files, 2 s for the Shikmona phone logs) and the longest part is kept; ground truth outside the IMU window is dropped and decimated to about 10 Hz; for the land-vehicle tables, implausible altitude and velocity are masked and GPS fixes outside a declared region or implying more than 50 m/s are dropped |

Each processed dataset carries an `ekf_ready` verdict in `meta.json`, with reasons. The rule is a heuristic chosen for this project: at least 10 GPS fixes and 10 ground-truth samples, an IMU log of at least 60 s, GPS and ground truth each spanning at least half of it, and a static-looking start (mean specific force of 8 to 11.5 m/s² over the first second, which the attitude initialisation needs).

| Source | Datasets | Usable | Reason |
|---|---|---|---|
| ETH Zurich flight | 1 | **Yes** | IMU 10 Hz, GPS position and velocity, ground truth |
| iNav-WHU, `playground00` and `street00` | 2 | **Yes** | ADIS16465 IMU 200 Hz, F9P GNSS 1 Hz (position only, std about 0.8 m), ground truth, 1,327 s and 1,401 s |
| MV Shikmona (phone and MRU) | 8 | No | Each phone log holds only about 30 s of data, and its clock can be matched to the MRU only through file names. Shifting the ground truth moves the raw-GPS error from 6 to 7 m to 3 to 7 m, with inconsistent best offsets, so the alignment cannot be trusted. Two logs have no MRU |
| Remote control car | 46 | No | IMU only, no GPS, and ground truth is a single end point |
| Quadrotor | 32 | No | No GPS. Ground truth only |
| Land vehicle (MRU and phone) | 4 | No | GPS but no ground truth |

How the iNav-WHU files are read (`data_pipeline/adapters/inavwhu.py`): the IMU file holds angle and velocity increments, converted to rates with the sample interval (gyro = dθ/dt, accel = dv/dt; a static IMU reads az = −g, x front, y right, z down); ground truth is local NED and converted to ENU; the F9P `.pos` file has no velocity. The ground-truth frame starts at the vehicle's start and stays there until it moves, so the GNSS ENU origin is the mean of the fixes taken before the truth first moves (28 and 31 fixes), which uses no later truth.

Units differ from the descriptions in some of the other sources: the land-vehicle and Shikmona MRU accelerometers log in g and their gyros in deg/s (checked against the heading rate), and the Shikmona phone logs in g. Every such correction is declared in the adapter and noted in `meta.json`.

## Results on other datasets

The EKF was run on the three clean datasets, the ones marked `ekf_ready`: ETH, iNav-WHU `street00` and `playground00`. "Before" is the filter without the GNSS-course heading initialisation (`--no-init-heading`, the filter as it was); "after" is the current default. The GPS gate is off in both. ETH has GPS velocity, so the heading initialisation does not apply to it and its before and after are identical by construction.

### Baseline (`THETA0`, whole-flight RMSE_h in metres)

| Dataset | Raw GNSS | EKF before | EKF after | Mean NIS (expected) | Robustness mean ΔRMSE_h, before → after |
|---|---|---|---|---|---|
| ETH | 3.604 | 3.775 | 3.775 | 0.97 (6) | +0.022 → +0.022 |
| iNav-WHU `street00` | 1.034 | 1.042 | 1.042 | 0.00 (3) | +0.510 → +0.512 |
| iNav-WHU `playground00` | 1.117 | 1.133 | **1.113** | 0.00 (3) | +0.522 → +0.507 |

On `playground00` the vehicle starts facing about 179° from north, and the old initial yaw guess (east) was 91° off; the heading initialisation brings that to 5°, and the baseline goes from 0.017 m worse than raw GNSS to 0.004 m better. On `street00` the vehicle already starts facing east, so nothing changes. With realistic sensor noise the effect is much larger: on `playground00` the RMSE falls from 3.314 m to 1.792 m (a start at the true attitude gives 1.781 m).

### Why the EKF cannot do much better than GNSS

Measured on these datasets, in order of importance:

1. **The GNSS error is almost all slow bias, which no filter can observe.** RMS of the part of the horizontal error that varies slower and faster than 10 s:

   | Dataset | Raw GNSS RMSE_h | Slower than 10 s | Faster than 10 s |
   |---|---|---|---|
   | ETH | 3.617 | 3.454 | 0.600 |
   | `street00` | 1.033 | 1.024 | 0.072 |
   | `playground00` | 1.116 | 1.114 | 0.043 |

   An IMU can only help with the fast part, so the best possible gain over raw GNSS is about 0.16 m on ETH and about 0.01 m on iNav-WHU. A fine grid of Q and R on `street00` reaches 1.0359 m against 1.0338 m raw, and on `playground00` 1.107 m against 1.117 m.
2. **`THETA0` and its bounds were built for the ETH sensor (fixed since).** When this was measured, every dataset used ETH's `THETA0` and bounds. On the iNav-WHU static start the white-noise densities are log10 q_acc ≈ −5.6 and −5.4 and log10 q_gyro ≈ −8.9 and −8.4, against ETH's 0.2 and −3, and the bounds (± 3) stopped at −2.8 and −6, so no optimizer could reach the sensor-consistent region; with ETH's `THETA0` the filter's mean NIS was about 0 against an expected 3. `ekf.load_data` now gives each dataset its own `THETA0` from its sensors and centres the bounds on it ([Per-dataset THETA0](#per-dataset-theta0)), so this no longer applies.
3. **Trusting the IMU makes the result worse.** The GNSS error is time-correlated (autocorrelation 0.95 at a 10 s lag), but the filter treats each fix as independent. With sensor-consistent Q the filter absorbs the GNSS drift into its attitude and bias states: 1.606 m on `street00`. In a 32-point sweep the RMSE always improved with larger Q and smaller R, ending at the corner where the filter ignores the IMU.
4. **Local gravity does not matter, and neither does ETH's low accelerometer reading.** On iNav-WHU the IMU reads 9.792 m/s² against the filter's 9.80665; the result is identical to three decimals either way. ETH's accelerometer reads less: 9.03 m/s² over the first second at rest and 9.26 m/s² averaged over the flight, varying with the phase of flight (hover 9.40, cruise 9.36, turn 9.62), so it is not a clean scale factor. Correcting it as one (× 1.0589, so the flight average reads g) moves the `THETA0` error from 609.3 to 603.3 m. Over THETA0 and 199 random candidates in the version-2 bounds, it improves the best score from 224 to 200 but worsens that candidate's RMSE_h from 157 to 164 m; in the version-1 bounds it worsened the best RMSE_h from 52.5 to 76.6 m. Neither change is consistent, and both are small against the 212 m (1 σ per axis) the accelerometer's white noise alone predicts over the 82 s outage (`analysis/eth_accelerometer.py`, `ISSUES.md` #10).
5. **The large ETH errors are not jumps.** Errors of 15 to 25 m at about 450, 1,350 and 2,030 s are slow GNSS excursions during hover, where position and velocity drift together. The filter's normalised innovation stays below 11, so no innovation test sees them. 1.6 % of the ETH samples (errors above 10 m) carry 28.5 % of the squared error.

The filter itself checks out against the iNav-WHU truth: with `THETA0` its attitude stays within about 1° over the run and its velocity error is 0.07 m/s, so there is no frame or sign error.

### GPS plausibility rule

Before every update the filter asks whether the fix is physically possible, without using its own covariance: could the platform have travelled from where the filter was at the last accepted fix to where this fix says it is, in the time since?

$$\lVert z_{en} - \hat p_{en}(t_a) \rVert \;>\; d_{\text{gps}} + v_{\max}\,(t - t_a) \quad\Rightarrow\quad \text{discard the fix}$$

$t_a$ is the time of the last accepted fix and $\hat p_{en}(t_a)$ the filter's horizontal position right after it. A discarded fix changes nothing: the filter keeps its IMU prediction, as in an outage, and the fix counts in `n_rejected` (`n_gate_rejected` in `runs.csv`). ETH and iNav-WHU are walking-speed platforms (top speed 2.0–5.0 m/s in the ground truth), so `max_speed_ms` $v_{\max}$ = 6 m/s for them; the `rig` cars use 35 m/s. `ekf.load_data` sets it for each dataset it loads (`ekf.data.MAX_SPEED_MS`), so a scenario can mix the two, and `runs.csv` records it (`max_speed_ms`). `plausible_m` $d_{\text{gps}}$ = 25 m allows for normal GPS error and the filter's own error: ETH's raw fixes are off by up to 24.6 m, iNav-WHU's by up to 2.1 m, so the rule leaves raw GPS alone and catches only fixes that jump further than the platform could move. The allowance grows while fixes are being discarded, so a run of rejections ends by itself: after an outage, or ETH's kilometre drift, the next fix within reach is accepted and the filter snaps back. There is no lockout.

**Measured on the `outages` datasets** (`THETA0` and 199 random candidates on the GPU, rule off / on with `plausible_m` = 25, 15 and 10 m):

| | `plausible_m` | Fixes discarded at `THETA0` | RMSE_h at `THETA0` (m) | Lowest optimizer score of the 200: RMSE_h (m), NIS |
|---|---:|---:|---:|---|
| ETH (13,118 fixes) | off | 0 | 610.5 | 53.1, 2.15 |
| | **25** | 25 | 609.3 | 52.5, 0.67 |
| | 15 | 183 | 606.0 | 56.4, 12.1 |
| | 10 | 346 | 602.2 | 60.8, 8.54 |
| `playground00` (1,271 fixes) | off | 0 | 5.39 | 2.03, 3.23 |
| | **25** | 6 | 6.58 | 1.95, 2.76 |
| | 15 | 14 | 18.5 | 2.05, 2.36 |
| | 10 | 29 | 36.2 | 2.27, 4.37 |
| `street00` (1,339 fixes) | off | 0 | 2.98 | 2.39, 3.06 |
| | **25** | 5 | 3.94 | 2.27, 3.66 |
| | 15 | 18 | 23.5 | 2.30, 2.85 |
| | 10 | 29 | 4.61 | 3.06, 2.50 |

At 25 m the rule touches only bad fixes. On `playground00` at `THETA0` the six it discards all lie in the 15 m section, five of them 23–41 m off, and the section's largest error falls from 23.9 to 21.2 m. The whole-drive RMSE_h still rises (5.39 → 6.58 m) because of the outage that follows: the filter enters it in a slightly different state, and its IMU-only drift there grows from 66 to 75 m. Tighter allowances (15 m, 10 m) also discard good fixes and let the filter wander, so `THETA0` gets much worse. With the rule on, the best of the 200 random candidates is about as accurate as without it, or slightly better (RMSE_h 1.95 against 2.03 m on `playground00`, 2.27 against 2.39 m on `street00`). The GPU matches the CPU to 10⁻¹⁴ with the rule on, rejection counts included.

It is `ekf.filter.OPTIONS["plausibility"]` (with `max_speed_ms` and `plausible_m`), on by default; `main.py` sets it per scenario (`PLAUSIBILITY`). The CPU filter and the GPU evaluator apply the same rule, and `runs.csv` records it (`plausibility`).

### GPS gate

A chi-square gate on each fix is implemented (`OPTIONS["gate"]`, with a timeout that forces acceptance so a persistent shift cannot lock the filter out) and is **off by default**, because it hurts ETH: `THETA0` goes from 3.775 m to 5.108 m (50 fixes rejected) and the PSO seed-5 theta from 3.499 m to 22.3 m (1,174 rejected). Flooring the innovation covariance at 3 to 8 m either never triggers or still gives about 10 m. The tuned filter's own covariance is not consistent enough to judge fixes by. On iNav-WHU it rejects nothing. The CPU and GPU implementations agree to about 1e-13 m, including the rejection counts.

## Known limits

1. **Tuned on one drive at a time.** Each dataset is tuned on its own complete recording, so the main results show how well each optimizer calibrates Q/R for that drive under a fixed budget. The [out-of-sample check](#out-of-sample-check) scores the tuned values on new noise draws of the same drive and, for iNav-WHU, on the other drive; there is no second ETH flight, so ETH's θ are only checked on new noise. The perturbation tests are not a substitute for an independent flight.
2. **GPS bias.** Ground truth differs from GPS by a slowly varying offset that no GPS–IMU filter can observe, which caps how far any tuning can get below raw GPS outside the degraded sections.
3. **RMSE alone can favour following GPS.** Very large process noise makes the filter copy GPS. Read the mean NIS (consistent ≈ dof) alongside RMSE.
4. **Constant Q and R cannot be consistent in both good and degraded GPS.** This is the design under study: Q and R are set once and the filter is not told when the GPS degrades. With one R, the filter is either overconfident in the noisy sections or underconfident everywhere else; the tuned filters do both and average to the target NIS (`mean_nis_degraded` against `mean_nis_clean`). An adaptive or time-varying R (from the receiver's reported σ, or innovation-based) would address it, but it changes the filter being tuned, so it is future work rather than part of this benchmark (`ISSUES.md` #11).
5. **ETH's IMU cannot bridge an 82 s outage.** At 10 Hz with aliased vibration, the accelerometer's white noise alone integrates to about 212 m (1 σ per axis) over the outage, which matches the 50–300 m the tuned filters drift. Its low specific force (9.03 m/s² at rest) is not the cause: correcting it as a scale factor has no consistent effect (item 4 of [Why the EKF cannot do much better than GNSS](#why-the-ekf-cannot-do-much-better-than-gnss), `ISSUES.md` #10). ETH results are therefore dominated by the outage and change with each noise draw.
6. **Sensor-log breaks** at t = 774.49, 1772.16 and 2616.03 s, where ETH's GPS jumps by 4–13 m (`is_jump`). The filter takes a few seconds to recover. An optional gate exists but is off, because it hurts; the largest ETH errors are slow excursions, not these jumps (see [Results on other datasets](#results-on-other-datasets)).
7. **Ground-truth timing** of ETH is a fit, good to about ±0.3 s over most of the flight; the last 102 rows (`stretch` 3) are less certain.
8. **10 Hz IMU (ETH).** The IMU log is sparse and heavily aliased, so the accelerometer noise density is large and the prediction is weak between fixes.
9. **Wall-clock time** depends on the machine, the `backend` and `n_workers`; compare optimizers on $N_{eval}$ and on convergence curves first. Version 2 runs every optimizer on the same GPU; in version 1 BO ran on a slower one.
10. **`THETA0` is partly borrowed.** Each dataset gets its own `THETA0` from its sensors, but only `q_acc`, `q_gyro`, `r_xy` and `r_z` are measured; the bias random walks and `r_vel` keep the ETH values. The iNav-WHU sequences are about 10 times longer than ETH in IMU steps, so a candidate costs about 7 times as much on the GPU; that is why the budget is 1,000 evaluations per seed.
11. **Synthetic GPS noise.** The noise is white, per fix. The optimizers tune on one realisation (seed 0); the out-of-sample check uses seeds 1–3.
