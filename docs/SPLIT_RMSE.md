# Split RMSE by GPS availability: running it on the city drives

`analysis/split_rmse.py` scores every benchmark run in four parts of the drive instead of one:

| Column | Ground-truth times it covers |
|---|---|
| Whole drive | all of them (equals `rmse_h` in `runs.csv`) |
| GPS available | the last GPS fix is at most 1.5 median fix intervals old |
| Clean | GPS available and outside the dataset's degraded sections (same as "GPS available" when it has none) |
| GPS outage | the rest |

It re-runs the EKF on the CPU with each saved θ (baseline + 5 optimizers × 10 seeds) and scores raw GPS (last fix held) the same way. **No GPU search is repeated**, and the tuned parameters are not changed.

All eight benchmark drives are done: the results are in `results/benchmark/summary/split_rmse*.md` and in Table 5 of the paper. The steps below reproduce the three city drives (`ppc/nagoya_run1`, `urbannav/odaiba`, `cardiffnav/seq04`), whose processed data is now in the repository, so step 3 can be skipped.

## 1. Get the code and results

```bash
git clone https://github.com/Niterousnebula/Joint-Tuning-of-QR-Matricies-in-GPS-IMU-EKF.git
cd Joint-Tuning-of-QR-Matricies-in-GPS-IMU-EKF
# or, in an existing clone:
git pull origin main
```

Check that the tuned runs are there (they are in git):

```bash
ls results/benchmark/ppc/nagoya_run1 results/benchmark/urbannav/odaiba results/benchmark/cardiffnav/seq04
# each should list baseline/ GA/ PSO/ DE/ GWO/ BO/, each with runs.csv
```

## 2. Python environment

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate
# Linux:    source .venv/bin/activate
pip install -r requirements.txt
```

## 3. Raw data and RTKLIB

Skip this step if `processed_data/ppc/nagoya_run1/`, `processed_data/urbannav/odaiba/` and `processed_data/cardiffnav/seq04/` already exist on the machine: the script then uses them directly.

Otherwise follow **"Getting the raw data"** in `README.md` (section *The city drives*):

- `raw_data/ppc/nagoya_run1/`: `imu.csv`, `reference.csv`, `rover.obs`, `base.nav`
- `raw_data/urbannav/odaiba/`: `imu.csv`, `reference.csv`, `rover_ublox.obs`, `base.nav`
- `raw_data/cardiffnav/seq04/`: the sequence 04 `.bag`, `cardiff4_ecef.tum`, `cardiff4.obs`, `cardiff.nav`
- `tools/rtklib/rnx2rtkp.exe` from RTKLIB 2.4.3 b34. **This binary runs on Windows only**, so do the first processing on Windows.

The first load of each dataset runs the adapter and RTKLIB and writes `processed_data/<dataset>/`. CardiffNav also reads its 25.7 GB bag once and saves `imu.csv` next to it. Later runs reuse these files.

Optional check that all three load:

```bash
python -c "import ekf; [print(d, len(ekf.load_data(d)['t_gps']), 'fixes') for d in ['ppc/nagoya_run1','urbannav/odaiba','cardiffnav/seq04']]"
```

## 4. Run the split

```bash
python analysis/split_rmse.py --datasets ppc/nagoya_run1 urbannav/odaiba cardiffnav/seq04
```

Options:

| Flag | Default | Use |
|---|---|---|
| `--datasets` | all 8 benchmark datasets | which drives to score |
| `--workers` | CPU cores − 2 | parallel filter runs |
| `--root` | `results/benchmark` | where `runs.csv` files are read |
| `--out` | `results/benchmark/summary` | where the tables are written |

That is 153 filter runs (3 datasets × 51). Each is a full CPU run of the filter, so expect roughly 10–40 minutes on a 12–16-core machine; PPC (1,530 s at 100 Hz) is the slowest.

To score all 8 datasets in one table on a machine that has every dataset:

```bash
python analysis/split_rmse.py
```

## 5. Output

Written to `results/benchmark/summary/`:

- `split_rmse_ppc_urbannav_cardiffnav.md`: the table, mean ± std over seeds
- `split_rmse_runs_ppc_urbannav_cardiffnav.csv`: one row per run (dataset, method, seed, whole, avail, gap, clean)

With no `--datasets`, the files are `split_rmse.md` and `split_rmse_runs.csv`.

Sanity check: the "Whole drive" column must equal the RMSE_h column of `results/benchmark/summary/results_table.md` (for example PPC baseline 192.55 m, UrbanNav BO 19.18 m). A mismatch means different data or code from the benchmark run.

Commit and push the two files so they can be merged into the report:

```bash
git add results/benchmark/summary/split_rmse_*
git commit -m "Split RMSE by GPS availability for the city drives"
git push origin main
```

## Results: iNav-WHU and rig (first machine)

| Dataset | Method | Whole drive | GPS available | Clean | GPS outage |
|---|---|---:|---:|---:|---:|
| iNav-WHU playground | raw GPS (hold) | 9.74 | 3.88 | 1.53 | 44.3 |
| | baseline | 6.58 | 2.43 | 1.27 | 30.3 |
| | tuned (5 optimizers) | 1.80–1.88 | 1.81–1.84 | 1.37–1.39 | 1.5–2.5 |
| iNav-WHU street | raw GPS (hold) | 10.16 | 4.08 | 1.31 | 44.5 |
| | baseline | 3.94 | 2.40 | 1.20 | 15.1 |
| | tuned (5 optimizers) | 2.05–2.27 | 2.03–2.14 | 1.23–1.30 | 2.4–4.1 |
| Rig cars A / B / C | all methods | as in `results_table.md` | same | same | no outages |

Expected on the city drives: errors of a few metres for every method while GPS is available, with most of the baseline's 92–323 m and most of tuning's gain in the outage column.
