# Own rig drives

Copies of the laptop_logger recordings (`btp camera/rig/laptop_logger/recordings/`), renamed in the order they were taken.

| Name | Recording | Start (UTC) | Duration | Distance | Top speed |
|---|---|---|---|---|---|
| carA | `sensor_20261205T122102` | 2026-12-05 12:21 | 552 s | 6.7 km | 24.1 m/s |
| carB | `sensor_20261205T123653` | 2026-12-05 12:36 | 450 s | 4.2 km | 18.6 m/s |
| carC | `sensor_20261205T130001` | 2026-12-05 13:00 | 414 s | 3.7 km | 21.9 m/s |

The files are unchanged, except for `osm_roads.json`. It caches the OpenStreetMap roads around the drive and is written the first time the drive is processed.

To process a drive:

```
python -m data_pipeline --select rig/carA
python plot_rig_truth.py
```

- **Processing:** `python -m data_pipeline --select rig/carA` writes `processed_data/rig/carA/` (`imu.csv`, `gps.csv`, `gt.csv`, `meta.json`). See `data_pipeline/adapters/rig.py` for the cleaning steps.
- **Ground truth:** comes from `data_pipeline/osm_truth.py`, which explains what the OSM-traced truth can and cannot measure.
- **Check figure:** `python plot_rig_truth.py` writes `truth.png` next to each processed drive.

Road data © OpenStreetMap contributors, ODbL.
