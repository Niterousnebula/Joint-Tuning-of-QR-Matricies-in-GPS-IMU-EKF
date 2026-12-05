"""Our own sensor rig (raw_data/rig/<car>/): laptop_logger recordings of a car drive.

    imu.csv       board_us, ax_ms2, ay_ms2, az_ms2, gx_dps, gy_dps, gz_dps, mx/my/mz_uT (NaN: no magnetometer),
                  temp_C, plus the laptop's receive times. About 100 Hz.
    gps.csv       one row per GGA fix: board_us (when the board received it), gps_utc, lat_deg, lon_deg,
                  alt_m, fix_quality, sats, hdop, speed_mps and course_deg (from RMC). One fix every 2 s.
    session.json  start/stop and the board-to-laptop clock offset.
    osm_roads.json  cached OpenStreetMap roads for the ground truth (written on the first load).

The recordings are renamed carA, carB, ... in the order they were taken (README.md in raw_data/rig/).

Cleaning and conversions:
  - Time is GPS time. Every IMU sample and GPS sentence carries the board's microsecond clock (board_us);
    the laptop clock is not used. Rows with a missing value, a repeated or a backwards board_us are dropped.
  - Gyro deg/s -> rad/s. Accelerometer kept in m/s^2. The IMU axes are as logged (static az = +g: z up);
    the pipeline does not rotate the IMU.
  - Clock. A fix's time is the GPS UTC in its GGA sentence. board_us of a fix is when its GGA arrived:
    the epoch plus a delay that jitters by tens of ms and, on some drives, creeps up by about 0.1 s (the
    GPS module's output, not the board clock, which agrees with the laptop's within about 10 ppm). The
    board clock is shifted onto GPS time by the lower 5 % of the delays (the fastest arrivals); its rate
    is not changed.
  - Fixes with no fix (quality 0), HDOP above MAX_HDOP or no speed (the first fix of a recording has no
    RMC yet) are dropped.
  - GPS velocity from RMC: ve = speed sin(course), vn = speed cos(course); vu is not measured (NaN).
  - ENU origin: the mean of the fixes before the car first moves (at least MIN_STATIC_FIXES of them),
    otherwise the first fix.
  - Ground truth: no reference system was fitted, so the truth is the centre line of the OpenStreetMap
    road that was followed, interpolated in time (data_pipeline/osm_truth.py, which explains what that
    truth can and cannot measure).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .. import geo, osm_truth
from ..core import Adapter, Candidate, Recording, register

FILES = ("imu.csv", "gps.csv", "session.json")
MAX_HDOP = 5.0
STATIC_SPEED = 0.3          # m/s
MIN_STATIC_FIXES = 3
LATENCY_QUANTILE = 5.0      # percent


def _seconds_of_day(hms: pd.Series) -> np.ndarray:
    s = pd.to_timedelta(hms).dt.total_seconds().to_numpy().copy()
    s += 86400.0 * np.concatenate([[0], np.cumsum(np.diff(s) < -43200)])     # past midnight
    return s


def clock_map(board_s, utc_s):
    """Board clock -> GPS time: a constant offset, the lower LATENCY_QUANTILE % of the GGA arrival delays.
    Returns (to_utc, the delays above that offset in s: first and last minute's minimum, and their spread)."""
    delay = board_s - utc_s
    offset = np.percentile(delay, LATENCY_QUANTILE)
    first, last = utc_s < utc_s[0] + 60, utc_s > utc_s[-1] - 60
    info = {"delay_first_minute_min_s": float(delay[first].min() - offset),
            "delay_last_minute_min_s": float(delay[last].min() - offset),
            "delay_std_s": float(np.std(delay))}
    return (lambda b: np.asarray(b, float) - offset), info


@register
class Rig(Adapter):
    @classmethod
    def discover(cls, raw_root: Path) -> list[Candidate]:
        root = Path(raw_root) / "rig"
        if not root.is_dir():
            return []
        found = []
        for folder in sorted(p for p in root.iterdir() if p.is_dir()):
            if all((folder / f).is_file() for f in FILES):
                session = json.loads((folder / "session.json").read_text())
                found.append(Candidate(f"rig/{folder.name}",
                                       f"Own rig {folder.name}, {session['started_utc'][:16].replace('T', ' ')} UTC "
                                       "(IMU 100 Hz, GNSS 0.5 Hz, truth: OSM road centre line)",
                                       cls, {"folder": folder}))
        return found

    @classmethod
    def load(cls, cand: Candidate) -> Recording:
        folder = cand.paths["folder"]
        session = json.loads((folder / "session.json").read_text())

        raw = pd.read_csv(folder / "imu.csv")
        n_raw = len(raw)
        cols = ["board_us", "ax_ms2", "ay_ms2", "az_ms2", "gx_dps", "gy_dps", "gz_dps"]
        raw = raw.dropna(subset=cols)
        raw = raw[np.concatenate([[True], np.diff(raw["board_us"].to_numpy()) > 0])]
        k = np.pi / 180.0
        g = pd.read_csv(folder / "gps.csv")
        n_fixes = len(g)
        g = g[(g["fix_quality"] > 0) & g["lat_deg"].notna() & g["lon_deg"].notna()].reset_index(drop=True)
        utc = _seconds_of_day(g["gps_utc"])
        to_utc, delays = clock_map(g["board_us"].to_numpy() / 1e6, utc)
        g["t"] = utc
        g = g[(g["hdop"] <= MAX_HDOP) & g["speed_mps"].notna() & g["course_deg"].notna()].reset_index(drop=True)

        imu = pd.DataFrame({"t": to_utc(raw["board_us"].to_numpy() / 1e6),
                            "ax": raw["ax_ms2"], "ay": raw["ay_ms2"], "az": raw["az_ms2"],
                            "wx": raw["gx_dps"] * k, "wy": raw["gy_dps"] * k, "wz": raw["gz_dps"] * k,
                            "temp_c": raw["temp_C"]}).reset_index(drop=True)
        acc = imu[["ax", "ay", "az"]].to_numpy()
        gyr = imu[["wx", "wy", "wz"]].to_numpy() / k

        moving = np.flatnonzero(g["speed_mps"].to_numpy() > STATIC_SPEED)
        n_static = int(moving[0]) if len(moving) else len(g)
        use = g.iloc[:n_static] if n_static >= MIN_STATIC_FIXES else g.iloc[:1]
        lat0, lon0, alt0 = (float(use[c].mean()) for c in ("lat_deg", "lon_deg", "alt_m"))
        e, n, u = geo.latlon_to_enu(g["lat_deg"], g["lon_deg"], g["alt_m"], lat0, lon0, alt0)
        crs = np.radians(g["course_deg"].to_numpy())
        spd = g["speed_mps"].to_numpy()
        gps = pd.DataFrame({"t": g["t"], "e": e, "n": n, "u": u,
                            "ve": spd * np.sin(crs), "vn": spd * np.cos(crs), "vu": np.nan,
                            "hdop": g["hdop"], "sats": g["sats"]})

        truth, report = osm_truth.trace(g["t"].to_numpy(), np.column_stack([e, n]), spd, g["course_deg"].to_numpy(),
                                        (lat0, lon0), folder / "osm_roads.json", alt=u)
        gt = pd.DataFrame(truth)

        meta = {
            "source_folder": f"raw_data/rig/{folder.name}",
            "recording_started_utc": session["started_utc"],
            "recording_stopped_utc": session["stopped_utc"],
            "time_base": "GPS time (UTC seconds of day before the rebase to the first IMU sample); the IMU's "
                         "board clock is mapped onto it (gnss_fix_time)",
            "imu_rows_raw": n_raw,
            "imu_frame": "as logged; static az = +g, so z points up",
            "imu_magnetometer": "none (mx, my, mz are NaN in the raw file; not carried)",
            "imu_peaks": {"max_abs_accel_ms2": np.abs(acc).max(axis=0).round(2).tolist(),
                          "max_abs_gyro_dps": np.abs(gyr).max(axis=0).round(1).tolist(),
                          "samples_over_30ms2": int((np.abs(acc) > 30).any(axis=1).sum())},
            "imu_temperature_c": [float(imu["temp_c"].min()), float(imu["temp_c"].max())],
            "gnss": "GGA position + RMC speed/course, one fix every 2 s; vu is NaN; hdop and sats kept",
            "gnss_fixes_raw": n_fixes,
            "gnss_fixes_dropped": n_fixes - len(g),
            "gnss_fix_time": {"method": "fixes at their GPS UTC; board clock shifted onto it by the fastest "
                                        "5 % of the GGA arrival delays (the board clock agrees with the laptop's "
                                        "within about 10 ppm, so no rate correction)", **delays},
            "gps_origin_lat_lon_alt": [lat0, lon0, alt0],
            "gps_origin_method": (f"mean of {n_static} fixes before the car moves" if n_static >= MIN_STATIC_FIXES
                                  else "first fix (the car is already moving)"),
            "gt_source": "centre line of the OpenStreetMap road followed (data_pipeline/osm_truth.py), "
                         "interpolated at 10 Hz: position across the road from the map, along the road from "
                         "the GPS fixes and the Doppler speed; u is the GPS altitude smoothed over 10 s, not a truth",
            "gt_osm_matching": report,
            "osm_attribution": "Road data (c) OpenStreetMap contributors, ODbL",
        }
        return Recording(cand.id, cand.label, imu, gps, gt, meta)
