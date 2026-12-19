"""PPC-Dataset (github.com/taroz/PPC-Dataset, MIT licence): car drives in Nagoya and Tokyo, 2024.

raw_data/ppc/<city>_run<k>/ holds one run as published (the 155 MB zip from the README's OneDrive link):
    imu.csv        GPS TOW (s), GPS Week, Acc X/Y/Z (m/s^2), Ang Rate X/Y/Z (deg/s); ADIS16505-2, 100 Hz
    reference.csv  Applanix POS LV (RTK GNSS/INS), 5 Hz: GPS TOW, week, latitude, longitude, ellipsoid
                   height, ECEF, roll/pitch/heading, East/North/Up velocity
    rover.obs      Septentrio mosaic-X5 raw observations, RINEX 3.04, 5 Hz
    base.nav       broadcast ephemeris (logged by the base station)

Cleaning and conversions:
  - Time is GPS time (week x 604800 + TOW) for the IMU, the truth and the fixes.
  - Gyro deg/s -> rad/s; accelerometer kept in m/s^2. The IMU is kept as logged. The README says x forward,
    y right, z down, but the data behave as x forward, y left, z up: static az = +9.8 m/s^2, gyro z
    against the truth's heading rate correlates at -0.999, ax against the change of speed at +0.97.
  - GPS: no position solution is published, so the fixes are RTKLIB single-point solutions from rover.obs
    (data_pipeline/rtklib.py): position and Doppler velocity, 1 Hz, with RTKLIB's sigmas. The base
    station's observations are not used, so this is a standalone receiver, not RTK.
  - Ground truth: reference.csv as is (position and ENU velocity). ENU origin: its first sample.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .. import geo, rtklib
from ..core import Adapter, Candidate, Recording, register

FILES = ("imu.csv", "reference.csv", "rover.obs", "base.nav")


def _csv(path):
    df = pd.read_csv(path, skipinitialspace=True)
    df.columns = df.columns.str.strip()
    return df


@register
class PPC(Adapter):
    @classmethod
    def discover(cls, raw_root: Path) -> list[Candidate]:
        root = Path(raw_root) / "ppc"
        if not root.is_dir():
            return []
        return [Candidate(f"ppc/{f.name}", f"PPC-Dataset {f.name} (car; IMU 100 Hz, RTKLIB SPP 1 Hz, "
                                           "truth Applanix POS LV)", cls, {"folder": f})
                for f in sorted(p for p in root.iterdir() if p.is_dir()) if all((f / n).is_file() for n in FILES)]

    @classmethod
    def load(cls, cand: Candidate) -> Recording:
        folder = cand.paths["folder"]
        raw = _csv(folder / "imu.csv")
        k = np.pi / 180.0
        imu = pd.DataFrame({"t": rtklib.gps_seconds(raw["GPS Week"], raw["GPS TOW (s)"]),
                            **{a: raw[f"Acc {a[1].upper()} (m/s^2)"] for a in ("ax", "ay", "az")},
                            **{w: raw[f"Ang Rate {w[1].upper()} (deg/s)"] * k for w in ("wx", "wy", "wz")}})
        ref = _csv(folder / "reference.csv")
        lat0, lon0, h0 = (float(ref[c].iloc[0]) for c in ("Latitude (deg)", "Longitude (deg)", "Ellipsoid Height (m)"))
        e, n, u = geo.latlon_to_enu(ref["Latitude (deg)"], ref["Longitude (deg)"], ref["Ellipsoid Height (m)"],
                                    lat0, lon0, h0)
        gt = pd.DataFrame({"t": rtklib.gps_seconds(ref["GPS Week"], ref["GPS TOW (s)"]), "e": e, "n": n, "u": u,
                           "ve": ref["East Velocity (m/s)"], "vn": ref["North Velocity (m/s)"],
                           "vu": ref["Up Velocity (m/s)"]})
        fixes, spp = rtklib.spp(folder / "rover.obs", folder / "base.nav", folder / "spp.pos")
        meta = {"source_folder": f"raw_data/ppc/{folder.name}",
                "time_base": "GPS seconds since 1980-01-06 (before the rebase to the first IMU sample)",
                "imu": "Analog Devices ADIS16505-2, 100 Hz",
                "imu_frame": "as logged; behaves as x forward, y left, z up (the README's 'z down' does not "
                             "match the data: static az = +g, gyro z opposite to the heading rate)",
                "gnss": "Septentrio mosaic-X5; fixes from RTKLIB single point (std_e/std_n/std_u are RTKLIB's sigmas)",
                "gnss_spp": spp,
                "gt_source": "Applanix POS LV reference.csv (RTK GNSS/INS), 5 Hz, position and ENU velocity",
                "gps_origin_lat_lon_alt": [lat0, lon0, h0],
                "gps_origin_method": "first ground-truth sample"}
        return Recording(cand.id, cand.label, imu, rtklib.enu(fixes, lat0, lon0, h0), gt, meta)
