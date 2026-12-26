"""UrbanNav Tokyo (github.com/IPNL-POLYU/UrbanNavDataset, MIT licence): car drives in Tokyo, December 2018.

raw_data/urbannav/<run>/ holds one run of Tokyo_Data.zip (the README's Dropbox link; Odaiba or Shinjuku),
without the LiDAR bag:
    imu.csv          GPS TOW (s), GPS Week, Acceleration X/Y/Z (m/s^2), Angular rate X/Y/Z (rad/s), Wheel
                     velocity (m/s); Tamagawa-seiki TAG264, 50 Hz
    reference.csv    Applanix POS LV620 (RTK GNSS/INS), 10 Hz: GPS TOW, week, latitude, longitude, ellipsoid
                     height, ECEF, roll/pitch/heading, Velocity X/Y/Z, ...
    rover_ublox.obs  u-blox F9P raw observations, RINEX, 5 Hz
    base.nav         broadcast ephemeris

Cleaning and conversions:
  - Time is GPS time (week x 604800 + TOW) for the IMU, the truth and the fixes.
  - The IMU is kept as logged: x forward, y right, z down (static az = -g; gyro z against the truth's heading
    rate correlates at +0.99). The wheel speed is not carried.
  - GPS: RTKLIB single-point solutions from rover_ublox.obs (data_pipeline/rtklib.py), 1 Hz, position and
    Doppler velocity with RTKLIB's sigmas; the Trimble receiver and the base station are not used.
  - Ground truth: reference.csv. Its Velocity X/Y/Z are east, north, up (they match the derivative of its
    positions to 0.01 m/s RMS horizontally). ENU origin: its first sample.
  - The car moves off 7.9 s into the Odaiba run, so the 10 s "at rest" window of THETA0 (ekf.data) holds
    about 2 s of driving.
"""
from pathlib import Path

import pandas as pd

from .. import geo, rtklib
from ..core import Adapter, Candidate, Recording, register
from .ppc import _csv

FILES = ("imu.csv", "reference.csv", "rover_ublox.obs", "base.nav")


@register
class UrbanNav(Adapter):
    @classmethod
    def discover(cls, raw_root: Path) -> list[Candidate]:
        root = Path(raw_root) / "urbannav"
        if not root.is_dir():
            return []
        return [Candidate(f"urbannav/{f.name}", f"UrbanNav Tokyo {f.name} (car; IMU 50 Hz, RTKLIB SPP 1 Hz, "
                                                "truth Applanix POS LV620)", cls, {"folder": f})
                for f in sorted(p for p in root.iterdir() if p.is_dir()) if all((f / n).is_file() for n in FILES)]

    @classmethod
    def load(cls, cand: Candidate) -> Recording:
        folder = cand.paths["folder"]
        raw = _csv(folder / "imu.csv")
        imu = pd.DataFrame({"t": rtklib.gps_seconds(raw["GPS Week"], raw["GPS TOW (s)"]),
                            **{a: raw[f"Acceleration {a[1].upper()} (m/s^2)"] for a in ("ax", "ay", "az")},
                            **{w: raw[f"Angular rate {w[1].upper()} (rad/s)"] for w in ("wx", "wy", "wz")}})
        ref = _csv(folder / "reference.csv")
        lat0, lon0, h0 = (float(ref[c].iloc[0]) for c in ("Latitude (deg)", "Longitude (deg)", "Ellipsoid Height (m)"))
        e, n, u = geo.latlon_to_enu(ref["Latitude (deg)"], ref["Longitude (deg)"], ref["Ellipsoid Height (m)"],
                                    lat0, lon0, h0)
        gt = pd.DataFrame({"t": rtklib.gps_seconds(ref["GPS Week"], ref["GPS TOW (s)"]), "e": e, "n": n, "u": u,
                           "ve": ref["Velocity X (m/s)"], "vn": ref["Velocity Y (m/s)"], "vu": ref["Velocity Z (m/s)"]})
        fixes, spp = rtklib.spp(folder / "rover_ublox.obs", folder / "base.nav", folder / "spp.pos")
        meta = {"source_folder": f"raw_data/urbannav/{folder.name}",
                "time_base": "GPS seconds since 1980-01-06 (before the rebase to the first IMU sample)",
                "imu": "Tamagawa-seiki TAG264, 50 Hz",
                "imu_frame": "as logged: x forward, y right, z down (static az = -g)",
                "gnss": "u-blox F9P; fixes from RTKLIB single point (std_e/std_n/std_u are RTKLIB's sigmas)",
                "gnss_spp": spp,
                "gt_source": "Applanix POS LV620 reference.csv (RTK GNSS/INS), 10 Hz, position and ENU velocity",
                "gps_origin_lat_lon_alt": [lat0, lon0, h0],
                "gps_origin_method": "first ground-truth sample"}
        return Recording(cand.id, cand.label, imu, rtklib.enu(fixes, lat0, lon0, h0), gt, meta)
