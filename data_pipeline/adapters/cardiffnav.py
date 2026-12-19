"""CardiffNav (github.com/Erika1kuta/CardiffNav, DOI 10.17035/cardiff.33329613): car drives in Cardiff, July 2025.

raw_data/cardiffnav/<seq>/ holds one sequence:
    cardiff_<seq>.bag   the sequence's ROS 1 bag (Google Drive link of the README; sequence 04 is 25.7 GB);
                        only /imu/data is read: Microstrain 3DM-GX5-AHRS, 500 Hz, sensor_msgs/Imu
    cardiff<k>_ecef.tum ground truth from the GitHub repo (GroundTruth/): NovAtel SPAN-CPT7 tightly coupled
                        RTK/INS, 1 Hz: UNIX_Time ECEF_X ECEF_Y ECEF_Z and an attitude quaternion
    cardiff<k>.obs      u-blox F9P raw observations, RINEX 3.04, 1 Hz (RINEX/ in the repo)
    cardiff.nav         broadcast ephemeris (RINEX/ in the repo)

Cleaning and conversions:
  - Time is GPS time. The truth's UNIX_Time is UTC: matching the single-point fixes against it needs
    GPS time = UTC + 18 s (median error 2.8 m; 21 m at 17 s, 16 m at 19 s). The IMU's header stamps are on the
    same UTC clock. GPS seconds since 1980-01-06 = UNIX time - 315964800 + LEAP_S.
  - The IMU is read from the bag once and cached as imu.csv next to it (t_unix, ax..az in m/s^2, wx..wz in
    rad/s, as published), kept as logged.
  - GPS: RTKLIB single-point solutions from the RINEX file (data_pipeline/rtklib.py), 1 Hz, position and
    Doppler velocity with RTKLIB's sigmas.
  - Ground truth: ECEF -> latitude/longitude/height -> ENU, origin at its first sample; velocity from the
    differences of the 1 Hz positions.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .. import geo, rtklib
from ..core import Adapter, Candidate, Recording, register

LEAP_S = 18                 # GPS - UTC since 2017
UNIX_TO_GPS = 315964800.0   # 1980-01-06 in UNIX seconds


def _files(folder):
    """bag (or the imu.csv cached from it, so the 25.7 GB bag can be deleted once read), truth, obs, nav."""
    bag = next(folder.glob("*.bag"), None) or folder / "imu.csv"
    tum = next(folder.glob("cardiff*_ecef.tum"), None)
    obs = next(folder.glob("cardiff*.obs"), None)
    return bag, tum, obs, folder / "cardiff.nav"


def bag_imu(bag, cache):
    """/imu/data of the bag as a DataFrame (t_unix from the header stamps), cached as cache (CSV)."""
    if not cache.is_file():
        from rosbags.highlevel import AnyReader
        rows = []
        with AnyReader([bag]) as reader:
            conns = [c for c in reader.connections if c.topic == "/imu/data"]
            for conn, _, raw in reader.messages(connections=conns):
                m = reader.deserialize(raw, conn.msgtype)
                a, w = m.linear_acceleration, m.angular_velocity
                rows.append((m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, a.x, a.y, a.z, w.x, w.y, w.z))
        tmp = cache.with_suffix(".csv.tmp")            # written whole, then renamed: an interrupted read is redone
        pd.DataFrame(rows, columns=["t_unix", "ax", "ay", "az", "wx", "wy", "wz"]).to_csv(tmp, index=False, float_format="%.9f")
        tmp.replace(cache)
    return pd.read_csv(cache)


@register
class CardiffNav(Adapter):
    @classmethod
    def discover(cls, raw_root: Path) -> list[Candidate]:
        root = Path(raw_root) / "cardiffnav"
        if not root.is_dir():
            return []
        return [Candidate(f"cardiffnav/{f.name}", f"CardiffNav {f.name} (car; IMU 500 Hz, RTKLIB SPP 1 Hz, "
                                                  "truth NovAtel SPAN-CPT7)", cls, {"folder": f})
                for f in sorted(p for p in root.iterdir() if p.is_dir())
                if all(p is not None and p.is_file() for p in _files(f))]

    @classmethod
    def load(cls, cand: Candidate) -> Recording:
        folder = cand.paths["folder"]
        bag, tum, obs, nav = _files(folder)
        to_gps = lambda t_unix: np.asarray(t_unix, dtype=float) - UNIX_TO_GPS + LEAP_S
        imu = bag_imu(bag, folder / "imu.csv")
        imu = imu.assign(t=to_gps(imu.pop("t_unix")))
        ref = pd.read_csv(tum, sep=r"\s+")
        lat, lon, h = geo.ecef_to_latlon(ref["ECEF_X"], ref["ECEF_Y"], ref["ECEF_Z"])
        lat0, lon0, h0 = float(lat[0]), float(lon[0]), float(h[0])
        t = to_gps(ref["UNIX_Time"])
        p = np.column_stack(geo.latlon_to_enu(lat, lon, h, lat0, lon0, h0))
        v = np.gradient(p, t, axis=0)
        gt = pd.DataFrame({"t": t, "e": p[:, 0], "n": p[:, 1], "u": p[:, 2], "ve": v[:, 0], "vn": v[:, 1], "vu": v[:, 2]})
        fixes, spp = rtklib.spp(obs, nav, folder / "spp.pos")
        meta = {"source_folder": f"raw_data/cardiffnav/{folder.name}",
                "time_base": "GPS seconds since 1980-01-06 (UNIX UTC + 18 s; before the rebase to the first IMU sample)",
                "imu": "Microstrain 3DM-GX5-AHRS, 500 Hz, /imu/data of the bag",
                "imu_frame": "as published on /imu/data",
                "gnss": "u-blox F9P; fixes from RTKLIB single point (std_e/std_n/std_u are RTKLIB's sigmas)",
                "gnss_spp": spp,
                "gt_source": f"NovAtel SPAN-CPT7 RTK/INS {tum.name}, 1 Hz ECEF; velocity from position differences",
                "gps_origin_lat_lon_alt": [lat0, lon0, h0],
                "gps_origin_method": "first ground-truth sample"}
        return Recording(cand.id, cand.label, imu[["t", "ax", "ay", "az", "wx", "wy", "wz"]],
                         rtklib.enu(fixes, lat0, lon0, h0), gt, meta)
