"""GNSS fixes from raw RINEX observations: RTKLIB single-point positioning (SPP).

The public datasets PPC, UrbanNav and CardiffNav give the receiver's raw observations (RINEX), not
its positions. RTKLIB's rnx2rtkp (tools/rtklib/rnx2rtkp.exe, RTKLIB 2.4.3 b34 from
github.com/tomojitakasu/RTKLIB) turns them into one fix per epoch, as a standalone receiver would:
pseudorange position and Doppler velocity, GPS + GLONASS + Galileo + QZSS + BeiDou, elevation mask 15 deg,
broadcast ephemeris and ionosphere (Klobuchar), Saastamoinen troposphere, no base station, no RTK. RAIM fault exclusion is on: when an epoch's solution fails
RTKLIB's consistency test, the worst satellite is dropped and it is tried again, as a receiver does. On PPC
Nagoya run 1 that gives 1,073 fixes instead of 818 and closes a 292 s gap to 111 s, at 5.4 m RMS horizontal
error instead of 4.8 m. The fixes are decimated to 1 Hz (SPP_INTERVAL_S).
The solution is cached next to the observations (spp.pos), so RTKLIB runs once per recording.
"""
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from . import geo
from .core import REPO_ROOT

RNX2RTKP = REPO_ROOT / "tools" / "rtklib" / "rnx2rtkp.exe"
SPP_INTERVAL_S = 1.0
# With -k RTKLIB starts from its defaults, which switch the ionosphere and troposphere models off (PPC's
# heights come out 17-29 m high without them); a receiver applies both, so they are set here.
OPTIONS = {"pos1-posmode": "single", "pos1-navsys": 61,      # 1 GPS + 4 GLONASS + 8 Galileo + 16 QZSS + 32 BeiDou
           "pos1-elmask": 15, "pos1-ionoopt": "brdc", "pos1-tropopt": "saas",   # Klobuchar, Saastamoinen
           "pos1-posopt5": "on",                                     # posopt5: RAIM fault exclusion
           "out-outvel": "on", "out-solformat": "llh", "out-timesys": "gpst", "out-timeform": "hms"}
GPS_EPOCH = pd.Timestamp("1980-01-06")


def spp(obs: Path, nav: Path, cache: Path):
    """Single-point fixes from one rover RINEX file: a DataFrame with t (GPS seconds since 1980-01-06),
    lat, lon, h, std_n, std_e, std_u (RTKLIB's formal sigmas, m), vn, ve, vu (m/s) and sats, and a report."""
    cache, conf = Path(cache), Path(cache).with_suffix(".conf")
    settings = "".join(f"{k}={v}\n" for k, v in OPTIONS.items()) + f"# -ti {SPP_INTERVAL_S}\n"
    if not cache.is_file() or not conf.is_file() or conf.read_text() != settings:     # run again when OPTIONS change
        if not RNX2RTKP.is_file():
            raise FileNotFoundError(f"{RNX2RTKP} is missing: download RTKLIB 2.4.3 b34 from "
                                    "github.com/tomojitakasu/RTKLIB/releases and copy bin/rnx2rtkp.exe there")
        # the settings file is kept only after a complete run, so a failed or interrupted one is redone
        tmp_conf, tmp_pos = conf.with_suffix(".conf.tmp"), cache.with_suffix(".pos.tmp")
        tmp_conf.write_text(settings)
        run = subprocess.run([str(RNX2RTKP), "-k", str(tmp_conf), "-ti", str(SPP_INTERVAL_S), "-o", str(tmp_pos),
                              str(obs), str(nav)], capture_output=True, text=True)
        if run.returncode or not tmp_pos.is_file():
            raise RuntimeError(f"rnx2rtkp failed on {obs} (exit {run.returncode}): {run.stderr[-2000:]}")
        os.replace(tmp_pos, cache)
        os.replace(tmp_conf, conf)
    names = ["date", "time", "lat", "lon", "h", "q", "sats", "std_n", "std_e", "std_u", "sdne", "sdeu", "sdun",
             "age", "ratio", "vn", "ve", "vu", "sdvn", "sdve", "sdvu", "sdvne", "sdveu", "sdvun"]
    s = pd.read_csv(cache, comment="%", sep=r"\s+", header=None, names=names)
    s = s[s["q"] == 5]                                  # 5 = single point; nothing else is expected in SPP
    t = (pd.to_datetime(s["date"] + " " + s["time"], format="%Y/%m/%d %H:%M:%S.%f") - GPS_EPOCH).dt.total_seconds().to_numpy()
    out = s[["lat", "lon", "h", "std_n", "std_e", "std_u", "vn", "ve", "vu", "sats"]].assign(t=t)
    return out.reset_index(drop=True), {"method": "RTKLIB 2.4.3 b34 rnx2rtkp, single point (pseudorange + Doppler), "
                                                  f"options {OPTIONS}, one fix every {SPP_INTERVAL_S:g} s",
                                        "rinex_obs": Path(obs).name, "rinex_nav": Path(nav).name,
                                        "fixes": len(out)}


def enu(fixes: pd.DataFrame, lat0, lon0, h0) -> pd.DataFrame:
    """spp() fixes as the canonical GPS table in the recording's ENU frame (sigmas and sats kept)."""
    e, n, u = geo.latlon_to_enu(fixes["lat"], fixes["lon"], fixes["h"], lat0, lon0, h0)
    return pd.DataFrame({"t": fixes["t"], "e": e, "n": n, "u": u, "ve": fixes["ve"], "vn": fixes["vn"],
                         "vu": fixes["vu"], "std_e": fixes["std_e"], "std_n": fixes["std_n"],
                         "std_u": fixes["std_u"], "sats": fixes["sats"]})


def gps_seconds(week, tow):
    """GPS week and time of week -> GPS seconds since 1980-01-06, the time base of spp()."""
    return np.asarray(week, dtype=float) * 604800.0 + np.asarray(tow, dtype=float)
