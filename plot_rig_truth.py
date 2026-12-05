"""Check figure of the OSM-traced ground truth of our own rig's drives (data_pipeline/osm_truth.py).

    python plot_rig_truth.py                 # every processed_data/rig/<car>/
    python plot_rig_truth.py --cars carA

Writes processed_data/rig/<car>/truth.png: the GPS fixes and the truth on OpenStreetMap (whole drive and
the worst stretch), and the GPS error against the truth over time, split into along- and cross-track.
"""
import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data_pipeline.geo import enu_to_latlon
from ekf.data import PROCESSED_DIR
from plot_maps import _merc, basemap

RIG = PROCESSED_DIR / "rig"


def gps_errors(gps, gt):
    """GPS minus truth at each fix: along-track, cross-track (left positive) and horizontal, in metres."""
    e = np.interp(gps["t"], gt["t"], gt["e"])
    n = np.interp(gps["t"], gt["t"], gt["n"])
    ve = np.interp(gps["t"], gt["t"], gt["ve"])
    vn = np.interp(gps["t"], gt["t"], gt["vn"])
    d = np.column_stack([gps["e"] - e, gps["n"] - n])
    sp = np.hypot(ve, vn)
    tang = np.column_stack([ve, vn]) / np.maximum(sp, 1e-9)[:, None]
    along = (d * tang).sum(axis=1)
    cross = d[:, 1] * tang[:, 0] - d[:, 0] * tang[:, 1]
    moving = sp > 1.0
    return along, cross, np.hypot(d[:, 0], d[:, 1]), moving


def draw(car):
    folder = RIG / car
    meta = json.loads((folder / "meta.json").read_text())
    gps, gt = pd.read_csv(folder / "gps.csv"), pd.read_csv(folder / "gt.csv")
    lat0, lon0 = meta["gps_origin_lat_lon_alt"][:2]
    g_lat, g_lon = enu_to_latlon(gps["e"], gps["n"], lat0, lon0)
    t_lat, t_lon = enu_to_latlon(gt["e"], gt["n"], lat0, lon0)
    along, cross, horiz, moving = gps_errors(gps, gt)
    worst = int(np.argmax(horiz))

    fig = plt.figure(figsize=(17, 11))
    ax_map = fig.add_axes((0.03, 0.36, 0.55, 0.6))
    ax_zoom = fig.add_axes((0.61, 0.36, 0.37, 0.6))
    ax_err = fig.add_axes((0.05, 0.05, 0.92, 0.25))
    for ax, (la, lo), half in ((ax_map, (None, None), None), (ax_zoom, (g_lat[worst], g_lon[worst]), 150.0)):
        if half is None:
            lat_min, lat_max, lon_min, lon_max = t_lat.min(), t_lat.max(), t_lon.min(), t_lon.max()
            pad_lat, pad_lon = 0.05 * (lat_max - lat_min) + 2e-4, 0.05 * (lon_max - lon_min) + 2e-4
        else:
            dlat, dlon = half / 111_320, half / (111_320 * np.cos(np.radians(la)))
            lat_min, lat_max, lon_min, lon_max, pad_lat, pad_lon = la, la, lo, lo, dlat, dlon
        box = (lat_min - pad_lat, lat_max + pad_lat, lon_min - pad_lon, lon_max + pad_lon)
        tiles = basemap(ax, *box, max_tiles=6 if half is None else 3)
        gx, gy = _merc(g_lat, g_lon)
        tx, ty = _merc(t_lat, t_lon)
        ax.plot(tx, ty, color="#d62728", lw=1.6 if half is None else 2.2, label="truth (OSM road centre line)", zorder=3)
        ax.plot(gx, gy, "o", ms=2.5 if half is None else 5, color="#1f77b4", label="GPS fixes", zorder=4)
        if half is not None:
            for i in np.flatnonzero(np.hypot(*(np.array(_merc(g_lat, g_lon)) - np.array(_merc(la, lo))[:, None])) < 2.5 * half):
                tlat_i, tlon_i = enu_to_latlon(np.interp(gps["t"][i], gt["t"], gt["e"]),
                                               np.interp(gps["t"][i], gt["t"], gt["n"]), lat0, lon0)
                ax.plot(*zip(_merc(g_lat[i], g_lon[i]), _merc(tlat_i, tlon_i)), color="#1f77b4", lw=0.7, zorder=4)
        (xl, yb), (xr, yt) = _merc(box[0], box[2]), _merc(box[1], box[3])
        ax.set_xlim(xl, xr)
        ax.set_ylim(yb, yt)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        if tiles:
            ax.text(0.99, 0.005, "© OpenStreetMap contributors", transform=ax.transAxes, ha="right", va="bottom",
                    fontsize=6, bbox=dict(facecolor="white", alpha=0.7, lw=0))
    ax_map.legend(loc="upper left", fontsize=9)
    rep = meta["gt_osm_matching"]
    ax_map.set_title(f"{car}: {rep['path_length_m'] / 1000:.2f} km, {len(gps)} fixes, "
                     f"{rep['matched_ways']} OSM ways, {rep['off_network_jumps']} off-network links", fontsize=11)
    ax_zoom.set_title(f"Largest GPS-truth distance: {horiz[worst]:.1f} m at t = {gps['t'][worst]:.0f} s "
                      "(lines join each fix to the truth at its time)", fontsize=10)

    ax_err.plot(gps["t"], along, ".-", ms=3, lw=0.6, label="along-track")
    ax_err.plot(gps["t"], cross, ".-", ms=3, lw=0.6, label="cross-track (left +)")
    ax_err.plot(gps["t"], horiz, color="0.3", lw=0.8, label="horizontal")
    ax_err.axhline(0, color="k", lw=0.5)
    rms = lambda x: float(np.sqrt(np.mean(np.square(x))))
    ax_err.set_title(f"GPS minus truth while moving: along {rms(along[moving]):.2f} m RMS, "
                     f"cross {rms(cross[moving]):.2f} m RMS, horizontal {rms(horiz[moving]):.2f} m RMS "
                     f"(all fixes: {rms(horiz):.2f} m)", fontsize=10)
    ax_err.set_xlabel("time (s)")
    ax_err.set_ylabel("m")
    ax_err.grid(alpha=0.3)
    ax_err.legend(fontsize=8, ncol=3, loc="upper left")
    fig.savefig(folder / "truth.png", dpi=130)
    plt.close(fig)
    print(f"wrote {folder / 'truth.png'}: along {rms(along[moving]):.2f}, cross {rms(cross[moving]):.2f}, "
          f"horizontal {rms(horiz):.2f} m RMS, max {horiz.max():.1f} m")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--cars", nargs="+", default=sorted(d.name for d in RIG.iterdir() if (d / "gt.csv").is_file()))
    for car in p.parse_args().cars:
        draw(car)
