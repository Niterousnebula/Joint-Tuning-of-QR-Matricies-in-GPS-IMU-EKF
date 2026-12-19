"""Latitude / longitude / altitude to a local ENU frame around a chosen origin."""
import numpy as np

_A = 6378137.0            # WGS84 semi-major axis, m
_E2 = 0.00669437999014    # WGS84 first eccentricity squared


def latlon_to_enu(lat, lon, alt, lat0, lon0, alt0):
    """Tangent-plane ENU offsets from the origin (lat0, lon0, alt0), in metres.

    Uses the WGS84 radii of curvature at the origin latitude. Good for the extent of a
    single recording; it is not a full geodetic transform for very large distances.
    """
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    alt = np.asarray(alt, dtype=float)
    k = np.pi / 180.0
    s = np.sin(lat0 * k) ** 2
    meridional = _A * (1 - _E2) / (1 - _E2 * s) ** 1.5
    prime_vertical = _A / np.sqrt(1 - _E2 * s)
    e = (lon - lon0) * k * prime_vertical * np.cos(lat0 * k)
    n = (lat - lat0) * k * meridional
    u = alt - alt0
    return e, n, u


def ecef_to_latlon(x, y, z):
    """WGS84 ECEF metres to latitude, longitude (deg) and ellipsoidal height (m), by fixed-point iteration."""
    x, y, z = (np.asarray(c, dtype=float) for c in (x, y, z))
    p = np.hypot(x, y)
    lat = np.arctan2(z, p * (1 - _E2))
    for _ in range(6):                     # converges to below 1e-12 rad near the Earth's surface
        nu = _A / np.sqrt(1 - _E2 * np.sin(lat) ** 2)
        h = p / np.cos(lat) - nu
        lat = np.arctan2(z, p * (1 - _E2 * nu / (nu + h)))
    nu = _A / np.sqrt(1 - _E2 * np.sin(lat) ** 2)
    return np.degrees(lat), np.degrees(np.arctan2(y, x)), p / np.cos(lat) - nu


def enu_to_latlon(e, n, lat0, lon0):
    """Inverse of latlon_to_enu (horizontal only): ENU metres back to latitude and longitude."""
    k = np.pi / 180.0
    s = np.sin(lat0 * k) ** 2
    meridional = _A * (1 - _E2) / (1 - _E2 * s) ** 1.5
    prime_vertical = _A / np.sqrt(1 - _E2 * s)
    lat = lat0 + np.asarray(n, dtype=float) / (k * meridional)
    lon = lon0 + np.asarray(e, dtype=float) / (k * prime_vertical * np.cos(lat0 * k))
    return lat, lon
