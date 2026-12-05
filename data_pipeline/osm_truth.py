"""Ground truth for a road drive with no reference system: the GPS track snapped to OpenStreetMap roads.

    truth = trace(t_fix, enu_fix, speed, course, origin, cache)    # see trace() for the inputs

Steps:
  1. Roads. Every drivable OSM way around the track (Overpass API), cached as osm_roads.json next to
     the raw recording, so later runs are offline and give the same result.
  2. Map matching (hidden Markov model, Viterbi). The hidden state of a fix is a point on a directed
     road segment. Emission: distance from the fix to that point (Gaussian, SIGMA_POS_M) and, when the
     vehicle is moving, the angle between the GPS course and the segment's direction (SIGMA_COURSE_DEG).
     Transition: the road distance between the two points against the distance the GPS Doppler speed
     says was driven (exponential, BETA_M); one-way streets are respected.
  3. Path. The matched points joined along the roads give one polyline: the centre line of the road that
     was followed, exactly as OSM draws it (the way's own geometry; a dual carriageway is two one-way
     ways, so it is the centre of the carriageway driven on). No lane offset, no corner rounding.
  4. Along-track position. Each fix's position along the centre line is fused with the Doppler distance
     between fixes (least squares: SIGMA_ALONG_M per fix, SIGMA_STEP_M + SIGMA_STEP_REL x distance per
     step), kept monotone, and interpolated in time (PCHIP) to GT_HZ; the truth at time t is the point at
     that distance along the centre line (linear between the OSM nodes).

What this truth is good for: the cross-track position comes from the map, so it is independent of the
GPS; it is the road's centre, so it differs from where the car was by its place across the road (half a
lane to a few metres) plus the OSM geometry error (a few metres), and it cuts no corners. The along-track
position still comes from the GPS fixes, smoothed by the Doppler speed; a slow GPS error along the
road stays in the truth. Altitude is not in OSM: u is the GPS altitude smoothed over 10 s.
"""
from __future__ import annotations

import heapq
import json
import math
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

from . import geo

OVERPASS_URLS = ("https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter",
                 "https://overpass.private.coffee/api/interpreter")   # tried in turn
DRIVABLE = ("motorway|trunk|primary|secondary|tertiary|unclassified|residential|service|living_street|road|"
            "motorway_link|trunk_link|primary_link|secondary_link|tertiary_link")
BBOX_PAD_M = 300.0

SIGMA_POS_M = 6.0            # GPS position error for the emission
SIGMA_COURSE_DEG = 35.0      # GPS course against the road direction, used above COURSE_MIN_SPEED
COURSE_MIN_SPEED = 2.0       # m/s
BETA_M = 10.0                # transition: |road distance - Doppler distance| scale
SEARCH_M = (35.0, 60.0, 100.0)  # candidate radius, widened when a fix has no road nearby
MAX_CANDIDATES = 12
JITTER_BACK_M = 15.0         # a stopped car's fixes may step back this far along the same segment
JUMP_PENALTY = 50.0          # log-likelihood cost of leaving the road network between two fixes (straight line)
JUMP = [-1]                  # marker of such a link

SIGMA_ALONG_M = 3.0          # along-track GPS error per fix
SIGMA_STEP_M = 1.0           # Doppler distance error per step between fixes: SIGMA_STEP_M + SIGMA_STEP_REL * distance
SIGMA_STEP_REL = 0.10        # (the road path is not exactly the driven one: corners, lanes, OSM geometry)
GT_HZ = 10.0
ALT_SMOOTH_S = 10.0


# ---------------------------------------------------------------------------
# 1. Roads
# ---------------------------------------------------------------------------
def fetch_roads(lat, lon, cache: Path) -> dict:
    """Overpass JSON of the drivable ways in the box around the fixes; read from cache when it exists."""
    cache = Path(cache)
    if cache.is_file():
        return json.loads(cache.read_text())
    pad_lat = BBOX_PAD_M / 111_320.0
    pad_lon = BBOX_PAD_M / (111_320.0 * math.cos(math.radians(float(np.mean(lat)))))
    box = (float(np.min(lat)) - pad_lat, float(np.min(lon)) - pad_lon,
           float(np.max(lat)) + pad_lat, float(np.max(lon)) + pad_lon)
    query = (f'[out:json][timeout:90];way["highway"~"^({DRIVABLE})$"]'
             f'({box[0]:.6f},{box[1]:.6f},{box[2]:.6f},{box[3]:.6f});out geom;')
    errors = []
    for url in OVERPASS_URLS:
        req = urllib.request.Request(url, data=urllib.parse.urlencode({"data": query}).encode(),
                                     headers={"User-Agent": "EKF-QR-tuning-osm-truth/1.0"})
        try:
            roads = json.loads(urllib.request.urlopen(req, timeout=120).read())
            break
        except (OSError, ValueError) as err:
            errors.append(f"{url}: {err}")
    else:
        raise OSError("no Overpass server answered: " + "; ".join(errors))
    roads["overpass_url"] = url
    roads["bbox_s_w_n_e"] = box
    cache.write_text(json.dumps(roads))
    return roads


def road_graph(roads: dict, origin):
    """Directed segments in ENU: arrays a (start xy), b (end xy), node ids, way id; and the adjacency."""
    lat0, lon0 = origin
    xy = {}
    seg_a, seg_b, seg_u, seg_v, seg_way = [], [], [], [], []
    for w in roads["elements"]:
        if w.get("type") != "way" or "geometry" not in w:
            continue
        tags = w.get("tags", {})
        nodes = w["nodes"]
        e, n = geo.latlon_to_enu([g["lat"] for g in w["geometry"]], [g["lon"] for g in w["geometry"]],
                                 np.zeros(len(nodes)), lat0, lon0, 0.0)[:2]
        for nid, ee, nn in zip(nodes, e, n):
            xy[nid] = (ee, nn)
        ow = tags.get("oneway", "no")
        oneway = ow in ("yes", "true", "1", "-1") or tags.get("junction") in ("roundabout", "circular") \
            or tags.get("highway") in ("motorway", "motorway_link")
        reverse = ow == "-1"
        for i in range(len(nodes) - 1):
            pairs = [(i + 1, i)] if reverse else [(i, i + 1)]
            if not oneway:
                pairs.append((i + 1, i))
            for p, q in pairs:
                if nodes[p] == nodes[q]:
                    continue
                seg_a.append((e[p], n[p]))
                seg_b.append((e[q], n[q]))
                seg_u.append(nodes[p])
                seg_v.append(nodes[q])
                seg_way.append(w["id"])
    seg = {"a": np.array(seg_a), "b": np.array(seg_b), "u": np.array(seg_u), "v": np.array(seg_v),
           "way": np.array(seg_way)}
    seg["len"] = np.linalg.norm(seg["b"] - seg["a"], axis=1)
    adj = {}
    for k, (u, v, length) in enumerate(zip(seg["u"], seg["v"], seg["len"])):
        adj.setdefault(u, []).append((v, length, k))
    return seg, adj, xy


# ---------------------------------------------------------------------------
# 2. Map matching
# ---------------------------------------------------------------------------
def _project(p, seg):
    """Distance from p to every segment, and the position along it (metres from its start)."""
    d = seg["b"] - seg["a"]
    L = np.maximum(seg["len"], 1e-9)
    s = np.clip(((p - seg["a"]) * d).sum(axis=1) / L, 0.0, L)
    foot = seg["a"] + d * (s / L)[:, None]
    return np.linalg.norm(p - foot, axis=1), s


def candidates(p, course, speed, seg):
    """[(segment, s, log emission)] for one fix, the MAX_CANDIDATES best."""
    dist, s = _project(p, seg)
    for radius in SEARCH_M:
        idx = np.flatnonzero(dist <= radius)
        if len(idx):
            break
    else:
        return []
    logp = -0.5 * (dist[idx] / SIGMA_POS_M) ** 2
    if np.isfinite(course) and speed >= COURSE_MIN_SPEED:
        d = seg["b"][idx] - seg["a"][idx]
        heading = np.degrees(np.arctan2(d[:, 0], d[:, 1]))          # from north, clockwise
        diff = (course - heading + 180.0) % 360.0 - 180.0
        logp += -0.5 * (diff / SIGMA_COURSE_DEG) ** 2
    keep = np.argsort(-logp)[:MAX_CANDIDATES]
    return [(int(idx[k]), float(s[idx][k]), float(logp[k])) for k in keep]


def _dijkstra(adj, source, cutoff):
    dist = {source: 0.0}
    prev = {}
    heap = [(0.0, source)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist.get(u, np.inf) or d > cutoff:
            continue
        for v, length, k in adj.get(u, ()):
            nd = d + length
            if nd < dist.get(v, np.inf) and nd <= cutoff:
                dist[v] = nd
                prev[v] = (u, k)
                heapq.heappush(heap, (nd, v))
    return dist, prev


def _route(c1, c2, seg, adj, cutoff, cache):
    """Road distance from candidate c1 to c2 and the segments in between, or (inf, None)."""
    k1, s1, _ = c1
    k2, s2, _ = c2
    if k1 == k2 and s2 >= s1 - JITTER_BACK_M:
        return abs(s2 - s1), []
    v1, u2 = seg["v"][k1], seg["u"][k2]
    key = (v1, round(cutoff))
    if key not in cache:
        cache[key] = _dijkstra(adj, v1, cutoff)
    dist, prev = cache[key]
    if u2 not in dist:
        return np.inf, None
    path, node = [], u2
    while node != v1:
        node, k = prev[node]
        path.append(k)
    return (seg["len"][k1] - s1) + dist[u2] + s2, path[::-1]


def match(fixes, course, speed, dt, seg, adj):
    """Viterbi path: one (segment, s) per fix, plus the segments joining consecutive fixes."""
    cands = [candidates(p, c, v, seg) for p, c, v in zip(fixes, course, speed)]
    missing = [i for i, c in enumerate(cands) if not c]
    if missing:
        raise ValueError(f"{len(missing)} GPS fixes have no road within {SEARCH_M[-1]:.0f} m (first at fix {missing[0]})")
    score = [np.array([c[2] for c in cands[0]])]
    back, links = [], []
    for k in range(1, len(fixes)):
        expected = 0.5 * (speed[k - 1] + speed[k]) * dt[k - 1]
        cutoff = expected + 150.0
        cache = {}
        prev_score = score[-1]
        cur, arg, link = [], [], []
        for c2 in cands[k]:
            best, best_i, best_path = -np.inf, 0, None
            for i, c1 in enumerate(cands[k - 1]):
                if not np.isfinite(prev_score[i]):
                    continue
                d, path = _route(c1, c2, seg, adj, cutoff, cache)
                if path is None:
                    continue
                total = prev_score[i] - abs(d - expected) / BETA_M + c2[2]
                if total > best:
                    best, best_i, best_path = total, i, path
            cur.append(best)
            arg.append(best_i)
            link.append(best_path)
        cur = np.array(cur)
        if not np.isfinite(cur).any():          # the OSM graph has a break here (unmapped lane, car park ...)
            for j2, c2 in enumerate(cands[k]):
                gaps = [np.linalg.norm(_point(seg, c2[0], c2[1]) - _point(seg, c1[0], c1[1])) for c1 in cands[k - 1]]
                totals = prev_score - np.abs(np.array(gaps) - expected) / BETA_M - JUMP_PENALTY + c2[2]
                cur[j2], arg[j2], link[j2] = float(np.max(totals)), int(np.argmax(totals)), JUMP
        score.append(cur)
        back.append(arg)
        links.append(link)
    j = int(np.argmax(score[-1]))
    states, joins = [cands[-1][j]], []
    for k in range(len(fixes) - 1, 0, -1):
        joins.append(links[k - 1][j])
        j = back[k - 1][j]
        states.append(cands[k - 1][j])
    return states[::-1], joins[::-1]


# ---------------------------------------------------------------------------
# 3. Path and 4. along-track position
# ---------------------------------------------------------------------------
def _point(seg, k, s):
    d = seg["b"][k] - seg["a"][k]
    return seg["a"][k] + d * (s / max(seg["len"][k], 1e-9))


def build_path(states, joins, seg):
    """The centre line followed, as (arc length of each vertex, vertices N x 2), and each fix's arc length."""
    pts, s_fix = [], []

    def add(p):
        if not pts or np.linalg.norm(p - pts[-1]) > 1e-6:
            pts.append(np.asarray(p, float))

    k0, s0, _ = states[0]
    add(_point(seg, k0, s0))
    s_fix.append(0.0)
    for (k1, s1, _), (k2, s2, _), path in zip(states[:-1], states[1:], joins):
        if path == JUMP:                            # off the OSM network: straight line
            add(_point(seg, k2, s2))
        elif path == [] and k1 == k2:
            if s2 > s1:                             # else: backward jitter of a stopped car, no movement
                add(_point(seg, k2, s2))
        else:
            add(seg["b"][k1])
            for k in path:
                add(seg["b"][k])
            add(_point(seg, k2, s2))
        s_fix.append(len(pts) - 1)                  # vertex index for now, arc length below
    pts = np.array(pts)
    vertex_s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    return vertex_s, pts, vertex_s[np.array(s_fix, int)]


def along_track(t, s_fix, speed):
    """Least-squares fusion of the per-fix arc length with the Doppler distance per step; monotone."""
    n = len(t)
    step = 0.5 * (speed[:-1] + speed[1:]) * np.diff(t)
    A = np.zeros((2 * n - 1, n))
    b = np.zeros(2 * n - 1)
    sigma = SIGMA_STEP_M + SIGMA_STEP_REL * step
    A[:n, :n] = np.eye(n) / SIGMA_ALONG_M
    b[:n] = s_fix / SIGMA_ALONG_M
    for k in range(n - 1):
        A[n + k, k], A[n + k, k + 1] = -1.0 / sigma[k], 1.0 / sigma[k]
        b[n + k] = step[k] / sigma[k]
    s = np.linalg.lstsq(A, b, rcond=None)[0]
    return np.maximum.accumulate(np.clip(s, 0.0, None))


# ---------------------------------------------------------------------------
def trace(t_fix, enu_fix, speed, course, origin, cache, alt=None):
    """Ground truth from GPS fixes and OSM roads.

    t_fix (s), enu_fix (N x 2, metres, ENU around origin), speed (m/s, NaN = unknown), course (degrees
    from north), origin (lat0, lon0), cache (path of osm_roads.json). Returns (truth dict of arrays t, e,
    n, u, ve, vn, vu at GT_HZ, report dict).
    """
    t_fix = np.asarray(t_fix, float)
    speed = np.nan_to_num(np.asarray(speed, float), nan=0.0)
    course = np.asarray(course, float)
    lat, lon = geo.enu_to_latlon(enu_fix[:, 0], enu_fix[:, 1], *origin)
    roads = fetch_roads(lat, lon, cache)
    seg, adj, _ = road_graph(roads, origin)
    states, joins = match(enu_fix, course, speed, np.diff(t_fix), seg, adj)
    path_s, path, s_fix = build_path(states, joins, seg)
    s_fused = np.minimum(along_track(t_fix, s_fix, speed), path_s[-1])

    t = np.arange(t_fix[0], t_fix[-1] + 1e-9, 1.0 / GT_HZ)
    s_t = PchipInterpolator(t_fix, s_fused)(t)
    e = np.interp(s_t, path_s, path[:, 0])
    n = np.interp(s_t, path_s, path[:, 1])
    ve, vn = np.gradient(e, t), np.gradient(n, t)
    if alt is not None:
        u_fix = gaussian_filter1d(np.asarray(alt, float), ALT_SMOOTH_S / float(np.median(np.diff(t_fix))), mode="nearest")
        u = np.interp(t, t_fix, u_fix)
        vu = np.gradient(u, t)
    else:
        u = vu = np.full(len(t), np.nan)

    on_road = np.column_stack([np.interp(s_fused, path_s, path[:, 0]), np.interp(s_fused, path_s, path[:, 1])])
    resid = enu_fix - on_road
    ways = [int(seg["way"][k]) for k, _, _ in states]
    report = {
        "osm_ways_in_box": sum(1 for w in roads["elements"] if w.get("type") == "way"),
        "osm_bbox_s_w_n_e": roads.get("bbox_s_w_n_e"),
        "matched_ways": len(set(ways)),
        "off_network_jumps": sum(1 for j in joins if j == JUMP),
        "path_length_m": float(path_s[-1]),
        "doppler_distance_m": float(np.sum(0.5 * (speed[:-1] + speed[1:]) * np.diff(t_fix))),
        "gps_vs_truth_rmse_h_m": float(np.sqrt(np.mean(np.sum(resid ** 2, axis=1)))),
        "gps_vs_truth_max_h_m": float(np.linalg.norm(resid, axis=1).max()),
        "fix_to_road_rmse_m": float(np.sqrt(np.mean([np.sum((p - _point(seg, k, s)) ** 2)
                                                     for p, (k, s, _) in zip(enu_fix, states)]))),
        "along_track_correction_rms_m": float(np.sqrt(np.mean((s_fused - s_fix) ** 2))),
    }
    return {"t": t, "e": e, "n": n, "u": u, "ve": ve, "vn": vn, "vu": vu}, report
