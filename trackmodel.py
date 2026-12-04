"""trackmodel - 3D circuits from tif1 telemetry, with the city around them and a lap replay.

    import tif1, trackmodel
    session = tif1.get_session(2024, "Monaco Grand Prix", "Qualifying")
    model = trackmodel.build(session)                     # prints a quality report
    folder = model.save("tracks/2024_monaco-grand-prix")
    trackmodel.show(model)                                # the circuit
    trackmodel.replay(folder, session, "LEC", "PIA")      # two cars driving their laps

    trackmodel.build_event(2024, "Italian Grand Prix")    # any other event, built once

Where each part comes from:
  * road and elevation: the cars' own position data. The fastest laps of the
    quickest drivers are averaged into one centre line.
  * pit lane: traced from the cars' slow running beside the main straight,
    when the data includes it.
  * buildings, water, streets, parks: OpenStreetMap, downloaded once per
    circuit (needs internet) and cached. The telemetry is fitted onto the
    map's roads to put everything in the right place.
  * walls, fences, run-off, gravel, grandstands, grid and start gantry: placed
    by rule, since no data says where they are. On street circuits the walls
    sit at the kerb and there is no run-off.

Each build writes track.glb (the 3D model: three.js, Blender, ...), track.json
(centre line, corners, build checks) and track.html (a viewer you can
double-click). The viewer loads three.js from a CDN in the browser, so it
needs an internet connection but no notebook extension.

Map data © OpenStreetMap contributors, available under the Open Database
License (https://www.openstreetmap.org/copyright).
"""
import base64
import html
import io
import json
import re
import struct
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.path import Path as MplPath
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import distance_transform_edt, minimum_filter1d, uniform_filter1d
from scipy.signal import fftconvolve, savgol_filter
from scipy.spatial import ConvexHull, cKDTree

__version__ = "0.8.2"
__all__ = ["build", "build_event", "show", "replay", "TrackModel"]

WIDTH = 13.0        # road width in metres (F1 circuits are 12-15 m)
PIT_WIDTH = 11.0    # pit lane width in metres
STEP = 2.0          # spacing of the centre line in metres
UP = np.array([0.0, 0.0, 1.0])

COLOURS = {         # sRGB; converted to linear when written, as glTF requires
    "asphalt": "#3d4148", "pit": "#4a4e55", "line": "#eef0f2", "kerb_red": "#c4122f",
    "kerb_white": "#f2f2f2", "check_dark": "#16181b", "check_light": "#f2f2f2",
    "skirt": "#2b2e33", "grass": "#4c7a33", "grass_high": "#6d8f45", "urban": "#bdb6a8",
    "park": "#5c8a3c", "sand": "#d8c9a0", "seabed": "#3e5a5e", "water": "#2a6f9f",
    "runoff": "#5f646b", "gravel": "#c9b38a", "wall": "#c4c9cf", "wall_top": "#eceef0",
    "fence": "#2c3136", "garage": "#d4d7db", "door": "#1b1e22", "roof": "#9aa1a8",
    "riser": "#8e959d", "stand_roof": "#e4e7ea", "gantry": "#2a2e33", "light": "#d31f1f",
    "street": "#6e7279", "pier": "#cdc7bb",
}
SEATS = ["#1f4e9c", "#b3202a", "#2e7d32", "#5b3f99"]
FACADES = ["#efe6d2", "#eedcb6", "#ebc3a5", "#f3e5bd", "#f3f1ec", "#ddd6cb", "#e9d7b9", "#e4c7b0"]
ROOF_FLAT = ["#b9b5ad", "#aaa69f", "#c4c0b8"]
ROOF_TILES = ["#b8643c", "#a8573a", "#c3744c", "#b06a45"]
NAMED = {"white": "#f2f0ea", "beige": "#e6d8b8", "cream": "#efe6cf", "yellow": "#efd88e",
         "brown": "#9a6b4b", "red": "#b5533c", "grey": "#b9bcbf", "gray": "#b9bcbf",
         "orange": "#e0a060", "pink": "#e8b9a8", "blue": "#8fa8c4", "green": "#8fae8a",
         "black": "#3a3c3f", "tan": "#d2b48c", "ochre": "#d9a95b", "terracotta": "#b8643c",
         "silver": "#c7ccd1", "darkgrey": "#7d8186", "lightgrey": "#d3d5d7", "maroon": "#7a3a32"}
SHOP_KINDS = {"apartments", "residential", "commercial", "retail", "yes", "hotel", "mixed_use"}


def _colour(tag, fallback):
    """An OSM colour tag (name or hex) as #rrggbb, or the fallback."""
    t = str(tag or "").strip().lower().replace(" ", "").replace("_", "")
    if re.fullmatch(r"#?[0-9a-f]{6}", t):
        return "#" + t.lstrip("#")
    if re.fullmatch(r"#[0-9a-f]{3}", t):
        return "#" + "".join(ch * 2 for ch in t[1:])
    return NAMED.get(t, fallback)

# Rough circuit centres (lat, lon), matched against the event name. They only
# need to be within ~1.5 km: the fit to the map's roads finds the exact spot.
LOCATIONS = {
    "monaco": (43.7347, 7.4206), "united states": (30.1328, -97.6411),
    "miami": (25.9581, -80.2389), "las vegas": (36.1147, -115.1728),
    "mexico": (19.4042, -99.0907), "são paulo": (-23.7036, -46.6997),
    "sao paulo": (-23.7036, -46.6997), "brazil": (-23.7036, -46.6997),
    "canad": (45.5005, -73.5228), "british": (52.0786, -1.0169),
    "70th anniversary": (52.0786, -1.0169), "italian": (45.6156, 9.2811),
    "emilia": (44.3439, 11.7167), "belgian": (50.4372, 5.9714),
    "dutch": (52.3888, 4.5409), "austrian": (47.2197, 14.7647),
    "styrian": (47.2197, 14.7647), "hungarian": (47.5789, 19.2486),
    "spanish": (41.5700, 2.2611), "japanese": (34.8431, 136.5407),
    "chinese": (31.3389, 121.2197), "singapore": (1.2914, 103.8640),
    "azerbaijan": (40.3725, 49.8533), "saudi": (21.6319, 39.1044),
    "bahrain": (26.0325, 50.5106), "sakhir": (26.0325, 50.5106),
    "australian": (-37.8497, 144.9680), "qatar": (25.4900, 51.4542),
    "abu dhabi": (24.4672, 54.6031), "french": (43.2506, 5.7917),
    "portuguese": (37.2270, -8.6267), "turkish": (40.9517, 29.4050),
    "russian": (43.4057, 39.9578), "eifel": (50.3356, 6.9475),
    "tuscan": (43.9975, 11.3719), "german": (49.3278, 8.5656),
}


def _linear(hexcol):
    c = np.array([int(hexcol[i:i + 2], 16) for i in (1, 3, 5)]) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _slug(text):
    return re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")


# =================================================================== data

def _num(tel, col):
    return pd.to_numeric(tel[col], errors="coerce").to_numpy(float)


def _best_codes(session, n):
    laps = session.laps
    table = pd.DataFrame({"Driver": np.asarray(laps["Driver"]),
                          "LapTime": np.asarray(laps["LapTime"])})
    best = table[table["LapTime"].notna()].groupby("Driver")["LapTime"].min().sort_values()
    return list(best.index[:n])


def _session_title(session):
    info = _session_meta(session)
    return " · ".join(str(info[k]) for k in ("Year", "EventName") if info.get(k))


def _pick_lap(session, code):
    """A driver's fastest lap, with a plain message when the session has none for them."""
    laps = session.laps
    try:
        mine = laps.pick_drivers(code)
    except Exception:
        mine = laps.iloc[0:0]
    title = _session_title(session) or "this session"
    if mine is None or len(mine) == 0:
        have = sorted({str(c) for c in np.asarray(laps["Driver"]) if pd.notna(c)})
        raise ValueError(f"{code} has no laps in {title}. Drivers in this session: {', '.join(have)}")
    lap = mine.pick_fastest()
    if lap is None:                             # no lap marked as a personal best (e.g. all deleted)
        try:
            lap = mine.pick_fastest(only_by_time=True)
        except Exception:
            lap = None
        if lap is None:
            raise ValueError(f"{code} has {len(mine)} laps in {title} but none with a lap time")
        print(f"note: none of {code}'s laps counts as a personal best (deleted?), "
              f"so the quickest timed one is used")
    return lap


def _lap_lines(session, drivers, n_laps):
    """Distance and X/Y/Z of the fastest lap of each chosen driver."""
    laps = session.laps
    codes = list(drivers) if drivers else _best_codes(session, n_laps)
    out = []
    for code in codes:
        try:
            tel = laps.pick_drivers(code).pick_fastest().get_telemetry()
        except Exception:
            continue
        d, x, y = _num(tel, "Distance"), _num(tel, "X"), _num(tel, "Y")
        z = _num(tel, "Z") if "Z" in tel.columns else np.zeros_like(x)
        ok = np.isfinite(d) & np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
        d, x, y, z = d[ok], x[ok], y[ok], z[ok]
        keep = np.r_[True, d[1:] > np.maximum.accumulate(d)[:-1]]
        d, x, y, z = d[keep], x[keep], y[keep], z[keep]
        if len(d) > 100:
            out.append(dict(code=code, d=d - d[0], x=x, y=y, z=z,
                            has_z="Z" in tel.columns))
    if not out:
        raise ValueError("no lap in this session has usable position data")
    return out


def _centre_line(lines, step=STEP):
    """Average the laps into one closed, evenly spaced centre line in metres."""
    s = np.linspace(0.0, 1.0, 3000)
    stack = np.array([np.column_stack([np.interp(s, L["d"] / L["d"][-1], L[k])
                                       for k in ("x", "y", "z")]) for L in lines])
    # position units -> metres: scale so the path is as long as the reported distance
    raw = np.median([np.hypot(*np.diff(S[:, :2], axis=0).T).sum() for S in stack])
    reported = float(np.median([L["d"][-1] for L in lines]))
    scale = reported / raw
    stack *= scale
    mean = stack.mean(axis=0)
    spread = np.hypot(*(stack[:, :, :2] - mean[:, :2]).transpose(2, 0, 1)).mean(axis=1)

    gap = mean[-1] - mean[0]                       # the lap should end where it began
    mean -= s[:, None] * gap
    loop = np.vstack([mean[:-1], mean[:1]])
    cum = np.r_[0.0, np.cumsum(np.hypot(*np.diff(loop[:, :2], axis=0).T))]
    n = int(round(cum[-1] / step))
    u = np.linspace(0.0, cum[-1], n, endpoint=False)
    P = np.column_stack([np.interp(u, cum, loop[:, k]) for k in range(3)])
    P[:, 0] = savgol_filter(P[:, 0], 9, 3, mode="wrap")     # ~18 m: remove jitter
    P[:, 1] = savgol_filter(P[:, 1], 9, 3, mode="wrap")
    P[:, 2] = savgol_filter(P[:, 2], 61, 2, mode="wrap")    # ~120 m: elevation is noisier
    checks = dict(laps=[L["code"] for L in lines], scale=float(scale), reported=reported,
                  length=float(n * step), spread=float(spread.mean()),
                  closing=float(np.hypot(*gap[:2])),
                  has_z=any(L["has_z"] for L in lines))
    return P, checks


def _frame(P, step=STEP):
    """Unit tangent, left normal (both horizontal) and signed curvature (+ = left)."""
    T = np.roll(P, -1, axis=0) - np.roll(P, 1, axis=0)
    T[:, 2] = 0.0
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    N = np.column_stack([-T[:, 1], T[:, 0], np.zeros(len(P))])
    x, y = P[:, 0], P[:, 1]
    dx = (np.roll(x, -1) - np.roll(x, 1)) / (2 * step)
    dy = (np.roll(y, -1) - np.roll(y, 1)) / (2 * step)
    ddx = (np.roll(x, -1) - 2 * x + np.roll(x, 1)) / step ** 2
    ddy = (np.roll(y, -1) - 2 * y + np.roll(y, 1)) / step ** 2
    k = (dx * ddy - dy * ddx) / np.maximum((dx ** 2 + dy ** 2) ** 1.5, 1e-9)
    return T, N, savgol_filter(k, 15, 2, mode="wrap")


def _corners(session, length, reported):
    try:
        table = session.get_circuit_info().corners
    except Exception:
        return []
    out = []
    for _, r in table.iterrows():
        letter = r.get("Letter", "")
        letter = "" if letter is None or pd.isna(letter) else str(letter)
        d = float(r["Distance"]) * length / reported      # onto this centre line
        if 0 <= d < length:
            out.append((f"{int(r['Number'])}{letter}", d))
    return sorted(out, key=lambda c: c[1])


def _session_meta(session):
    info = {}
    try:
        info.update({k: v for k, v in dict(session.session_info or {}).items() if v})
    except Exception:
        pass
    try:
        info.setdefault("EventName", session.event["EventName"])
    except Exception:
        pass
    for key, attr in (("SessionName", "name"), ("Year", "year")):
        v = getattr(session, attr, None)
        if v and key not in info:
            info[key] = v
    return info


def _apexes(P, k, corners, step=STEP):
    """(apex index, inside side, |curvature|) per corner; inside +1 = left of travel."""
    n = len(P)
    if corners:
        centres = [int(round(d / step)) % n for _, d in corners]
    else:                                       # no corner list: use curvature peaks
        a = np.abs(k)
        centres = [i for i in range(n) if a[i] > 1 / 300
                   and a[i] == a[np.arange(i - 40, i + 41) % n].max()]
    out = []
    for c in centres:
        win = np.arange(c - 35, c + 36) % n     # look 70 m either side of the marker
        apex = int(win[np.argmax(np.abs(k[win]))])
        if abs(k[apex]) >= 1 / 600:             # a gentle kink is not a corner
            out.append((apex, 1 if k[apex] > 0 else -1, float(abs(k[apex]))))
    return out


def _kerb_runs(apexes):
    """(first index, last index, side) of each kerb: inside at the apex, outside on exit."""
    runs = []
    for apex, inside, _ in apexes:
        runs.append((apex - 20, apex + 20, inside))
        runs.append((apex + 5, apex + 55, -inside))
    return runs


# ============================================================== pit lane

def _telemetry_frames(session, codes):
    """Telemetry that should include pit-lane running, for a few drivers."""
    laps = session.laps
    for code in codes:
        mine = laps.pick_drivers(code)
        try:
            yield mine.get_telemetry()          # all of this driver's laps at once
            continue
        except Exception:
            pass
        for col in ("PitOutTime", "PitInTime"):
            if col not in getattr(mine, "columns", []):
                continue
            rows = mine[pd.notna(mine[col])]
            for i in range(min(len(rows), 3)):
                try:
                    yield rows.iloc[i].get_telemetry()
                except Exception:
                    break


def _pit_lane(session, P, N, scale, half, step=STEP):
    """Trace the pit lane as a sideways offset from the track near the line."""
    n = len(P)
    tree = cKDTree(P[:, :2])
    found, drivers = [], 0
    for tel in _telemetry_frames(session, _best_codes(session, 3)):
        try:
            x, y, v = _num(tel, "X") * scale, _num(tel, "Y") * scale, _num(tel, "Speed")
        except Exception:
            continue
        ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(v)
        q, v = np.column_stack([x[ok], y[ok]]), v[ok]
        if len(q) == 0:
            continue
        dist, idx = tree.query(q)
        off = ((q - P[idx, :2]) * N[idx, :2]).sum(1)
        s = np.where(idx > n // 2, idx - n, idx)            # index counted from the line
        keep = ((v > 20) & (v < 100) & (np.abs(off) > half + 4) & (dist < 120)
                & (np.abs(s) * step < 1500))
        if keep.sum() > 20:
            found.append((s[keep], off[keep]))
            drivers += 1
    if not found:
        return None, "no slow running beside the main straight in this data"
    s = np.concatenate([f[0] for f in found])
    off = np.concatenate([f[1] for f in found])
    side = 1.0 if np.median(off) > 0 else -1.0
    s, off = s[np.sign(off) == side], off[np.sign(off) == side]

    order = np.argsort(s)
    s, off = s[order], off[order]
    bins = np.arange(s.min(), s.max() + 1)
    lo, hi = np.searchsorted(s, bins - 1), np.searchsorted(s, bins + 2)   # 6 m windows
    med = np.array([np.median(off[a:b]) if b - a >= 3 else np.nan for a, b in zip(lo, hi)])
    have = np.flatnonzero(np.isfinite(med))
    if len(have) < 50:
        return None, "too little pit-lane running to trace it"
    groups = np.split(have, np.flatnonzero(np.diff(have) > 20) + 1)
    g = max(groups, key=len)
    seg_s, seg = bins[g[0]:g[-1] + 1], med[g[0]:g[-1] + 1]
    fin = np.isfinite(seg)
    seg = np.interp(np.arange(len(seg)), np.flatnonzero(fin), seg[fin])
    if len(seg) >= 15:
        seg = savgol_filter(seg, 15, 2)
    if len(seg) * step < 150:
        return None, "the pit-lane trace is too short"

    ramp, edge = 45, side * (half - 2.5)                     # ease into the track, 90 m
    ease = 0.5 - 0.5 * np.cos(np.pi * np.arange(1, ramp + 1) / ramp)
    pre = seg[0] + (edge - seg[0]) * ease[::-1]
    post = seg[-1] + (edge - seg[-1]) * ease
    S = np.concatenate([np.arange(seg_s[0] - ramp, seg_s[0]), seg_s,
                        np.arange(seg_s[-1] + 1, seg_s[-1] + 1 + ramp)]).astype(int)
    off = np.concatenate([pre, seg, post])
    return dict(s=S, off=off, side=side, drivers=drivers,
                length=float(len(S) * step)), None


def _pit_points(P, N, pit):
    i = pit["s"] % len(P)
    return P[i] + N[i] * pit["off"][:, None]


# ============================================================ map layer

R_EARTH = 6371008.8
OVERPASS = ["https://overpass-api.de/api/interpreter",
            "https://overpass.kumi.systems/api/interpreter"]
ROAD_TYPES = ("motorway|trunk|primary|secondary|tertiary|unclassified|residential|service|"
              "living_street|pedestrian|motorway_link|trunk_link|primary_link|"
              "secondary_link|tertiary_link|raceway")
STREET_WIDTH = {"motorway": 14, "trunk": 12, "primary": 10, "secondary": 9, "tertiary": 8,
                "unclassified": 6, "residential": 6, "living_street": 5, "pedestrian": 5,
                "service": 4}
DEFAULT_HEIGHT = {"house": 8, "detached": 8, "residential": 14, "apartments": 18,
                  "commercial": 16, "office": 22, "retail": 8, "industrial": 9,
                  "warehouse": 9, "garage": 3, "garages": 3, "roof": 4, "shed": 3,
                  "hotel": 24, "church": 15, "grandstand": 12, "yes": 11}


def _http(url, data=None, timeout=200):
    req = urllib.request.Request(url, data=data, headers={
        "User-Agent": f"trackmodel/{__version__} (personal motorsport analysis)"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8")


def _overpass(query):
    err = None
    for url in OVERPASS:
        try:
            return json.loads(_http(url, urllib.parse.urlencode({"data": query}).encode()))
        except Exception as e:                  # try the next server
            err = e
    raise RuntimeError(f"OpenStreetMap download failed ({err})")


def _guess_location(info, session):
    name = str(info.get("EventName", "")).lower()
    for key, ll in LOCATIONS.items():
        if key in name:
            return ll, f"known location for '{key}'"
    query = name
    try:
        ev = session.event
        parts = [str(ev[k]) for k in ("Location", "Country") if k in ev and pd.notna(ev[k])]
        query = ", ".join(parts) or name
    except Exception:
        pass
    url = "https://nominatim.openstreetmap.org/search?" + urllib.parse.urlencode(
        {"q": query, "format": "json", "limit": 1})
    res = json.loads(_http(url, timeout=60))
    if not res:
        raise RuntimeError(f"could not find '{query}' on the map")
    return (float(res[0]["lat"]), float(res[0]["lon"])), f"looked up '{query}'"


def _enu(ll, lat0, lon0):
    """lat/lon (m, 2) -> east/north metres around (lat0, lon0)."""
    ll = np.asarray(ll, float)
    return np.column_stack([np.radians(ll[:, 1] - lon0) * R_EARTH * np.cos(np.radians(lat0)),
                            np.radians(ll[:, 0] - lat0) * R_EARTH])


def _latlon(en, lat0, lon0):
    en = np.asarray(en, float)
    return np.column_stack([lat0 + np.degrees(en[:, 1] / R_EARTH),
                            lon0 + np.degrees(en[:, 0] / (R_EARTH * np.cos(np.radians(lat0))))])


def _geom(g):
    return np.array([[p["lat"], p["lon"]] for p in g if p])


def _elements(data, test):
    """(tags, role, lat/lon array, relation id) of ways and relation members matching test."""
    for el in data.get("elements", []):
        tags = el.get("tags", {})
        if not test(tags):
            continue
        if el.get("type") == "way" and el.get("geometry"):
            yield tags, "way", _geom(el["geometry"]), None
        elif el.get("type") == "relation":
            for m in el.get("members", []):
                if m.get("type") == "way" and m.get("geometry"):
                    yield tags, m.get("role") or "outer", _geom(m["geometry"]), el.get("id")


def _rings(pieces):
    """Join way pieces (lists of points) into closed rings by matching end points."""
    pieces = [list(map(tuple, p)) for p in pieces if len(p) >= 2]
    rings = []
    while pieces:
        ring = pieces.pop()
        grown = True
        while ring[0] != ring[-1] and grown:
            grown = False
            for i, p in enumerate(pieces):
                if p[0] == ring[-1]:
                    ring += p[1:]
                elif p[-1] == ring[-1]:
                    ring += p[::-1][1:]
                elif p[-1] == ring[0]:
                    ring = p[:-1] + ring
                elif p[0] == ring[0]:
                    ring = p[::-1][:-1] + ring
                else:
                    continue
                pieces.pop(i)
                grown = True
                break
        if len(ring) >= 4 and ring[0] == ring[-1]:
            rings.append(np.array(ring))
    return rings


def _areas(data, test):
    """(tags, element id, outer ring, [inner rings]) from closed ways and multipolygons."""
    out = []
    for el in data.get("elements", []):
        tags = el.get("tags", {})
        if not test(tags):
            continue
        if el.get("type") == "way" and el.get("geometry"):
            ring = _geom(el["geometry"])
            if len(ring) >= 4 and np.allclose(ring[0], ring[-1]):
                out.append((tags, el.get("id", 0), ring, []))
        elif el.get("type") == "relation":
            parts = {"outer": [], "inner": []}
            for m in el.get("members", []):
                if m.get("type") == "way" and m.get("geometry"):
                    parts["inner" if m.get("role") == "inner" else "outer"].append(_geom(m["geometry"]))
            inners = _rings(parts["inner"])
            for outer in _rings(parts["outer"]):
                out.append((tags, el.get("id", 0), outer, inners))
    return out


def _densify(xy, step):
    xy = np.asarray(xy, float)
    if len(xy) < 2:
        return xy[:1]
    seg = np.hypot(*np.diff(xy, axis=0).T)
    cum = np.r_[0.0, np.cumsum(seg)]
    if cum[-1] == 0:
        return xy[:1]
    u = np.arange(0.0, cum[-1] + 1e-9, step)
    return np.column_stack([np.interp(u, cum, xy[:, 0]), np.interp(u, cum, xy[:, 1])])


def _umeyama(src, dst):
    """Rotation, uniform scale (kept within 3% of 1) and shift taking src onto dst."""
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    U, S, Vt = np.linalg.svd(b.T @ a / len(a))
    D = np.diag([1.0, 1.0 if np.linalg.det(U @ Vt) >= 0 else -1.0])
    R = U @ D @ Vt
    s = float(np.clip(np.trace(np.diag(S) @ D) / (a ** 2).sum(1).mean(), 0.97, 1.03))
    return s, R, md - s * R @ ms


def _rot(th):
    return np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])


def _fit(track, target, res=10.0, cap=40.0):
    """Find where the track sits on the map.

    Every rotation (3° steps) and mirror is tried; for each, the best shift on a
    10 m grid comes from correlating the track's outline with a distance map of
    the roads. The best few are refined point by point (ICP).
    """
    tree = cKDTree(target)
    lo = target.min(0) - 300
    hi = target.max(0) + 300
    shape = (int((hi[1] - lo[1]) / res) + 1, int((hi[0] - lo[0]) / res) + 1)
    free = np.ones(shape, bool)
    ij = np.round((target - lo) / res).astype(int)
    free[ij[:, 1], ij[:, 0]] = False
    D = np.minimum(distance_transform_edt(free) * res, cap)      # metres to the nearest road
    c = track.mean(0)
    Q = track[::2] - c
    starts = []
    for mirror in (False, True):
        base = Q * ([-1.0, 1.0] if mirror else [1.0, 1.0])
        for th in np.radians(np.arange(0, 360, 3)):
            pts = base @ _rot(th).T
            pmin = pts.min(0)
            k = np.round((pts - pmin) / res).astype(int)
            K = np.zeros((k[:, 1].max() + 1, k[:, 0].max() + 1))
            np.add.at(K, (k[:, 1], k[:, 0]), 1.0)
            if K.shape[0] >= shape[0] or K.shape[1] >= shape[1]:
                continue
            S = fftconvolve(D, K[::-1, ::-1], mode="valid")       # mean distance at each shift
            j = np.unravel_index(int(np.argmin(S)), S.shape)
            starts.append((float(S[j]) / len(pts), mirror, th,
                           lo + np.array([j[1], j[0]]) * res - pmin))
    if not starts:
        raise RuntimeError("the map area is smaller than the track")
    starts.sort(key=lambda r: r[0])
    full = track - c
    best = None
    for _, mirror, th, shift in starts[:8]:
        flip = np.array([-1.0 if mirror else 1.0, 1.0])
        src = full * flip
        s, R, t = 1.0, _rot(th), shift.astype(float)
        for it in range(80):
            d, j = tree.query(s * src @ R.T + t)
            m = d < (30 if it < 10 else 15 if it < 25 else 8 if it < 45 else 4)
            if m.sum() < 30:
                break
            s, R, t = _umeyama(src[m], target[j[m]])
        d = tree.query(s * src @ R.T + t)[0]
        score = float(np.mean(np.minimum(d, 30)))
        if best is None or score < best["score"]:
            best = dict(score=score, gap=float(np.median(d)), s=s, R=R, t=t, flip=flip,
                        c=c, mirror=mirror, angle=float(np.degrees(np.arctan2(R[1, 0], R[0, 0]))))
    return best


def _to_track(en, fit):
    """Map east/north metres -> the telemetry's own frame (metres)."""
    return ((np.asarray(en) - fit["t"]) @ fit["R"] / fit["s"]) * fit["flip"] + fit["c"]


def _from_track(xy, fit):
    return fit["s"] * ((np.asarray(xy) - fit["c"]) * fit["flip"]) @ fit["R"].T + fit["t"]


def _height(tags):
    for key in ("height", "est_height"):
        v = tags.get(key)
        if v:
            try:
                return float(str(v).split()[0].replace(",", "."))
            except ValueError:
                pass
    lv = tags.get("building:levels")
    if lv:
        try:
            return float(str(lv).split(";")[0]) * 3.2 + 1.5
        except ValueError:
            pass
    return float(DEFAULT_HEIGHT.get(tags.get("building"), 11))


def _min_height(tags):
    for key, k in (("min_height", 1.0), ("building:min_level", 3.2)):
        v = tags.get(key)
        if v:
            try:
                return float(str(v).split()[0]) * k
            except ValueError:
                pass
    return 0.0


def _poly_area(xy):
    return 0.5 * float(np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - np.roll(xy[:, 0], -1) * xy[:, 1]))


def _city(P, info, session, half, location=None, cache_dir="tracks/_osm"):
    """Buildings, water, streets and parks from OpenStreetMap, in the track's own frame."""
    (lat0, lon0), how = (tuple(location), "location given") if location \
        else _guess_location(info, session)
    cache = Path(cache_dir) / f"{_slug(info.get('EventName', 'circuit'))}_{lat0:.3f}_{lon0:.3f}.json"
    store = json.loads(cache.read_text()) if cache.exists() else {}
    span = float((P[:, :2].max(0) - P[:, :2].min(0)).max())

    def keep(store):
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(store))

    if "roads" not in store:
        radius = span / 2 + 2000
        store["roads"] = _overpass(f'[out:json][timeout:180];way["highway"~"^({ROAD_TYPES})$"]'
                                   f'(around:{radius:.0f},{lat0:.6f},{lon0:.6f});out geom;')
        keep(store)

    roads = [(t, _enu(ll, lat0, lon0)) for t, _, ll, _ in
             _elements(store["roads"], lambda t: "highway" in t) if len(ll) >= 2]
    if not roads:
        raise RuntimeError("no roads found near the circuit")
    race = [xy for t, xy in roads if t.get("highway") == "raceway"]
    race_len = sum(float(np.hypot(*np.diff(xy, axis=0).T).sum()) for xy in race)
    use = race if race_len > 1.2 * span else [xy for _, xy in roads]
    key = f"{len(P)}_{P[:, 0].mean():.1f}_{P[:, 1].mean():.1f}_{len(use)}"
    if store.get("fit_key") == key:                       # same track, same roads: reuse
        fit = {k: np.asarray(v) if isinstance(v, list) else v for k, v in store["fit"].items()}
    else:
        fit = _fit(P[:, :2], np.vstack([_densify(xy, 4.0) for xy in use]))
        store["fit_key"] = key
        store["fit"] = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in fit.items()}
        keep(store)
    fit["source"] = "the raceway" if use is race else "the streets"
    fit["how"] = how
    if fit["gap"] > 15:
        raise RuntimeError(f"the track does not line up with the map's roads "
                           f"(typical gap {fit['gap']:.0f} m)")

    # the area around the track, in lat/lon
    lo, hi = P[:, :2].min(0) - 450, P[:, :2].max(0) + 450
    box_ = np.array([[lo[0], lo[1]], [lo[0], hi[1]], [hi[0], lo[1]], [hi[0], hi[1]]])
    ll = _latlon(_from_track(box_, fit), lat0, lon0)
    bbox = f"{ll[:, 0].min():.5f},{ll[:, 1].min():.5f},{ll[:, 0].max():.5f},{ll[:, 1].max():.5f}"
    if store.get("bbox") != bbox or "map" not in store:
        store["map"] = _overpass(
            "[out:json][timeout:240];("
            f'way["building"]({bbox});relation["building"]({bbox});'
            f'way["natural"~"^(water|coastline|wood|scrub|grassland|beach|sand)$"]({bbox});'
            f'relation["natural"~"^(water|wood)$"]({bbox});'
            f'way["waterway"="riverbank"]({bbox});'
            f'way["landuse"~"^(basin|reservoir|grass|meadow|forest|recreation_ground|village_green)$"]({bbox});'
            f'way["leisure"~"^(park|garden|pitch|golf_course)$"]({bbox});'
            f'way["man_made"~"^(pier|breakwater|groyne)$"]({bbox});'
            ");out geom;")
        store["bbox"] = bbox
        keep(store)
    data = store["map"]

    ours = lambda ll_: _to_track(_enu(ll_, lat0, lon0), fit)
    track_tree = cKDTree(P[:, :2])

    buildings = []
    for tags, eid, outer, _ in _areas(data, lambda t: "building" in t):
        xy = ours(outer)[:-1]
        if len(xy) < 3 or abs(_poly_area(xy)) < 25 or track_tree.query(xy)[0].min() > 450:
            continue
        buildings.append(dict(xy=xy, height=_height(tags), min_height=_min_height(tags),
                              mapped=bool(tags.get("height") or tags.get("building:levels")),
                              id=int(eid), kind=tags.get("building"),
                              colour=_colour(tags.get("building:colour"), FACADES[int(eid) % len(FACADES)]),
                              roof_colour=_colour(tags.get("roof:colour"), None),
                              roof_shape=tags.get("roof:shape")))

    polys = lambda test: [(ours(o), [ours(i) for i in inn]) for _, _, o, inn in _areas(data, test)]
    water = polys(lambda t: t.get("natural") == "water" or t.get("waterway") == "riverbank"
                  or t.get("landuse") in ("basin", "reservoir"))
    green = polys(lambda t: t.get("leisure") in ("park", "garden", "pitch", "golf_course")
                  or t.get("landuse") in ("grass", "meadow", "forest", "recreation_ground",
                                          "village_green")
                  or t.get("natural") in ("wood", "scrub", "grassland"))
    sand = polys(lambda t: t.get("natural") in ("beach", "sand"))
    coast = [ours(l_) for t, _, l_, rid in _elements(data, lambda t: t.get("natural") == "coastline")
             if rid is None and len(l_) >= 2]
    piers_area, piers_line = [], []
    for t, _, l_, rid in _elements(data, lambda t: t.get("man_made") in ("pier", "breakwater", "groyne")):
        xy = ours(l_)
        if len(xy) >= 4 and np.allclose(xy[0], xy[-1]) and abs(_poly_area(xy[:-1])) > 20:
            piers_area.append(xy[:-1])
        elif len(xy) >= 2:
            piers_line.append(xy)
    streets = [(_to_track(en, fit), STREET_WIDTH[t["highway"]]) for t, en in roads
               if t.get("highway") in STREET_WIDTH]

    # which side of the coastline is land: the track has to be on land
    land_left = True
    if coast:
        land_left = bool(_sea_side(coast, P[:, :2], True).mean() < 0.5)

    # obstacles for walls, run-off and stands: building outlines and the shore near the track
    outlines = [_densify(np.vstack([b["xy"], b["xy"][:1]]), 3.0) for b in buildings]
    shore = [_densify(c, 3.0) for c in coast] + [_densify(o, 3.0) for o, _ in water]
    obstacles = np.vstack(outlines + shore) if outlines + shore else np.zeros((0, 2))
    if len(obstacles):
        obstacles = obstacles[track_tree.query(obstacles)[0] < 80]
    # a street circuit has buildings within 20 m of the road edge for much of the lap
    urban = 0.0
    if outlines:
        urban = float((cKDTree(np.vstack(outlines)).query(P[:, :2])[0] < half + 20).mean())

    return dict(buildings=buildings, water=water, green=green, sand=sand, coast=coast,
                land_left=land_left, piers_area=piers_area, piers_line=piers_line,
                streets=streets, obstacles=obstacles, urban=urban,
                street_circuit=urban > 0.35, fit=fit, lat0=lat0, lon0=lon0,
                cache=str(cache)), None


def _sea_side(coasts, pts, land_left):
    """True where pts are on the water side of the nearest coastline."""
    dense, dirs = [], []
    for c in coasts:
        d = _densify(c, 3.0)
        if len(d) < 2:
            continue
        dense.append(d)
        g = np.gradient(d, axis=0)
        dirs.append(g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9))
    if not dense:
        return np.zeros(len(pts), bool)
    D, V = np.vstack(dense), np.vstack(dirs)
    _, j = cKDTree(D).query(pts)
    rel = pts - D[j]
    left = V[j, 0] * rel[:, 1] - V[j, 1] * rel[:, 0] > 0
    return ~left if land_left else left


def _inside(polys, pts):
    """True for pts inside any (outer, inners) polygon."""
    mask = np.zeros(len(pts), bool)
    for outer, inners in polys:
        lo, hi = outer.min(0), outer.max(0)
        cand = np.flatnonzero((pts[:, 0] >= lo[0]) & (pts[:, 0] <= hi[0])
                              & (pts[:, 1] >= lo[1]) & (pts[:, 1] <= hi[1]))
        if len(cand) == 0:
            continue
        inside = MplPath(outer).contains_points(pts[cand])
        for inner in inners:
            inside &= ~MplPath(inner).contains_points(pts[cand])
        mask[cand[inside]] = True
    return mask


# ================================================================ meshes
# Builders return (positions, colours, triangles) in track coordinates:
# x, y horizontal (the telemetry's own frame), z up, metres.

def _strip(A, B, colour, closed=True):
    """Quads between two matching edge lines."""
    n = len(A)
    i = np.arange(n if closed else n - 1)
    j = (i + 1) % n
    tris = np.vstack([np.column_stack([i, j, n + i]), np.column_stack([j, n + j, n + i])])
    cols = np.repeat(np.atleast_2d(colour), 2 * n, axis=0) if np.ndim(colour) == 1 \
        else np.vstack([colour, colour])
    return np.vstack([A, B]), cols, tris


def _quads(corners, colours):
    """Separate quads (4 corners each, (m, 4, 3)) with one colour each (m, 3)."""
    corners = np.asarray(corners, float)
    m = len(corners)
    pos = corners.reshape(-1, 3)
    base = np.arange(m)[:, None] * 4
    tris = np.vstack([base + [0, 1, 2], base + [0, 2, 3]])
    colours = np.atleast_2d(colours)
    if len(colours) == 1:
        colours = np.repeat(colours, m, axis=0)
    return pos, np.repeat(colours, 4, axis=0), tris


def _merge(parts):
    parts = [p for p in parts if p is not None and len(p[0])]
    if not parts:
        return None
    pos, col, tris, off = [], [], [], 0
    for p, c, t in parts:
        pos.append(p); col.append(c); tris.append(t + off)
        off += len(p)
    return np.vstack(pos), np.vstack(col), np.vstack(tris)


def _runs(mask, closed=True):
    """Index arrays of the True runs of mask; with closed=True a run may wrap the end."""
    n = len(mask)
    if mask.all():
        return [np.arange(n)]
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return []
    groups = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
    if closed and mask[0] and mask[-1] and len(groups) > 1:
        groups[0] = np.concatenate([groups.pop(), groups[0]])
    return groups


def _box(c, ax, ay, size, colour):
    """Box centred at c, length along ax, width along ay, height up."""
    hx, hy, hz = np.asarray(size, float) / 2
    v = lambda sx, sy, sz: c + ax * sx * hx + ay * sy * hy + UP * sz * hz
    faces = [[(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1)],
             [(-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)],
             [(-1, -1, -1), (1, -1, -1), (1, -1, 1), (-1, -1, 1)],
             [(-1, 1, -1), (1, 1, -1), (1, 1, 1), (-1, 1, 1)],
             [(-1, -1, -1), (-1, 1, -1), (-1, 1, 1), (-1, -1, 1)],
             [(1, -1, -1), (1, 1, -1), (1, 1, 1), (1, -1, 1)]]
    return _quads(np.array([[v(*p) for p in f] for f in faces]), colour)


def _triangulate(poly):
    """Triangles (k, 3) of a simple polygon (m, 2): fan if convex, ear clipping otherwise."""
    pts = np.asarray(poly, float)
    n = len(pts)
    if n < 3:
        return np.zeros((0, 3), int)
    order = list(range(n)) if _poly_area(pts) > 0 else list(range(n))[::-1]
    p = pts[order]
    e1, e2 = np.roll(p, -1, 0) - p, np.roll(p, -2, 0) - np.roll(p, -1, 0)
    if (e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0] >= -1e-9).all():       # convex: fan
        return np.array([[order[0], order[i], order[i + 1]] for i in range(1, n - 1)])
    cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    idx, tris = order[:], []
    for _ in range(4 * n):
        if len(idx) <= 3:
            break
        m = len(idx)
        for k in range(m):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % m]
            a, b, c = pts[i0], pts[i1], pts[i2]
            if cross(a, b, c) <= 1e-12:
                continue
            if any(cross(a, b, pts[j]) >= 0 and cross(b, c, pts[j]) >= 0 and cross(c, a, pts[j]) >= 0
                   for j in idx if j not in (i0, i1, i2)):
                continue
            tris.append((i0, i1, i2))
            idx.pop(k)
            break
        else:
            break                                # not a simple polygon: fan the rest
    if len(idx) >= 3:
        tris += [(idx[0], idx[i], idx[i + 1]) for i in range(1, len(idx) - 1)]
    return np.array(tris, int).reshape(-1, 3)


def _prism(xy, z0, z1, wall, roof):
    """Vertical walls and a flat roof over a footprint."""
    m = len(xy)
    a = np.column_stack([xy, np.full(m, z0)])
    b = np.column_stack([xy, np.full(m, z1)])
    j = (np.arange(m) + 1) % m
    walls = _quads(np.stack([a, a[j], b[j], b], axis=1), wall)
    top = (b, np.repeat(np.atleast_2d(roof), m, 0), _triangulate(xy))
    return _merge([walls, top])


def _wall(line, lat, colour, top_colour, height=1.1, thick=0.5, closed=False, bottom=-0.6):
    """A barrier along line (m, 3); lat is the sideways unit vector at each point."""
    a, b = line - lat * thick / 2, line + lat * thick / 2
    return _merge([_strip(a + UP * bottom, a + UP * height, colour, closed),
                   _strip(b + UP * bottom, b + UP * height, colour, closed),
                   _strip(a + UP * height, b + UP * height, top_colour, closed)])


def _clear(P, N, side, o, half, track, others=(), tries=8):
    """Pull an offset line in wherever another stretch of track, the pit lane or a
    mapped obstacle (building, shore) is closer than the line itself."""
    o = np.asarray(o, float).copy()
    for _ in range(tries):
        pts = P[:, :2] + side * N[:, :2] * (half + o)[:, None]
        bad = track.query(pts)[0] < half + o - 0.75
        for tree, gap in others:
            if tree is not None:
                bad |= tree.query(pts)[0] < gap
        if not bad.any():
            break
        o[bad] = np.maximum(0.6, o[bad] * 0.7)
    return uniform_filter1d(minimum_filter1d(o, 9, mode="wrap"), 9, mode="wrap")


def _ground(P, cells=150):
    """Height field around the circuit following the track's elevation, just below the road."""
    lo, hi = P[:, :2].min(axis=0), P[:, :2].max(axis=0)
    span = float((hi - lo).max())
    pad = max(300.0, 0.18 * span)
    h = max(4.0, (span + 2 * pad) / cells)
    xs = np.arange(lo[0] - pad, hi[0] + pad + h, h)
    ys = np.arange(lo[1] - pad, hi[1] + pad + h, h)
    GX, GY = np.meshgrid(xs, ys)
    G = np.column_stack([GX.ravel(), GY.ravel()])
    dist, idx = cKDTree(P[:, :2]).query(G, k=4)
    w = 1.0 / np.maximum(dist, 1.0) ** 2
    z_near = (P[idx, 2] * w).sum(1) / w.sum(1)
    S = P[::10]
    z_far = np.empty(len(G))
    for a in range(0, len(G), 4000):                       # in chunks to bound memory
        dd = np.hypot(G[a:a + 4000, None, 0] - S[None, :, 0], G[a:a + 4000, None, 1] - S[None, :, 1])
        ww = 1.0 / np.maximum(dd, 1.0) ** 2.5              # smooth between stretches of road
        z_far[a:a + 4000] = (ww * S[:, 2]).sum(1) / ww.sum(1)
    blend = np.clip((dist[:, 0] - 15.0) / 60.0, 0.0, 1.0)
    z = (1 - blend) * z_near + blend * z_far - 0.5
    return dict(xs=xs, ys=ys, shape=GX.shape, G=G, z=z, dist=dist[:, 0])


def _heights(ground, xy):
    """Ground height at points xy (bilinear), before any water is cut out."""
    f = RegularGridInterpolator((ground["ys"], ground["xs"]), ground["z"].reshape(ground["shape"]),
                                bounds_error=False, fill_value=None)
    return f(np.column_stack([xy[:, 1], xy[:, 0]]))


def _grid_mesh(ground, z, cols):
    ny, nx = ground["shape"]
    r = (np.arange(ny - 1)[:, None] * nx + np.arange(nx - 1)[None, :]).ravel()
    tris = np.vstack([np.column_stack([r, r + 1, r + nx]),
                      np.column_stack([r + 1, r + nx + 1, r + nx])])
    return np.column_stack([ground["G"], z]), cols, tris


def _stand(P, N, idx, side, start, seat, C):
    """A covered, stepped grandstand along idx, facing the track."""
    L = side * N[idx]
    B = P[idx] + L * start
    at = lambda a, h: B + L * a + UP * h
    tiers, tread, rise, low = 8, 3.0, 1.4, -0.5
    segs = [((0, low), (0, 1.0), C["riser"])]
    for t in range(tiers):
        h = 1.0 + rise * t
        segs.append(((tread * t, h), (tread * t + tread, h), seat))
        if t < tiers - 1:
            segs.append(((tread * t + tread, h), (tread * t + tread, h + rise), C["riser"]))
    back = tread * tiers
    segs += [((back, 1.0 + rise * (tiers - 1)), (back, 16.0), C["riser"]),
             ((back + 1, low), (back + 1, 16.5), C["riser"]),
             ((5.0, 16.0), (back + 1, 16.0), C["stand_roof"]),
             ((5.0, 16.5), (back + 1, 16.5), C["stand_roof"]),
             ((5.0, 16.0), (5.0, 16.5), C["stand_roof"])]
    parts = [_strip(at(*p), at(*q), col, closed=False) for p, q, col in segs]
    caps = []
    for k in (0, -1):                                   # close both ends
        o, lat = B[k], L[k]
        rect = lambda a0, a1, h0, h1: [o + lat * a0 + UP * h0, o + lat * a1 + UP * h0,
                                       o + lat * a1 + UP * h1, o + lat * a0 + UP * h1]
        caps += [rect(tread * t, tread * t + tread, low, 1.0 + rise * t) for t in range(tiers)]
        caps += [rect(back, back + 1, low, 16.5), rect(5.0, back + 1, 16.0, 16.5)]
    parts.append(_quads(np.array(caps), C["riser"]))
    return _merge(parts)


def _garages(line, lat, C, depth=14.0, height=9.0):
    """Pit building along line (m, 3), a door every 10 m; lat points away from the pit lane."""
    m = len(line)
    s = np.arange(m - 1)
    low, door_top = line + UP * -0.5, line + UP * 5.0
    door = np.where(((s % 5) != 4)[:, None], C["door"], C["garage"])
    front = _quads(np.stack([low[s], low[s + 1], door_top[s + 1], door_top[s]], axis=1), door)
    top, back = line + UP * height, line + lat * depth + UP * height
    back_low = line + lat * depth + UP * -0.5
    ends = [[low[k], back_low[k], back[k], top[k]] for k in (0, -1)]
    return _merge([front, _strip(door_top, top, C["garage"], False),
                   _strip(top, back, C["roof"], False), _strip(back, back_low, C["garage"], False),
                   _quads(np.array(ends), C["garage"])])


def _merge_uv(parts):
    """Like _merge, for parts that also carry texture coordinates."""
    parts = [p for p in parts if p is not None and len(p[0])]
    if not parts:
        return None
    pos, col, tris, uv, off = [], [], [], [], 0
    for p, c, t, u in parts:
        pos.append(p); col.append(c); tris.append(t + off); uv.append(u)
        off += len(p)
    return np.vstack(pos), np.vstack(col), np.vstack(tris), np.vstack(uv)


def _walls_uv(xy, z0, z1, colour, bay, floor):
    """Walls round a footprint, mapped so the texture repeats once per window bay and floor."""
    m = len(xy)
    j = (np.arange(m) + 1) % m
    a = np.column_stack([xy, np.full(m, z0)])
    b = np.column_stack([xy, np.full(m, z1)])
    bays = np.round(np.hypot(*(xy[j] - xy).T) / bay)
    floors = max(1.0, round((z1 - z0) / floor))
    u0 = np.where(bays < 1, 0.02, 0.0)                    # walls too short for a window: plain
    u1 = np.where(bays < 1, 0.02, bays)
    zero, top = np.zeros(m), np.full(m, -floors)          # v runs down the image as the wall rises
    uv = np.stack([np.c_[u0, zero], np.c_[u1, zero], np.c_[u1, top], np.c_[u0, top]], axis=1)
    pos, col, tris = _quads(np.stack([a, a[j], b[j], b], axis=1), colour)
    return pos, col, tris, uv.reshape(-1, 2)


def _hip_roof(xy, z, colour):
    """A tiled roof sloping up from every wall to a short ridge."""
    c = xy.mean(0)
    rise = float(np.clip(0.22 * np.sqrt(abs(_poly_area(xy))), 1.5, 4.0))
    inner = c + 0.3 * (xy - c)
    m = len(xy)
    j = (np.arange(m) + 1) % m
    A = np.column_stack([xy, np.full(m, z)])
    B = np.column_stack([inner, np.full(m, z + rise)])
    sides = _quads(np.stack([A, A[j], B[j], B], axis=1), colour)
    return _merge([sides, (B, np.repeat(np.atleast_2d(colour), m, 0), _triangulate(inner))])


def _buildings(city, ground, track, P, half, pit_tree):
    """Buildings with window textures, shopfronts, tiled or flat roofs and rooftop plant."""
    walls = {"facades": [], "glass": [], "shops": []}
    roofs = []
    notes = dict(tunnels=0, dropped=0, tiled=0, glass=0)
    plant = _linear("#9da3a8")
    for b in city["buildings"]:
        xy, eid = b["xy"], b["id"]
        if pit_tree is not None and pit_tree.query(_densify(np.vstack([xy, xy[:1]]), 2.0))[0].min() \
                < PIT_WIDTH / 2 + 0.5:
            notes["dropped"] += 1                         # never on the pit lane
            continue
        zg = float(_heights(ground, xy.mean(0)[None])[0])
        top, low = zg + 0.5 + b["height"], zg - 0.5 + b["min_height"]
        d, j = track.query(xy)
        near = track.query_ball_point(xy.mean(0), float(np.ptp(xy, 0).max()) + half)
        over = d.min() < half + 0.5 or (len(near) > 0 and MplPath(
            np.vstack([xy, xy[:1]])).contains_points(P[near, :2]).any())
        if over:                                          # over the track: lift it, a tunnel
            low = max(low, float(P[j[np.argmin(d)], 2]) + 6.5)
            top = max(top, low + 4.0)
            notes["tunnels"] += 1
        tall = top - low
        glass = tall >= 45 or (b["kind"] in ("office", "commercial") and tall >= 25)
        shop = not over and not glass and tall >= 9 and b["kind"] in SHOP_KINDS
        facade = _linear(b["colour"])
        base = low + 4.0 if shop else low
        if shop:
            walls["shops"].append(_walls_uv(xy, low, base, facade * 0.9, 4.0, 4.0))
        if glass:
            walls["glass"].append(_walls_uv(xy, base, top, _linear("#d9e2e9"), 3.2, 3.6))
            notes["glass"] += 1
        else:                                             # bays and storeys vary a little
            walls["facades"].append(_walls_uv(xy, base, top, facade, 2.7 + (eid % 6) * 0.15,
                                              3.0 + (eid % 4) * 0.1))
        area = abs(_poly_area(xy))
        try:
            hull = ConvexHull(xy).volume
        except Exception:
            hull = area
        shape = b.get("roof_shape")
        tiled = (not glass and tall <= 15 and 40 <= area <= 1500 and area >= 0.9 * hull
                 and shape in (None, "hipped", "gabled", "pyramidal", "half-hipped"))
        palette = ROOF_TILES if tiled else ROOF_FLAT
        roof = _linear(b.get("roof_colour") or palette[eid % len(palette)])
        if tiled:
            roofs.append(_hip_roof(xy, top, roof))
            notes["tiled"] += 1
            continue
        roofs.append((np.column_stack([xy, np.full(len(xy), top)]),
                      np.repeat(np.atleast_2d(roof), len(xy), 0), _triangulate(xy)))
        if area > 250 and not over:                       # air-conditioning plant on flat roofs
            e = xy[(np.argmax(np.hypot(*(np.roll(xy, -1, 0) - xy).T)) + 1) % len(xy)] - \
                xy[np.argmax(np.hypot(*(np.roll(xy, -1, 0) - xy).T))]
            ax = np.r_[e / max(np.linalg.norm(e), 1e-9), 0.0]
            ay = np.r_[-ax[1], ax[0], 0.0]
            inside = MplPath(np.vstack([xy, xy[:1]]))
            r = np.sqrt(area) * 0.22
            for k in range(1 + eid % 3):
                ang = (eid * 2.39996 + k * 2.1) % (2 * np.pi)
                spot = xy.mean(0) + r * np.array([np.cos(ang), np.sin(ang)]) * (0.4 + 0.3 * k)
                if inside.contains_point(spot):
                    roofs.append(_box(np.r_[spot, top + 0.8], ax, ay, (3.0, 2.2, 1.6), plant))
    meshes = {name: _merge_uv(parts) for name, parts in walls.items() if parts}
    meshes["roofs"] = _merge(roofs)
    return {k: v for k, v in meshes.items() if v is not None}, notes


def _texture_png(kind):
    """The repeating images for walls: one window bay and storey each (top = top of the storey)."""
    from PIL import Image as PILImage, ImageDraw
    S = 128
    im = PILImage.new("RGB", (S, S), (255, 255, 255))
    d = ImageDraw.Draw(im)
    mix = lambda a, b, t: tuple(int(x + (y - x) * t) for x, y in zip(a, b))
    if kind == "facades":                                  # a framed window with a sill
        d.rectangle([0, 0, S, 3], fill=(230, 230, 230))
        for y in range(22, 96):
            d.line([(32, y), (96, y)], fill=mix((116, 132, 146), (50, 60, 72), (y - 22) / 74))
        d.rectangle([30, 20, 98, 96], outline=(240, 240, 240), width=3)
        d.line([(64, 22), (64, 95)], fill=(226, 226, 226), width=3)
        d.rectangle([26, 97, 102, 104], fill=(212, 212, 212))
    elif kind == "glass":                                  # a curtain wall
        for y in range(S):
            d.line([(0, y), (S, y)], fill=mix((126, 148, 164), (82, 102, 118), y / S))
        d.rectangle([0, 108, S, S], fill=(74, 84, 94))
        for x in (0, 64):
            d.rectangle([x, 0, x + 3, S], fill=(206, 211, 215))
        d.rectangle([0, 105, S, 108], fill=(206, 211, 215))
    elif kind == "shops":                                  # shop windows under a fascia
        d.rectangle([0, 20, S, 28], fill=(186, 186, 186))
        for y in range(32, S):
            d.line([(10, y), (118, y)], fill=mix((74, 84, 94), (40, 47, 55), (y - 32) / 96))
        d.rectangle([60, 32, 67, S], fill=(150, 150, 150))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def _scene(m):
    """Every mesh of the circuit, keyed by name, plus a summary of what was placed."""
    P, N, T, k, half = m.P, m.N, m.T, m.k, m.width / 2
    C = {name: _linear(h) for name, h in COLOURS.items()}
    n = len(P)
    out, notes = {}, {}
    track = cKDTree(P[:, :2])
    pit, city = m.pit, m.city
    pitQ = _pit_points(P, N, pit) if pit else None
    pit_tree = cKDTree(pitQ[:, :2]) if pitQ is not None else None
    obs = city["obstacles"] if city else np.zeros((0, 2))
    obs_tree = cKDTree(obs) if len(obs) else None
    street = bool(city and city["street_circuit"])
    sea = float(P[:, 2].min() - 2.5)

    # ---------------------------------------------------- ground and water
    ground = _ground(P, cells=220 if city else 150)
    G = ground["G"]
    z = ground["z"].copy()
    rng = np.random.default_rng(7)
    rel = (z - z.min()) / max(float(np.ptp(z)), 1.0)
    mix = np.clip(0.25 * rel + rng.normal(0, 0.06, len(z)), 0, 1)[:, None]
    if city and city["urban"] > 0.15:
        cols = C["urban"] * (1 - mix * 0.4) + C["grass_high"] * mix * 0.4
    else:
        cols = C["grass"] * (1 - mix) + C["grass_high"] * mix
    wet = np.zeros(len(G), bool)
    if city:
        cols[_inside(city["green"], G)] = C["park"]
        cols[_inside(city["sand"], G)] = C["sand"]
        if city["coast"]:
            wet |= _sea_side(city["coast"], G, city["land_left"])
        wet |= _inside(city["water"], G)
        wet &= ground["dist"] > half + 8                     # never flood the road
        if pit_tree is not None:
            wet &= pit_tree.query(G)[0] > PIT_WIDTH / 2 + 6
        z = np.where(wet, np.minimum(z, sea - 4.0), z)
        cols[wet] = C["seabed"]
    out["terrain"] = _grid_mesh(ground, z, cols)
    if wet.any():
        lo, hi = G.min(0), G.max(0)
        sq = np.array([[[lo[0], lo[1], sea], [hi[0], lo[1], sea], [hi[0], hi[1], sea],
                        [lo[0], hi[1], sea]]])
        out["water"] = _quads(sq, C["water"])
    notes["water"] = float(wet.mean())

    # ---------------------------------------------------- road
    left, right = P + N * half, P - N * half
    out["road"] = _strip(left, right, C["asphalt"])
    out["lines"] = _merge([
        _strip(P + N * (half - 0.15) + UP * 0.05, P + N * (half - 0.5) + UP * 0.05, C["line"]),
        _strip(P - N * (half - 0.5) + UP * 0.05, P - N * (half - 0.15) + UP * 0.05, C["line"])])
    out["skirt"] = _merge([_strip(left, left - UP * 2.5, C["skirt"]),
                           _strip(right, right - UP * 2.5, C["skirt"])])

    quads, cols_k = [], []
    for first, last, side in _kerb_runs(m.apexes):
        i = np.arange(first, last) % n
        j = (i + 1) % n
        inner = lambda q: P[q] + side * N[q] * half + UP * 0.06
        outer = lambda q: P[q] + side * N[q] * (half + 1.6) + UP * 0.06
        quads.append(np.stack([inner(i), outer(i), outer(j), inner(j)], axis=1))
        cols_k.append(np.where((i % 2 == 0)[:, None], C["kerb_red"], C["kerb_white"]))
    if quads:
        out["kerbs"] = _quads(np.vstack(quads), np.vstack(cols_k))

    # start/finish: a chequered band 2 m deep across the road
    T0 = T[0]
    cells = int(round(m.width))
    sq, sc = [], []
    for row in range(2):
        for col in range(cells):
            a0, a1 = row - 1.0, row
            b0, b1 = -half + col * m.width / cells, -half + (col + 1) * m.width / cells
            sq.append([P[0] + T0 * a + N[0] * b + UP * 0.07 for a, b in
                       ((a0, b0), (a0, b1), (a1, b1), (a1, b0))])
            sc.append(C["check_dark"] if (row + col) % 2 else C["check_light"])
    out["startline"] = _quads(np.array(sq), np.array(sc))

    # grid: 20 slots behind the line, two by two, 8 m apart
    gq = []
    for slot in range(20):
        i = (-int(round((6 + 8 * slot) / STEP))) % n
        lat = (1 if slot % 2 == 0 else -1) * half * 0.42
        c0, t, nn = P[i] + N[i] * lat + UP * 0.06, T[i], N[i]
        rect = lambda a0, a1, b0, b1: [c0 + t * a0 + nn * b0, c0 + t * a0 + nn * b1,
                                       c0 + t * a1 + nn * b1, c0 + t * a1 + nn * b0]
        edge = -1.8 * np.sign(lat)
        gq += [rect(-0.15, 0.15, -1.8, 1.8), rect(-1.4, 0.0, edge - 0.15, edge + 0.15)]
    out["grid"] = _quads(np.array(gq), C["line"])

    # start-light gantry over the line
    span_g = half + 2.5
    parts = [_box(P[0] + N[0] * s * span_g + UP * 3.5, T0, N[0], (0.6, 0.6, 7.6), C["gantry"])
             for s in (-1, 1)]
    parts.append(_box(P[0] + UP * 6.9, T0, N[0], (1.0, 2 * span_g + 0.6, 0.8), C["gantry"]))
    parts.append(_box(P[0] + UP * 6.0 - T0 * 0.2, T0, N[0], (0.4, 4.2, 1.0), C["gantry"]))
    for j in range(5):
        parts.append(_box(P[0] + UP * 6.0 - T0 * 0.45 + N[0] * (j - 2) * 0.8, T0, N[0],
                          (0.05, 0.45, 0.45), C["light"]))
    out["gantry"] = _merge(parts)

    # ---------------------------------------------------- run-off, walls
    others = [(obs_tree, 1.5), (pit_tree, PIT_WIDTH / 2 + 1.0)]
    ro = {1: np.zeros(n), -1: np.zeros(n)}
    if not street:
        for apex, inside, kk in m.apexes:
            wmax = float(np.clip(10 + 0.17 / kk, 12, 38))
            idx = np.arange(apex - 35, apex + 46)
            w = wmax * np.sin(np.pi * (idx - idx[0]) / (len(idx) - 1)) ** 0.7
            ro[-inside][idx % n] = np.maximum(ro[-inside][idx % n], w)
        for side in (1, -1):
            ro[side] = _clear(P, N, side, ro[side], half, track, others)
    tarmac, gravel = [], []
    for side in (1, -1):
        for run in _runs(ro[side] > 0.8, closed=True):
            closed = len(run) == n
            r, nn = ro[side][run], side * N[run]
            base = P[run] + UP * -0.02
            mid = np.minimum(r, 6.0)
            tarmac.append(_strip(base + nn * half, base + nn * (half + mid)[:, None],
                                 C["runoff"], closed))
            if (r > 6.5).any():
                gravel.append(_strip(base + nn * (half + mid)[:, None],
                                     base + nn * (half + np.maximum(r, mid))[:, None],
                                     C["gravel"], closed))
    if tarmac:
        out["runoff"] = _merge(tarmac)
    if gravel:
        out["gravel"] = _merge(gravel)
    notes["runoff"] = int(sum(len(_runs(ro[side] > 0.8)) for side in (1, -1)))

    wall_o, walls, fences = {}, [], []
    base_o = 1.2 if street else 9.0
    radius = 1.0 / np.maximum(np.abs(k), 1e-6)
    for side in (1, -1):
        o = np.full(n, base_o) if street else np.maximum(base_o, ro[side] + 3.0)
        inside = np.sign(k) == side
        o = np.where(inside, np.minimum(o, np.maximum(0.8, 0.75 * radius - half)), o)
        o = _clear(P, N, side, o, half, track, others)
        wall_o[side] = o
        keep = np.ones(n, bool)
        if pit and side == pit["side"]:
            keep[pit["s"] % n] = False                   # the pit wall takes over here
        for run in _runs(keep, closed=True):
            closed = len(run) == n
            run = run[::2] if closed else np.r_[run[:-1:2], run[-1]]
            if len(run) < 2:
                continue
            line = P[run] + side * N[run] * (half + o[run] + 0.25)[:, None]
            lat = side * N[run]
            walls.append(_wall(line, lat, C["wall"], C["wall_top"], closed=closed))
            fences.append(_strip(line + UP * 1.1, line + UP * (4.6 if street else 4.1),
                                 C["fence"], closed))
    notes["walls"] = "at the kerb (street circuit)" if street else "set back from the track"

    # ---------------------------------------------------- pit lane
    if pit:
        i, off, side = pit["s"] % n, pit["off"], pit["side"]
        Nn, base = N[i], P[i] - UP * 0.03
        out["pitlane"] = _strip(base + Nn * (off + PIT_WIDTH / 2)[:, None],
                                base + Nn * (off - PIT_WIDTH / 2)[:, None], C["pit"], closed=False)
        out["pitlines"] = _merge([
            _strip(base + UP * 0.08 + Nn * (off + s * (PIT_WIDTH / 2 - 0.15))[:, None],
                   base + UP * 0.08 + Nn * (off + s * (PIT_WIDTH / 2 - 0.45))[:, None],
                   C["line"], closed=False) for s in (1, -1)])
        gap = np.abs(off) - PIT_WIDTH / 2 - half
        pw = []
        for run in _runs(gap > 2.5, closed=False):
            if len(run) < 3:
                continue
            line = P[i[run]] + Nn[run] * (side * (half + gap[run] / 2))[:, None]
            pw.append(_wall(line, Nn[run], C["wall"], C["wall_top"]))
            fences.append(_strip(line + UP * 1.1, line + UP * 4.1, C["fence"], False))
        out["pitwall"] = _merge(pw)
        far = np.abs(off) > 0.75 * np.abs(off).max()
        runs = sorted(_runs(far, closed=False), key=len)
        lat = side * Nn
        front_off = np.abs(off) + PIT_WIDTH / 2 + 1.5
        garage_run = runs[-1] if runs else np.array([], int)
        mapped = False
        if len(garage_run) and obs_tree is not None:
            front = P[i[garage_run]] + lat[garage_run] * (front_off[garage_run] + 7)[:, None]
            mapped = bool((obs_tree.query(front[:, :2])[0] < 9).mean() > 0.3)
        if len(garage_run) >= 10 and not mapped:
            line = P[i[garage_run]] + lat[garage_run] * front_off[garage_run][:, None]
            out["garages"] = _garages(line, lat[garage_run], C)
        notes["garages"] = "from the map" if mapped else ("added" if "garages" in out else "none")
        rest = np.ones(len(i), bool)
        rest[garage_run] = False
        rest &= np.abs(off) > half + PIT_WIDTH / 2
        for run in _runs(rest, closed=False):
            if len(run) >= 3:
                line = P[i[run]] + lat[run] * (front_off[run] - 0.5)[:, None]
                walls.append(_wall(line, lat[run], C["wall"], C["wall_top"]))
    out["walls"] = _merge(walls)
    out["fence"] = _merge(fences)

    # ---------------------------------------------------- grandstands
    stands = 0
    if not street:
        spots = [(np.arange(-70, 51), -pit["side"] if pit else 1)]
        for apex, inside, kk in sorted(m.apexes, key=lambda a: -a[2]):
            if min(apex, n - apex) * STEP < 300:
                continue
            if any(abs(((apex - s[0][len(s[0]) // 2]) + n // 2) % n - n // 2) < 120 for s in spots):
                continue
            spots.append((np.arange(apex - 30, apex + 31), -inside))
            if len(spots) == 4:
                break
        parts = []
        for j, (idx, side) in enumerate(spots):
            ii = idx % n
            start = half + float(wall_o[side][ii].max()) + 4.0
            ok = np.ones(len(ii), bool)
            for a in (0.0, 12.0, 25.0):
                q = P[ii, :2] + side * N[ii, :2] * (start + a)
                ok &= track.query(q)[0] >= start + a - 1.0
                if pit_tree is not None:
                    ok &= pit_tree.query(q)[0] >= PIT_WIDTH / 2 + 15
                if obs_tree is not None:
                    ok &= obs_tree.query(q)[0] >= 3.0
            runs = sorted(_runs(ok, closed=False), key=len)
            if not runs or len(runs[-1]) < 30:
                continue
            sel = ii[runs[-1]][::2]
            parts.append(_stand(P, N, sel, side, start, _linear(SEATS[j % len(SEATS)]), C))
            stands += 1
        if parts:
            out["stands"] = _merge(parts)
    notes["stands"] = stands

    # ---------------------------------------------------- the city
    if city:
        built, bnotes = _buildings(city, ground, track, P, half, pit_tree)
        out.update(built)
        notes.update(bnotes)
        pa = [_prism(xy, sea - 1.0, sea + 1.0, C["pier"], C["pier"]) for xy in city["piers_area"]]
        for line in city["piers_line"]:
            d = _densify(line, 4.0)
            if len(d) < 2:
                continue
            g = np.gradient(d, axis=0)
            g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
            lat = np.column_stack([-g[:, 1], g[:, 0]]) * 2.0
            top = np.full(len(d), sea + 1.0)
            pa.append(_strip(np.column_stack([d + lat, top]), np.column_stack([d - lat, top]),
                             C["pier"], closed=False))
        out["piers"] = _merge(pa)
        sl = []
        lo, hi = G.min(0), G.max(0)
        for xy, width in city["streets"]:
            d = _densify(xy, 6.0)
            inside = (d[:, 0] > lo[0]) & (d[:, 0] < hi[0]) & (d[:, 1] > lo[1]) & (d[:, 1] < hi[1])
            for run in _runs(inside, closed=False):
                if len(run) < 2:
                    continue
                q = d[run]
                g = np.gradient(q, axis=0)
                g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
                lat = np.column_stack([-g[:, 1], g[:, 0]]) * width / 2
                zz = _heights(ground, q) + 0.12
                sl.append(_strip(np.column_stack([q + lat, zz]), np.column_stack([q - lat, zz]),
                                 C["street"], closed=False))
        out["streets"] = _merge(sl)
    return {k_: v for k_, v in out.items() if v is not None}, notes


# ================================================================== glTF

def _to_gltf(p, origin):
    """Track coordinates (x, y horizontal, z up) -> glTF (x, y up, z = -track y)."""
    q = np.asarray(p, float) - origin
    return np.column_stack([q[:, 0], q[:, 2], -q[:, 1]]).astype(np.float32)


def _normals(pos, tris):
    nrm = np.zeros_like(pos, dtype=np.float64)
    face = np.cross(pos[tris[:, 1]] - pos[tris[:, 0]], pos[tris[:, 2]] - pos[tris[:, 0]])
    for c in range(3):
        np.add.at(nrm, tris[:, c], face)
    if nrm[:, 1].sum() < 0:                                # point the surface up
        nrm = -nrm
    length = np.linalg.norm(nrm, axis=1, keepdims=True)
    nrm = np.where(length > 0, nrm / np.where(length > 0, length, 1), [0.0, 1.0, 0.0])
    return nrm.astype(np.float32)


ROUGHNESS = {"road": 0.85, "pitlane": 0.85, "lines": 0.6, "kerbs": 0.55, "startline": 0.6,
             "skirt": 1.0, "terrain": 1.0, "water": 0.12, "fence": 0.8, "gantry": 0.5,
             "glass": 0.25, "shops": 0.6, "facades": 0.85, "roofs": 0.9}
ALPHA = {"fence": 0.32, "water": 0.92}
FLAT = {"buildings", "walls", "pitwall", "stands", "garages", "gantry", "piers", "grid",
        "facades", "glass", "shops", "roofs"}
TEXTURED = {"facades", "glass", "shops"}


def write_glb(meshes, origin):
    """Bytes of a binary glTF 2.0 file with one node, mesh and material per part."""
    doc = {"asset": {"version": "2.0", "generator": f"trackmodel {__version__}"},
           "scene": 0, "scenes": [{"nodes": []}], "nodes": [], "meshes": [],
           "materials": [], "accessors": [], "bufferViews": [], "buffers": []}
    blob = bytearray()

    def view(data, target):
        while len(blob) % 4:
            blob.append(0)
        bv = {"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)}
        if target:
            bv["target"] = target
        doc["bufferViews"].append(bv)
        blob.extend(data)
        return len(doc["bufferViews"]) - 1

    textures = {}

    def texture(name):
        if name not in textures:
            doc.setdefault("images", []).append({"bufferView": view(_texture_png(name), None),
                                                 "mimeType": "image/png"})
            doc.setdefault("samplers", [{"magFilter": 9729, "minFilter": 9987,
                                         "wrapS": 10497, "wrapT": 10497}])
            doc.setdefault("textures", []).append({"sampler": 0, "source": len(doc["images"]) - 1})
            textures[name] = len(doc["textures"]) - 1
        return textures[name]

    def accessor(arr, ctype, kind, target, normalized=False, bounds=False):
        acc = {"bufferView": view(arr.tobytes(), target), "componentType": ctype,
               "count": int(arr.shape[0]), "type": kind}
        if normalized:
            acc["normalized"] = True
        if bounds:
            acc["min"] = arr.min(axis=0).tolist()
            acc["max"] = arr.max(axis=0).tolist()
        doc["accessors"].append(acc)
        return len(doc["accessors"]) - 1

    for name, mesh in meshes.items():
        pos, cols, tris = mesh[:3]
        uv = mesh[3] if len(mesh) > 3 else None
        P = _to_gltf(pos, origin)
        rgba = np.column_stack([np.clip(cols, 0, 1), np.ones(len(cols))])
        rgba = np.round(rgba * 255).astype(np.uint8)
        wide = len(P) > 65535
        idx = tris.astype(np.uint32 if wide else np.uint16).ravel()
        attrs = {"POSITION": accessor(P, 5126, "VEC3", 34962, bounds=True),
                 "COLOR_0": accessor(rgba, 5121, "VEC4", 34962, normalized=True)}
        if name not in FLAT:                     # flat parts: the viewer shades each face
            attrs["NORMAL"] = accessor(_normals(P, tris), 5126, "VEC3", 34962)
        if uv is not None:
            attrs["TEXCOORD_0"] = accessor(np.asarray(uv, np.float32), 5126, "VEC2", 34962)
        prim = {"attributes": attrs,
                "indices": accessor(idx, 5125 if wide else 5123, "SCALAR", 34963),
                "material": len(doc["materials"]), "mode": 4}
        mat = {"name": name, "doubleSided": True,
               "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, ALPHA.get(name, 1.0)],
                                        "metallicFactor": 0.0,
                                        "roughnessFactor": ROUGHNESS.get(name, 0.9)}}
        if name in ALPHA:
            mat["alphaMode"] = "BLEND"
        if uv is not None and name in TEXTURED:
            mat["pbrMetallicRoughness"]["baseColorTexture"] = {"index": texture(name)}
        doc["materials"].append(mat)
        doc["meshes"].append({"name": name, "primitives": [prim]})
        doc["nodes"].append({"name": name, "mesh": len(doc["meshes"]) - 1})
        doc["scenes"][0]["nodes"].append(len(doc["nodes"]) - 1)
    while len(blob) % 4:
        blob.append(0)
    doc["buffers"].append({"byteLength": len(blob)})

    js = json.dumps(doc, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    total = 12 + 8 + len(js) + 8 + len(blob)
    return (struct.pack("<III", 0x46546C67, 2, total)
            + struct.pack("<II", len(js), 0x4E4F534A) + js
            + struct.pack("<II", len(blob), 0x004E4942) + bytes(blob))


# ================================================================= model

class TrackModel:
    """A built circuit: centre line, meshes, and everything needed to save or show it."""

    def __init__(self, P, checks, corners, info, width=WIDTH, pit=None, pit_note=None,
                 city=None, city_note=None):
        self.P, self.checks, self.info, self.width = P, checks, info, width
        self.T, self.N, self.k = _frame(P)
        self.corners = corners
        self.apexes = _apexes(P, self.k, corners)
        self.pit, self.pit_note = pit, pit_note
        self.city, self.city_note = city, city_note
        self.meshes, self.notes = _scene(self)
        self.origin = np.array([*(P[:, :2].min(0) + P[:, :2].max(0)) / 2, P[:, 2].min()])
        self.title = " · ".join(str(info[k]) for k in ("Year", "EventName") if info.get(k)) \
            or "Circuit"

    # --------------------------------------------------------- report
    def report(self):
        c, z, nt = self.checks, self.P[:, 2], self.notes
        lines = [
            f"{self.title} · centre line from {len(c['laps'])} laps ({', '.join(c['laps'])})",
            f"length {c['length']:,.0f} m (telemetry distance {c['reported']:,.0f} m) · "
            f"position units × {c['scale']:.4f} → metres",
            f"laps agree within {c['spread']:.1f} m on average · "
            f"loop closed with a {c['closing']:.1f} m correction",
            (f"elevation range {np.ptp(z):.1f} m" if c["has_z"]
             else "no elevation channel in this data: the track is flat"),
            f"{len(self.corners)} corners · {len(_kerb_runs(self.apexes))} kerbs",
        ]
        if self.pit:
            lines.append(f"pit lane {self.pit['length']:,.0f} m on the "
                         f"{'left' if self.pit['side'] > 0 else 'right'}, traced from "
                         f"{self.pit['drivers']} drivers' running · garages {nt.get('garages')}")
        else:
            lines.append(f"pit lane not added: {self.pit_note}")
        if self.city:
            f, cy = self.city["fit"], self.city
            mapped = sum(b["mapped"] for b in cy["buildings"])
            lines.append(f"map: fitted onto {f['source']} ({f['how']}) · typical gap "
                         f"{f['gap']:.1f} m · scale {f['s']:.3f}"
                         + (" · telemetry is mirrored" if f["mirror"] else ""))
            lines.append(f"map: {len(cy['buildings']):,} buildings ({mapped:,} with mapped "
                         f"heights, {nt.get('glass', 0)} glass towers, {nt.get('tiled', 0)} tiled "
                         f"roofs, {nt.get('tunnels', 0)} over the track) · "
                         f"{len(cy['streets']):,} streets · water on "
                         f"{nt['water'] * 100:.0f}% of the area"
                         + (" · street circuit" if cy["street_circuit"] else ""))
        else:
            lines.append(f"map: not added ({self.city_note})")
        lines.append(f"scenery: walls {nt['walls']} · run-off at {nt['runoff']} places · "
                     f"{nt['stands']} grandstands · 20 grid slots · start gantry")
        warn = []
        if abs(c["length"] / c["reported"] - 1) > 0.02:
            warn.append("centre line length is more than 2% off the telemetry distance")
        if c["spread"] > 6:
            warn.append("the laps disagree by more than 6 m: check the laps used")
        if c["closing"] > 40:
            warn.append("the lap start and end are far apart: the loop correction is large")
        if self.city and self.city["fit"]["gap"] > 8:
            warn.append("the fit to the map is loose: buildings may sit a few metres off")
        return "\n".join(lines + [f"CHECK: {w}" for w in warn])

    # --------------------------------------------------------- outputs
    def glb(self):
        return write_glb(self.meshes, self.origin)

    def meta(self):
        g = lambda p: _to_gltf(np.atleast_2d(p), self.origin)
        lo, hi = self.P[:, :2].min(0), self.P[:, :2].max(0)
        corners = []
        for label, d in self.corners:
            i = int(round(d / STEP)) % len(self.P)
            win = np.arange(i - 35, i + 36) % len(self.P)
            apex = int(win[np.argmax(np.abs(self.k[win]))])
            outside = -1 if self.k[apex] > 0 else 1
            spot = self.P[apex] + outside * self.N[apex] * (self.width / 2 + 22)
            x, y, z = g(spot)[0].tolist()
            corners.append({"label": label, "d": round(d, 1),
                            "x": round(x, 2), "y": round(y, 2), "z": round(z, 2)})
        every = max(1, int(round(5 / STEP)))
        line = g(self.P[::every])
        checks = dict(self.checks)
        if self.city:
            f = self.city["fit"]
            checks["map"] = {"gap": f["gap"], "scale": f["s"], "mirror": f["mirror"],
                             "lat0": self.city["lat0"], "lon0": self.city["lon0"]}
        return {"title": self.title, "info": {k: str(v) for k, v in self.info.items()},
                "axes": "glTF: x, y up, z = -track y; metres from 'origin'",
                "version": __version__, "width": self.width, "step": STEP * every,
                "span": float((hi - lo).max()), "elevation": float(np.ptp(self.P[:, 2])),
                "origin": self.origin.tolist(), "checks": checks, "osm": bool(self.city),
                "corners": corners, "centreline": np.round(line, 2).tolist()}

    def viewer_html(self, glb=None, cars=None):
        return _page(self.meta(), self.glb() if glb is None else glb, cars)

    def save(self, folder):
        """Write track.glb, track.json and track.html; returns the folder."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        try:
            was = json.loads((folder / "track.json").read_text()).get("title")
        except Exception:
            was = None
        if was and was != self.title:
            print(f"note: {folder} held {was}; it now holds {self.title}")
        glb, meta = self.glb(), self.meta()
        (folder / "track.glb").write_bytes(glb)
        (folder / "track.json").write_text(json.dumps(meta, indent=1))
        (folder / "track.html").write_text(_page(meta, glb), encoding="utf-8")
        return folder


def build(session, drivers=None, n_laps=5, width=WIDTH, city=True, location=None,
          cache_dir="tracks/_osm", quiet=False):
    """Build the circuit of a loaded session.

    city=False leaves out the OpenStreetMap layer; location=(lat, lon) helps it
    find a circuit it does not know.
    """
    lines = _lap_lines(session, drivers, n_laps)
    P, checks = _centre_line(lines)
    corners = _corners(session, checks["length"], checks["reported"])
    info = _session_meta(session)
    _, N, _ = _frame(P)
    try:
        pit, pit_note = _pit_lane(session, P, N, checks["scale"], width / 2)
    except Exception as e:
        pit, pit_note = None, f"could not read pit running ({e})"
    city_data, city_note = None, "city=False"
    if city:
        try:
            city_data, city_note = _city(P, info, session, width / 2, location, cache_dir)
        except Exception as e:
            city_data, city_note = None, str(e)
    model = TrackModel(P, checks, corners, info, width, pit, pit_note, city_data, city_note)
    if not quiet:
        print(model.report())
    return model


def build_event(year, event, session="Qualifying", out="tracks", overwrite=False, **kw):
    """Build one event's circuit into out/<year>_<event>/, or reuse it if already there."""
    folder = Path(out) / f"{year}_{_slug(event)}"
    if (folder / "track.html").exists() and not overwrite:
        print(f"{folder} is already built (overwrite=True rebuilds it)")
        return folder
    import tif1
    s = tif1.get_session(year, event, session)
    kw.setdefault("cache_dir", str(Path(out) / "_osm"))
    model = build(s, **kw)
    model.save(folder)
    print(f"saved to {folder}")
    return folder


def _iframe(page, height):
    from IPython.display import HTML
    # wrapped in a div: IPython warns about any HTML that starts with <iframe
    return HTML(f'<div><iframe srcdoc="{html.escape(page, quote=True)}" '
                f'style="width:100%;height:{int(height)}px;border:0;border-radius:8px" '
                f'allowfullscreen></iframe></div>')


def show(model_or_folder, height=660):
    """Interactive 3D view in the notebook, from a TrackModel or a saved folder."""
    if isinstance(model_or_folder, TrackModel):
        page = model_or_folder.viewer_html()
    else:
        page = (Path(model_or_folder) / "track.html").read_text(encoding="utf-8")
    return _iframe(page, height)


# ================================================================== cars

CAR_HZ = 10


def _along(line, step, x, z):
    """Metres along the centre line from the start line for points (x, z) in glTF coordinates."""
    m = len(line)
    _, k = cKDTree(line[:, [0, 2]]).query(np.column_stack([x, z]))
    tan = line[(k + 1) % m][:, [0, 2]] - line[(k - 1) % m][:, [0, 2]]
    tan /= np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-9)
    return k * step + ((np.column_stack([x, z]) - line[k][:, [0, 2]]) * tan).sum(1)


def _on_line(line, step, s, off=0.0):
    """glTF x/z of the point s metres along the lap and `off` metres to the left of the centre line,
    and the left normal there."""
    m = len(line)
    u = (np.asarray(s, float) % (m * step)) / step
    i = np.floor(u).astype(int) % m
    f = (u - np.floor(u))[:, None]
    j = (i + 1) % m
    a, b = line[i][:, [0, 2]], line[j][:, [0, 2]]
    tan = (b - a) / np.maximum(np.linalg.norm(b - a, axis=1, keepdims=True), 1e-9)
    nrm = np.column_stack([tan[:, 1], -tan[:, 0]])
    return a * (1 - f) + b * f + nrm * np.asarray(off, float).reshape(-1, 1), nrm


def _clean_positions(t, gx, gz, v, line, step, length):
    """Position readings that can't be right are filled in from the good ones around them: a dropout
    (often to 0,0, which can land on another part of the circuit), a jump the car's own speed can't
    explain, or a stalled stream repeating one reading while the car moves. Left in, one of these
    throws the car half a lap along the track."""
    lat = cKDTree(line[:, [0, 2]]).query(np.column_stack([gx, gz]))[0]
    run = np.r_[0.0, np.cumsum(np.diff(t) * (v[1:] + v[:-1]) / 2 / 3.6)]   # distance from the speed
    s_mod = _along(line, step, gx, gz) % length
    first = (s_mod[:15] - run[:15] + length / 2) % length - length / 2
    s_fix = s_mod + length * np.round((run + np.median(first) - s_mod) / length)
    off = s_fix - run
    centre = pd.Series(off).rolling(9, center=True, min_periods=3).median().to_numpy()
    still = np.r_[False, (np.diff(gx) == 0) & (np.diff(gz) == 0)] & (v > 30)
    bad = (lat > 25.0) | (np.abs(off - centre) > 12.0) | still
    good = np.flatnonzero(~bad)
    if not bad.any() or len(good) < 20:
        return gx, gz
    def fill(a):
        out = np.interp(t, t[good], a[good])
        lo, hi = t < t[good[0]], t > t[good[-1]]
        out[lo] = a[good[0]] + (t[lo] - t[good[0]]) * (a[good[1]] - a[good[0]]) / (t[good[1]] - t[good[0]])
        out[hi] = a[good[-1]] + (t[hi] - t[good[-1]]) * (a[good[-1]] - a[good[-2]]) / (t[good[-1]] - t[good[-2]])
        return out
    return fill(gx), fill(gz)


TEAM_COLOURS = [               # plain team colours (no marks or logos), by a word in the team's name
    ("red bull", "#3671C6"), ("ferrari", "#E8002D"), ("mclaren", "#FF8000"), ("mercedes", "#27F4D2"),
    ("aston", "#229971"), ("alpine", "#0093CC"), ("williams", "#64C4FF"), ("alphatauri", "#5E8FAA"),
    ("racing bulls", "#6692FF"), ("rb", "#6692FF"), ("kick", "#52E252"), ("sauber", "#52E252"),
    ("alfa", "#C92D4B"), ("haas", "#B6BABD"), ("audi", "#C0C3C7"), ("cadillac", "#9C9FA2")]


def _livery(session, code, lap):
    """(team, colour, race number, teammate) for a driver: from the session's results where they say,
    else from the lap and a table of team colours. Teammate is 0 or 1 within the team (by race
    number), so the two cars of one team can be marked differently."""
    team, colour, number = str(lap.get("Team", "") or ""), None, lap.get("DriverNumber", None)
    num = lambda x: float(pd.to_numeric(x, errors="coerce")) if x is not None else np.nan
    mates = []
    try:
        res = session.results
        row = res[res["Abbreviation"] == code].iloc[0]
        team = str(row.get("TeamName", team) or team)
        col = str(row.get("TeamColor", "") or "").strip().lstrip("#")
        if len(col) == 6:
            colour = "#" + col
        number = row.get("DriverNumber", number)
        same = res[res["TeamName"] == row.get("TeamName")]
        mates = [(num(n), str(a)) for a, n in zip(same["Abbreviation"], same["DriverNumber"])]
    except Exception:
        pass
    if len(mates) < 2:
        try:
            laps = session.laps
            same = laps[laps["Team"] == team] if team else laps.iloc[:0]
            nums = same["DriverNumber"] if "DriverNumber" in same.columns else pd.Series(np.nan, index=same.index)
            mates = sorted({(num(n), str(a)) for a, n in zip(same["Driver"], nums)})
        except Exception:
            mates = []
    if colour is None:
        low = team.lower()
        colour = next((c for k, c in TEAM_COLOURS if k in low.split() or (" " in k and k in low)), None)
    order = [a for _, a in sorted(mates, key=lambda m: (np.nan_to_num(m[0], nan=1e9), m[1]))]
    mate = order.index(code) % 2 if code in order else 0
    try:
        number = str(int(float(number)))
    except Exception:
        number = None
    return team, colour, number, mate


def _car_run(session, code, meta):
    """One driver's fastest lap as recorded: seconds from the moment the car crosses the
    start/finish line (found from its position on the track), metres along the lap, channels."""
    lap = _pick_lap(session, code)
    tel = lap.get_telemetry()
    t = tel["Time"].dt.total_seconds().to_numpy(float)
    ch = {k: _num(tel, c) for k, c in (("x", "X"), ("y", "Y"), ("v", "Speed"),
                                       ("thr", "Throttle"), ("brk", "Brake"))}
    ch["gear"] = _num(tel, "nGear" if "nGear" in tel.columns else "Gear")
    for col, key in (("RPM", "rpm"), ("DRS", "drs")):  # optional: may have gaps
        if col in tel.columns:
            ch[key] = _num(tel, col)
    need = ("x", "y", "v", "thr", "brk", "gear")
    ok = np.isfinite(t) & np.all([np.isfinite(ch[k]) for k in need], axis=0)
    t, ch = t[ok], {k: v[ok] for k, v in ch.items()}
    keep = np.r_[True, t[1:] > np.maximum.accumulate(t)[:-1]]
    t, ch = t[keep], {k: v[keep] for k, v in ch.items()}
    if len(t) < 50:
        raise ValueError(f"{code}'s lap has too little telemetry")

    scale, (ox, oy, _) = meta["checks"]["scale"], meta["origin"]
    gx, gz = ch.pop("x") * scale - ox, -(ch.pop("y") * scale - oy)
    line = np.asarray(meta["centreline"], float)
    length = len(line) * float(meta["step"])
    gx, gz = _clean_positions(t, gx, gz, ch["v"], line, float(meta["step"]), length)
    # where the car is along the lap, unwrapped so it runs from about 0 to about the lap length
    s_ = np.unwrap(_along(line, float(meta["step"]), gx, gz) / length * 2 * np.pi) * length / (2 * np.pi)
    if s_[0] > length / 2:
        s_ -= length
    s_ = np.maximum.accumulate(s_)
    v0, v1 = max(ch["v"][0], 30.0) / 3.6, max(ch["v"][-1], 30.0) / 3.6
    t_start = np.interp(0.0, s_, t) if s_[0] <= 0 <= s_[-1] else t[0] - s_[0] / v0
    t_end = np.interp(length, s_, t) if s_[-1] >= length else t[-1] + (length - s_[-1]) / v1
    def secs(col):
        try:
            v = lap[col]
            return None if v is None or pd.isna(v) else float(pd.Timedelta(v).total_seconds())
        except Exception:
            return None
    compound = lap.get("Compound", "")
    compound = "" if compound is None or (isinstance(compound, float) and np.isnan(compound)) \
        else str(compound)
    team, colour, number, mate = _livery(session, code, lap)
    return {"code": code, "team": team, "colour": colour, "number": number, "mate": mate,
            "official": secs("LapTime"), "measured": float(t_end - t_start),
            "sectors": [secs(f"Sector{i}Time") for i in (1, 2, 3)], "start_shift": float(t_start),
            "compound": compound.upper(), "length": length, "line": line,
            "t": t - t_start, "s": s_, "gx": gx, "gz": gz, "ch": ch}


def _uniform(run):
    """One scale for the whole lap, so it takes the official time (if the data is within 1%)."""
    m, o = run["measured"], run["official"]
    T = o if o and abs(m / o - 1) < 0.01 else m
    return [0.0, m], [0.0, T]


def _anchors(runs):
    """Clock knots that put every car on each official split at exactly its split time.

    The sector lines' places are not known, so each is put where the cars, on one scale
    for the lap, are at their split times (their average). The gap between the cars at each
    split then equals the official gap whatever that estimate; the spread of the estimates is
    how far the position data alone was off, in metres.
    """
    lines = []
    usable = [r for r in runs if r["sectors"][0] and r["sectors"][1] and _uniform(r)[1][1] == r["official"]]
    if usable and (len(usable) == len(runs) or len(usable) >= 3):
        for j in (1, 2):
            est = [float(np.interp(sum(r["sectors"][:j]) * r["measured"] / r["official"], r["t"], r["s"]))
                   for r in usable]
            lines.append((float(np.median(est) if len(est) > 2 else np.mean(est)), float(np.ptp(est))))
    knots = []
    for r in runs:
        xs, ys = _uniform(r)
        if lines and r in usable:
            xs = [0.0] + [float(np.interp(D, r["s"], r["t"])) for D, _ in lines] + [r["measured"]]
            ys = [0.0, r["sectors"][0], r["sectors"][0] + r["sectors"][1], r["official"]]
            rate = np.diff(ys) / np.maximum(np.diff(xs), 1e-6)
            if not np.all((rate > 0.97) & (rate < 1.03)):       # something is off: don't bend the clock
                xs, ys = _uniform(r)
        knots.append((xs, ys))
    return knots, lines


def _warp(t, xs, ys):
    """Piecewise-linear clock change through the knots, carried straight on past the ends."""
    xs, ys, t = np.asarray(xs, float), np.asarray(ys, float), np.asarray(t, float)
    out = np.interp(t, xs, ys)
    lo, hi = t < xs[0], t > xs[-1]
    out[lo] = ys[0] + (t[lo] - xs[0]) * (ys[1] - ys[0]) / (xs[1] - xs[0])
    out[hi] = ys[-1] + (t[hi] - xs[-1]) * (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
    return out


def _car_frames(run, knots, until=None):
    """The run on the replay clock, 10 times a second, in the model's coordinates.

    Frames go on past the car's own finish to `until` (the slower car's lap time) plus a
    little, so a car that has finished keeps driving instead of stopping short of the line.
    """
    xs, ys = knots
    T = ys[-1]
    t = _warp(run["t"], xs, ys)                 # 0 at the line, the lap time at the line again
    gx, gz, s_, ch, line, length = run["gx"], run["gz"], run["s"], run["ch"], run["line"], run["length"]
    step = length / len(line)
    t_all = max(T, until or T) + 3.0
    tt = np.arange(0.0, t_all + 1e-9, 1.0 / CAR_HZ)
    def optional(key):                          # channels the wheel display can do without
        if key not in ch:
            return None
        fin = np.isfinite(ch[key])
        return np.interp(tt, t[fin], ch[key][fin]) if fin.sum() > 10 else None
    rpm, drs = optional("rpm"), optional("drs")
    # how far left of the centre line the car is at its first and last samples
    def side(k):
        base, nrm = _on_line(line, step, [s_[k]])
        return float((np.array([gx[k], gz[k]]) - base[0]) @ nrm[0])
    off0, off1 = side(0), side(-1)
    # data that starts after the line: put the car on the line at 0, on its own side of the road
    if t[0] > 1e-3:
        p, _ = _on_line(line, step, [0.0], off0)
        t, gx, gz, s_ = np.r_[0.0, t], np.r_[p[0, 0], gx], np.r_[p[0, 1], gz], np.r_[0.0, s_]
        ch = {c: np.r_[v[0], v] for c, v in ch.items()}
    # data that ends before the end of the replay: carry on along the track at the same speed
    # (reaching the line exactly at the lap time if the data stops short of it)
    if t[-1] < t_all:
        v = (length - s_[-1]) / (T - t[-1]) if t[-1] < T - 1e-3 and s_[-1] < length \
            else max(float(ch["v"][-1]), 30.0) / 3.6
        et = np.r_[T if t[-1] < T - 1e-3 else [], np.arange(t[-1] + 0.05, t_all + 0.25, 0.05)]
        et = np.unique(et[et > t[-1]])
        es = s_[-1] + v * (et - t[-1])
        p, _ = _on_line(line, step, es, off1)
        t, gx, gz, s_ = np.r_[t, et], np.r_[gx, p[:, 0]], np.r_[gz, p[:, 1]], np.r_[s_, es]
        ch = {c: np.r_[a, np.full(len(et), a[-1])] for c, a in ch.items()}
    # How far along the track the car is. The feed's position timestamps are a few hundredths of a
    # second out, which at 280 km/h puts the car a few metres ahead or behind several times a
    # second; the speed readings are timed exactly. So progress comes from the speed over short
    # spans and from the positions over a few seconds (which keeps it pinned to the official splits).
    from scipy.ndimage import gaussian_filter1d
    s_pos = np.interp(tt, t, s_)
    v_tt = np.interp(tt, t, ch["v"]) / 3.6
    s_spd = np.r_[0.0, np.cumsum((v_tt[1:] + v_tt[:-1]) / 2 * np.diff(tt))]
    s_f = s_spd + gaussian_filter1d(s_pos - s_spd, 2.0 * CAR_HZ, mode="nearest")
    # back exactly onto the line and the sector lines at the official split times
    kt = np.asarray(ys, float)
    s_f = s_f + np.interp(tt, kt, np.interp(kt, t, s_) - np.interp(kt, tt, s_f))
    # the path it drove, as a function of distance, smoothed over about 30 m; the car sits on it
    keep = np.r_[True, np.diff(s_) > 0.05]
    ss, px, pz = s_[keep], gx[keep], gz[keep]
    grid = np.arange(ss[0], ss[-1], 2.0)
    PX, PZ = np.interp(grid, ss, px), np.interp(grid, ss, pz)
    if len(grid) > 15:
        PX, PZ = savgol_filter(PX, 15, 2), savgol_filter(PZ, 15, 2)
    X, Z = np.interp(s_f, grid, PX), np.interp(s_f, grid, PZ)
    dist, idx = cKDTree(line[:, [0, 2]]).query(np.column_stack([X, Z]), k=2)
    w = 1.0 / np.maximum(dist, 0.01)
    Y = (line[idx, 1] * w).sum(1) / w.sum(1)                 # sit on the road
    dX, dZ = np.gradient(X), np.gradient(Z)
    ds = np.maximum(np.hypot(dX, dZ), 1e-3)
    smooth = lambda a, w_: savgol_filter(a, w_, 2) if len(a) > w_ else a
    yaw = smooth(np.unwrap(np.arctan2(-dZ, dX)), 11)
    slope = smooth(np.gradient(Y) / ds, 21)
    steer = np.clip(smooth(np.arctan(3.6 * np.gradient(yaw) / ds), 7), -0.45, 0.45)
    brk = np.interp(tt, t, ch["brk"])
    if np.nanmax(ch["brk"]) <= 1.0:
        brk = brk * 100.0
    r = lambda a, k_: np.round(np.asarray(a, float), k_).tolist()
    return {"code": run["code"], "team": run.get("team", ""), "colour": run.get("colour"),
            "number": run.get("number"), "mate": int(run.get("mate", 0) or 0),
            "compound": run["compound"], "lap": float(T),
            "sectors": run["sectors"], "lap_measured": run["measured"],
            "start_shift": run["start_shift"], "pinned": len(xs) > 2,
            "rescaled": abs(T - run["measured"]) > 1e-9,
            "adjust": float(np.max(np.abs(np.diff(ys) - np.diff(xs)))),
            "dt": 1.0 / CAR_HZ, "n": int(len(tt)), "L": round(length, 1),
            "x": r(X, 2), "y": r(Y, 2), "z": r(Z, 2), "yaw": r(yaw, 4), "slope": r(slope, 4),
            "steer": r(steer, 3), "v": r(np.interp(tt, t, ch["v"]), 1),
            "thr": r(np.interp(tt, t, ch["thr"]), 0), "brk": r(np.clip(brk, 0, 100), 0),
            "gear": np.round(np.interp(tt, t, ch["gear"])).astype(int).tolist(),
            # the same ruler for both cars (it passes the lap length at the finish)
            "d": r(np.maximum(s_f, 0), 1),
            "offset": float(np.median(dist[:, 0])),
            "rpm": r(rpm, -1) if rpm is not None else None,
            "drs": np.round(drs).astype(int).tolist() if drs is not None else None}


def _car_data(session, code, meta, until=None):
    """One driver's lap on its own (one scale for the lap); replay() pins pairs to the splits."""
    run = _car_run(session, code, meta)
    return _car_frames(run, _uniform(run), until)


def _gap(a, b, Ta):
    """Seconds b is behind a at the moment a has run Ta seconds (a and b as frames)."""
    ta, tb = np.arange(a["n"]) * a["dt"], np.arange(b["n"]) * b["dt"]
    return float(np.interp(float(np.interp(Ta, ta, a["d"])), b["d"], tb)) - Ta


def _sector_check(a, b, raw_a, raw_b, lines):
    """Gap between the cars at each official split: from the position data alone, official, replay."""
    marks = []
    if a["sectors"][0] and b["sectors"][0]:
        marks.append(("sector 1", a["sectors"][0], b["sectors"][0]))
    if all(a["sectors"][:2]) and all(b["sectors"][:2]):
        marks.append(("sector 2", sum(a["sectors"][:2]), sum(b["sectors"][:2])))
    marks.append(("finish", a["lap"], b["lap"]))
    print(f"check: {b['code']} relative to {a['code']} (+ behind, - ahead)")
    print(f"  {'':<10}{'position data':>14}{'official':>10}{'replay':>9}")
    for name, Ta, Tb in marks:
        print(f"  {name:<10}{_gap(raw_a, raw_b, Ta):+14.3f}{Tb - Ta:+10.3f}{_gap(a, b, Ta):+9.3f} s")
    if lines:
        print("  replay pinned to the official splits; sector lines put at "
              + " and ".join(f"{D:,.0f} m (the cars' data disagreed by {sp:.1f} m)" for D, sp in lines))
    ta, tb = np.arange(a["n"]) * a["dt"], np.arange(b["n"]) * b["dt"]
    behind = a["L"] - np.interp(a["lap"], tb, b["d"])
    past = np.interp(b["lap"], ta, a["d"]) - a["L"]
    print(f"  both start on the line ({a['code']} {a['d'][0]:.1f} m, {b['code']} {b['d'][0]:.1f} m); "
          f"when {a['code']} finishes, {b['code']} is {behind:.1f} m behind; when {b['code']} "
          f"finishes, {a['code']} is {past:.1f} m past the line")


def _source(source):
    """(meta, glb, folder) from a TrackModel or a saved folder."""
    if isinstance(source, TrackModel):
        return source.meta(), source.glb(), None
    folder = Path(source)
    return (json.loads((folder / "track.json").read_text()), (folder / "track.glb").read_bytes(), folder)


def _replay_cars(meta, session, code_a=None, code_b=None, quiet=False):
    """The two cars' laps on the replay clock, pinned to the official splits, with the checks printed."""
    built, here = meta.get("title", ""), _session_title(session)
    if built and here and built != here:
        if str(meta.get("info", {}).get("EventName")) != str(_session_meta(session).get("EventName")):
            raise ValueError(f"this track was built from {built}, but the session passed in is "
                             f"{here}. Load the {built} session, or build the track from this one.")
        if not quiet:
            print(f"note: track built from {built}, laps from {here} (fine if the layout is unchanged)")
    codes = [c for c in (code_a, code_b) if c] or _best_codes(session, 2)
    if len(codes) == 1:
        codes += [c for c in _best_codes(session, 3) if c != codes[0]][:1]
    runs = [_car_run(session, c, meta) for c in codes]
    knots, lines = _anchors(runs)
    until = max(k[1][-1] for k in knots)                 # the replay ends when the last car finishes
    cars = [_car_frames(r, k, until) for r, k in zip(runs, knots)]
    for c in ([] if quiet else cars):
        mins, secs = divmod(c["lap"], 60)
        how = (f"pinned to the official splits (largest change {c['adjust']:.3f} s in a sector)"
               if c["pinned"] else "scaled to the official time" if c["rescaled"]
               else "NOT scaled, too far from the official time")
        print(f"{c['code']}: {int(mins)}:{secs:06.3f} · line to line in the position data "
              f"{c['lap_measured']:.3f} s, {how} · {c['compound'].title() or 'tyre unknown'} · "
              f"{c['offset']:.1f} m from the centre line on average")
    if len(cars) == 2 and not quiet:
        order = sorted(range(2), key=lambda i: cars[i]["lap"])
        raw = [_car_frames(r, _uniform(r), until) for r in runs]
        _sector_check(cars[order[0]], cars[order[1]], raw[order[0]], raw[order[1]], lines)
    return cars, codes


def replay(source, session, code_a=None, code_b=None, height=720, save=True):
    """Two cars driving their fastest laps on a built circuit, with camera views.

    source is a TrackModel or a folder written by save()/build_event(). When it
    is a folder the replay is also saved there as replay_<A>_<B>.html.
    """
    meta, glb, folder = _source(source)
    cars, codes = _replay_cars(meta, session, code_a, code_b)
    page = _page(meta, glb, cars)
    if folder is not None and save:
        (folder / f"replay_{'_'.join(codes)}.html").write_text(page, encoding="utf-8")
    return _iframe(page, height)


# ================================================================ viewer

def _page(meta, glb, cars=None, head="", body=""):
    sub = f"{meta['checks']['length']:,.0f} m · elevation range {meta['elevation']:.0f} m"
    keep = {k: meta.get(k) for k in ("title", "span", "corners", "width", "osm")}
    return (_VIEWER.replace("__TITLE__", html.escape(meta["title"]))
            .replace("__SUB__", html.escape(sub))
            .replace("__META__", json.dumps(keep))
            .replace("__CARS__", json.dumps(cars or []))
            .replace("__EXTRA_HEAD__", head).replace("__EXTRA_BODY__", body)
            .replace("__GLB__", base64.b64encode(glb).decode()))


_VIEWER = r"""<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<style>
  html,body{margin:0;height:100%;overflow:hidden;background:#a9c8e6;
            font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif}
  #seat{position:fixed;inset:0;overflow:hidden}
  #seat canvas{display:block}
  #tgt-timer{position:absolute;top:10px;left:50%;transform:translateX(-50%);display:none;z-index:5;padding:6px 14px 7px;
             border-radius:8px;background:rgba(10,15,21,.86);color:#e8eef4;border-left:4px solid #b07cff;white-space:nowrap;
             font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif;text-align:center}
  #tgt-timer .h{font-size:10px;letter-spacing:.08em;text-transform:uppercase;color:#c9b3ff;font-weight:700}
  #tgt-timer .c{font:700 24px ui-monospace,Menlo,monospace;letter-spacing:.02em}
  #tgt-timer .d{display:inline-block;margin-left:10px;font:700 14px ui-monospace,Menlo,monospace;padding:1px 7px;border-radius:5px;
                vertical-align:4px;background:#5b3bb8}
  #tgt-timer .d.behind{background:#b33a3a}
  #tgt-timer .s{font-size:10.5px;color:#9fb3c6}
  body.cockpit #tgt-timer{top:66px}             /* the play bar sits along the top in the cockpit */
  #banner{position:absolute;top:12px;left:50%;transform:translateX(-50%);display:none;padding:8px 16px;
          border-radius:8px;background:rgba(10,15,21,.88);color:#fff;font-weight:700;font-size:15px;
          border:2px solid #b07cff;white-space:nowrap}
  .panel{position:absolute;padding:10px 12px;border-radius:8px;background:rgba(10,15,21,.80);
         color:#e8eef4;font-size:12px;line-height:1.5}
  #ui{top:10px;left:10px;max-width:310px}
  #ui b{font-size:14px} .sub{color:#9bafc1}
  .row{margin-top:6px;display:flex;gap:6px;align-items:center;flex-wrap:wrap}
  button,select{background:#1e2c3a;color:#e8eef4;border:1px solid #2d3f50;border-radius:5px;
         padding:3px 9px;font-size:12px;cursor:pointer;font-family:inherit}
  button.on{background:#0C9CA8;border-color:#0C9CA8}
  #ui input[type=range]{width:110px}
  #hud{left:50%;bottom:12px;transform:translateX(-50%);display:none;min-width:560px}
  #hud .top{display:flex;gap:8px;align-items:center}
  #scrub{flex:1;min-width:200px}
  #clock{font-family:ui-monospace,Menlo,monospace;min-width:120px;text-align:right}
  #stats{display:flex;gap:16px;align-items:center;margin-top:8px}
  #hcode{font-weight:700;font-size:16px;min-width:44px}
  .big{font-family:ui-monospace,Menlo,monospace;font-size:22px;font-weight:700}
  .unit{color:#9bafc1;font-size:11px;margin-left:3px}
  .bar{width:90px;height:10px;background:#1e2c3a;border-radius:3px;overflow:hidden;display:inline-block;vertical-align:middle}
  .bar i{display:block;height:100%;width:0}
  #gap{color:#c8d4de;min-width:150px}
  #credit{position:absolute;right:8px;bottom:6px;font-size:10px;color:#1d2b36;opacity:.8}
  #cockpit{position:absolute;inset:0;pointer-events:none;display:none}
  #rims{position:absolute;left:0;top:0;width:100%;height:100%}
  #wheel{position:absolute;left:50%;bottom:-4%;transform:translateX(-50%);width:min(54%,640px);
         height:auto;filter:drop-shadow(0 8px 22px rgba(0,0,0,.6))}
  body.cockpit #cockpit{display:block}
  body.cockpit #hud{top:10px;right:10px;left:auto;bottom:auto;transform:none;min-width:0}
  body.cockpit #stats,body.cockpit #credit{display:none}
  #status{position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);color:#0e1a23;
          font-size:14px;text-align:center;max-width:70%}
</style>
<script type="importmap">
{"imports":{"three":"https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js",
            "three/addons/":"https://cdn.jsdelivr.net/npm/three@0.160.0/examples/jsm/"}}
</script>
__EXTRA_HEAD__
</head><body>
<div id="seat">
<div id="tgt-timer"><div class="h">Target · <span id="tt-mode"></span></div>
  <div><span class="c" id="tt-clock">0:00.000</span><span class="d" id="tt-delta"></span></div><div class="s" id="tt-sub"></div></div>
<div id="banner"></div>
<div id="ui" class="panel"><b>__TITLE__</b><div class="sub">__SUB__</div>
  <div class="row">Elevation <input id="ex" type="range" min="1" max="6" step="0.5" value="1">
    <span id="exv">1×</span></div>
  <div class="row"><button id="angled" class="on">Angled</button><button id="top">Top</button>
    <button id="low">Low</button><button id="spin">Spin</button><button id="labels" class="on">Corners</button></div>
  <div class="row cam" style="display:none">Camera <button id="m-orbit">Orbit</button><button id="m-chase">Chase</button>
    <button id="m-above">Above</button><button id="m-cockpit">Cockpit</button></div>
  <div class="row cam" style="display:none">Follow <button id="f0"></button><button id="f1"></button>
    <button id="ghost" title="Show the car you are not following as a see-through ghost">Ghost</button></div>
  <div class="row cam" style="display:none">Pedals <button id="p-off" class="on">Off</button><button id="p-road">Road</button>
    <button id="p-tron">Tron</button><select id="p-len"><option value="150">150 m</option><option value="250" selected>250 m</option>
    <option value="500">500 m</option><option value="lap">whole lap</option></select></div>
  <div class="sub" id="p-key" style="display:none"><span style="color:#2ee26a">■</span> throttle
    <span style="color:#ff3a2e">■</span> brake <span style="color:#8a8f98">■</span> coasting · edge: whose ribbon
    <span id="p-who"></span></div>
  <div class="sub" style="margin-top:6px">Drag to orbit · right-drag to pan · scroll to zoom<span class="cam" style="display:none"> · space plays</span></div>
</div>
<div id="hud" class="panel">
  <div class="top"><button id="play">▶ Play</button>
    <select id="speed"><option value="0.5">½×</option><option value="1" selected>1×</option>
      <option value="2">2×</option><option value="4">4×</option></select>
    <input id="scrub" type="range" min="0" max="1000" value="0"><span id="clock"></span></div>
  <div id="stats"><span id="hcode"></span>
    <span><span class="big" id="hspeed">0</span><span class="unit">km/h</span></span>
    <span><span class="unit">gear</span> <span class="big" id="hgear">-</span></span>
    <span><span class="unit">throttle</span> <span class="bar"><i id="hthr" style="background:#2BB35A"></i></span></span>
    <span><span class="unit">brake</span> <span class="bar"><i id="hbrk" style="background:#D93636"></i></span></span>
    <span id="gap"></span></div>
</div>
<div id="credit"></div>
<div id="cockpit">
  <svg id="rims" viewBox="0 0 1000 600" preserveAspectRatio="none">
    <defs><linearGradient id="rimG" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="#1b1f24"/><stop offset="1" stop-color="#050607"/></linearGradient></defs>
    <path d="M0,350 C95,372 175,450 212,600 L0,600 Z" fill="url(#rimG)"/>
    <path d="M1000,350 C905,372 825,450 788,600 L1000,600 Z" fill="url(#rimG)"/>
    <path id="rimL" d="M0,350 C95,372 175,450 212,600" fill="none" stroke-width="3" opacity="0.8"/>
    <path id="rimR" d="M1000,350 C905,372 825,450 788,600" fill="none" stroke-width="3" opacity="0.8"/>
  </svg>
  <svg id="wheel" viewBox="0 0 640 360">
    <defs>
      <linearGradient id="carbon" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0" stop-color="#2c3137"/><stop offset="0.55" stop-color="#15181c"/><stop offset="1" stop-color="#0b0d0f"/></linearGradient>
      <pattern id="weave" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
        <rect width="3.5" height="7" fill="#ffffff" opacity="0.035"/></pattern>
      <linearGradient id="grip" x1="0" y1="0" x2="1" y2="0">
        <stop offset="0" stop-color="#1a1d21"/><stop offset="0.5" stop-color="#2d3238"/><stop offset="1" stop-color="#16191c"/></linearGradient>
      <radialGradient id="shine" cx="0.35" cy="0.3" r="0.7">
        <stop offset="0" stop-color="#ffffff" stop-opacity="0.55"/><stop offset="1" stop-color="#ffffff" stop-opacity="0"/></radialGradient>
      <filter id="glow" x="-80%" y="-80%" width="260%" height="260%">
        <feGaussianBlur stdDeviation="2.4" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>
    </defs>
    <g id="wheelg"></g>
  </svg>
</div>
<div id="status">Loading the 3D view…</div>
</div>
__EXTRA_BODY__
<script type="application/octet-stream" id="glb">__GLB__</script>
<script>
  setTimeout(function () {
    if (!window.__trackReady) document.getElementById("status").textContent =
      "Couldn't load the 3D engine (three.js). This view needs an internet connection.";
  }, 10000);
</script>
<script type="module">
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";

const META = __META__;
let CARS = __CARS__;
const $ = (id) => document.getElementById(id);
const status = $("status");
const span = META.span;
if (META.osm) $("credit").textContent = "Map data © OpenStreetMap contributors";

// ------------------------------------------------------------ scene
const SEAT = $("seat");
const seatW = () => SEAT.clientWidth || window.innerWidth, seatH = () => SEAT.clientHeight || window.innerHeight;
const renderer = new THREE.WebGLRenderer({ antialias: true, logarithmicDepthBuffer: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(seatW(), seatH());
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
SEAT.appendChild(renderer.domElement);

const scene = new THREE.Scene();
const sky = new THREE.Color("#a9c8e6");
scene.background = sky;
scene.fog = new THREE.Fog(sky, span * 1.2, span * 4.0);
const hemi = new THREE.HemisphereLight(0xe4f0ff, 0x3b4a2a, 1.25);
scene.add(hemi);
const sun = new THREE.DirectionalLight(0xfff1dc, 2.1);
sun.castShadow = true;
sun.shadow.mapSize.set(4096, 4096);
sun.shadow.bias = -0.0004;
sun.shadow.normalBias = 0.6;
scene.add(sun, sun.target);
const SUN = new THREE.Vector3(-0.4, 0.9, 0.3).normalize();
function aimSun(cx, cz, reach) {          // shadows cover the whole circuit, or the area round a car
  const step = reach / 50;
  cx = Math.round(cx / step) * step; cz = Math.round(cz / step) * step;   // no shimmer
  sun.target.position.set(cx, 0, cz);
  sun.position.set(cx + SUN.x * span, SUN.y * span, cz + SUN.z * span);
  const cam = sun.shadow.camera;
  cam.left = -reach; cam.right = reach; cam.top = reach; cam.bottom = -reach;
  cam.near = 1; cam.far = span * 3;
  cam.updateProjectionMatrix();
}
aimSun(0, 0, span * 0.75);

// ------------------------------------------------------------ made here, no images: noise for surfaces
function hash2(x, y) {
  let h = Math.imul(x | 0, 374761393) + Math.imul(y | 0, 668265263);
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}
function vnoise(x, y, per) {             // smooth value noise; repeats every `per` cells when given
  const xi = Math.floor(x), yi = Math.floor(y), fx = x - xi, fy = y - yi;
  const u = fx * fx * (3 - 2 * fx), v = fy * fy * (3 - 2 * fy);
  const w = (i) => (per ? ((i % per) + per) % per : i);
  const a = hash2(w(xi), w(yi)), b = hash2(w(xi + 1), w(yi)), c = hash2(w(xi), w(yi + 1)), d = hash2(w(xi + 1), w(yi + 1));
  return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v;
}
function fbm(x, y) { let s = 0, a = 0.5, f = 1; for (let o = 0; o < 4; o++) { s += a * vnoise(x * f, y * f); f *= 2; a *= 0.5; } return s / 0.9375; }

// a sky to reflect: blue above, pale at the horizon, a bright sun; the hemisphere light then only fills in
function skyEnvironment() {
  const R = 100, g = new THREE.SphereGeometry(R, 48, 24), pos = g.attributes.position, col = [];
  const zen = [0.16, 0.33, 0.72], hor = [0.78, 0.84, 0.92], gnd = [0.13, 0.13, 0.11];
  const mix = (a, b, t) => a.map((v, j) => v + (b[j] - v) * t);
  for (let i = 0; i < pos.count; i++) {
    const y = pos.getY(i) / R;
    col.push(...(y >= 0 ? mix(hor, zen, Math.pow(y, 0.55)) : mix(hor, gnd, Math.min(1, -y * 5))));
  }
  g.setAttribute("color", new THREE.Float32BufferAttribute(col, 3));
  const s = new THREE.Scene();
  s.add(new THREE.Mesh(g, new THREE.MeshBasicMaterial({ color: 0xffffff, vertexColors: true, side: THREE.BackSide })));
  const ball = new THREE.Mesh(new THREE.SphereGeometry(4, 16, 8), new THREE.MeshBasicMaterial({ color: new THREE.Color(6, 5.6, 5) }));
  ball.position.set(SUN.x * 80, SUN.y * 80, SUN.z * 80);
  s.add(ball);
  const pm = new THREE.PMREMGenerator(renderer);
  const env = pm.fromScene(s, 0.02).texture;
  pm.dispose();
  return env;
}
try {
  scene.environment = skyEnvironment();
  hemi.intensity = 0.6;
  renderer.toneMappingExposure = 1.05;
} catch (e) { console.warn("sky reflections left out:", e); }

// the asphalt: fine grain, stones of the aggregate catching the light, and a surface that is rough in
// some places and smoother in others; it repeats every 3.5 m, so a slow variation in the road's own
// colour goes on top to hide that
const ASPHALT_M = 3.5;
function asphaltMaps(N) {
  const mk = () => { const c = document.createElement("canvas"); c.width = c.height = N; return c; };
  const alb = mk(), rgh = mk(), bmp = mk();
  const ga = alb.getContext("2d"), gr = rgh.getContext("2d"), gb = bmp.getContext("2d");
  const A = ga.createImageData(N, N), Rg = gr.createImageData(N, N), B = gb.createImageData(N, N);
  for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
    const m = 0.6 * vnoise(x / N * 12, y / N * 12, 12) + 0.4 * vnoise(x / N * 48, y / N * 48, 48);
    const r = hash2(x * 7 + 11, y * 13 + 5), q = hash2(x + 3, y * 3 + 1), i = 4 * (y * N + x);
    const tone = 0.78 + 0.12 * (m - 0.5) + 0.12 * (r - 0.5);
    A.data[i] = A.data[i + 1] = A.data[i + 2] = Math.round(255 * tone); A.data[i + 3] = 255;
    const ro = 0.84 + 0.12 * (q - 0.5) - 0.08 * (m - 0.5);
    Rg.data[i] = Rg.data[i + 1] = Rg.data[i + 2] = Math.round(255 * ro); Rg.data[i + 3] = 255;
    const h = 0.5 + 0.22 * (r - 0.5) + 0.1 * (m - 0.5);
    B.data[i] = B.data[i + 1] = B.data[i + 2] = Math.round(255 * h); B.data[i + 3] = 255;
  }
  ga.putImageData(A, 0, 0); gr.putImageData(Rg, 0, 0); gb.putImageData(B, 0, 0);
  let seed = 9;
  const rnd = () => (seed = (Math.imul(seed, 16807) % 2147483647 + 2147483647) % 2147483647) / 2147483647;
  for (let k = 0; k < N * N * 0.006; k++) {          // stones, also drawn across the edges so the tile joins up
    const x = rnd() * N, y = rnd() * N, rad = 0.6 + 1.6 * rnd(), light = rnd() > 0.35, sh = light ? 0.86 + 0.14 * rnd() : 0.45 + 0.2 * rnd();
    for (const dx of [-N, 0, N]) for (const dy of [-N, 0, N]) {
      const px = x + dx, py = y + dy;
      if (px < -4 || px > N + 4 || py < -4 || py > N + 4) continue;
      ga.fillStyle = `rgb(${Math.round(255 * sh)},${Math.round(255 * sh * 0.98)},${Math.round(255 * sh * 0.95)})`;
      ga.beginPath(); ga.arc(px, py, rad, 0, 2 * Math.PI); ga.fill();
      gr.fillStyle = light ? "rgb(150,150,150)" : "rgb(235,235,235)";       // stones polished smooth by the tyres
      gr.beginPath(); gr.arc(px, py, rad, 0, 2 * Math.PI); gr.fill();
      gb.fillStyle = light ? "rgb(235,235,235)" : "rgb(60,60,60)";
      gb.beginPath(); gb.arc(px, py, rad, 0, 2 * Math.PI); gb.fill();
    }
  }
  const tex = (c, srgb) => {
    const t = new THREE.CanvasTexture(c);
    t.wrapS = t.wrapT = THREE.RepeatWrapping;
    if (srgb) t.colorSpace = THREE.SRGBColorSpace;
    t.anisotropy = renderer.capabilities && renderer.capabilities.getMaxAnisotropy ? renderer.capabilities.getMaxAnisotropy() : 4;
    return t;
  };
  return { map: tex(alb, true), roughnessMap: tex(rgh, false), bumpMap: tex(bmp, false) };
}
const ROADS = { road: 1.0, pitlane: 1.0, runoff: 0.9 };    // the meshes that get it, and how strongly
function dressRoad(root) {
  let maps = null;
  root.traverse((o) => {
    if (!o.isMesh || !(o.name in ROADS) || !o.geometry || !o.geometry.attributes) return;
    maps = maps || asphaltMaps(512);
    const g = o.geometry, P = g.attributes.position, C = g.attributes.color, n = P.count, uv = new Float32Array(2 * n);
    for (let i = 0; i < n; i++) {
      const x = P.getX(i), z = P.getZ(i);
      uv[2 * i] = x / ASPHALT_M; uv[2 * i + 1] = z / ASPHALT_M;
      if (C) {                                      // a slow variation in colour: older and newer asphalt
        const f = 1 + 0.16 * (fbm(x / 45, z / 45) - 0.5) + 0.08 * (fbm(x / 11 + 100, z / 11) - 0.5);
        C.setXYZ(i, Math.min(1, C.getX(i) * f), Math.min(1, C.getY(i) * f), Math.min(1, C.getZ(i) * f));
      }
    }
    g.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
    if (C) C.needsUpdate = true;
    const m = o.material;
    m.map = maps.map; m.roughnessMap = maps.roughnessMap; m.roughness = 1.0;
    m.bumpMap = maps.bumpMap; m.bumpScale = 0.7 * ROADS[o.name];
    m.color.setScalar(1.22);                         // the grain map averages about 0.8
    m.envMapIntensity = 0.5;
    m.needsUpdate = true;
  });
}

const CASTS = new Set(["facades", "glass", "shops", "roofs", "stands", "garages", "walls", "pitwall", "gantry"]);

const camera = new THREE.PerspectiveCamera(45, seatW() / seatH(), 0.5, span * 12);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.maxPolarAngle = Math.PI * 0.49;
controls.autoRotateSpeed = 0.6;

const world = new THREE.Group();
scene.add(world);

function makeLabel(text, bg, opts) {      // opts: { tab: colour of a band down the left, edge: outline colour }
  const c = document.createElement("canvas");
  c.width = 128; c.height = 64;
  const g = c.getContext("2d");
  const shape = () => {
    g.beginPath();
    g.moveTo(12, 4); g.lineTo(116, 4); g.quadraticCurveTo(124, 4, 124, 12);
    g.lineTo(124, 52); g.quadraticCurveTo(124, 60, 116, 60); g.lineTo(12, 60);
    g.quadraticCurveTo(4, 60, 4, 52); g.lineTo(4, 12); g.quadraticCurveTo(4, 4, 12, 4);
  };
  g.fillStyle = bg || "rgba(10,15,21,0.82)";
  shape(); g.fill();
  const tab = opts && opts.tab, edge = opts && opts.edge;
  if (tab) { g.save(); shape(); g.clip(); g.fillStyle = tab; g.fillRect(4, 4, 13, 56); g.restore(); }
  if (edge) { g.lineWidth = 5; g.strokeStyle = edge; shape(); g.stroke(); }
  g.fillStyle = (opts && opts.ink) || "#ffffff";
  let size = 34;                          // smaller letters for a longer label, so it fits
  do { g.font = `bold ${size}px -apple-system, Helvetica, Arial, sans-serif`; size -= 2; }
  while (size > 14 && g.measureText(text).width > (tab ? 100 : 112));
  g.textAlign = "center"; g.textBaseline = "middle";
  g.fillText(text, tab ? 70 : 64, 34);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  const sprite = new THREE.Sprite(new THREE.SpriteMaterial({
    map: tex, depthTest: false, transparent: true, sizeAttenuation: false }));
  sprite.scale.set(0.05, 0.025, 1);
  sprite.renderOrder = 10;
  return sprite;
}

const labels = META.corners.map((c) => {
  const s = makeLabel("T" + c.label);
  s.userData.base = c;
  scene.add(s);
  return s;
});
let labelsOn = true;

// ------------------------------------------------------------ cars
const TEAM = [0x0c9ca8, 0xe35f3c];
const COMPOUND = { SOFT: 0xda291c, MEDIUM: 0xffd12e, HARD: 0xf0f0ec, INTERMEDIATE: 0x43b02a, WET: 0x0067ad };
const std = (color, rough, metal) => new THREE.MeshStandardMaterial({
  color, roughness: rough ?? 0.5, metalness: metal ?? 0.1, side: THREE.DoubleSide });

function loft(sections, ring) {          // a tube through [x, half-width, bottom, top] sections
  ring = ring || 16;
  const pos = [], idx = [], e = 0.6;
  for (const [x, hw, y0, y1] of sections) {
    const yc = (y0 + y1) / 2, hh = (y1 - y0) / 2;
    for (let i = 0; i < ring; i++) {
      const a = (i / ring) * Math.PI * 2, c = Math.cos(a), s = Math.sin(a);
      pos.push(x, yc + hh * Math.sign(s) * Math.pow(Math.abs(s), e),
               hw * Math.sign(c) * Math.pow(Math.abs(c), e));
    }
  }
  const S = sections.length;
  for (let k = 0; k < S - 1; k++) for (let i = 0; i < ring; i++) {
    const a = k * ring + i, b = k * ring + (i + 1) % ring;
    idx.push(a, a + ring, b, b, a + ring, b + ring);
  }
  for (const k of [0, S - 1]) {          // close the ends
    const [x, , y0, y1] = sections[k];
    const ci = pos.length / 3;
    pos.push(x, (y0 + y1) / 2, 0);
    for (let i = 0; i < ring; i++) idx.push(ci, k * ring + i, k * ring + (i + 1) % ring);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  g.setIndex(idx);
  g.computeVertexNormals();
  return g;
}
const at = (o, x, y, z) => { o.position.set(x, y, z); return o; };
const box = (w, h, d, x, y, z, m) => at(new THREE.Mesh(new THREE.BoxGeometry(w, h, d), m), x, y, z);
function rod(a, b, r, m) {
  const A = new THREE.Vector3(a[0], a[1], a[2]), B = new THREE.Vector3(b[0], b[1], b[2]);
  const dir = B.clone().sub(A);
  const o = new THREE.Mesh(new THREE.CylinderGeometry(r, r, dir.length(), 6), m);
  o.position.copy(A).add(B).multiplyScalar(0.5);
  o.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.normalize());
  return o;
}

// x forward (nose), y up, z to the right; metres, 5.6 m long
const BODY = [[2.78, 0.07, 0.20, 0.27], [2.40, 0.12, 0.17, 0.36], [1.90, 0.17, 0.15, 0.46],
  [1.30, 0.24, 0.12, 0.56], [0.70, 0.30, 0.10, 0.60], [0.10, 0.36, 0.10, 0.66],
  [-0.30, 0.38, 0.10, 0.92], [-0.70, 0.33, 0.10, 0.88], [-1.30, 0.24, 0.10, 0.66],
  [-1.90, 0.15, 0.12, 0.48], [-2.35, 0.09, 0.14, 0.36]];
const POD = [[0.55, 0.20, 0.12, 0.46], [0.20, 0.27, 0.10, 0.54], [-0.40, 0.25, 0.10, 0.50],
  [-1.00, 0.17, 0.10, 0.38], [-1.50, 0.08, 0.12, 0.26]];

// the car's surface, from the same sections the body is lofted through (smooth, so a decal laid
// a few millimetres off it sits just outside the faceted mesh)
function section(S, x) {                     // [half-width, bottom, top] at x
  for (let k = 0; k < S.length - 1; k++) {
    const [xa, ha, a0, a1] = S[k], [xb, hb, b0, b1] = S[k + 1];
    if (x <= xa && x >= xb) { const t = (xa - x) / (xa - xb); return [ha + t * (hb - ha), a0 + t * (b0 - a0), a1 + t * (b1 - a1)]; }
  }
  const e = x > S[0][0] ? S[0] : S[S.length - 1];
  return [e[1], e[2], e[3]];
}
function topY(S, x, z) {                     // height of the top surface at (x, z)
  const [hw, y0, y1] = section(S, x), yc = (y0 + y1) / 2, hh = (y1 - y0) / 2;
  const c = Math.min(1, Math.pow(Math.min(Math.abs(z) / hw, 1), 1 / 0.6));
  return yc + hh * Math.pow(Math.sqrt(1 - c * c), 0.6);
}
function sideZ(S, x, y) {                    // how far out the side is at (x, y)
  const [hw, y0, y1] = section(S, x), yc = (y0 + y1) / 2, hh = (y1 - y0) / 2;
  const s = Math.min(1, Math.pow(Math.min(Math.abs(y - yc) / hh, 1), 1 / 0.6));
  return hw * Math.pow(Math.sqrt(1 - s * s), 0.6);
}
function sheet(fn, nu, nv, mat) {            // a decal laid over a surface: fn(u, v) -> [x, y, z], u left to right
  const pos = [], uv = [], idx = [];         // and v bottom to top as it is read
  for (let j = 0; j <= nv; j++) for (let i = 0; i <= nu; i++) { pos.push(...fn(i / nu, j / nv)); uv.push(i / nu, j / nv); }
  for (let j = 0; j < nv; j++) for (let i = 0; i < nu; i++) {
    const a = j * (nu + 1) + i;
    idx.push(a, a + 1, a + nu + 2, a, a + nu + 2, a + nu + 1);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
  g.setIndex(idx);
  g.computeVertexNormals();
  return new THREE.Mesh(g, mat);
}
const lerp = (a, b, t) => a + (b - a) * t;
function decalTexture(text, wide, fill) {    // text with a dark edge, on a clear background
  const c = document.createElement("canvas");
  c.width = wide ? 512 : 256; c.height = 128;
  const g = c.getContext("2d");
  g.font = `900 ${wide ? 92 : 108}px -apple-system, Helvetica, Arial, sans-serif`;
  g.textAlign = "center"; g.textBaseline = "middle";
  g.lineWidth = 14; g.strokeStyle = "rgba(10,12,16,0.92)"; g.lineJoin = "round";
  g.strokeText(text, c.width / 2, 68);
  g.fillStyle = fill || "#ffffff";
  g.fillText(text, c.width / 2, 68);
  return new THREE.CanvasTexture(c);
}
function quad(p, mat) {                     // corners in order bottom-left, bottom-right, top-right, top-left
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(p.flat(), 3));
  g.setAttribute("uv", new THREE.Float32BufferAttribute([0, 0, 1, 0, 1, 1, 0, 1], 2));
  g.setIndex([0, 1, 2, 0, 2, 3]);
  g.computeVertexNormals();
  return new THREE.Mesh(g, mat);
}
const POD_Z = 0.55, OFF = 0.008;
function livery(car, number, code, fill) {  // race number and driver code; `fill` tells teammates apart
  const decals = [];
  const mat = (tex) => {
    const m = new THREE.MeshStandardMaterial({ color: 0xffffff, map: tex, transparent: true, roughness: 0.45, metalness: 0.05,
      side: THREE.DoubleSide, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -2 });
    decals.push(m);
    return m;
  };
  if (number) {
    const n = mat(decalTexture(String(number), false, fill));
    // on top of the nose, read from behind the car (up the page = forwards, +x; right = +z)
    car.add(sheet((u, v) => { const x = lerp(1.24, 1.88, v), z = lerp(-0.13, 0.13, u); return [x, topY(BODY, x, z) + OFF, z]; }, 6, 6, n));
    // big on both sidepods, read from that side (+z side: right = forwards)
    for (const sd of [1, -1]) {
      car.add(sheet((u, v) => {
        const x = sd > 0 ? lerp(-0.30, 0.36, u) : lerp(0.36, -0.30, u), y = lerp(0.16, 0.46, v);
        return [x, y, sd * (POD_Z + sideZ(POD, x, y) + OFF)];
      }, 8, 6, n));
      // and smaller on the engine cover, above the pods
      car.add(sheet((u, v) => {
        const x = sd > 0 ? lerp(-0.86, -0.30, u) : lerp(-0.30, -0.86, u), y = lerp(0.57, lerp(0.77, 0.82, (x + 0.86) / 0.56), v);
        return [x, y, sd * (sideZ(BODY, x, y) + OFF)];
      }, 6, 6, n));
      // on the outside of each rear-wing endplate
      const zp = sd * 0.539, xs = sd > 0 ? [-2.76, -2.34] : [-2.34, -2.76];
      car.add(quad([[xs[0], 0.60, zp], [xs[1], 0.60, zp], [xs[1], 0.82, zp], [xs[0], 0.82, zp]], n));
    }
  }
  if (code) {                               // across the top of the rear wing, read from behind
    const c = mat(decalTexture(code, true, fill));
    car.add(quad([[-2.59, 0.973, -0.40], [-2.59, 0.973, 0.40], [-2.41, 0.973, 0.40], [-2.41, 0.973, -0.40]], c));
  }
  return decals;
}
function buildCar(colour, compound, look) {  // look: { accent } marks one car of a team apart from the other
  const car = new THREE.Group();
  const body = std(colour, 0.35, 0.25);
  const trim = std(new THREE.Color(colour).multiplyScalar(0.55), 0.4, 0.2);
  const carbon = std(0x1c2026, 0.6, 0.2), wing = std(0xe8ecf0, 0.5, 0.1);
  const tyre = std(0x161616, 0.92, 0), rim = std(0x2b2f35, 0.35, 0.8), black = std(0x050505, 0.8, 0);
  const accent = look ? std(look.accent, 0.4, 0.15) : carbon;
  car.add(new THREE.Mesh(loft(BODY), body));
  for (const s of [-1, 1]) {
    const pod = new THREE.Mesh(loft(POD), body); pod.position.z = POD_Z * s; car.add(pod);
    // the undercut along the bottom of each pod, in a darker shade of the team colour
    const under = new THREE.Mesh(loft(POD.map(([x, hw, y0, y1]) => [x, hw + 0.008, y0 - 0.004, y0 + 0.42 * (y1 - y0)])), trim);
    under.position.z = POD_Z * s; car.add(under);
  }
  car.add(box(3.7, 0.04, 1.55, -0.15, 0.06, 0, carbon));                    // floor
  car.add(box(0.62, 0.03, 0.42, 0.40, 0.645, 0, black));                    // cockpit opening
  const helmet = at(new THREE.Mesh(new THREE.SphereGeometry(0.125, 16, 12), std(0xf4f4f4, 0.3, 0.1)), 0.32, 0.74, 0);
  car.add(helmet);
  const visor = box(0.05, 0.05, 0.16, 0.44, 0.75, 0, black);
  car.add(visor);
  const arc = Math.PI + 0.6;                                                // halo
  const hg = new THREE.TorusGeometry(0.30, 0.022, 8, 24, arc);
  hg.rotateX(-Math.PI / 2); hg.rotateY(-arc / 2);
  car.add(at(new THREE.Mesh(hg, accent), 0.38, 0.86, 0));
  car.add(rod([0.68, 0.86, 0], [0.95, 0.58, 0], 0.025, accent));
  for (const s of [-1, 1]) car.add(rod([0.29, 0.86, 0.287 * s], [0.18, 0.64, 0.28 * s], 0.022, accent));
  if (look) {
    car.add(box(0.12, 0.05, 0.30, -0.40, 0.935, 0, accent));                // camera pod on the airbox
    car.add(new THREE.Mesh(loft([[2.786, 0.076, 0.196, 0.276], [2.55, 0.106, 0.176, 0.331]]), accent));   // nose tip
    const stripe = std(look.accent, 0.4, 0.15);                             // down the middle of the nose and engine cover
    stripe.polygonOffset = true; stripe.polygonOffsetFactor = -2;
    const spine = (xa, xb) => sheet((u, v) => { const x = lerp(xa, xb, v), [hw] = section(BODY, x), z = lerp(-1, 1, u) * Math.min(0.05, 0.45 * hw);
                                                return [x, topY(BODY, x, z) + OFF, z]; }, 2, 16, stripe);
    car.add(spine(-2.30, -0.32));
    car.add(spine(1.92, 2.55));
  }
  car.add(box(0.42, 0.035, 1.96, 2.62, 0.09, 0, wing));                     // front wing
  car.add(box(0.26, 0.03, 1.80, 2.48, 0.15, 0, wing));
  car.add(box(0.22, 0.03, 1.60, 2.36, 0.20, 0, trim));
  for (const s of [-1, 1]) car.add(box(0.62, 0.26, 0.025, 2.56, 0.18, 0.99 * s, trim));
  for (const s of [-1, 1]) car.add(box(0.50, 0.66, 0.025, -2.55, 0.68, 0.52 * s, trim));   // rear wing
  car.add(box(0.30, 0.04, 1.04, -2.58, 0.84, 0, wing));
  car.add(box(0.20, 0.04, 1.04, -2.50, 0.95, 0, wing));
  car.add(box(0.18, 0.03, 0.80, -2.52, 0.42, 0, carbon));
  car.add(box(0.10, 0.40, 0.03, -2.50, 0.62, 0, carbon));
  for (const s of [-1, 1]) {                                                // mirrors
    car.add(rod([0.95, 0.60, 0.30 * s], [0.95, 0.66, 0.46 * s], 0.012, carbon));
    car.add(box(0.06, 0.06, 0.14, 0.95, 0.68, 0.52 * s, carbon));
  }
  const wheels = [];
  for (const [x, z, w, front] of [[1.80, 0.80, 0.37, true], [1.80, -0.80, 0.37, true],
                                  [-1.82, 0.78, 0.41, false], [-1.82, -0.78, 0.41, false]]) {
    const steer = at(new THREE.Group(), x, 0.36, z);
    const spin = new THREE.Group();
    steer.add(spin);
    const tg = new THREE.CylinderGeometry(0.36, 0.36, w, 28); tg.rotateX(Math.PI / 2);
    spin.add(new THREE.Mesh(tg, tyre));
    const rg = new THREE.CylinderGeometry(0.23, 0.23, w + 0.012, 20); rg.rotateX(Math.PI / 2);
    spin.add(new THREE.Mesh(rg, look ? accent : rim));                      // rims in the accent colour
    spin.add(box(0.40, 0.05, w + 0.03, 0, 0, 0, black));                    // makes the spin visible
    const ring = new THREE.Mesh(new THREE.TorusGeometry(0.30, 0.016, 6, 36),
                                std(COMPOUND[compound] ?? 0x888888, 0.6, 0));
    ring.position.z = Math.sign(z) * (w / 2 + 0.003);
    spin.add(ring);
    car.add(steer);
    wheels.push({ steer, spin, front });
    const sz = Math.sign(z), hubZ = (Math.abs(z) - 0.18) * sz;              // wishbones
    car.add(rod([front ? 1.55 : -1.55, 0.40, 0.17 * sz], [x, 0.40, hubZ], 0.018, carbon));
    car.add(rod([x + (front ? 0.15 : -0.23), 0.24, 0.15 * sz], [x, 0.26, hubZ], 0.018, carbon));
  }
  car.rotation.order = "YZX";
  return { car, wheels, hide: [helmet, visor] };
}

// teammates: the lower race number has black on the halo, camera pod, nose tip, rims and a stripe
// down the car, the other fluorescent yellow (as the camera pods are in F1), and its numbers in yellow
const MATE = [{ accent: 0x15171a, fill: "#ffffff" }, { accent: 0xe6ff1f, fill: "#e6ff1f" }];
const ROLE = ["rgba(12,156,168,0.92)", "rgba(227,95,60,0.92)"];
const hex = (c) => (typeof c === "string" && /^#?[0-9a-f]{6}$/i.test(c) ? parseInt(c.replace("#", ""), 16) : null);
function makeCar(c, j) {                    // in its team's colour when the data says what that is
  const look = MATE[c.mate ? 1 : 0];
  const m = buildCar(hex(c.colour) ?? TEAM[j % 2], (c.compound || "").toUpperCase(), look);
  m.decals = livery(m.car, c.number, c.code, look.fill);
  m.data = c;
  m.spinAngle = 0;
  // the name plate in the car's own colour (dark letters on a light colour), with a band down the
  // left in the colour the command center uses for this driver, and a yellow edge for the teammate
  // whose car has the yellow markings
  const col = hex(c.colour);
  if (col != null) {
    const r = (col >> 16) & 255, g_ = (col >> 8) & 255, b = col & 255;
    const light = (0.2126 * r + 0.7152 * g_ + 0.0722 * b) / 255 > 0.6;
    m.label = makeLabel(c.code, `rgba(${r},${g_},${b},0.95)`, { tab: ROLE[j % 2], ink: light ? "#0b1117" : "#ffffff",
                                                                edge: c.mate ? "#e6ff1f" : null });
  } else m.label = makeLabel(c.code, ROLE[j % 2]);
  scene.add(m.car);
  scene.add(m.label);
  m.mats = [];                              // every material of the car, for the ghost view
  m.car.traverse((o) => {
    if (o.material && !m.mats.includes(o.material) && !m.decals.includes(o.material)) m.mats.push(o.material);
    if (o.isMesh && !m.decals.includes(o.material)) o.castShadow = true;
  });
  return m;
}
const cars = [];
CARS.forEach((c, j) => cars.push(makeCar(c, j)));
const lapEnd = () => (CARS.length ? Math.max(...CARS.map((c) => Math.min(c.lap, (c.n - 1) * c.dt))) : 0);
let tEnd = lapEnd();
let ghostOn = false;
function applyGhost() {                   // the car you are not following becomes see-through
  cars.forEach((m, j) => {
    const ghost = ghostOn && j !== state.follow;
    for (const mat of m.mats) {
      mat.transparent = ghost;
      mat.opacity = ghost ? 0.35 : 1;
      mat.depthWrite = !ghost;
      mat.needsUpdate = true;
    }
    for (const mat of m.decals || []) mat.opacity = ghost ? 0.35 : 1;
  });
}
const state = { t: 0, playing: false, speed: 1, mode: "orbit", follow: 0, last: performance.now(),
                offset: [0, 0], loop: null };          // offset: seconds added to each car's clock; loop: {t0, t1}
const clk = (j) => state.t + (state.offset[j] || 0);
window.__viewer = { state, cars, camera };

// a target car on the first driver's own line, run on a clock the page gives it:
// spec.t[i] = when the target reaches distance i * spec.step
let target = null;
function setTarget(spec) {
  if (!spec) {
    if (target) { target.m.car.visible = false; target.m.label.visible = false; }
    target = null;
    if (trail) trail.visible = false;
    updateTimer(true);
    return;
  }
  let m = target ? target.m : (window.__targetCar || null);
  if (!m) {
    m = buildCar(0xb07cff, (CARS[0] && CARS[0].compound || "").toUpperCase());
    m.spinAngle = 0;
    m.label = makeLabel(spec.label || "TARGET", "rgba(176,124,255,0.92)");
    m.car.traverse((o) => {
      if (o.material) { o.material.transparent = true;            // this car's own materials
                        o.material.opacity = 0.45; o.material.depthWrite = false; }
    });
    scene.add(m.car); scene.add(m.label);
    window.__targetCar = m;
  }
  m.car.visible = m.label.visible = true;
  target = { t: spec.t, step: spec.step, m, title: spec.title || "" };
  if (cars.length) placeCars(0);
  updateTimer(true);
}
// the target's timer, top middle: its lap clock, and how far it is ahead of (▲) or behind (▼) the
// driver in the seat at the point the driver has reached; its name plate says the same
let timerAt = 0, plateText = "";
function updateTimer(now) {
  const box = $("tgt-timer");
  if (!box) return;
  const on = !!(target && cars[0] && cars[0].s);
  box.style.display = on ? "block" : "none";
  $("banner").style.top = on ? (state.mode === "cockpit" ? "140px" : "84px") : "12px";
  if (!on) return;
  const t = performance.now();
  if (!now && t - timerAt < 50) return;
  timerAt = t;
  const c0 = cars[0].data, L = c0.L || c0.d[c0.n - 1], tLap = targetTimeAt(L), mine = clk(0) - (state.offset[0] || 0);
  const done = mine >= c0.lap;
  const g = done ? c0.lap - tLap : mine - targetTimeAt(Math.min(cars[0].s.d, L));     // > 0: the target is ahead
  $("tt-mode").textContent = target.title || "";
  const fmt3 = (x) => { const m = Math.floor(x / 60); return m + ":" + (x - 60 * m).toFixed(3).padStart(6, "0"); };
  $("tt-clock").textContent = fmt3(Math.min(Math.max(state.t, 0), tLap));
  const dl = $("tt-delta");
  dl.textContent = Math.abs(g) < 0.0005 ? "±0.000" : (g > 0 ? "▲ " : "▼ ") + Math.abs(g).toFixed(3);
  dl.classList.toggle("behind", g < -0.0005);
  $("tt-sub").textContent = state.t >= tLap ? `finished · ${Math.abs(c0.lap - tLap).toFixed(3)} s ${c0.lap >= tLap ? "ahead of" : "behind"} ${c0.code}'s lap`
                                           : `${g >= 0 ? "ahead of" : "behind"} ${c0.code} where ${c0.code} is now`;
  const text = Math.abs(g) < 0.005 ? "TARGET ±0.00" : `TARGET ${g > 0 ? "▲" : "▼"}${Math.abs(g).toFixed(2)}`;
  if (text !== plateText && (now || t - (updateTimer.plateAt || 0) > 200)) {
    updateTimer.plateAt = t; plateText = text;
    setTargetLabel(text, g < -0.005 ? "rgba(214,64,64,0.92)" : "rgba(176,124,255,0.92)");
  }
}
function setTargetLabel(text, bg) {     // the target's name plate, e.g. how far it is ahead or behind
  const m = window.__targetCar;
  if (!m) return;
  const fresh = makeLabel(text, bg || "rgba(176,124,255,0.92)"), old = m.label.material.map;
  m.label.material.map = fresh.material.map;
  m.label.material.needsUpdate = true;
  if (old && old.dispose) old.dispose();
}
// ------------------------------------------------------------ pedal ribbons: what each driver is doing with the pedals
// A ribbon behind each car, coloured by its own telemetry: green on the throttle (brighter towards
// full throttle), red on the brake, grey coasting. "road" lays them on the road beside each car's path
// (the first car's on one side, the second's on the other); "tron" stands them up as walls behind
// the cars, the first car's low and the second's above it, so the two can be read where the paths
// overlap. A thin edge in each driver's command-center colour says whose ribbon it is.
// The feed's brake channel is on or off (no pressure), so red shows where and how long, not how hard.
const PEDAL_TRAIL_N = 161, PEDAL_STEP = 2;
const pedal = { mode: "off", length: 250 };     // length in metres behind the car, or "lap" for the whole lap
let pedalObjs = [], pedalKey = "";
const ROLE_RGB = [[0.05, 0.61, 0.66], [0.89, 0.37, 0.24]];
function pedalColour(thr, brk) {
  if (brk > 10) return [1.0, 0.17, 0.13];
  const k = Math.pow(Math.max(0, Math.min(1, thr / 100)), 1.6);
  return [0.42 + (0.10 - 0.42) * k, 0.44 + (0.98 - 0.44) * k, 0.48 + (0.30 - 0.48) * k];
}
function pedalAt(c, t) {                  // throttle and brake at time t on car c's lap
  const f = Math.max(0, Math.min(c.n - 1.001, t / c.dt)), i = Math.floor(f), u = f - i;
  return [c.thr[i] + (c.thr[i + 1] - c.thr[i]) * u, c.brk[Math.round(f)]];
}
function pedalStrip(n) {                  // a strip n points long, two vertices across, colour with alpha
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(new Float32Array(n * 2 * 3), 3));
  g.setAttribute("color", new THREE.Float32BufferAttribute(new Float32Array(n * 2 * 4), 4));
  const idx = [];
  for (let i = 0; i < n - 1; i++) { const a = 2 * i; idx.push(a, a + 1, a + 3, a, a + 3, a + 2); }
  g.setIndex(idx);
  const mesh = new THREE.Mesh(g, new THREE.MeshBasicMaterial({ color: 0xffffff, vertexColors: true, transparent: true,
    depthWrite: false, side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: -12 }));
  mesh.frustumCulled = false;
  mesh.name = "pedal-ribbon";
  scene.add(mesh);
  return mesh;
}
function pedalClear() {
  for (const o of pedalObjs) for (const m of [o.ribbon, o.edge]) { scene.remove(m); if (m.geometry.dispose) m.geometry.dispose(); }
  pedalObjs = [];
}
// where the ribbon of car j goes at a point: two vertices across it
function pedalVerts(p, j, part) {
  const ax = Math.sin(p.yaw), az = Math.cos(p.yaw), y = p.y * ex, side = j === 0 ? -1 : 1;
  if (pedal.mode === "road") {
    const o = side * 1.0, a = part === "edge" ? o + side * 0.45 : o - 0.45, b = part === "edge" ? o + side * 0.70 : o + 0.45;
    return [p.x + ax * a, y + 0.07, p.z + az * a, p.x + ax * b, y + 0.07, p.z + az * b];
  }
  const o = side * 0.3, base = j === 0 ? 0.3 : 1.35;                    // tron: walls, one above the other
  const y0 = y + (part === "edge" ? base + 0.72 : base), y1 = y + (part === "edge" ? base + 0.82 : base + 0.72);
  return [p.x + ax * o, y0, p.z + az * o, p.x + ax * o, y1, p.z + az * o];
}
function pedalFill(o, j, pts) {
  for (const [mesh, part] of [[o.ribbon, "ribbon"], [o.edge, "edge"]]) {
    const P = mesh.geometry.attributes.position.array, C = mesh.geometry.attributes.color.array;
    pts.forEach((p, k) => {
      P.set(pedalVerts(p, j, part), k * 6);
      const c = part === "edge" ? ROLE_RGB[j % 2] : pedalColour(p.thr, p.brk), a = part === "edge" ? p.a * 0.95 : p.a;
      C.set([c[0], c[1], c[2], a, c[0], c[1], c[2], a], k * 8);
    });
    mesh.geometry.attributes.position.needsUpdate = true;
    mesh.geometry.attributes.color.needsUpdate = true;
  }
}
function pedalPoints(c, d0, d1, n, fade) {  // n points from distance d0 to d1 along car c's own lap
  const pts = [];
  for (let k = 0; k < n; k++) {
    const d = d0 + (d1 - d0) * (n > 1 ? k / (n - 1) : 0), t = timeAt(c, Math.max(0, d)), s = sample(c, t), [thr, brk] = pedalAt(c, t);
    pts.push({ x: s.x, y: s.y, z: s.z, yaw: s.yaw, thr, brk, a: fade ? 0.92 * Math.pow(n > 1 ? k / (n - 1) : 1, 1.2) : 0.85 });
  }
  return pts;
}
function updatePedals() {
  const on = pedal.mode !== "off" && cars.length;
  const key = on ? `${pedal.mode}|${pedal.length}|${cars.map((m) => m.data.code).join(",")}` : "";
  if (key !== pedalKey) {                   // a different set-up: new strips
    pedalClear();
    pedalKey = key;
    if (!on) return;
    cars.forEach((m) => {
      const n = pedal.length === "lap" ? Math.ceil((m.data.L || m.data.d[m.data.n - 1]) / PEDAL_STEP) + 1 : PEDAL_TRAIL_N;
      pedalObjs.push({ ribbon: pedalStrip(n), edge: pedalStrip(n), n, ex: null });
    });
  }
  if (!on) return;
  cars.forEach((m, j) => {
    const o = pedalObjs[j];
    if (!o || !m.s) return;
    if (pedal.length === "lap") {             // the whole lap: drawn once (again when the elevation changes)
      if (o.ex === ex) return;
      o.ex = ex;
      pedalFill(o, j, pedalPoints(m.data, 0, m.data.L || m.data.d[m.data.n - 1], o.n, false));
    } else {
      const d = Math.min(m.s.d, m.data.L || 1e9);
      pedalFill(o, j, pedalPoints(m.data, d - pedal.length, d, o.n, true));
    }
  });
}
function pedalWho() {                     // the key: which ribbon is which driver's
  const w = $("p-who");
  if (!w) return;
  const where = pedal.mode === "tron" ? ["low", "high"] : ["one side", "the other"];
  w.innerHTML = cars.map((m, j) => `<span style="color:rgb(${ROLE_RGB[j % 2].map((v) => Math.round(255 * v)).join(",")})">${m.data.code}</span> ${where[j]}`).join(" · ");
}
function setPedals(spec) {                  // { mode: "off" | "road" | "tron", length: metres | "lap" }
  if (spec && spec.mode) pedal.mode = spec.mode;
  if (spec && spec.length) pedal.length = spec.length === "lap" ? "lap" : Number(spec.length);
  for (const k of ["off", "road", "tron"]) { const b = $("p-" + k); if (b) b.classList.toggle("on", pedal.mode === k); }
  const sel = $("p-len"); if (sel) sel.value = String(pedal.length);
  const key = $("p-key"); if (key) key.style.display = pedal.mode === "off" ? "none" : "";
  pedalWho();
  updatePedals();
}

// a fading trail on the road behind the target car, over the last `length` metres it drove
const TRAIL_N = 91;
let trail = null, trailOn = true, trailLen = 180;
function setTrail(spec) {               // { on, length }
  if (spec && "on" in spec) trailOn = !!spec.on;
  if (spec && spec.length) trailLen = spec.length;
  placeCars(0);
}
function makeTrail() {
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(new Float32Array(TRAIL_N * 2 * 3), 3));
  const col = new Float32Array(TRAIL_N * 2 * 4);
  for (let i = 0; i < TRAIL_N; i++) {     // purple, fading out towards the tail
    const a = 0.92 * Math.pow(i / (TRAIL_N - 1), 1.4);
    for (const k of [0, 1]) col.set([0.69, 0.49, 1.0, a], (2 * i + k) * 4);
  }
  g.setAttribute("color", new THREE.Float32BufferAttribute(col, 4));
  const idx = [];
  for (let i = 0; i < TRAIL_N - 1; i++) { const a = 2 * i; idx.push(a, a + 1, a + 3, a, a + 3, a + 2); }
  g.setIndex(idx);
  const mesh = new THREE.Mesh(g, new THREE.MeshBasicMaterial({ color: 0xffffff, vertexColors: true, transparent: true,
    depthWrite: false, side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: -12 }));
  mesh.frustumCulled = false;
  mesh.name = "target-trail";
  scene.add(mesh);
  return mesh;
}
function updateTrail(dT) {
  const show = !!(target && cars[0] && trailOn);
  if (!trail && !show) return;
  if (!trail) trail = makeTrail();
  trail.visible = show;
  if (!show) return;
  const P = trail.geometry.attributes.position.array, c0 = cars[0].data;
  for (let i = 0; i < TRAIL_N; i++) {
    const d = Math.max(0, dT - trailLen * (1 - i / (TRAIL_N - 1)));
    const s = sample(c0, timeAt(c0, d)), ax = Math.sin(s.yaw), az = Math.cos(s.yaw), w = 0.32, y = s.y * ex + 0.08;
    P.set([s.x - w * ax, y, s.z - w * az, s.x + w * ax, y, s.z + w * az], i * 6);
  }
  trail.geometry.attributes.position.needsUpdate = true;
}
function targetTimeAt(d) {
  const T = target.t, f = Math.max(0, Math.min(d / target.step, T.length - 1.0001));
  const i = Math.floor(f);
  return T[i] + (T[i + 1] - T[i]) * (f - i);
}
function targetDistance(t) {
  const T = target.t, n = T.length;
  if (t <= T[0]) return 0;
  if (t >= T[n - 1])                       // past the end of its clock: carry on at its last speed
    return (n - 1) * target.step + (t - T[n - 1]) * target.step / Math.max(T[n - 1] - T[n - 2], 1e-3);
  let lo = 0, hi = T.length - 1;
  while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (T[mid] < t) lo = mid; else hi = mid; }
  return (lo + (t - T[lo]) / Math.max(T[hi] - T[lo], 1e-6)) * target.step;
}
let message = null;
function setMessage(text, colour) {
  message = text ? { text, colour: colour || "#b07cff" } : null;
  W.msg.textContent = text || "";
  W.msg.setAttribute("display", text ? "" : "none");
  W.msgBg.setAttribute("display", text ? "" : "none");
  if (text) W.msgBg.setAttribute("fill", message.colour);
  const b = $("banner");
  b.textContent = text || "";
  b.style.borderColor = message ? message.colour : "";
  b.style.display = text && state.mode !== "cockpit" ? "block" : "none";
}

// ------------------------------------------------------------ elevation and views
let ex = 1;
function setElevation(v) {
  ex = v;
  world.scale.y = ex;
  for (const s of labels) {
    const c = s.userData.base;
    s.position.set(c.x, c.y * ex + 12, c.z);          // glTF: y is up
  }
  $("exv").textContent = ex + "×";
}

function view(kind) {
  if (state.mode !== "orbit") setMode("orbit");
  const h = span;
  if (kind === "top") camera.position.set(0, h * 1.25, h * 0.001);
  else if (kind === "low") camera.position.set(h * 0.55, h * 0.12, h * 0.55);
  else camera.position.set(h * 0.3, h * 0.55, h * 0.75);
  controls.target.set(0, 0, 0);
  controls.update();
  for (const id of ["angled", "top", "low"])
    $(id).classList.toggle("on", id === kind);
}

const raw = atob($("glb").textContent.trim());
const bytes = new Uint8Array(raw.length);
for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
new GLTFLoader().parse(bytes.buffer, "", (gltf) => {
  gltf.scene.traverse((o) => {
    if (!o.isMesh) return;
    o.castShadow = CASTS.has(o.name);
    o.receiveShadow = o.name !== "water" && o.name !== "fence";
  });
  try { dressRoad(gltf.scene); } catch (e) { console.warn("road surface left plain:", e); }
  world.add(gltf.scene);
  window.__trackReady = true;
  status.textContent = "";
}, (err) => {
  window.__trackReady = true;
  status.textContent = "Couldn't read the track model: " + (err && err.message ? err.message : err);
});

// ------------------------------------------------------------ replay
// ------------------------------------------------------------ steering wheel (cockpit view)
const NS = "http://www.w3.org/2000/svg";
function el(tag, attrs, parent, text) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (text !== undefined) e.textContent = text;
  if (parent) parent.appendChild(e);
  return e;
}
const WHEEL_BODY = "M118,34 Q320,6 522,34 L580,54 Q606,64 609,96 L616,300 Q618,352 572,354 L520,354 " +
  "Q490,352 488,318 L482,252 Q476,232 454,232 L186,232 Q164,232 158,252 L152,318 Q150,352 120,354 " +
  "L68,354 Q22,352 24,300 L31,96 Q34,64 60,54 Z";
const GRIP = "M34,122 Q36,100 62,97 L126,97 Q150,99 150,124 L146,320 Q144,350 118,350 L70,350 Q30,348 30,305 Z";
const LED_ON = (i) => (i < 5 ? "#3cf07c" : i < 10 ? "#ff3434" : "#5584ff");
const W = {};
function buildWheel() {
  const g = $("wheelg");
  el("path", { d: WHEEL_BODY, fill: "url(#carbon)", stroke: "#030405", "stroke-width": 2.5 }, g);
  el("path", { d: WHEEL_BODY, fill: "url(#weave)" }, g);
  W.accent = el("path", { d: "M130,40 Q320,14 510,40", fill: "none", "stroke-width": 4, "stroke-linecap": "round" }, g);
  for (const flip of [false, true]) {
    const grip = el("g", flip ? { transform: "translate(640,0) scale(-1,1)" } : {}, g);
    el("path", { d: GRIP, fill: "url(#grip)", stroke: "#0a0b0d", "stroke-width": 2 }, grip);
    for (let y = 130; y < 340; y += 13)
      el("line", { x1: 40, y1: y, x2: 142, y2: y + 2, stroke: "#0b0d0f", "stroke-width": 2.2, opacity: 0.7 }, grip);
    el("circle", { cx: 96, cy: 76, r: 13, fill: "#262a30", stroke: "#0a0b0d", "stroke-width": 2 }, grip);
    for (let k = 0; k < 10; k++) {
      const a = (k / 10) * Math.PI * 2;
      el("line", { x1: 96 + 9 * Math.cos(a), y1: 76 + 9 * Math.sin(a), x2: 96 + 13 * Math.cos(a), y2: 76 + 13 * Math.sin(a),
                   stroke: "#7c8792", "stroke-width": 1.4 }, grip);
    }
  }
  W.leds = [];
  for (let i = 0; i < 15; i++)
    W.leds.push(el("circle", { cx: 180 + i * 20, cy: 47, r: 6.5, fill: "#22262b", stroke: "#050607", "stroke-width": 1.6 }, g));
  el("rect", { x: 212, y: 60, width: 216, height: 144, rx: 13, fill: "#0d1013", stroke: "#3b424b", "stroke-width": 3 }, g);
  el("rect", { x: 221, y: 68, width: 198, height: 128, rx: 6, fill: "#020407" }, g);
  const mono = "ui-monospace, Menlo, monospace", sans = "-apple-system, Helvetica, Arial, sans-serif";
  el("text", { x: 229, y: 82, fill: "#8a96a3", "font-size": 9, "font-family": sans, "font-weight": 700 }, g, "LAP");
  W.lap = el("text", { x: 250, y: 82, fill: "#e9eef3", "font-size": 11, "font-family": mono }, g, "0:00.0");
  W.delta = el("text", { x: 411, y: 82, fill: "#e9eef3", "font-size": 12, "font-family": mono, "font-weight": 700, "text-anchor": "end" }, g, "+0.000");
  W.deltaVs = el("text", { x: 357, y: 81, fill: "#8a96a3", "font-size": 7.5, "font-family": sans, "font-weight": 700, "text-anchor": "end" }, g, "");
  W.msgBg = el("rect", { x: 225, y: 89, width: 190, height: 16, rx: 3, fill: "#b07cff", display: "none" }, g);
  W.msg = el("text", { x: 320, y: 101, fill: "#0b0d10", "font-size": 10.5, "font-family": sans, "font-weight": 800, "text-anchor": "middle", display: "none" }, g, "");
  W.gear = el("text", { x: 320, y: 158, fill: "#ffffff", "font-size": 66, "font-family": mono, "font-weight": 700, "text-anchor": "middle" }, g, "N");
  W.speed = el("text", { x: 262, y: 136, fill: "#ffffff", "font-size": 24, "font-family": mono, "font-weight": 700, "text-anchor": "middle" }, g, "0");
  el("text", { x: 262, y: 149, fill: "#8a96a3", "font-size": 8, "font-family": sans, "font-weight": 700, "text-anchor": "middle" }, g, "KM/H");
  W.rpm = el("text", { x: 378, y: 136, fill: "#ffffff", "font-size": 17, "font-family": mono, "font-weight": 700, "text-anchor": "middle" }, g, "");
  W.rpmLabel = el("text", { x: 378, y: 149, fill: "#8a96a3", "font-size": 8, "font-family": sans, "font-weight": 700, "text-anchor": "middle" }, g, "RPM");
  for (const [y, label] of [[170, "THR"], [182, "BRK"]]) {
    el("text", { x: 229, y: y + 6, fill: "#8a96a3", "font-size": 7.5, "font-family": sans, "font-weight": 700 }, g, label);
    el("rect", { x: 250, y, width: 160, height: 7, rx: 2, fill: "#161a1f" }, g);
  }
  W.thr = el("rect", { x: 250, y: 170, width: 0, height: 7, rx: 2, fill: "#2BB35A" }, g);
  W.brk = el("rect", { x: 250, y: 182, width: 0, height: 7, rx: 2, fill: "#D93636" }, g);
  W.drsBox = el("rect", { x: 302, y: 72, width: 36, height: 14, rx: 3, fill: "#161a1f", stroke: "#2b3138" }, g);
  W.drs = el("text", { x: 320, y: 83, fill: "#56606b", "font-size": 9.5, "font-family": sans, "font-weight": 800, "text-anchor": "middle" }, g, "DRS");
  const buttons = [[193, 88, "#f5c518", "N"], [193, 126, "#2fbf5b", "PL"], [193, 164, "#2f7df0", "BB−"],
                   [447, 88, "#e8333a", "RAD"], [447, 126, "#ff8a1f", "BOX"], [447, 164, "#2f7df0", "BB+"],
                   [151, 104, "#e9edf1", "DRS"], [151, 146, "#9b59f0", "MK"],
                   [489, 104, "#e9edf1", "OT"], [489, 146, "#2fbf5b", "OK"]];
  for (const [x, y, c, label] of buttons) {
    el("circle", { cx: x, cy: y, r: 11.5, fill: "#07080a" }, g);
    el("circle", { cx: x, cy: y, r: 9.5, fill: c }, g);
    el("circle", { cx: x, cy: y, r: 9.5, fill: "url(#shine)" }, g);
    el("text", { x, y: y + 22, fill: "#c9d0d7", "font-size": 7.5, "font-family": sans, "font-weight": 700, "text-anchor": "middle" }, g, label);
  }
  const dials = [[252, 284, "#4d9fff", "STRAT", 4], [320, 292, "#e9edf1", "DIFF", 7], [388, 284, "#7fd87f", "BRK", 2]];
  for (const [x, y, c, label, pos] of dials) {
    el("text", { x, y: y - 34, fill: "#c9d0d7", "font-size": 7.5, "font-family": sans, "font-weight": 700, "text-anchor": "middle" }, g, label);
    el("circle", { cx: x, cy: y, r: 27, fill: "#121519", stroke: "#2c3238", "stroke-width": 2 }, g);
    for (let k = 0; k < 12; k++) {
      const a = (-140 + (k * 280) / 11) * Math.PI / 180;
      el("text", { x: x + 21 * Math.sin(a), y: y - 21 * Math.cos(a) + 2.6, fill: c, "font-size": 6.5, "font-family": sans,
                   "font-weight": 700, "text-anchor": "middle" }, g, String(k + 1));
    }
    el("circle", { cx: x, cy: y, r: 14, fill: "#2a2f35", stroke: "#08090b", "stroke-width": 2 }, g);
    const a = (-140 + (pos * 280) / 11) * Math.PI / 180;
    el("line", { x1: x, y1: y, x2: x + 12 * Math.sin(a), y2: y - 12 * Math.cos(a), stroke: c, "stroke-width": 3, "stroke-linecap": "round" }, g);
  }
}
buildWheel();

function rpmRange(c) {                    // shift lights run over the top 1,800 rpm of this lap
  if (!c.rpm) return null;
  if (!c._rpmTop) {
    const v = c.rpm.filter((x) => x > 0).sort((a, b) => a - b);
    c._rpmTop = v.length ? v[Math.floor(v.length * 0.99)] : 0;
  }
  return c._rpmTop > 0 ? [c._rpmTop - 1800, c._rpmTop - 80] : null;
}

function updateWheel(m, o) {
  const s = m.s, c = m.data;
  const angle = Math.max(-110, Math.min(110, (-s.steer * 180 / Math.PI) * 5));   // ~5:1 steering ratio
  $("wheelg").setAttribute("transform", `rotate(${angle.toFixed(2)} 320 132)`);
  const range = rpmRange(c);
  const frac = range && s.rpm != null ? (s.rpm - range[0]) / (range[1] - range[0]) : 0;
  const flash = frac >= 1 && Math.floor(performance.now() / 90) % 2 === 0;
  const lit = Math.max(0, Math.min(15, Math.round(frac * 15)));
  W.leds.forEach((led, i) => {
    const on = frac >= 1 ? flash : i < lit;
    led.setAttribute("fill", on ? (frac >= 1 ? "#5584ff" : LED_ON(i)) : "#22262b");
    if (on) led.setAttribute("filter", "url(#glow)"); else led.removeAttribute("filter");
  });
  W.gear.textContent = s.gear > 0 ? String(s.gear) : "N";
  W.speed.textContent = String(Math.round(s.v));
  W.rpm.textContent = s.rpm != null ? Math.round(s.rpm).toLocaleString("en-US") : "";
  W.rpmLabel.textContent = s.rpm != null ? "RPM" : "";
  const mine = cars.indexOf(m), tm_ = clk(mine), jo = o ? cars.indexOf(o) : -1;
  W.lap.textContent = fmt(Math.min(Math.max(tm_, 0), c.lap));
  W.thr.setAttribute("width", (1.6 * Math.max(0, Math.min(100, s.thr))).toFixed(1));
  W.brk.setAttribute("width", (1.6 * Math.max(0, Math.min(100, s.brk))).toFixed(1));
  if (target && mine === 0) {             // against the target the command center has set
    const d = Math.min(tm_, c.lap) - targetTimeAt(c.L ? Math.min(s.d, c.L) : s.d);
    W.delta.textContent = (d > 0 ? "+" : d < 0 ? "−" : "±") + Math.abs(d).toFixed(3);
    W.delta.setAttribute("fill", d <= 0 ? "#3ee07a" : "#ff5a5a");
    W.deltaVs.textContent = "TGT";
  } else if (o) {                         // live delta: my time to this point minus theirs
    W.deltaVs.textContent = o.data.code;
    const d = (Math.min(tm_, c.lap) - (state.offset[mine] || 0)) - (timeAt(o.data, c.L ? Math.min(s.d, c.L) : s.d) - (state.offset[jo] || 0));
    W.delta.textContent = (d > 0 ? "+" : d < 0 ? "−" : "±") + Math.abs(d).toFixed(3);
    W.delta.setAttribute("fill", d <= 0 ? "#3ee07a" : "#ff5a5a");
  } else W.delta.textContent = "";
  const open = s.drs != null && s.drs >= 10;
  W.drsBox.style.display = W.drs.style.display = s.drs == null ? "none" : "";
  W.drsBox.setAttribute("fill", open ? "#1fa34a" : "#161a1f");
  W.drs.setAttribute("fill", open ? "#ffffff" : "#56606b");
}

function sample(c, t) {
  const f = Math.min(Math.max(t / c.dt, 0), c.n - 1.0001);
  const i = Math.floor(f), u = f - i;
  const L = (a) => a[i] + (a[i + 1] - a[i]) * u;
  return { x: L(c.x), y: L(c.y), z: L(c.z), yaw: L(c.yaw), slope: L(c.slope), steer: L(c.steer),
           v: L(c.v), thr: L(c.thr), brk: L(c.brk), d: L(c.d), gear: c.gear[Math.round(f)],
           rpm: c.rpm ? L(c.rpm) : null, drs: c.drs ? c.drs[Math.round(f)] : null };
}

function timeAt(c, d) {                   // when this car first reached distance d
  const D = c.d;
  if (d <= D[0]) return 0;
  if (d >= D[c.n - 1]) return (c.n - 1) * c.dt;
  let lo = 0, hi = c.n - 1;
  while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (D[mid] < d) lo = mid; else hi = mid; }
  return (lo + (d - D[lo]) / Math.max(D[hi] - D[lo], 1e-6)) * c.dt;
}

function placeCars(dtSim) {
  updateTrail(target && cars[0] ? targetDistance(state.t) : 0);
  if (target && cars[0]) {
    const tm = target.m, s = sample(cars[0].data, timeAt(cars[0].data, targetDistance(state.t)));
    tm.car.position.set(s.x, s.y * ex, s.z);
    tm.car.rotation.set(0, s.yaw, Math.atan(s.slope * ex));
    tm.spinAngle -= (s.v / 3.6) / 0.36 * dtSim;
    for (const w of tm.wheels) { w.spin.rotation.z = tm.spinAngle; if (w.front) w.steer.rotation.y = s.steer; }
    tm.label.position.set(s.x, s.y * ex + 4.5, s.z);
    tm.s = s;
  }
  cars.forEach((m, j) => {
    const s = sample(m.data, clk(j));
    m.s = s;
    m.car.position.set(s.x, s.y * ex, s.z);
    m.car.rotation.set(0, s.yaw, Math.atan(s.slope * ex));
    m.spinAngle -= (s.v / 3.6) / 0.36 * dtSim;
    for (const w of m.wheels) {
      w.spin.rotation.z = m.spinAngle;
      if (w.front) w.steer.rotation.y = s.steer;
    }
    m.label.position.set(s.x, s.y * ex + 4.5, s.z);
  });
  updatePedals();
}

const camPos = new THREE.Vector3(), camAim = new THREE.Vector3(), aim = new THREE.Vector3();
function followCamera(snap) {
  const m = cars[state.follow];
  if (!m || !m.s) return;
  const s = m.s, c = m.car.position;
  const fx = Math.cos(s.yaw), fz = -Math.sin(s.yaw);
  if (state.mode === "cockpit") {
    m.car.updateMatrixWorld();
    camera.position.copy(m.car.localToWorld(camPos.set(0.36, 0.78, 0)));    // the driver's eyes
    camera.lookAt(m.car.localToWorld(camAim.set(30, 0.62, 0)));
    return;
  }
  if (state.mode === "chase") {
    camPos.set(c.x - fx * 16, c.y + 6.5, c.z - fz * 16);
    camAim.set(c.x + fx * 12, c.y + 1.0, c.z + fz * 12);
  } else {                                 // above: high and a little behind
    camPos.set(c.x - fx * 35, c.y + 75, c.z - fz * 35);
    camAim.set(c.x + fx * 20, c.y, c.z + fz * 20);
  }
  if (snap) { camera.position.copy(camPos); aim.copy(camAim); }
  else { camera.position.lerp(camPos, 0.12); aim.lerp(camAim, 0.18); }
  camera.lookAt(aim);
}

function setMode(mode) {
  state.mode = mode;
  controls.enabled = mode === "orbit";
  camera.fov = mode === "cockpit" ? 75 : 45;
  camera.near = mode === "cockpit" ? 0.05 : 0.5;
  camera.updateProjectionMatrix();
  cars.forEach((m, j) => {
    const own = mode === "cockpit" && j === state.follow;
    for (const o of m.hide) o.visible = !own;
    m.label.visible = !own;
  });
  for (const s of labels) s.visible = labelsOn && mode !== "cockpit";
  applyGhost();
  document.body.classList.toggle("cockpit", mode === "cockpit");
  $("banner").style.display = message && mode !== "cockpit" ? "block" : "none";
  const accent = state.follow === 0 ? "#0C9CA8" : "#E35F3C";
  for (const e of [W.accent, $("rimL"), $("rimR")]) e.setAttribute("stroke", accent);
  if (mode === "orbit" && cars[state.follow]) {
    controls.target.copy(cars[state.follow].car.position);
    controls.update();
  }
  if (mode !== "orbit") followCamera(true);
  else aimSun(0, 0, span * 0.75);
  for (const k of ["orbit", "chase", "above", "cockpit"]) $("m-" + k).classList.toggle("on", k === mode);
}

function fmt(t) { const m = Math.floor(t / 60); return m + ":" + (t - 60 * m).toFixed(1).padStart(4, "0"); }
let scrubbing = false;
function updateHud() {
  const m = cars[state.follow], o = cars[1 - state.follow];
  const s = m.s;
  $("clock").textContent = fmt(state.t) + " / " + fmt(tEnd);
  if (!scrubbing) $("scrub").value = String(Math.round((state.t / tEnd) * 1000));
  $("hcode").textContent = m.data.code;
  $("hcode").style.color = state.follow === 0 ? "#0C9CA8" : "#E35F3C";
  $("hspeed").textContent = Math.round(s.v);
  $("hgear").textContent = s.gear;
  $("hthr").style.width = Math.max(0, Math.min(100, s.thr)) + "%";
  $("hbrk").style.width = Math.max(0, Math.min(100, s.brk)) + "%";
  if (!o) { $("gap").textContent = ""; return; }
  const os = o.s;
  const jm = state.follow, jo = 1 - state.follow, om = state.offset[jm] || 0, oo = state.offset[jo] || 0;
  if (!state.loop && (clk(jm) >= m.data.lap || clk(jo) >= o.data.lap)) {
    const dl = m.data.lap - o.data.lap;
    $("gap").textContent = "lap " + (dl <= 0 ? "faster than " : "slower than ") + o.data.code + " by " + Math.abs(dl).toFixed(3) + " s";
  } else if (s.d >= os.d) {
    $("gap").textContent = o.data.code + " " + Math.max(0, state.t - (timeAt(m.data, os.d) - om)).toFixed(2) + " s behind";
  } else {
    $("gap").textContent = o.data.code + " " + Math.max(0, state.t - (timeAt(o.data, s.d) - oo)).toFixed(2) + " s ahead";
  }
}

function setPlaying(on) {
  if (on && state.loop && (state.t >= state.loop.t1 || state.t < state.loop.t0)) state.t = state.loop.t0;
  else if (on && state.t >= tEnd) state.t = 0;
  state.playing = on;
  $("play").textContent = on ? "❚❚ Pause" : "▶ Play";
}

if (cars.length) {
  for (const el of document.querySelectorAll(".cam")) el.style.display = "";
  $("hud").style.display = "block";
  cars.forEach((m, j) => { $("f" + j).textContent = m.data.code; });
  if (cars.length < 2) $("f1").style.display = "none";
  for (const k of ["orbit", "chase", "above", "cockpit"]) $("m-" + k).addEventListener("click", () => setMode(k));
  for (const j of [0, 1]) $("f" + j).addEventListener("click", () => {
    state.follow = j;
    $("f0").classList.toggle("on", j === 0); $("f1").classList.toggle("on", j === 1);
    setMode(state.mode);
  });
  $("f0").classList.add("on");
  if (cars.length < 2) $("ghost").style.display = "none";
  $("ghost").addEventListener("click", (e) => {
    ghostOn = !ghostOn;
    e.target.classList.toggle("on", ghostOn);
    applyGhost();
  });
  for (const k of ["off", "road", "tron"]) $("p-" + k).addEventListener("click", () => setPedals({ mode: k }));
  $("p-len").addEventListener("change", (e) => setPedals({ length: e.target.value }));
  pedalWho();
  $("play").addEventListener("click", () => setPlaying(!state.playing));
  $("speed").addEventListener("change", (e) => { state.speed = parseFloat(e.target.value); });
  $("scrub").addEventListener("pointerdown", () => { scrubbing = true; });
  $("scrub").addEventListener("pointerup", () => { scrubbing = false; });
  $("scrub").addEventListener("input", (e) => { state.t = (parseFloat(e.target.value) / 1000) * tEnd; });
  window.addEventListener("keydown", (e) => {
    if (e.code === "Space") { e.preventDefault(); setPlaying(!state.playing); }
  });
}

$("ex").addEventListener("input", (e) => setElevation(parseFloat(e.target.value)));
for (const id of ["angled", "top", "low"]) $(id).addEventListener("click", () => view(id));
$("spin").addEventListener("click", (e) => {
  controls.autoRotate = !controls.autoRotate;
  e.target.classList.toggle("on", controls.autoRotate);
});
$("labels").addEventListener("click", (e) => {
  labelsOn = !labelsOn;
  for (const s of labels) s.visible = labelsOn && state.mode !== "cockpit";
  e.target.classList.toggle("on", labelsOn);
});
function fit() {
  camera.aspect = seatW() / seatH();
  camera.updateProjectionMatrix();
  renderer.setSize(seatW(), seatH());
}
window.addEventListener("resize", fit);
if (window.ResizeObserver) new ResizeObserver(fit).observe(SEAT);

function setCars(list) {
  for (const m of cars) { scene.remove(m.car); scene.remove(m.label); }
  cars.length = 0;
  CARS = list;
  list.forEach((c, j) => cars.push(makeCar(c, j)));
  tEnd = lapEnd();
  state.t = Math.min(state.t, tEnd);
  cars.forEach((m, j) => { $("f" + j).textContent = m.data.code; });
  $("f1").style.display = cars.length < 2 ? "none" : "";
  if (state.follow >= cars.length) state.follow = 0;
  applyGhost();
  pedalWho();
  placeCars(0);
}
// a piece of the track picked out: a band over the road and a line across it at each end
let secMesh = null;
function setSection(spec) {             // spec: { pts: [[x, y, z], ...] along the middle of the road, half: m } or null
  if (secMesh) { world.remove(secMesh); secMesh.traverse((o) => { if (o.geometry && o.geometry.dispose) o.geometry.dispose(); }); secMesh = null; }
  if (!spec || !spec.pts || spec.pts.length < 2) return;
  const P = spec.pts, half = spec.half || 6.5, n = P.length;
  const side = P.map((p, i) => {          // unit vector across the road at each point
    const a = P[Math.max(0, i - 1)], b = P[Math.min(n - 1, i + 1)];
    const dx = b[0] - a[0], dz = b[2] - a[2], l = Math.hypot(dx, dz) || 1;
    return [-dz / l, dx / l];
  });
  const band = (w, lift) => {
    const pos = [], idx = [];
    P.forEach((p, i) => { for (const sg of [-1, 1]) pos.push(p[0] + sg * w * side[i][0], p[1] + lift, p[2] + sg * w * side[i][1]); });
    for (let i = 0; i < n - 1; i++) { const a = 2 * i; idx.push(a, a + 1, a + 3, a, a + 3, a + 2); }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
    g.setIndex(idx); g.computeVertexNormals();
    return g;
  };
  const grp = new THREE.Group();
  const mat = new THREE.MeshBasicMaterial({ color: spec.colour ?? 0x9b6bff, transparent: true, opacity: 0.30,
    depthWrite: false, side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: -4 });
  grp.add(new THREE.Mesh(band(half, 0.10), mat));
  const lineMat = new THREE.MeshBasicMaterial({ color: 0xffffff, side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: -6 });
  for (const i of [0, n - 1]) {           // the start and end of the section, across the road
    const p = P[i], [sx, sz] = side[i], fx = sz, fz = -sx, w = 0.6;
    const pos = [p[0] - half * sx - w * fx, p[1] + 0.14, p[2] - half * sz - w * fz, p[0] + half * sx - w * fx, p[1] + 0.14, p[2] + half * sz - w * fz,
                 p[0] + half * sx + w * fx, p[1] + 0.14, p[2] + half * sz + w * fz, p[0] - half * sx + w * fx, p[1] + 0.14, p[2] - half * sz + w * fz];
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
    g.setIndex([0, 1, 2, 0, 2, 3]); g.computeVertexNormals();
    grp.add(new THREE.Mesh(g, lineMat));
  }
  world.add(grp);
  secMesh = grp;
}
// colour laid over the road (each strip: points along the middle of the road, a colour per point) and
// bars across it (a point, the way across, a colour, how solid)
let ovMesh = null;
function setOverlay(spec) {
  if (ovMesh) { world.remove(ovMesh); ovMesh.traverse((o) => { if (o.geometry && o.geometry.dispose) o.geometry.dispose(); }); ovMesh = null; }
  if (!spec) return;
  const grp = new THREE.Group();
  const across = (P, i) => {
    const a = P[Math.max(0, i - 1)], b = P[Math.min(P.length - 1, i + 1)];
    const dx = b[0] - a[0], dz = b[2] - a[2], l = Math.hypot(dx, dz) || 1;
    return [-dz / l, dx / l];
  };
  for (const st of spec.strips || []) {
    const P = st.pts, n = P.length, w = st.half || 5;
    if (n < 2) continue;
    const pos = [], col = [], idx = [];
    P.forEach((p, i) => {
      const [sx, sz] = across(P, i), c = st.colours[i];
      for (const sg of [-1, 1]) { pos.push(p[0] + sg * w * sx, p[1] + 0.16, p[2] + sg * w * sz); col.push(c[0], c[1], c[2]); }
    });
    for (let i = 0; i < n - 1; i++) { const a = 2 * i; idx.push(a, a + 1, a + 3, a, a + 3, a + 2); }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
    g.setAttribute("color", new THREE.Float32BufferAttribute(col, 3));
    g.setIndex(idx); g.computeVertexNormals();
    grp.add(new THREE.Mesh(g, new THREE.MeshBasicMaterial({ color: 0xffffff, vertexColors: true, transparent: true,
      opacity: st.opacity ?? 0.8, depthWrite: false, side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: -8 })));
  }
  for (const b of spec.bars || []) {
    const p = b.p, [sx, sz] = b.dir, fx = sz, fz = -sx, h = b.half || 6, w = b.width || 0.45;
    const pos = [p[0] - h * sx - w * fx, p[1] + 0.2, p[2] - h * sz - w * fz, p[0] + h * sx - w * fx, p[1] + 0.2, p[2] + h * sz - w * fz,
                 p[0] + h * sx + w * fx, p[1] + 0.2, p[2] + h * sz + w * fz, p[0] - h * sx + w * fx, p[1] + 0.2, p[2] - h * sz + w * fz];
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
    g.setIndex([0, 1, 2, 0, 2, 3]); g.computeVertexNormals();
    grp.add(new THREE.Mesh(g, new THREE.MeshBasicMaterial({ color: b.colour, transparent: true, opacity: b.opacity ?? 1,
      depthWrite: false, side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: -10 })));
  }
  world.add(grp);
  ovMesh = grp;
}
// the rubbered-in line: darker where the cars run, darkest in the braking zones, tyre streaks under the
// big stops, and rubber "marbles" swept off the line on the outside of the slow corners. Drawn from the
// cars' paths (as many as the page has), so it is a picture, not data.
let rubberMesh = null;
function marbleTexture() {
  const c = document.createElement("canvas"); c.width = c.height = 128;
  const g = c.getContext("2d");
  let seed = 5;
  const rnd = () => (seed = (Math.imul(seed, 16807) % 2147483647 + 2147483647) % 2147483647) / 2147483647;
  for (let k = 0; k < 260; k++) {
    const x = rnd() * 128, y = rnd() * 128, r = 0.7 + 1.4 * rnd();
    g.fillStyle = `rgba(20,20,22,${0.5 + 0.5 * rnd()})`;
    for (const dx of [-128, 0, 128]) for (const dy of [-128, 0, 128]) { g.beginPath(); g.arc(x + dx, y + dy, r, 0, 2 * Math.PI); g.fill(); }
  }
  const t = new THREE.CanvasTexture(c);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  return t;
}
function setRubber(list) {
  try { buildRubber(list); } catch (e) { console.warn("rubbered-in line left out:", e); }
}
function buildRubber(list) {
  if (rubberMesh) { world.remove(rubberMesh); rubberMesh.traverse((o) => { if (o.geometry && o.geometry.dispose) o.geometry.dispose(); }); rubberMesh = null; }
  const runs = (list || []).filter((c) => c && c.n > 20 && c.d && c.x);
  if (!runs.length) return;
  const L = Math.min(...runs.map((c) => Math.min(c.L || 1e9, c.d[c.n - 1])));
  const step = 2, N = Math.floor(L / step);
  const ptr = runs.map(() => 0);
  const raw = [];                                   // the average of the cars' paths, every 2 m
  for (let k = 0; k <= N; k++) {
    const d = k * step;
    let x = 0, y = 0, z = 0, v = 0;
    const pts = runs.map((c, j) => {
      while (ptr[j] < c.n - 2 && c.d[ptr[j] + 1] < d) ptr[j]++;
      const i = ptr[j], f = Math.max(0, Math.min(1, (d - c.d[i]) / Math.max(c.d[i + 1] - c.d[i], 1e-6)));
      const p = [c.x[i] + (c.x[i + 1] - c.x[i]) * f, c.y[i] + (c.y[i + 1] - c.y[i]) * f,
                 c.z[i] + (c.z[i + 1] - c.z[i]) * f, c.v[i] + (c.v[i + 1] - c.v[i]) * f];
      x += p[0]; y += p[1]; z += p[2]; v += p[3];
      return p;
    });
    const m = runs.length;
    x /= m; y /= m; z /= m; v /= m;
    const sd = Math.sqrt(pts.reduce((a, p) => a + (p[0] - x) ** 2 + (p[2] - z) ** 2, 0) / m);
    raw.push([x, y, z, v, sd]);
  }
  const n = raw.length;
  const sm = (k, h, j) => { let s_ = 0, c_ = 0; for (let q = Math.max(0, k - h); q <= Math.min(n - 1, k + h); q++) { s_ += raw[q][j]; c_++; } return s_ / c_; };
  const M = raw.map((_, k) => [sm(k, 3, 0), sm(k, 3, 1), sm(k, 3, 2), sm(k, 3, 3), sm(k, 6, 4)]);
  const info = M.map((p, k) => {                    // across the road, how hard they brake here, how tight it is
    const a = M[Math.max(0, k - 2)], b = M[Math.min(n - 1, k + 2)];
    let tx = b[0] - a[0], tz = b[2] - a[2]; const tl = Math.hypot(tx, tz) || 1; tx /= tl; tz /= tl;
    const across = [-tz, tx];
    const v0 = M[Math.max(0, k - 3)][3], v1 = M[Math.min(n - 1, k + 3)][3];
    const decel = (v0 - v1) / (2 * 3 * step);          // km/h lost per metre
    const a5 = M[Math.max(0, k - 5)], b5 = M[Math.min(n - 1, k + 5)];
    let ux = p[0] - a5[0], uz = p[2] - a5[2], wx = b5[0] - p[0], wz = b5[2] - p[2];
    const ul = Math.hypot(ux, uz) || 1, wl = Math.hypot(wx, wz) || 1;
    ux /= ul; uz /= ul; wx /= wl; wz /= wl;
    const bend = Math.hypot(wx - ux, wz - uz) / (5 * step);             // about 1 / radius (turn over 10 m)
    const outside = -Math.sign((wx - ux) * across[0] + (wz - uz) * across[1]) || 1;
    return { across, brake: Math.max(0, Math.min(1, (decel - 0.25) / 1.0)), corner: Math.max(0, Math.min(1, (bend - 0.01) / 0.03)),
             slow: Math.max(0, Math.min(1, (160 - p[3]) / 80)), outside };
  });
  const sm2 = (arr, h) => arr.map((_, k) => { let s_ = 0, c_ = 0; for (let q = Math.max(0, k - h); q <= Math.min(n - 1, k + h); q++) { s_ += arr[q]; c_++; } return s_ / c_; });
  const brake = sm2(info.map((q) => q.brake), 4), corner = sm2(info.map((q) => q.corner), 4);
  const half = (k) => Math.max(1.0, Math.min(2.6, 1.05 + 1.5 * M[k][4]));
  // a strip three points across (edge, middle, edge), its colour fading to nothing at both edges
  const strip = (offset, width, alpha, colour, lift, mat) => {
    const pos = [], col = [], uv = [], idx = [];
    M.forEach((p, k) => {
      const [ax, az] = info[k].across, o = offset(k), w = width(k), a = alpha(k);
      [-1, 0, 1].forEach((c, j) => {
        pos.push(p[0] + ax * (o + c * w), p[1] + lift, p[2] + az * (o + c * w));
        col.push(colour[0], colour[1], colour[2], j === 1 ? a : 0);
        uv.push(j / 2 * Math.max(0.2, 2 * w / 2.5), k * step / 2.5);
      });
    });
    for (let k = 0; k < n - 1; k++) for (let j = 0; j < 2; j++) {
      const a = 3 * k + j;
      idx.push(a, a + 1, a + 4, a, a + 4, a + 3);
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
    g.setAttribute("color", new THREE.Float32BufferAttribute(col, 4));
    g.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
    g.setIndex(idx); g.computeVertexNormals();
    const mesh = new THREE.Mesh(g, mat);
    mesh.renderOrder = 1;
    return mesh;
  };
  const mat = (extra) => new THREE.MeshBasicMaterial(Object.assign({ color: 0xffffff, vertexColors: true, transparent: true,
    depthWrite: false, side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: -2 }, extra || {}));
  const grp = new THREE.Group(), dark = [0.035, 0.035, 0.04];
  grp.add(strip(() => 0, half, (k) => Math.min(0.42, 0.14 + 0.2 * brake[k] + 0.06 * corner[k]), dark, 0.05, mat()));
  for (const sg of [-1, 1])                          // two tyre streaks under the big stops, broken up
    grp.add(strip(() => sg * 0.8, () => 0.17,
                  (k) => 0.35 * brake[k] * Math.max(0, vnoise(k * step / 9, sg * 50 + 7) * 1.6 - 0.4), dark, 0.055, mat()));
  grp.add(strip((k) => info[k].outside * (half(k) + 1.9), () => 1.4,       // marbles off the line
                (k) => 0.9 * corner[k] * (0.4 + 0.6 * info[k].slow), [1, 1, 1], 0.05, mat({ map: marbleTexture() })));
  grp.name = "rubber";
  world.add(grp);
  rubberMesh = grp;
}
function setLoop(spec) {                // { t0, t1 }: play from t0 to t1 and round again; null to stop
  state.loop = spec ? { t0: Math.max(0, spec.t0), t1: Math.min(spec.t1, tEnd) } : null;
}
function setOffset(j, dt) { state.offset[j] = dt || 0; placeCars(0); }
setRubber(CARS);
Object.defineProperty(window.__viewer, "tEnd", { get: () => tEnd });
Object.assign(window.__viewer, {
  setTarget, setMessage, setMode, setCars, setSection, setLoop, setOffset, setOverlay, setTrail, setRubber, setTargetLabel, setPedals,
  play: (on) => setPlaying(on), seek: (t) => { state.t = Math.max(0, Math.min(t, tEnd)); },
  follow: (j) => { if ($("f" + j)) $("f" + j).click(); },
});
setElevation(1);
view("angled");
if (cars.length) { placeCars(0); setMode("chase"); }
renderer.setAnimationLoop(() => {
  const now = performance.now();
  const dt = Math.min((now - state.last) / 1000, 0.1);
  state.last = now;
  let dtSim = 0;
  if (state.playing) {
    dtSim = dt * state.speed;
    state.t = Math.min(state.t + dtSim, tEnd);
    if (state.loop && state.t >= state.loop.t1) state.t = state.loop.t0;   // a section plays round and round
    else if (state.t >= tEnd) setPlaying(false);
  }
  if (cars.length) {
    placeCars(dtSim);
    updateHud();
    updateTimer(false);
    if (state.mode !== "orbit") {
      followCamera(false);
      const c = cars[state.follow].car.position;
      aimSun(c.x, c.z, state.mode === "above" ? 260 : 160);
    }
    if (state.mode === "cockpit") updateWheel(cars[state.follow], cars[1 - state.follow]);
  }
    if (state.mode === "orbit") {
    const cc = cars[state.follow];
    if (cc) {
      const d = cc.car.position.clone().sub(controls.target);
      camera.position.add(d);
      controls.target.copy(cc.car.position);
    }
    controls.update();
  }
  renderer.render(scene, camera);
});
</script>
</body></html>
"""
