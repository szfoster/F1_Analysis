"""consistency.py - how consistent each driver is, corner by corner, and whether it is
measurable above the noise in the public timing data.

    import consistency
    C = consistency.collect(2024, "Monaco Grand Prix")   # practice + qualifying push laps
    C.check()            # is the spread real, metric by metric?
    C.driver("LEC")      # one driver, corner by corner
    C.drivers()          # every driver: pace and consistency side by side

Each push lap is put onto one reference line (trackmodel's centre line) and measured
at every corner: time through the corner, apex speed, brake point, back to full
throttle, exit speed and the line at the apex. (Minimum speed is left out on purpose:
which reading happens to be the slowest depends too much on when the feed sampled it,
so its noise can't be pinned down; apex speed averages the speed over 40 m instead.)

The noise floor is measured, not assumed. Each lap is measured again several times as
the feed would have recorded it with its samples taken at other moments and fresh
position error added (the position error itself is measured on the straights). How
much the numbers move between those re-measurements is the measurement noise. A
driver's spread at a corner counts as real only when it is clearly bigger than that.
"""
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree
from scipy.stats import chi2, spearmanr

import trackmodel as tm

__version__ = "0.1.6"
# still measured (the saved results keep their columns), but not shown: the line at the apex turned out
# not to separate quick passes from slow ones in this feed (whatif 0.1.5's check), so it isn't used
HIDE = ("line_m",)
__all__ = ["collect", "Consistency", "METRICS"]

SESSIONS = ("Practice 1", "Practice 2", "Practice 3", "Qualifying")
METRICS = {                        # key: (name, unit, decimals, which way is better, what it is)
    "time_s":   ("corner time", "s", 3, "low",
                 "from the gate before the corner to the gate after it (gates half-way between corners)"),
    "apex_kmh": ("apex speed", "km/h", 1, "high", "average speed over the 40 m around the apex"),
    "brake_m":  ("brake point", "m before apex", 1, "low", "where the brakes go on"),
    "full_m":   ("full throttle", "m after apex", 1, "low", "where the throttle is back above 95%"),
    "exit_kmh": ("exit speed", "km/h", 1, "high", "speed 100 m after the apex (or half-way to the next corner)"),
    "line_m":   ("line at apex", "m left of ref", 2, None, "sideways position at the apex"),
}
KEYS = list(METRICS)
REMEASURE = 8          # re-measurements of each lap for the noise floor
EXIT_M = 100.0         # exit speed is read this far after the apex (or half-way to the next corner)
FULL = 95.0            # throttle % that counts as full
APEX_HALF = 20.0      # apex speed is the average over apex -/+ this many metres
# the re-measurement draws a smoother speed trace than the car drove, so for measurements read off
# the shape of the speed trace it slightly underestimates the noise; these margins bring the false
# alarms back to about 5% in tests on laps with known spread
MARGIN = {"apex_kmh": 1.25, "brake_m": 1.1, "full_m": 1.1}
ALPHA = 0.05           # spread counts as real when chance alone would give it less than 5% of the time


# ============================================================ reference

def _reference(session):
    """Centre line (metres), its frame, the corners and the gates between them."""
    lines = [_clean_line(L) for L in tm._lap_lines(session, None, 5)]
    P, checks = tm._centre_line(lines)
    _, N, k = tm._frame(P)
    L, scale = checks["length"], checks["scale"]
    ref = dict(P=P[:, :2], N=N[:, :2], k=k, step=tm.STEP, L=L, scale=scale,
               tree=cKDTree(P[:, :2]))
    corners = []
    try:
        table = session.get_circuit_info().corners
        for _, r in table.iterrows():
            letter = r.get("Letter", "")
            letter = "" if letter is None or pd.isna(letter) else str(letter)
            if {"X", "Y"} <= set(table.columns) and np.isfinite([r["X"], r["Y"]]).all():
                s, _ = _project(ref, np.array([[r["X"], r["Y"]]], float) * scale)
                s = float(s[0]) % L
            else:
                s = float(r["Distance"]) * L / checks["reported"]
            corners.append((f"T{int(r['Number'])}{letter}", s))
    except Exception:
        pass
    if not corners:
        raise ValueError("this session has no corner list (get_circuit_info), so corners can't be found")
    corners.sort(key=lambda c: c[1])
    ref["corners"] = [c for c, _ in corners]
    ref["apex"] = np.array([s for _, s in corners])
    a = ref["apex"]
    ref["gates"] = np.r_[0.0, (a[:-1] + a[1:]) / 2, L]        # the line is the first and last gate
    ref["exit"] = a + np.minimum(EXIT_M, ref["gates"][1:] - a)
    return ref


def _clean_line(L):
    """Drop position readings from a reference lap that sit far off the path through their neighbours."""
    d, x, y = L["d"], L["x"], L["y"]
    seg = np.hypot(np.diff(x), np.diff(y))
    dd = np.diff(d)
    unit = np.median(seg[dd > 0.5] / dd[dd > 0.5])                    # position units per metre
    keep = np.ones(len(d), bool)
    for _ in range(3):
        i = np.flatnonzero(keep)
        w = (d[i[1:-1]] - d[i[:-2]]) / np.maximum(d[i[2:]] - d[i[:-2]], 1e-6)
        mx = x[i[:-2]] + w * (x[i[2:]] - x[i[:-2]])
        my = y[i[:-2]] + w * (y[i[2:]] - y[i[:-2]])
        off = np.hypot(x[i[1:-1]] - mx, y[i[1:-1]] - my) / unit
        bad = i[1:-1][off > 10.0]
        if not len(bad):
            break
        keep[bad] = False
    out = dict(L)
    for k in ("d", "x", "y", "z"):
        out[k] = L[k][keep]
    return out


def _project(ref, xy):
    """Metres along the reference line and metres to its left for points (metres)."""
    P, N, step = ref["P"], ref["N"], ref["step"]
    _, k = ref["tree"].query(xy)
    T = np.column_stack([N[:, 1], -N[:, 0]])
    rel = xy - P[k]
    return k * step + (rel * T[k]).sum(1), (rel * N[k]).sum(1)


# ============================================================ one lap

def _num(tel, col):
    return pd.to_numeric(tel[col], errors="coerce").to_numpy(float)


def _seconds(col):
    try:
        return col.dt.total_seconds().to_numpy(float)
    except AttributeError:
        return pd.to_numeric(col, errors="coerce").to_numpy(float)


def _filled(t, a):
    """Rows the feed filled in between two original readings of this channel.

    Speed and position come in two streams at their own moments; the merged telemetry fills
    each stream in at the other's moments by drawing a straight line (in time) between its
    readings. So a filled-in row lies exactly on the line through its neighbours while the
    value is changing; an original reading almost never does.
    """
    n = len(a)
    out = np.zeros(n, bool)
    if n < 5:
        return out
    span = t[2:] - t[:-2]
    w = (t[1:-1] - t[:-2]) / np.where(span > 0, span, 1.0)
    chord = a[:-2] + w * (a[2:] - a[:-2])
    tol = 1e-5 * max(float(np.nanmax(np.abs(a))), 1.0)           # float32-safe
    out[1:-1] = (np.abs(a[1:-1] - chord) <= tol) & (np.abs(a[2:] - a[:-2]) > tol)
    return out


def _prep(tel, ref):
    """Telemetry of one lap -> arrays, with the lap placed on the reference line."""
    t = _seconds(tel["Time"])
    x, y, v, thr = _num(tel, "X"), _num(tel, "Y"), _num(tel, "Speed"), _num(tel, "Throttle")
    b = _num(tel, "Brake")
    ok = np.isfinite(t) & np.isfinite(x) & np.isfinite(y) & np.isfinite(v) & np.isfinite(thr) & np.isfinite(b)
    t, x, y, v, thr, b = t[ok], x[ok], y[ok], v[ok], thr[ok], b[ok]
    keep = np.r_[True, t[1:] > np.maximum.accumulate(t)[:-1]]
    t, x, y, v, thr, b = t[keep], x[keep], y[keep], v[keep], thr[keep], b[keep]
    if len(t) < 60:
        return None
    brk = b > (0.5 if np.nanmax(b) <= 1.0 else 5.0)
    posfill = _filled(t, x) & _filled(t, y)
    pos = ~posfill                                             # original position readings
    # in the merged feed every row comes from one stream or the other, so the rows whose position
    # was filled in are the speed readings (speed itself often repeats, which hides filled rows)
    car = posfill.copy() if posfill.mean() > 0.2 else ~_filled(t, v)
    # rows before the first position reading (after the last) hold a copy of it: the car looks
    # further on (back) than it was. Carry the readings on in time instead.
    same = (np.diff(x) == 0) & (np.diff(y) == 0)
    good = np.ones(len(t), bool)
    i = 0
    while i < len(same) and same[i]:
        good[i] = False
        i += 1
    j = len(t) - 1
    while j > 0 and same[j - 1]:
        good[j] = False
        j -= 1
    if (~good).any() and good.sum() > 10:
        g = np.flatnonzero(good)
        for arr in (x, y):
            lo, hi = g[:2], g[-2:]
            slope0 = (arr[lo[1]] - arr[lo[0]]) / (t[lo[1]] - t[lo[0]])
            slope1 = (arr[hi[1]] - arr[hi[0]]) / (t[hi[1]] - t[hi[0]])
            bad = ~good
            arr[bad] = np.where(t[bad] < t[g[0]], arr[g[0]] + (t[bad] - t[g[0]]) * slope0,
                                arr[g[-1]] + (t[bad] - t[g[-1]]) * slope1)
        pos &= good
        car |= ~good                                           # speed readings before the first position
    lap = dict(t=t, x=x * ref["scale"], y=y * ref["scale"], v=v, thr=thr, brk=brk,
               pos=pos, car=car)
    _place(lap, ref)
    bad = _glitches(lap, ref["L"])
    if bad.mean() > 0.2:
        return None
    if bad.any():
        # every position is rebuilt from the good original readings: a bad reading also spoils the
        # filled-in rows on either side of it, which were drawn towards it
        src = lap["pos"] & ~bad
        if src.sum() < 20:
            return None
        for k in ("x", "y"):
            lap[k] = _lin(t, t[src], lap[k][src])
        lap["pos"] = src
        lap["filled"] = bad
        _place(lap, ref)
    lap["glitches"] = int(bad.sum())
    if lap["s"][0] > 40 or lap["s"][-1] < ref["L"] - 40:    # not a whole lap
        return None
    return lap


def _glitches(lap, L):
    """Position readings that can't be right: far off the track, or a jump along it that the car's
    own speed can't explain (a dropout to 0,0 can land on another part of the circuit). One of
    these would otherwise make the car seem to pass several gates at once.

    Which lap a reading belongs to is decided from the distance the speed says the car has covered,
    which cannot jump, not from the readings before it."""
    lat, t, v = lap["lat"], lap["t"], lap["v"]
    run = np.r_[0.0, np.cumsum(np.diff(t) * (v[1:] + v[:-1]) / 2 / 3.6)]   # distance from the speed
    s_mod = lap["s_raw"] % L
    first = (s_mod[:15] - run[:15] + L / 2) % L - L / 2                    # where the lap starts
    s = s_mod + L * np.round((run + np.median(first) - s_mod) / L)
    off = s - run
    centre = pd.Series(off).rolling(9, center=True, min_periods=3).median().to_numpy()
    bad = (np.abs(lat) > 25.0) | (np.abs(off - centre) > 12.0)
    # a stalled position stream: the same reading repeated while the car is moving, or position
    # progress falling behind the speed's distance over several seconds (the 9-reading check above
    # follows a long stall along instead of flagging it)
    still = np.r_[False, (np.diff(lap["x"]) == 0) & (np.diff(lap["y"]) == 0)] & (v > 30)
    return bad | still


def _place(lap, ref):
    L = ref["L"]
    s, lat = _project(ref, np.column_stack([lap["x"], lap["y"]]))
    s = np.unwrap(s / L * 2 * np.pi) * L / (2 * np.pi)
    if s[0] > L / 2:
        s -= L
    lap["s_raw"], lap["s"], lap["lat"] = s, np.maximum.accumulate(s), lat


def _gate_times(lap, gates):
    """When the car passed each gate; carried on at its speed to the line if the data stops short."""
    s, t, v = lap["s"], lap["t"], lap["v"]
    tg = np.interp(gates, s, t)
    lo, hi = gates < s[0], gates > s[-1]
    tg[lo] = t[0] - (s[0] - gates[lo]) / max(v[0] / 3.6, 10.0)
    tg[hi] = t[-1] + (gates[hi] - s[-1]) / max(v[-1] / 3.6, 10.0)
    return tg


def _metrics(lap, ref):
    """(corners, metrics) array for one lap."""
    s, t, v, thr, brk, lat = lap["s"], lap["t"], lap["v"], lap["thr"], lap["brk"], lap["lat"]
    car = lap.get("car", np.ones(len(s), bool))
    g, a, e = ref["gates"], ref["apex"], ref["exit"]
    out = np.full((len(a), len(KEYS)), np.nan)
    tg = _gate_times(lap, g)
    col = {k: j for j, k in enumerate(KEYS)}
    out[:, col["time_s"]] = np.diff(tg)
    # the distance the car's own speed covers between a corner's two gates must match the corner's
    # length (to a few % for the line driven); where it doesn't, the position data is broken there
    run = np.r_[0.0, np.cumsum(np.diff(t) * (v[1:] + v[:-1]) / 2 / 3.6)]
    ratio = np.diff(_lin(tg, t, run)) / np.diff(g)
    off_s = np.abs(ratio / np.nanmedian(ratio) - 1) * np.diff(tg)     # seconds the timing is out by
    broken = off_s > np.maximum(0.35, 0.10 * np.diff(tg))
    if "filled" in lap and lap["filled"].any():      # more than half a second of positions filled in
        f = lap["filled"]
        for c in range(len(a)):
            inside = f & (s >= g[c]) & (s <= g[c + 1])
            if inside.any() and np.ptp(t[inside]) + np.median(np.diff(t)) > 0.5:
                broken[c] = True
    lo, hi = np.maximum(a - APEX_HALF, g[:-1]), np.minimum(a + APEX_HALF, g[1:])
    grid = lo[:, None] + (hi - lo)[:, None] * np.linspace(0, 1, 21)[None, :]
    out[:, col["apex_kmh"]] = np.interp(grid, s, v).mean(axis=1)      # the speed trace, averaged
    out[broken, :] = np.nan
    for c in range(len(a)):
        idx = np.flatnonzero((s >= g[c]) & (s <= g[c + 1]))
        if len(idx) < 4 or broken[c]:
            continue
        out[c, col["exit_kmh"]] = np.interp(e[c], s, v)
        out[c, col["line_m"]] = np.interp(a[c], s, lat)
        own = idx[car[idx]] if car[idx].sum() >= 4 else idx      # original speed readings
        j = int(np.argmin(v[own]))
        if j == 0 or j == len(own) - 1:              # slowest at the edge of the stretch: a flat-out kink
            continue
        smin = s[own[j]]
        before = idx[s[idx] <= smin]
        on = brk[before]
        if len(before) > 2 and on.any():             # the braking that loses the most speed
            edges = np.diff(np.r_[0, on.astype(int), 0])
            starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
            loss = v[before[starts]] - v[before[np.minimum(ends, len(before) - 1)]]
            k = int(np.argmax(loss))
            if starts[k] > 0:                        # (if it began before this stretch, it's not seen)
                out[c, col["brake_m"]] = a[c] - (s[before[starts[k] - 1]] + s[before[starts[k]]]) / 2
        after = idx[s[idx] >= smin]
        if len(after) > 1:
            full = thr[after] >= FULL
            if full.any() and not full[0]:
                k = int(np.argmax(full))
                out[c, col["full_m"]] = (s[after[k - 1]] + s[after[k]]) / 2 - a[c]
    return out


def _lin(tq, tk, vk):
    """np.interp, carried on in a straight line past both ends instead of held."""
    out = np.interp(tq, tk, vk)
    lo, hi = tq < tk[0], tq > tk[-1]
    out[lo] = vk[0] + (tq[lo] - tk[0]) * (vk[1] - vk[0]) / (tk[1] - tk[0])
    out[hi] = vk[-1] + (tq[hi] - tk[-1]) * (vk[-1] - vk[-2]) / (tk[-1] - tk[-2])
    return out


def _remeasure(lap, ref, rng, jitter, tjit=0.0):
    return _metrics(_resample(lap, ref, rng, jitter, tjit), ref)


def _resample(lap, ref, rng, jitter, tjit=0.0):
    """The same lap as the feed might have recorded it: samples at other moments, fresh position
    error, and (tjit) position readings stamped with a time that is a little off."""
    t = lap["t"]
    car, pos = lap["car"], lap["pos"]
    tc, tp = t[car], t[pos]
    dc = float(np.median(np.diff(tc))) if len(tc) > 2 else float(np.median(np.diff(t)))
    dp = float(np.median(np.diff(tp))) if len(tp) > 2 else float(np.median(np.diff(t)))
    gc = np.arange(t[0] + rng.uniform(0, dc), t[-1], dc)
    gp = np.arange(t[0] - rng.uniform(0, dp), t[-1] + dp, dp)       # readings either side of the lap
    v = np.round(CubicSpline(tc, lap["v"][car])(gc)) if len(tc) > 3 else np.round(np.interp(gc, tc, lap["v"][car]))
    thr = np.round(np.interp(gc, tc, lap["thr"][car]))
    hold = lambda grid, src_t, src: src[np.clip(np.searchsorted(src_t, grid, "right") - 1, 0, len(src) - 1)]
    brk = hold(gc, tc, lap["brk"][car])
    when = gp + rng.normal(0, tjit, len(gp)) if tjit > 0 else gp     # when each reading was really taken
    x = _lin(when, tp, lap["x"][pos]) + rng.normal(0, jitter, len(gp))
    y = _lin(when, tp, lap["y"][pos]) + rng.normal(0, jitter, len(gp))
    tt = np.union1d(gc, gp[(gp >= t[0]) & (gp <= t[-1])])   # merged the way the feed is
    new = dict(t=tt, v=np.interp(tt, gc, v), thr=np.interp(tt, gc, thr), brk=hold(tt, gc, brk),
               x=np.interp(tt, gp, x), y=np.interp(tt, gp, y), car=np.isin(tt, gc), pos=np.isin(tt, gp))
    _place(new, ref)
    return new


def _timing_error(preps, meta, ref, rng, jitter, lines):
    """How far off the position readings' timestamps are (1 sd, seconds).

    Found by making the re-measured middle-sector times scatter as much as the real ones do
    against the official splits. Zero when re-measuring already explains the scatter."""
    e2 = np.array([m.get("e2", np.nan) for m in meta])
    e2 = e2[np.isfinite(e2)]
    if len(e2) < 10 or lines is None:
        return 0.0
    observed = 1.4826 * np.median(np.abs(e2 - np.median(e2)))
    pick = rng.choice(len(preps), min(16, len(preps)), replace=False)
    grid = np.array([0.0, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.2])
    gates = np.array(lines)
    spread = []
    for tj in grid:
        var = []
        for i in pick:
            t2 = [np.diff(_gate_times(_resample(preps[i], ref, rng, jitter, tj), gates))[0] for _ in range(6)]
            var.append(np.var(t2, ddof=1))
        spread.append(np.sqrt(np.mean(var)))
    spread = np.maximum.accumulate(np.array(spread))
    if observed <= spread[0]:
        return 0.0
    return float(np.interp(observed, spread, grid))


def _jitter(laps, ref):
    """Position error (metres, 1 sd) from how much the line wobbles sample to sample on straights."""
    e = []
    for lap in laps:
        m = lap["pos"]
        s, lat = lap["s_raw"][m], lap["lat"][m]
        if len(s) < 5:
            continue
        s0, s1, s2 = s[:-2], s[1:-1], s[2:]
        l0, l1, l2 = lat[:-2], lat[1:-1], lat[2:]
        span = s2 - s0
        ok = (span > 1.0) & (span < 120)
        k = np.abs(ref["k"][(np.round(s1 / ref["step"]).astype(int)) % len(ref["k"])])
        ok &= k < 1 / 800                                     # straight enough
        w = np.where(ok, (s1 - s0) / np.where(ok, span, 1), 0.5)
        resid = l1 - (l0 * (1 - w) + l2 * w)
        f = np.sqrt(1 + w ** 2 + (1 - w) ** 2)                # white noise -> this many sds
        e.append((resid / f)[ok])
    e = np.concatenate(e) if e else np.array([])
    return float(1.4826 * np.median(np.abs(e))) if len(e) > 50 else 0.5


# ============================================================ collecting

def _push_laps(session, within, drivers):
    laps = session.laps
    df = pd.DataFrame({c: np.asarray(laps[c]) for c in laps.columns})
    df["lap_time"] = pd.to_timedelta(df["LapTime"], errors="coerce").dt.total_seconds()
    keep = df["lap_time"].notna()
    for col in ("PitInTime", "PitOutTime"):
        if col in df:
            keep &= pd.isna(df[col])
    if "TrackStatus" in df:
        ts = df["TrackStatus"].astype(str).str.replace(".0", "", regex=False)
        keep &= ts.isin(["1", "nan", "None", ""])
    if drivers:
        keep &= df["Driver"].isin(drivers)
    best = df[keep].groupby("Driver")["lap_time"].transform("min")
    keep &= df["lap_time"] <= within * best.reindex(df.index)
    return laps, df, keep.fillna(False).to_numpy()


def _lap_telemetry(laps, df, rows):
    """(row, telemetry) for the chosen laps of one driver: all in one request when possible."""
    parts = None
    try:
        tel = laps.iloc[rows].get_telemetry()
        nums = pd.to_numeric(tel["LapNumber"], errors="coerce").to_numpy()
        parts = [(r, tel[nums == float(df.iloc[r]["LapNumber"])]) for r in rows]
    except Exception:
        pass
    if parts is not None:
        for r, part in parts:
            if len(part) > 60:
                yield r, part
        return
    for r in rows:
        try:
            yield r, laps.iloc[r].get_telemetry()
        except Exception:
            continue


def _td(v):
    try:
        x = pd.to_timedelta(v)
        return float(x.total_seconds()) if pd.notna(x) else np.nan
    except Exception:
        return np.nan


def _sector_check(preps, meta, L):
    """Position-data sector times against the official ones, lap by lap.

    The official splits come from timing loops and are exact. Where the sector lines are isn't
    published, so each is put where the cars are, on average, at their official split time.
    The middle sector is timed between two gates out on the track, just like a corner, so
    how far its position-data time scatters from the official one is a direct, independent
    measure of how precisely the position data times a gate."""
    t0 = np.array([_gate_times(p, np.array([0.0]))[0] for p in preps])
    s1 = np.array([m["s1"] for m in meta])
    s2 = np.array([m["s2"] for m in meta])
    lines = []
    for split in (s1, s1 + s2):
        est = [np.interp(t0[i] + split[i], p["t"], p["s"]) for i, p in enumerate(preps) if np.isfinite(split[i])]
        lines.append(float(np.median(est)) if len(est) > 5 else np.nan)
    if not np.all(np.isfinite(lines)):
        return None
    for p, m in zip(preps, meta):
        tg = _gate_times(p, np.array([0.0, lines[0], lines[1], L]))
        for k, dt in enumerate(np.diff(tg), 1):
            m[f"e{k}"] = float(dt - m[f"s{k}"]) if np.isfinite(m[f"s{k}"]) else np.nan
        m["sector_lines"] = f"{lines[0]:.0f}/{lines[1]:.0f}"
    return lines


def _measure_session(name, session, ref, within, drivers, seed, quiet):
    laps, df, keep = _push_laps(session, within, drivers)
    rng = np.random.default_rng(seed)
    preps, meta = [], []
    codes = sorted(df.loc[keep, "Driver"].unique())
    pushed = pd.DataFrame({"session": name, "driver": df.loc[keep, "Driver"].astype(str).to_numpy(),
                           "lap": pd.to_numeric(df.loc[keep, "LapNumber"], errors="coerce").to_numpy()
                           if "LapNumber" in df else np.flatnonzero(keep),
                           "lap_time": df.loc[keep, "lap_time"].to_numpy(),
                           "compound": df.loc[keep, "Compound"].astype(str).str.upper().to_numpy()
                           if "Compound" in df else ""})
    t0 = time.time()
    for n, code in enumerate(codes, 1):
        rows = np.flatnonzero(keep & (df["Driver"] == code).to_numpy())
        for r, tel in _lap_telemetry(laps, df, rows):
            lap = _prep(tel, ref)
            if lap is None:
                continue
            row = df.iloc[r]
            preps.append(lap)
            num = pd.to_numeric(row.get("LapNumber", np.nan), errors="coerce")
            meta.append(dict(session=name, driver=code, lap=int(num) if np.isfinite(num) else int(r),
                             lap_time=float(row["lap_time"]), team=str(row.get("Team", "")),
                             compound=str(row.get("Compound", "")).upper(),
                             tyre_life=pd.to_numeric(row.get("TyreLife", np.nan), errors="coerce"),
                             **{f"s{k}": _td(row.get(f"Sector{k}Time")) for k in (1, 2, 3)}))
        if not quiet:
            print(f"\r  {name}: {n}/{len(codes)} drivers, {len(preps)} laps", end="", flush=True)
    if not preps:
        if not quiet:
            print(f"\r  {name}: no usable push laps")
        return None, pushed
    jitter = _jitter(preps, ref)
    lines = _sector_check(preps, meta, ref["L"])
    dropped = 0
    if lines is not None:
        # a lap whose position data puts a sector far off its official time has broken position data
        # somewhere in it (a frozen or missing stretch, say); its corners can't be trusted
        E = np.array([[m.get(f"e{k}", np.nan) for k in (1, 2, 3)] for m in meta])
        sd = 1.4826 * np.nanmedian(np.abs(E - np.nanmedian(E, axis=0)), axis=0)
        bad = np.any(np.abs(E - np.nanmedian(E, axis=0)) > np.maximum(0.3, 5 * sd), axis=1)
        if bad.any():
            dropped = int(bad.sum())
            preps = [p for p, b in zip(preps, bad) if not b]
            meta = [m for m, b in zip(meta, bad) if not b]
    tjit = _timing_error(preps, meta, ref, rng, jitter, lines)
    rows_out = []
    for lap, m in zip(preps, meta):
        val = _metrics(lap, ref)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            again = np.stack([_remeasure(lap, ref, rng, jitter, tjit) for _ in range(REMEASURE)])
            noise = np.nanstd(again, axis=0, ddof=1)
        dt_car = np.median(np.diff(lap["t"][lap["car"]])) if lap["car"].sum() > 2 else np.nan
        dt_pos = np.median(np.diff(lap["t"][lap["pos"]])) if lap["pos"].sum() > 2 else np.nan
        ends = _gate_times(lap, np.array([0.0, ref["L"]]))
        m.update(pos_line_s=float(ends[1] - ends[0]), broken=int(np.isnan(val[:, 0]).sum()),
                 dt_car=float(dt_car), dt_pos=float(dt_pos), jitter=jitter, time_jitter=tjit,
                 orig_car=float(lap["car"].mean()), orig_pos=float(lap["pos"].mean()),
                 glitches=lap.get("glitches", 0))
        for c, corner in enumerate(ref["corners"]):
            rec = dict(m, corner=corner)
            rec.update({k: val[c, j] for j, k in enumerate(KEYS)})
            rec.update({k + "_noise": noise[c, j] for j, k in enumerate(KEYS)})
            rows_out.append(rec)
    if not quiet:
        print(f"\r  {name}: {len(codes)} drivers, {len(preps)} push laps"
              + (f" ({dropped} dropped: position data far off the official sector times)" if dropped else "")
              + ", position error "
              f"{jitter:.2f} m, position timestamps off by {tjit:.3f} s ({time.time() - t0:.0f} s)")
    return pd.DataFrame(rows_out), pushed


def collect(year, event, sessions=None, within=1.025, drivers=None, cache="tracks/_consistency",
            refresh=False, quiet=False):
    """Measure every push lap of an event's practice and qualifying sessions.

    within: a lap counts as a push lap when it is within this factor of the driver's best
    in that session (1.025 = 2.5%), which leaves out cool-down laps and heavy-fuel runs.
    Results are saved in cache/<year>_<event>/, so running it again is instant
    (refresh=True measures again).
    """
    import tif1
    if sessions is None:
        try:
            sessions = [s for s in tif1.get_sessions(year, event)
                        if s not in ("Race", "Sprint")] or list(SESSIONS)
        except Exception:
            sessions = list(SESSIONS)
    folder = Path(cache) / f"{year}_{tm._slug(event)}"
    folder.mkdir(parents=True, exist_ok=True)
    info_path = folder / "info.json"
    info = json.loads(info_path.read_text()) if info_path.exists() and not refresh else {}
    ref_name = "Qualifying" if "Qualifying" in sessions else sessions[-1]
    ref, loaded, frames, pushes = None, {}, [], []

    def session(name):
        if name not in loaded:
            loaded[name] = tif1.get_session(year, event, name)
        return loaded[name]

    current = (info.get("within") == within and info.get("version") == __version__
               and info.get("drivers") == (sorted(drivers) if drivers else None))
    for i, name in enumerate(sessions):
        path = folder / f"{tm._slug(name)}.csv"
        if path.exists() and not refresh and current:
            frames.append(pd.read_csv(path))
            if path.with_name(path.stem + "_laps.csv").exists():
                pushes.append(pd.read_csv(path.with_name(path.stem + "_laps.csv")))
            if not quiet:
                print(f"  {name}: from {path}")
            continue
        if ref is None:
            if not quiet:
                print(f"{year} {event}: reference line and corners from {ref_name}")
            ref = _reference(session(ref_name))
            info.update(L=ref["L"], corners=ref["corners"], apex=ref["apex"].tolist(),
                        gates=ref["gates"].tolist(), scale=ref["scale"], within=within,
                        drivers=sorted(drivers) if drivers else None, title=f"{year} {event}",
                        version=__version__)
        try:
            frame, pushed = _measure_session(name, session(name), ref, within, drivers, i, quiet)
        except Exception as e:
            if not quiet:
                print(f"\r  {name}: skipped ({e})")
            continue
        if pushed is not None:
            pushed.to_csv(path.with_name(path.stem + "_laps.csv"), index=False)
            pushes.append(pushed)
        if frame is not None:
            frame.to_csv(path, index=False)
            frames.append(frame)
    if not frames:
        raise ValueError("no push laps could be measured")
    info_path.write_text(json.dumps(info, indent=1))
    rows = pd.concat(frames, ignore_index=True)
    rows = rows[rows["session"].isin(sessions)]
    push = pd.concat(pushes, ignore_index=True) if pushes else None
    return Consistency(rows, info, sessions, push)


# ============================================================ results

def _residuals(g):
    """A driver's values in one session on one tyre, less their average and any drift through the session
    (the track rubbering in, fuel burning off), so only lap-to-lap differences are left."""
    out = pd.DataFrame(index=g.index)
    x = g["lap"].to_numpy(float)
    for k in KEYS:
        y = g[k].to_numpy(float)
        ok = np.isfinite(y)
        r = np.full(len(y), np.nan)
        if ok.sum() >= 4 and np.ptp(x[ok]) > 0:
            A = np.polyfit(x[ok], y[ok], 1)
            r[ok] = y[ok] - np.polyval(A, x[ok])
            used = 2
        elif ok.sum() >= 2:
            r[ok] = y[ok] - y[ok].mean()
            used = 1
        else:
            used = ok.sum()
        out[k] = r
        out[k + "_df"] = max(int(ok.sum()) - used, 0) if ok.sum() else 0
    return out


class Consistency:
    """Per-corner measurements of every push lap, with the noise of each measurement."""

    def __init__(self, rows, info, sessions, push=None):
        self.rows, self.info, self.sessions = rows, info, list(sessions)
        self.push = push          # every push lap's official time, measured or not
        self.corners = list(info["corners"])
        res = rows.groupby(["driver", "session", "compound", "corner"], group_keys=False,
                           dropna=False).apply(_residuals)
        self._res = res.loc[rows.index]
        self._cells = None

    # ---------------------------------------------------------------- tables
    @property
    def laps(self):
        cols = [c for c in ("session", "driver", "lap", "lap_time", "compound", "tyre_life", "team",
                            "pos_line_s", "s1", "s2", "s3", "e1", "e2", "e3") if c in self.rows]
        return self.rows.drop_duplicates(["session", "driver", "lap"])[cols].reset_index(drop=True)

    def cells(self):
        """One row per driver x corner x measurement: spread, noise and whether the spread is real."""
        if self._cells is not None:
            return self._cells
        out = []
        R = self.rows.copy()
        if "e2" in R:
            e2 = R.drop_duplicates(["session", "driver", "lap"]).groupby("session")["e2"]
            floor = e2.apply(lambda e: 1.4826 * np.nanmedian(np.abs(e - np.nanmedian(e))))
            R["time_s_noise"] = np.sqrt(np.maximum(R["time_s_noise"] ** 2, R["session"].map(floor) ** 2))
        R = R.assign(**{k + "_r": self._res[k] for k in KEYS},
                             **{k + "_dfg": self._res[k + "_df"] for k in KEYS})
        dfs = R.drop_duplicates(["driver", "session", "compound", "corner"])
        for (drv, corner), g in R.groupby(["driver", "corner"], sort=False):
            gd = dfs[(dfs["driver"] == drv) & (dfs["corner"] == corner)]
            for k in KEYS:
                r = g[k + "_r"].to_numpy(float)
                ok = np.isfinite(r)
                df_ = int(gd[k + "_dfg"].sum())
                if df_ < 2:
                    continue
                s2 = float(np.sum(r[ok] ** 2) / df_)
                n2 = float(np.nanmean(g[k + "_noise"].to_numpy(float)[ok] ** 2)) * MARGIN.get(k, 1.0) ** 2
                stat = df_ * s2 / max(n2, 1e-12)
                vals = g[k].to_numpy(float)
                better = METRICS[k][3]
                best = np.nanmin(vals) if better == "low" else np.nanmax(vals) if better == "high" else np.nan
                out.append(dict(driver=drv, corner=corner, metric=k, laps=int(ok.sum()), df=df_,
                                typical=float(np.nanmedian(vals)), best=float(best),
                                spread=np.sqrt(s2), noise=np.sqrt(n2),
                                excess=np.sqrt(max(s2 - n2, 0.0)),
                                p=float(chi2.sf(stat, df_)), real=bool(chi2.sf(stat, df_) < ALPHA)))
        self._cells = pd.DataFrame(out)
        return self._cells

    def check(self):
        """Metric by metric: how big the measurement noise is next to the spread between laps."""
        C, laps = self.cells(), self.laps
        jit = self.rows.drop_duplicates("session")["jitter"].median()
        dc, dp = self.rows["dt_car"].median(), self.rows["dt_pos"].median()
        err = (laps["pos_line_s"] - laps["lap_time"]).abs()
        print(f"{self.info.get('title', '')} · {', '.join(self.sessions)}")
        print(f"{laps['driver'].nunique()} drivers · {len(laps)} push laps · {len(self.corners)} corners")
        print(f"speed read every {dc:.2f} s, position every {dp:.2f} s · position error {jit:.2f} m (1 sd, "
              f"from the straights)")
        oc, op = self.rows["orig_car"].median(), self.rows["orig_pos"].median()
        print(f"original readings: {oc:.0%} of rows for speed, {op:.0%} for position (the rest filled in "
              f"between readings)")
        calibrated = "time_jitter" in self.rows and self.rows["e2"].notna().any() if "e2" in self.rows else False
        if jit < 0.15 or dp < 0.18:
            if calibrated:
                print("note: this feed's positions are smoothed, so their error can't be read off the data. "
                      "Along the track that doesn't matter: the timing check below calibrates it against the "
                      "official sector times. Sideways (the line at the apex) it can't be checked.")
            else:
                print("warning: this feed's positions look smoothed and there are no official sector times to "
                      "calibrate against, so the noise is probably underestimated")
        elif dc < 0.18:
            print("warning: the original speed readings could not be told apart from filled-in ones, so the "
                  "noise is probably underestimated")
        g = laps_g = self.rows.drop_duplicates(["session", "driver", "lap"])
        if "glitches" in g and g["glitches"].sum():
            print(f"position readings that couldn't be right (off the track or jumps): "
                  f"{int(g['glitches'].sum())} in {int((g['glitches'] > 0).sum())} laps, filled in from their neighbours")
        if "e2" in laps_g:
            e = laps_g.groupby("session")["e2"].apply(lambda e: 1.4826 * np.nanmedian(np.abs(e - np.nanmedian(e))))
            rem = self.rows.groupby("session")["time_s_noise"].median()
            tj = laps_g.groupby("session")["time_jitter"].first() if "time_jitter" in laps_g else pd.Series(dtype=float)
            print("timing check: the middle sector is timed between two gates out on the track, like a corner; "
                  "its position-data time against the official split:")
            for sname in self.sessions:
                if sname in e.index:
                    print(f"  {sname}: scatters by {e[sname]:.3f} s (1 sd) · position timestamps taken to be off by "
                          f"{tj.get(sname, np.nan):.3f} s to match · re-measured corner time then varies by "
                          f"{rem.get(sname, np.nan):.3f} s")
            print("  (that timestamp error goes into the noise of every measurement)")
        if "broken" in laps_g and laps_g["broken"].sum():
            print(f"corners set aside because the position data broke there (the speed's distance between the "
                  f"gates didn't match the corner): {int(laps_g['broken'].sum())} of "
                  f"{len(laps_g) * len(self.corners)} lap-corners")
        print(f"calibration: line-to-line time from the position data vs the official lap time, "
              f"median {err.median():.3f} s off, 90% within {err.quantile(0.9):.3f} s")
        print(f"a spread counts as real when it is bigger than the noise could make it 95% of the time; "
              f"with no real spread about {ALPHA:.0%} of cells would still pass")
        rows = []
        for k in KEYS:
            c = C[C["metric"] == k]
            if c.empty or k in HIDE:
                continue
            share = c["real"].mean()
            verdict = ("real: measurable for most drivers and corners" if share >= 0.6 else
                       "partly real: measurable at some corners" if share >= 0.25 else
                       "mostly noise at this sampling rate")
            u = METRICS[k][1]
            rows.append({"measurement": METRICS[k][0], "unit": u, "what it is": METRICS[k][4],
                         "noise (typical)": round(c["noise"].median(), METRICS[k][2]),
                         "spread between laps (typical)": round(c["spread"].median(), METRICS[k][2]),
                         "cells above noise": f"{share:.0%} of {len(c)}", "verdict": verdict})
        return pd.DataFrame(rows).set_index("measurement")

    def driver(self, code, metrics=("time_s", "apex_kmh", "brake_m", "full_m")):
        """One driver, corner by corner: typical value, spread between laps, noise; * = spread is real."""
        C = self.cells()
        c = C[C["driver"] == code]
        if c.empty:
            have = ", ".join(sorted(C["driver"].unique()))
            raise ValueError(f"no measurements for {code}; drivers: {have}")
        laps = self.laps[self.laps["driver"] == code]
        per = laps.groupby("session").size()
        print(f"{code} · {len(laps)} push laps (" + ", ".join(f"{s} {per.get(s, 0)}" for s in self.sessions
                                                       if per.get(s, 0)) + f") · best {_fmt(laps['lap_time'].min())}")
        print("each cell: typical value · spread between laps (noise) · * when the spread is bigger than the noise")
        table = {}
        for k in metrics:
            d = METRICS[k][2]
            ck = c[c["metric"] == k].set_index("corner")
            table[f"{METRICS[k][0]} ({METRICS[k][1]})"] = {
                corner: (f"{r.typical:.{d}f} · ±{r.spread:.{d}f} ({r.noise:.{d}f}){' *' if r.real else ''}"
                         if corner in ck.index and np.isfinite(r.typical) else "")
                for corner in self.corners for r in [ck.loc[corner] if corner in ck.index else None]}
        return pd.DataFrame(table).reindex(self.corners)

    def drivers(self):
        """Every driver: pace, and how much lap time their corner-to-corner inconsistency costs."""
        C, laps = self.cells(), self.laps
        best = laps.groupby("driver")["lap_time"].min()
        out = []
        for drv, c in C.groupby("driver"):
            t = c[c["metric"] == "time_s"]
            row = {"driver": drv, "best lap": _fmt(best.get(drv)), "_best": best.get(drv),
                   "push laps": int((laps["driver"] == drv).sum()),
                   # lap-time spread made of corner-time spreads above the noise (assumes corners independent)
                   "lap spread from corners (s)": round(float(np.sqrt((t["excess"] ** 2).sum())), 3),
                   "corners with real time spread": f"{int(t['real'].sum())}/{len(t)}"}
            for k in ("apex_kmh", "brake_m", "full_m"):
                ck = c[c["metric"] == k]
                row[f"{METRICS[k][0].split(',')[0]} spread ({METRICS[k][1]})"] = \
                    round(float(ck["excess"].median()), METRICS[k][2]) if len(ck) else np.nan
            out.append(row)
        T = pd.DataFrame(out)
        # the official lap times, treated the same way (less each session/tyre average and drift);
        # every push lap counts here, including ones whose position data couldn't be used
        src = self.push if self.push is not None and len(self.push) else laps
        L = src.assign(time_s=src["lap_time"])
        for k in KEYS:
            if k not in L:
                L[k] = np.nan
        r = L.groupby(["driver", "session", "compound"], group_keys=False, dropna=False).apply(_residuals)
        L["res"], L["df"] = r["time_s"], r["time_s_df"]
        off = {}
        for drv, g in L.groupby("driver"):
            d = g.drop_duplicates(["session", "compound"])["df"].sum()
            off[drv] = round(float(np.sqrt(np.nansum(g["res"] ** 2) / d)), 3) if d > 0 else np.nan
        T.insert(4, "official lap spread (s)", T["driver"].map(off))
        T.insert(4, "push laps (official)", T["driver"].map(src.groupby("driver").size()))
        T = T.sort_values("_best")
        T.insert(1, "pace rank", np.arange(1, len(T) + 1))
        ok = T["official lap spread (s)"].notna()
        rho, p = spearmanr(T.loc[ok, "_best"], T.loc[ok, "official lap spread (s)"])
        print(f"pace vs consistency (official lap times, which are exact) across {ok.sum()} drivers: "
              f"Spearman rho {rho:+.2f} (p = {p:.2f}); + means quicker drivers have less lap-to-lap spread")
        print("official lap spread: each driver's push-lap times less their session/tyre average and drift; "
              "it also holds run-plan differences (fuel, traffic, laps not fully committed)")
        return T.drop(columns="_best").set_index("driver")


def _fmt(sec):
    if sec is None or not np.isfinite(sec):
        return ""
    m, s = divmod(float(sec), 60)
    return f"{int(m)}:{s:06.3f}"
