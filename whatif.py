"""whatif.py - what a driver could gain at each corner, and how often they have actually done it.

    import consistency, whatif
    C = consistency.collect(2024, "Monaco Grand Prix")
    W = whatif.build(C, "LEC", rival="PIA")      # prints the checks against the official timing
    W.options                                     # every what-if, corner by corner
    W.corner("T10")                               # one corner: the driver, the rival, the options
    whatif.line_check(C)                          # is the line at the apex measurable? fast vs slow passes

How it works
------------
Corner-by-corner times can't be measured from the public feed (step 2 showed position
timing is only good to about +-0.08 s), but speed can. So every gain here comes from the
speed trace: the driver's fastest lap is laid on the reference line, one corner is changed,
and the time is the distance divided by the speed, summed along the lap.

The changes ("levers") are the four things step 2 showed are measurable:
  * apex speed +x km/h: the slowest point of the corner is raised; braking starts later to
    reach it and the exit starts from higher up, using the braking and acceleration this
    lap actually used at each speed
  * brake x m later: the car keeps accelerating x m further, then has to brake harder to make
    the same corner; it is only possible if that braking is no harder than the driver has
    ever braked at that speed (their own best braking, from all their push laps)
  * full throttle x m earlier: the exit uses the driver's best acceleration at each speed
    from x m earlier
  * the rival's apex speed, where the rival carries more

"How often" comes from step 2: on how many of the driver's own push laps (with the session,
tyre and track rubbering-in taken out) they were already that much better than on this lap.

Before any of this is trusted, build() checks the speed-only timing against the official
lap and sector times, which are exact.
"""
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

import consistency as cs

__version__ = "0.1.5"
STEP = 1.0                      # metres between points on the speed profile
EXPORT_STEP = 5.0               # metres between points in what the page receives


# ============================================================ laps -> speed profiles

def _profile(lap, L, key="v"):
    s = np.arange(0.0, L, STEP)
    return np.interp(s, lap["s"], lap[key])


_SESSIONS, _REFS, _BUILT = {}, {}, {}


def _session(year, event, name):
    import tif1
    key = (int(year), event, name)
    if key not in _SESSIONS:
        _SESSIONS[key] = tif1.get_session(int(year), event, name)
    return _SESSIONS[key]


def _laps_for(C, ref, code, sessions):
    """The driver's push laps, placed on the reference line, with their row in C."""
    import tif1
    year, event = C.info["title"].split(" ", 1)
    out = []
    for name in sessions:
        session = _session(year, event, name)
        laps, df, keep = cs._push_laps(session, C.info.get("within", 1.025), [code])
        rows = np.flatnonzero(keep)
        for r, tel in cs._lap_telemetry(laps, df, rows):
            lap = cs._prep(tel, ref)
            if lap is None:
                continue
            row = df.iloc[r]
            num = pd.to_numeric(row.get("LapNumber", np.nan), errors="coerce")
            lap.update(session=name, lap=int(num) if np.isfinite(num) else int(r),
                       lap_time=float(row["lap_time"]),
                       sectors=[cs._td(row.get(f"Sector{k}Time")) for k in (1, 2, 3)])
            out.append(lap)
    return out


def _rates(prof):
    """Acceleration along a speed profile (m/s^2; + speeding up, - slowing), lightly smoothed."""
    vs = savgol_filter(prof, 15, 2)
    u = vs / 3.6
    return vs, u * np.gradient(u, STEP)


def _envelope(laps, L):
    """The driver's own best braking and full-throttle acceleration at each speed (m/s^2), from
    every push lap: the 90th percentile of what they did, a demonstrated capability, not a spike."""
    brake, accel = [], []
    for lap in laps:
        vs, rate = _rates(lap["prof"])
        thr = _profile(lap, L, "thr")
        brk = _profile(lap, L, "brk") > 0.5
        on, full = brk & (rate < -3), (thr >= cs.FULL) & (rate > 0)
        brake.append(np.column_stack([vs[on], -rate[on]]))
        accel.append(np.column_stack([vs[full], rate[full]]))
    edges = np.arange(40, 381, 20)
    def law(pairs):
        pairs = np.vstack(pairs) if pairs else np.zeros((0, 2))
        mid, val = [], []
        for lo in edges[:-1]:
            sel = pairs[(pairs[:, 0] >= lo) & (pairs[:, 0] < lo + 20), 1]
            if len(sel) >= 30:
                mid.append(lo + 10)
                val.append(np.percentile(sel, 90))
        if len(mid) < 2:
            return None
        mid, val = np.array(mid), np.array(val)
        return lambda v_kmh: np.interp(v_kmh, mid, val)
    return law(brake), law(accel)


def _law(v_kmh, rate):
    """rate (m/s^2) as a function of speed, from one stretch of one lap."""
    ok = np.isfinite(rate) & (rate > 0.5)
    if ok.sum() < 5:
        return None
    order = np.argsort(v_kmh[ok])
    x, y = v_kmh[ok][order], rate[ok][order]
    return lambda v: np.interp(v, x, y)


# ============================================================ levers

def _run(v_start, i0, i1, law, direction):
    """Speed (km/h) along the profile from index i0 towards i1 at a constant rate law (m/s^2).
    direction +1: accelerating forwards; -1: building speed backwards from a braking point."""
    out = {}
    u = v_start / 3.6
    for i in range(i0, i1, direction):
        out[i] = u * 3.6
        u = np.sqrt(max(u * u + 2 * law(u * 3.6) * STEP, 0.0))
    return out


def _brake_fwd(v_start, i0, i_stop, law, lam):
    out, u = {}, v_start / 3.6
    for i in range(i0, i_stop):
        out[i] = u * 3.6
        u = np.sqrt(max(u * u - 2 * lam * law(u * 3.6) * STEP, 0.0))
    return out


class _Corner:
    """Where things happen in one corner of one lap's speed profile.

    The slowest point is looked for around the corner's own apex (150 m before to 80 m after),
    not between the half-way points to its neighbours: at Monaco the corners come in tight pairs,
    and a chicane's slowest point often sits right on that half-way line. Of two corners close
    together, the one whose apex is nearer the slowest point owns it."""

    def __init__(self, v, thr, apex, before, after, L):
        n = len(v)
        vs, rate = _rates(v)
        lo, hi = max(int((apex - 150) / STEP), 0), min(int((apex + 80) / STEP), n - 1)
        j = int(np.argmin(vs[lo:hi + 1]))
        self.i_min = lo + j
        self.v_min = float(v[self.i_min])
        s_min = self.i_min * STEP
        self.why = ""
        owner = min([(abs(s_min - apex), None)] + [(abs(s_min - b), b) for b in (before, after) if b is not None])
        if j == 0 or j == hi - lo:
            self.why = "no slow point of its own (taken flat out, or as part of the corner before or after it)"
        elif owner[1] is not None:
            self.why = "its slowest point belongs to the corner next to it"
        # braking starts at the last point where the car was within 1 km/h of its top speed before
        # the corner (searched back to the previous corner's apex, or 500 m)
        start = min(max(self.i_min - int(500 / STEP), int(before / STEP) if before is not None else 0, 0), self.i_min)
        pre = vs[start:self.i_min + 1]
        self.i_peak = start + int(np.flatnonzero(pre >= pre.max() - 1.0)[-1])
        if not self.why and vs[self.i_peak] - vs[self.i_min] <= 8:
            self.why = "barely slows here (a kink)"
        self.ok = not self.why
        self.brake_seen = self.i_peak > start + 2
        # the exit runs until the speed starts to fall away for the next corner (or 700 m)
        post = vs[self.i_min:min(self.i_min + int(700 / STEP), n - 1) + 1]
        fall = np.flatnonzero(post < np.maximum.accumulate(post) - 2.0)
        end = int(fall[0]) if len(fall) else len(post) - 1
        self.i_top = self.i_min + int(np.argmax(post[:end + 1]))
        full = np.flatnonzero(thr[self.i_min:self.i_top + 1] >= cs.FULL)
        self.i_full = self.i_min + int(full[0]) if len(full) and full[0] > 0 else None
        k = max(self.i_peak - 50, 0)                      # how the car was gaining speed before braking
        self.pre_slope = max((vs[self.i_peak] - vs[k]) / max(self.i_peak - k, 1), 0.0)   # km/h per metre
        self.v_cap = float(np.max(vs)) + 1.0
        self.g0, self.g1 = lo, hi
        bz = slice(self.i_peak, self.i_min + 1)
        ez = slice(self.i_min, self.i_top + 1)
        self.decel = _law(vs[bz], -rate[bz])
        self.accel = _law(vs[ez], rate[ez])

    def reach(self, v, i1):
        """Speed if the car had not started braking: carrying on as it was, up to its top speed."""
        return {i: min(v[self.i_peak] + self.pre_slope * (i - self.i_peak) * STEP, self.v_cap)
                for i in range(self.i_peak, i1)}


def _apex(v, cn, delta, env_acc):
    """Raise the corner's slowest point by delta km/h.

    The car keeps the same braking and acceleration at each point of the track (so the whole
    slow part of the corner goes about delta km/h quicker, and the difference fades as the speed
    builds); braking starts where that higher braking curve meets the speed it had before braking."""
    if not cn.ok:
        return None, cn.why
    u0 = v / 3.6
    c = ((cn.v_min + delta) / 3.6) ** 2 - (cn.v_min / 3.6) ** 2      # the same braking/acceleration per metre
    new = v.copy()
    reach = cn.reach(v, cn.i_min + 1)
    for i in range(cn.i_peak, cn.i_min + 1):
        new[i] = max(v[i], min(np.sqrt(u0[i] ** 2 + c) * 3.6, reach[i]))
    for i in range(cn.i_min, cn.i_top + 1):
        new[i] = max(new[i], np.sqrt(u0[i] ** 2 + c) * 3.6)
    return new, ""


def _brake_later(v, cn, metres, env_brk, env_acc):
    """Keep accelerating `metres` further, then brake harder to make the same corner."""
    if not cn.ok or not cn.brake_seen or cn.decel is None or env_brk is None:
        return None, "the braking for this corner starts before it can be seen"
    i_b = cn.i_peak + int(round(metres / STEP))
    if i_b >= cn.i_min - 5:
        return None, "that is past the slowest point"
    reach = cn.reach(v, i_b + 1)
    v_b = reach[i_b]
    def meets(lam):
        prof = _brake_fwd(v_b, i_b, cn.i_min + 1, cn.decel, lam)
        hit = [i for i, u in prof.items() if u <= v[i]]
        return (hit[0] if hit else None), prof
    lo, hi = 1.0, 3.0
    if meets(hi)[0] is None:
        return None, "can't be made at any braking level"
    for _ in range(30):
        mid = (lo + hi) / 2
        if meets(mid)[0] is None:
            lo = mid
        else:
            hi = mid
    i_hit, prof = meets(hi)
    speeds = np.array([u for i, u in prof.items() if i <= i_hit])
    need = max(hi * cn.decel(u) / max(env_brk(u), 1e-6) for u in speeds)    # vs their own best braking
    new = v.copy()
    for i, u in reach.items():
        new[i] = max(v[i], u)
    for i, u in prof.items():
        if i <= i_hit:
            new[i] = max(v[i], u)
    note = "" if need <= 1.0 else f"needs {100 * (need - 1):.0f}% harder braking than they've shown"
    return new, note


def _throttle_earlier(v, cn, metres, env_acc):
    """Full throttle `metres` earlier: over those metres the car accelerates as it did once it was
    flat out (no harder than the driver's best at that speed), and keeps the gain from there on."""
    if not cn.ok or cn.i_full is None:
        return None, "no part-throttle stretch to shorten"
    i0 = cn.i_full - int(round(metres / STEP))
    if i0 <= cn.i_min:
        return None, "that is before the slowest point"
    vs, rate = _rates(v)
    a_full = float(np.mean(rate[cn.i_full:cn.i_full + 20]))         # flat out, just after it went flat out
    if a_full <= 0:
        return None, "no acceleration once flat out"
    new = v.copy()
    u = v[i0] / 3.6
    for i in range(i0, cn.i_full):
        a = max(a_full, rate[i])
        if env_acc is not None:
            a = min(a, max(float(env_acc(u * 3.6)), rate[i]))
        new[i] = max(v[i], u * 3.6)
        u = np.sqrt(max(u * u + 2 * a * STEP, 0.0))
    c = u ** 2 - (v[cn.i_full] / 3.6) ** 2
    for i in range(cn.i_full, cn.i_top + 1):
        new[i] = max(v[i], np.sqrt((v[i] / 3.6) ** 2 + max(c, 0.0)) * 3.6)
    return new, ""


# ============================================================ the result

class WhatIf:
    def __init__(self, **kw):
        self.__dict__.update(kw)

    def corner(self, name):
        o = self.options[self.options["corner"] == name]
        c = self.cells
        print(f"{self.code} at {name}: this lap's slowest point {self.base_min.get(name, float('nan')):.1f} km/h"
              + (f", {self.rival} {self.rival_min.get(name, float('nan')):.1f} km/h" if self.rival else ""))
        if c is not None:
            cc = c[(c["driver"] == self.code) & (c["corner"] == name)]
            for k in ("apex_kmh", "brake_m", "full_m", "exit_kmh"):
                r = cc[cc["metric"] == k]
                if len(r):
                    r = r.iloc[0]
                    print(f"  {cs.METRICS[k][0]:<14} typical {r.typical:7.1f} {cs.METRICS[k][1]:<14} "
                          f"spread +-{r.spread:.1f} (noise {r.noise:.1f}){'  real' if r.real else ''}")
        return o.drop(columns=["corner"]).reset_index(drop=True)


def _success(R, code, corner, key, base, need, sign):
    """On how many of the driver's push laps were they already `need` better than the base lap."""
    r = R[(R["driver"] == code) & (R["corner"] == corner)][key + "_r"].dropna().to_numpy()
    if not len(r) or not np.isfinite(base):
        return np.nan, 0, 0
    hit = (r >= base + need) if sign > 0 else (r <= base - need)
    return float(hit.mean()), int(hit.sum()), len(r)


def _chance(hit, n):
    """The chance an attempt comes off, from `hit` of `n` laps: (hit + 0.5) / (n + 1), so 0 of 22 is
    'about 2%, rarely' rather than 'impossible', and 22 of 22 is 'about 98%' rather than 'certain'."""
    return (hit + 0.5) / (n + 1) if n else None


def _misses(R, code, corner, base):
    """What a missed attempt costs at a corner, in km/h of apex speed below this lap: how much slower
    the driver was there on their own laps that were worse than this one (session, tyre and track
    rubbering-in taken out). A miss is assumed to look like one of those passes."""
    r = R[(R["driver"] == code) & (R["corner"] == corner)]["apex_kmh_r"].dropna().to_numpy()
    if len(r) < 4:
        return np.array([])
    ref = base if np.isfinite(base) else float(np.median(r))
    short = ref - r[r < ref]
    if len(short) < 3:
        short = np.median(r) - r[r < np.median(r)]
    return np.round(short, 2)


def _turns(ref):
    """+1 where the corner turns left, -1 right (the way the reference line bends through the apex)."""
    P, step = ref["P"], ref["step"]
    n, out = len(P), []
    for a in ref["apex"]:
        i = int(round(a / step))
        b, c, d = P[(i - int(25 / step)) % n], P[i % n], P[(i + int(25 / step)) % n]
        t1, t2 = c - b, d - c
        out.append(1 if t1[0] * t2[1] - t1[1] * t2[0] > 0 else -1)
    return out


def _detrend(g):
    """One driver's corner times in one session on one tyre, less their average and any drift through
    the session, as step 2 does for every measurement."""
    x, y = g["lap"].to_numpy(float), g["time"].to_numpy(float)
    ok = np.isfinite(y)
    r = np.full(len(y), np.nan)
    if ok.sum() >= 4 and np.ptp(x[ok]) > 0:
        r[ok] = y[ok] - np.polyval(np.polyfit(x[ok], y[ok], 1), x[ok])
    elif ok.sum() >= 2:
        r[ok] = y[ok] - y[ok].mean()
    return pd.Series(r, index=g.index)


def _passes(laps, R, code, corners, gates, base):
    """Every pass the driver made through each corner on their push laps, next to this lap's:
    apex speed (km/h, + faster), brake point and full throttle (m, - later / earlier), and the time
    through the corner (s, + slower). The time is from the speed trace, scaled to each lap's
    official time, so a lap's corners add up to its official lap time. Session, tyre and the track
    rubbering in are taken out, as in step 2."""
    ct = []
    for lap in laps:
        step_t = lap["k"] * STEP / (lap["prof"] / 3.6)
        for c, name in enumerate(corners):
            i0, i1 = int(gates[c] / STEP), int(gates[c + 1] / STEP)
            ct.append(dict(session=lap["session"], lap=lap["lap"], corner=name, time=float(step_t[i0:i1].sum())))
    ct = pd.DataFrame(ct)
    mine = R[R["driver"] == code][["session", "lap", "corner", "compound", "apex_kmh_r", "brake_m_r", "full_m_r", "line_m_r"]]
    P = ct.merge(mine, on=["session", "lap", "corner"], how="inner")
    if not len(P):
        return {}, np.nan
    P["time_r"] = P.groupby(["session", "compound", "corner"], group_keys=False, dropna=False)[["lap", "time"]].apply(_detrend)
    short = {n: "".join(w[0] for w in n.split()) for n in P["session"].unique()}      # "Practice 2" -> "P2"
    out = {}
    for name, g in P.groupby("corner"):
        b = g[(g["session"] == base["session"]) & (g["lap"] == base["lap"])]
        if not len(b) or not np.isfinite(b["time_r"].iloc[0]):
            continue
        b = b.iloc[0]
        rel = np.column_stack([g["apex_kmh_r"] - b["apex_kmh_r"], g["brake_m_r"] - b["brake_m_r"],
                               g["full_m_r"] - b["full_m_r"], g["time_r"] - b["time_r"],
                               g["line_m_r"] - b["line_m_r"]])
        keep = np.isfinite(rel[:, 3])
        rows = [[None if not np.isfinite(x) else round(float(x), 3) for x in r_] for r_ in rel[keep]]
        out[name] = dict(cols=["apex_kmh", "brake_m", "full_m", "time_s", "line_m"], rows=rows,
                         laps=[f"{short[s_]} L{l_}" for s_, l_ in zip(g["session"][keep], g["lap"][keep])])
    # are a lap's corners independent of each other? the spread of whole laps (corners summed)
    # against what independent corners would give
    wide = P.pivot_table(index=["session", "lap"], columns="corner", values="time_r")
    wide = wide.dropna(axis=1, thresh=max(4, int(0.8 * len(wide)))).dropna()
    ratio = float(np.std(wide.sum(axis=1)) / np.sqrt(np.sum(np.var(wide, axis=0)))) if len(wide) >= 4 else np.nan
    return out, ratio


def build(C, code, rival=None, session="Qualifying", quiet=False):
    """What-ifs for one driver's fastest lap in `session`, checked against the official timing."""
    key = (id(C), C.info.get("version"), len(C.rows), code, rival, session)
    if key in _BUILT:
        W = _BUILT[key]
        if not quiet:
            _report(W)
        return W
    W = _build(C, code, rival, session)
    _BUILT[key] = W
    if not quiet:
        _report(W)
    return W


def _build(C, code, rival, session):
    import tif1
    year, event = C.info["title"].split(" ", 1)
    key = C.info["title"]
    if key not in _REFS:                       # the reference line, worked out once per event
        _REFS[key] = cs._reference(_session(year, event, "Qualifying" if "Qualifying" in C.sessions else C.sessions[-1]))
    ref = _REFS[key]
    L = ref["L"]
    corners, gates = list(ref["corners"]), ref["gates"]
    if corners != list(C.info["corners"]):
        raise ValueError("the reference line no longer matches the saved consistency results; "
                         "run consistency.collect(..., refresh=True)")
    laps = _laps_for(C, ref, code, C.sessions)
    if not laps:
        raise ValueError(f"no usable push laps for {code}")
    for lap in laps:
        lap["prof"] = _profile(lap, L)
        lap["T_speed"] = float(np.sum(STEP / (lap["prof"] / 3.6)))
    env_brk, env_acc = _envelope(laps, L)

    # ---- checks against the official timing, which is exact
    k = np.array([lap["lap_time"] / lap["T_speed"] for lap in laps])
    kk = float(np.median(k))
    for lap, k_ in zip(laps, k):
        lap["k"] = float(k_)                     # this lap's own speed scale
    lines = C.rows[C.rows["driver"] == code]["sector_lines"].dropna() if "sector_lines" in C.rows else []
    lines = [float(x) for x in lines.iloc[0].split("/")] if len(lines) else None
    pair_err, sec_err, sec_own = [], [], []
    for name in C.sessions:
        mine = [l for l in laps if l["session"] == name]
        for i in range(len(mine)):
            for j in range(i + 1, len(mine)):
                a, b = mine[i], mine[j]
                pair_err.append(kk * (a["T_speed"] - b["T_speed"]) - (a["lap_time"] - b["lap_time"]))
                if lines and all(np.isfinite(a["sectors"] + b["sectors"])):
                    for sk, (lo, hi) in enumerate(zip([0.0] + lines, lines + [L])):
                        i0, i1 = int(lo / STEP), int(hi / STEP)
                        ta = np.sum(STEP / (a["prof"][i0:i1] / 3.6))
                        tb = np.sum(STEP / (b["prof"][i0:i1] / 3.6))
                        sec_err.append(kk * (ta - tb) - (a["sectors"][sk] - b["sectors"][sk]))
                        sec_own.append(a["k"] * ta - b["k"] * tb - (a["sectors"][sk] - b["sectors"][sk]))
    pair_err, sec_err, sec_own = np.array(pair_err), np.array(sec_err), np.array(sec_own)
    robust = lambda e: 1.4826 * np.median(np.abs(e - np.median(e))) if len(e) else np.nan
    check = dict(scale=kk, scale_sd=float(np.std(k) / kk), laps=len(laps),
                 pair_sd=robust(pair_err), pairs=len(pair_err), sector_sd_common=robust(sec_err),
                 sector_sd=robust(sec_own), sector_pairs=len(sec_own))

    # ---- the base lap and the rival's
    in_session = [l for l in laps if l["session"] == session] or laps
    base = min(in_session, key=lambda l: l["lap_time"])
    v0, thr0 = base["prof"], _profile(base, L, "thr")
    rv = None
    if rival:
        rlaps = _laps_for(C, ref, rival, [session])
        if rlaps:
            rb = min(rlaps, key=lambda l: l["lap_time"])
            rv = dict(prof=_profile(rb, L), lap_time=rb["lap_time"], lap=rb["lap"])

    # ---- step 2's lap-to-lap differences, for "how often have they done it"
    R = C.rows.assign(**{kk_ + "_r": C._res[kk_] for kk_ in cs.KEYS})
    brow = R[(R["driver"] == code) & (R["session"] == base["session"]) & (R["lap"] == base["lap"])]
    cells = C.cells()

    rows, curves, base_min, rival_min, why, misses, grid, ares = [], {}, {}, {}, {}, {}, {}, {}
    apex = ref["apex"]
    kb = base["k"]                                    # gains in this lap's own speed scale
    for c, name in enumerate(corners):
        cn = _Corner(v0, thr0, apex[c], apex[c - 1] if c > 0 else None,
                     apex[c + 1] if c + 1 < len(apex) else None, L)
        base_min[name] = cn.v_min
        if cn.why:
            why[name] = cn.why
        if rv is not None:
            rival_min[name] = float(np.min(rv["prof"][cn.g0:cn.g1 + 1]))
        b = brow[brow["corner"] == name]
        b_apex = float(b["apex_kmh_r"].iloc[0]) if len(b) else np.nan
        b_brk = float(b["brake_m_r"].iloc[0]) if len(b) else np.nan
        b_full = float(b["full_m_r"].iloc[0]) if len(b) else np.nan
        tries = []
        if not cn.ok:
            continue
        dd = list(range(1, 13))
        gg = []
        for d in dd:
            new, _ = _apex(v0, cn, float(d), env_acc)
            gg.append(round(kb * float((STEP / (v0 / 3.6) - STEP / (new / 3.6)).sum()), 4) if new is not None else 0.0)
        r_all = R[(R["driver"] == code) & (R["corner"] == name)]["apex_kmh_r"].dropna().to_numpy()
        grid[name] = dict(d=dd, g=gg)
        ares[name] = dict(base=None if not np.isfinite(b_apex) else round(b_apex, 2), r=np.round(r_all, 2).tolist())
        for d in (1.0, 2.0, 3.0):
            tries.append(("apex speed", f"+{d:.0f} km/h at the apex", lambda d=d: _apex(v0, cn, d, env_acc),
                          ("apex_kmh", b_apex, d, +1)))
        if rv is not None and cn.ok:
            gap = rival_min[name] - cn.v_min
            if gap >= 1.0:
                tries.append(("rival's apex", f"{rival}'s apex speed (+{gap:.1f} km/h)",
                              lambda g=gap: _apex(v0, cn, g, env_acc), ("apex_kmh", b_apex, gap, +1)))
        for m in (5.0, 10.0):
            tries.append(("brake later", f"brake {m:.0f} m later",
                          lambda m=m: _brake_later(v0, cn, m, env_brk, env_acc), ("brake_m", b_brk, m, -1)))
            tries.append(("throttle earlier", f"full throttle {m:.0f} m earlier",
                          lambda m=m: _throttle_earlier(v0, cn, m, env_acc), ("full_m", b_full, m, -1)))
        for lever, label, fn, (key, b_val, need, sign) in tries:
            new, note = fn()
            if new is None:
                continue
            dt = STEP / (v0 / 3.6) - STEP / (new / 3.6)               # seconds saved at each metre
            gain = kb * float(dt.sum())
            if gain < 0.001:
                continue
            share, hit, n = _success(R, code, name, key, b_val, need, sign)
            p_ok = _chance(hit, n)
            cum = np.cumsum(dt) * kb
            nz = np.flatnonzero(dt > 1e-7)
            lo, hi = int(nz[0]), int(nz[-1]) + 1
            oid = f"{name}:{lever}:{label}"
            curves[oid] = dict(lo=lo, hi=hi, cum=cum[lo:hi])
            rows.append(dict(id=oid, corner=name, lever=lever, change=label, gain_s=round(gain, 3),
                             done_on=f"{hit} of {n} laps" if n else "no data", chance=share, p=p_ok,
                             feasible=note == "", note=note,
                             cond=[["apex_kmh", "brake_m", "full_m"].index(key), sign, float(need)]))
        # what a miss costs here: the time per km/h of apex speed (from the +1 km/h what-if) times
        # how far below this lap the driver's worse passes were
        unit = [r_ for r_ in rows if r_["corner"] == name and r_["change"] == "+1 km/h at the apex"]
        if unit:
            misses[name] = dict(unit=unit[0]["id"], per_kmh=unit[0]["gain_s"],
                                short=_misses(R, code, name, b_apex).tolist())
    options = pd.DataFrame(rows)
    passes, ratio = _passes(laps, R, code, corners, gates, base)
    check["lap_vs_corners"] = ratio

    # ---- the ideal lap from the best official sectors (exact), as a target
    ideal = None
    secs = np.array([l["sectors"] for l in in_session], float)
    if lines and np.isfinite(secs).any(axis=0).all():
        best = [in_session[int(np.nanargmin(secs[:, k_]))] for k_ in range(3)]
        bounds = [0.0] + lines + [L]
        t_ideal, t0 = np.zeros(len(v0)), 0.0
        for k_, lap in enumerate(best):
            i0, i1 = int(bounds[k_] / STEP), int(bounds[k_ + 1] / STEP)
            step_t = STEP / (lap["prof"][i0:i1] / 3.6)
            step_t *= lap["sectors"][k_] / step_t.sum()            # exactly the official sector time
            t_ideal[i0:i1] = t0 + np.cumsum(step_t)
            t0 += lap["sectors"][k_]
        ideal = dict(time=float(t0), gain=float(base["lap_time"] - t0), t=t_ideal,
                     laps=[f"{lap['session']} lap {lap['lap']}" for lap in best])

    W = WhatIf(code=code, rival=rival, session=base["session"], base_lap=base["lap"], lap_time=base["lap_time"],
               L=L, corners=corners, gates=gates, apex=ref["apex"], options=options, curves=curves,
               check=check, v=v0, rival_v=rv["prof"] if rv is not None else None,
               rival_time=rv["lap_time"] if rv is not None else None, base_min=base_min, rival_min=rival_min,
               ideal=ideal, cells=cells, scale=kb, why=why, misses=misses, apex_grid=grid, apex_res=ares,
               passes=passes, turn=_turns(ref), sector_laps=[dict(lap=l["lap"], sectors=l["sectors"]) for l in in_session])
    return W


def _report(W):
    c = W.check
    n_c = W.options['corner'].nunique() if len(W.options) else 0
    print(f"{W.code}: what-ifs on {W.session} lap {W.base_lap} ({cs._fmt(W.lap_time)}), {len(W.options)} options "
          f"over {n_c} of {len(W.corners)} corners")
    for name, reason in W.why.items():
        print(f"  {name}: none, {reason}")
    print("checks against the official timing (exact):")
    print(f"  lap time from speed alone: {c['laps']} push laps, each {100 * c['scale_sd']:.2f}% off its official time "
          f"(1 sd) on one common scale; between two laps that is +-{c['pair_sd']:.3f} s over {c['pairs']} pairs.")
    print("  That is a per-lap scale: the speed reading runs a little fast or slow from lap to lap (tyre wear")
    print("  and pressure change the rolling radius, one likely cause). Corrected to each lap's own official")
    print("  time, which is how the gains are worked out:")
    if np.isfinite(c["sector_sd"]):
        print(f"  sector times between two laps, speed alone vs official: +-{c['sector_sd']:.3f} s over "
              f"{c['sector_pairs']} sector pairs (+-{c['sector_sd_common']:.3f} s without the correction)")
        print(f"  -> differences smaller than about {c['sector_sd']:.2f} s between real laps can't be told apart;")
        print("     a what-if is worked out on one lap, so most of that error is shared, but it rests on the")
        print("     assumptions in whatif's notes")
    P = getattr(W, "passes", {})
    if P:
        n = sum(len(v["rows"]) for v in P.values())
        print(f"  each corner's real passes ({n} over {len(P)} corners), timed from the speed trace scaled to each")
        print("  lap's official time, so a lap's corners add up to its official lap time")
        if np.isfinite(c.get("lap_vs_corners", np.nan)):
            print(f"  whole laps vary {c['lap_vs_corners']:.2f}x as much as independent corners would (1 = corners")
            print("  independent; above 1, a good corner tends to come with other good ones on the same lap)")
    if W.ideal:
        print(f"ideal lap from the best official sectors: {cs._fmt(W.ideal['time'])} "
              f"({W.ideal['gain']:.3f} s quicker; from {', '.join(W.ideal['laps'])})")
    if len(W.options):
        top = W.options[W.options["feasible"]].sort_values("gain_s", ascending=False).head(8)
        print("biggest feasible gains:")
        for _, r in top.iterrows():
            print(f"  {r.corner:<4} {r.change:<32} {r.gain_s:+.3f} s · done on {r.done_on}")


def export(W, step=EXPORT_STEP):
    """What the command-center page needs, on a `step`-metre grid."""
    n = int(W.L / step)
    idx = (np.arange(n) * step / STEP).astype(int)
    opts = []
    for _, r in W.options.iterrows():
        cv = W.curves[r["id"]]
        full = np.zeros(len(W.v))
        full[cv["lo"]:cv["hi"]] = cv["cum"]
        full[cv["hi"]:] = cv["cum"][-1]
        g = full[idx]
        nz = np.flatnonzero(np.abs(g) > 1e-6)
        lo = int(nz[0]) if len(nz) else 0
        moving = np.flatnonzero(np.abs(np.diff(g)) > 1e-7)
        hi = int(moving[-1]) + 2 if len(moving) else lo + 1        # constant from here on
        g = g[:hi]
        opts.append(dict(id=r["id"], corner=r["corner"], lever=r["lever"], change=r["change"],
                         gain=r["gain_s"], done=r["done_on"],
                         chance=None if pd.isna(r["chance"]) else round(float(r["chance"]), 3),
                         p=None if r["p"] is None or pd.isna(r["p"]) else round(float(r["p"]), 3),
                         feasible=bool(r["feasible"]), note=r["note"], lo=lo, cond=r["cond"],
                         cum=np.round(g[lo:], 4).tolist()))
    cells = W.cells
    cons = {}
    for who in [W.code] + ([W.rival] if W.rival else []):
        cc = cells[cells["driver"] == who]
        cons[who] = {corner: {k: dict(typical=round(float(r.typical), 2), spread=round(float(r.spread), 2),
                                      noise=round(float(r.noise), 2), real=bool(r.real),
                                      best=None if pd.isna(r.best) else round(float(r.best), 2))
                              for k, r in g.set_index("metric").iterrows()}
                     for corner, g in cc.groupby("corner")}
    return dict(code=W.code, rival=W.rival, session=W.session, lap=W.base_lap, lap_time=W.lap_time,
                rival_time=W.rival_time, L=W.L, step=step, corners=W.corners,
                apex=np.round(W.apex, 1).tolist(), gates=np.round(W.gates, 1).tolist(),
                v=np.round(W.v[idx], 1).tolist(),
                rival_v=np.round(W.rival_v[idx], 1).tolist() if W.rival_v is not None else None,
                options=opts, consistency=cons,
                why=W.why, misses=getattr(W, "misses", {}), apex_grid=getattr(W, "apex_grid", {}),
                apex_res=getattr(W, "apex_res", {}), passes=getattr(W, "passes", {}), k=float(W.scale),
                turn=getattr(W, "turn", None),
                sector_laps=[dict(lap=int(r["lap"]), sectors=[None if x is None or not np.isfinite(x) else round(float(x), 3)
                                                            for x in r["sectors"]]) for r in getattr(W, "sector_laps", [])],
                base_min={k: round(float(v), 1) for k, v in W.base_min.items()},
                rival_min={k: round(float(v), 1) for k, v in W.rival_min.items()}, check={k: (None if not np.isfinite(v) else round(float(v), 4))
                                                       for k, v in W.check.items()},
                ideal=None if not W.ideal else dict(time=W.ideal["time"], gain=W.ideal["gain"],
                                                    laps=W.ideal["laps"], t=np.round(W.ideal["t"][idx], 3).tolist()))


# ============================================================ is the line measurable?

def line_check(C, drivers=None, session="Qualifying", quiet=False):
    """Before drawing fast and slow lines on the track: at each corner, were a driver's quickest passes
    (fastest third, by time through the corner from the speed trace) on a different line at the apex
    from their slowest third, by more than the position data's noise?

    For each driver and corner: the difference in mean line at the apex (m, + = nearer the inside),
    its standard error from the passes' own scatter, and z = difference / error. With no real
    difference anywhere, about 1 driver in 20 would still show |z| > 2. Pooled over drivers
    (weighted by 1/error^2) the difference is measured much more tightly."""
    drivers = drivers or sorted(C.rows["driver"].unique())
    per = []
    for code in drivers:
        try:
            W = build(C, code, session=session, quiet=True)
        except Exception:
            continue
        for c, name in enumerate(W.corners):
            P = W.passes.get(name)
            if not P:
                continue
            r = np.array([[x if x is not None else np.nan for x in row] for row in P["rows"]], float)
            r = r[np.isfinite(r[:, 3]) & np.isfinite(r[:, 4])]
            if len(r) < 9:
                continue
            r = r[np.argsort(r[:, 3])]
            k = len(r) // 3
            fast, slow = r[:k, 4] * W.turn[c], r[-k:, 4] * W.turn[c]          # + = nearer the inside
            se = np.sqrt(fast.var(ddof=1) / k + slow.var(ddof=1) / k)
            per.append(dict(corner=name, driver=code, n=len(r), diff=fast.mean() - slow.mean(), se=se,
                            time_gap=r[-k:, 3].mean() - r[:k, 3].mean()))
    D = pd.DataFrame(per)
    if D.empty:
        print("no corner had enough passes with both a time and a line")
        return D
    D["z"] = D["diff"] / D["se"]
    cells = C.cells()
    noise = cells[cells["metric"] == "line_m"].groupby("corner")["noise"].median() if cells is not None else pd.Series(dtype=float)
    rows = []
    order = {n: i for i, n in enumerate(C.corners)}
    for name, g in sorted(D.groupby("corner"), key=lambda kv: order.get(kv[0], 99)):
        w = 1 / np.maximum(g["se"], 1e-3) ** 2
        pooled, pse = float((w * g["diff"]).sum() / w.sum()), float(1 / np.sqrt(w.sum()))
        zp = pooled / pse
        many = int((g["z"].abs() > 2).sum())
        rows.append({"corner": name, "drivers": len(g), "|z| > 2": f"{many} (by chance ~{0.05 * len(g):.1f})",
                     "line noise (m)": round(float(noise.get(name, np.nan)), 2),
                     "fast - slow at apex (m)": round(pooled, 2), "+-": round(pse, 2), "z": round(zp, 1),
                     "time fast vs slow (s)": round(float(g["time_gap"].median()), 3),
                     "verdict": ("fast laps nearer the inside" if zp > 3 else "fast laps nearer the outside" if zp < -3
                                 else "no measurable difference")})
    T = pd.DataFrame(rows).set_index("corner")
    if not quiet:
        print(f"line at the apex, fastest third vs slowest third of each driver's {session} weekend passes "
              f"(+ = nearer the inside); a difference counts when the pooled |z| > 3")
        with pd.option_context("display.width", 200, "display.max_columns", 20):
            print(T.to_string())
        real = (T["verdict"] != "no measurable difference").sum()
        print(f"{real} of {len(T)} corners show a measurable line difference between fast and slow passes")
    return T
