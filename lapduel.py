"""lapduel - compare two drivers' fastest laps from a tif1 session.

    import lapduel
    lapduel.duel(session)

The dashboard is drawn with matplotlib's Agg engine and shown in an
ipywidgets Image, and the play button is a standard ipywidgets Play control.
It does not use pyplot, so the notebook's matplotlib backend does not matter
and ipympl is not needed.
"""
import io
import time

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.style
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.gridspec import GridSpec
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, to_rgb
from PIL import Image

__version__ = "1.2"
__all__ = ["duel", "build", "Dashboard", "Detail", "context", "positions", "decided",
           "corner_facts", "ribbon_rows", "load_lap"]

THR_COL = "#2BB35A"  # throttle bar
BRK_COL = "#D93636"  # brake bar
A_COL = "#0C9CA8"   # driver A, teal
B_COL = "#E35F3C"   # driver B, orange
DIVERGE = LinearSegmentedColormap.from_list("lapduel", [B_COL, "#8a8f94", A_COL])

THEMES = {
    "dark": dict(bg="#0a0f15", panel="#111a23", ink="#e8eef4", ink2="#9bafc1",
                 ink3="#62778a", grid="#1e2c3a", tyre="#59646f",
                 carbon="#1e242b", carbon_lt="#5c6773", wing="#e9edf1"),
    "light": dict(bg="#ffffff", panel="#f3f6f8", ink="#0e1a23", ink2="#4b5f6e",
                  ink3="#7d8e9c", grid="#d6dfe6", tyre="#2f3338",
                  carbon="#2b3138", carbon_lt="#6b7682", wing="#c9d2d9"),
}

SESSIONS = ["Practice 1", "Practice 2", "Practice 3",
            "Sprint Qualifying", "Sprint", "Qualifying", "Race"]


# The figures under each dial, each compared with the other driver.
# better: +1 higher is better, -1 lower is better, 0 no "better" direction.
# edge:   smallest difference that counts as substantial; anything smaller shows ≈.
# These cut-offs are starting points; tune them to taste.
LIVE_ROWS = [   # compared with the other driver at the same point of the track
    # label      channel  format     edge  better
    ("speed",    "v",     "{:.0f}",   5.0, +1),
    ("gear",     "gear",  "{:.0f}",   1.0,  0),
    ("rpm",      "rpm",   "{:,.0f}", 300,   0),
    ("throttle", "thr",   "{:.0f}%", 10.0, +1),
    ("brake",    "brk",   "{:.0f}%", 10.0,  0),
]
LAP_ROWS = [    # whole-lap figures
    ("top speed",     lambda X: X["v"].max(),                      "{:.0f}",   3.0, +1),
    ("min speed",     lambda X: X["v"].min(),                      "{:.0f}",   3.0, +1),
    ("avg speed",     lambda X: X["g"]["v"].mean(),                "{:.1f}",   0.5, +1),
    ("full throttle", lambda X: (X["g"]["thr"] > 95).mean() * 100, "{:.1f}%",  2.0, +1),
    ("on brakes",     lambda X: (X["g"]["brk"] > 5).mean() * 100,  "{:.1f}%",  1.5,  0),
]


GAIN_EDGE = 10.0   # ms per 100 m: the ribbon's "time gained" row counts as substantial above this


def _edge(diff, edge, better):
    """Indicator for one driver's difference to the other: ▲ clearly ahead,
    ▼ clearly behind, ◆ clearly different (no better direction), ≈ minimal."""
    if abs(diff) < edge:
        return "≈"
    if better == 0:
        return "◆"
    return "▲" if diff * better > 0 else "▼"


def _signed(diff, fmt):
    """A difference in the row's own format, with its sign."""
    body = fmt.format(abs(diff))
    return ("+" if diff >= 0 else "−") + body


def fmt_lap(s):
    m, r = divmod(float(s), 60.0)
    return f"{int(m)}:{r:06.3f}" if m else f"{r:.3f}"


def _seconds(x):
    return pd.Timedelta(x).total_seconds()


# =================================================================== data

def load_lap(session, code):
    """One driver's fastest lap as plain numpy arrays."""
    lap = session.laps.pick_drivers(code).pick_fastest()
    if lap is None or pd.isna(lap.get("LapTime")):
        raise ValueError(f"{code} has no timed lap in this session")
    tel = lap.get_telemetry()

    def num(col):
        return pd.to_numeric(tel[col], errors="coerce").to_numpy(float)

    ch = dict(d=num("Distance"), t=tel["Time"].dt.total_seconds().to_numpy(float),
              v=num("Speed"), thr=num("Throttle"), brk=num("Brake"),
              gear=num("nGear" if "nGear" in tel.columns else "Gear"), rpm=num("RPM"),
              x=num("X"), y=num("Y"))
    # drop samples with any blank channel
    ok = np.all([np.isfinite(v) for v in ch.values()], axis=0)
    z = num("Z")[ok] if "Z" in tel.columns else np.zeros(int(ok.sum()))
    ch = {k: v[ok] for k, v in ch.items()}
    # keep only samples where distance and time both move strictly forward,
    # so every interpolation below is well defined
    d, t = ch["d"], ch["t"]
    keep = (np.r_[True, d[1:] > np.maximum.accumulate(d)[:-1]]
            & np.r_[True, t[1:] > np.maximum.accumulate(t)[:-1]])
    ch = {k: v[keep] for k, v in ch.items()}
    z = np.nan_to_num(z[keep])
    if len(ch["d"]) < 50:
        raise ValueError(f"{code}'s telemetry has too few usable samples")

    d, t, x, y, brk = ch["d"], ch["t"], ch["x"], ch["y"], ch["brk"]
    if brk.max() <= 1.0:                 # the feed sends brake as on/off
        brk = brk * 100.0
    gear = ch["gear"]

    hx, hy = np.gradient(x, d), np.gradient(y, d)
    norm = np.hypot(hx, hy)
    norm[norm == 0] = 1.0

    secs = [lap.get(f"Sector{i}Time") for i in (1, 2, 3)]
    secs = [_seconds(s) for s in secs] if all(pd.notna(s) for s in secs) else None

    def text(key):
        v = lap.get(key)
        return "" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v)

    return dict(code=code, team=text("Team"), compound=text("Compound").title(),
                lap_time=_seconds(lap["LapTime"]), sectors=secs,
                d=d, t=t - t[0], v=ch["v"], thr=ch["thr"], brk=np.clip(brk, 0, 100),
                gear=gear, rpm=ch["rpm"], x=x, y=y, z=z, hx=hx / norm, hy=hy / norm)


def session_meta(session):
    """EventName, SessionName and Year of a session, as far as it says."""
    info = {}
    try:
        info.update({k: v for k, v in dict(session.session_info or {}).items() if v})
    except Exception:
        pass
    try:                                   # fastf1-style attributes
        info.setdefault("EventName", session.event["EventName"])
    except Exception:
        pass
    for key, attr in (("SessionName", "name"), ("Year", "year")):
        v = getattr(session, attr, None)
        if v and key not in info:
            info[key] = v
    if "Year" not in info:
        try:
            info["Year"] = pd.Timestamp(session.date).year
        except Exception:
            pass
    try:
        info["Year"] = int(info["Year"])
    except Exception:
        info.pop("Year", None)
    return info


def _corners(session, length):
    try:
        table = session.get_circuit_info().corners
    except Exception:
        return []
    out = []
    for _, r in table.iterrows():
        dist = float(r["Distance"])
        if 0.0 <= dist <= length:
            letter = r.get("Letter", "")
            letter = "" if letter is None or pd.isna(letter) else str(letter)
            out.append((f"{int(r['Number'])}{letter}", dist))
    return sorted(out, key=lambda c: c[1])


def build(session, code_a, code_b, n=800, label=None):
    """Both laps on one distance grid, plus everything derived from them."""
    A, B = load_lap(session, code_a), load_lap(session, code_b)
    length = float(min(A["d"][-1], B["d"][-1]))
    g = np.linspace(0.0, length, n)
    for X in (A, B):
        X["g"] = {k: np.interp(g, X["d"], X[k])
                  for k in ("t", "v", "thr", "brk", "gear", "rpm")}

    # time lost or gained on each grid segment, assigned to the nearest corner;
    # the per-corner sums therefore add up exactly to the final gap
    seg = np.diff(A["g"]["t"]) - np.diff(B["g"]["t"])
    corners = _corners(session, length)
    by_corner = []
    if corners:
        cd = np.array([c[1] for c in corners])
        owner = np.searchsorted((cd[:-1] + cd[1:]) / 2, (g[:-1] + g[1:]) / 2)
        by_corner = [(lbl, dist, float(seg[owner == i].sum()))
                     for i, (lbl, dist) in enumerate(corners)]

    if label is None:
        info = session_meta(session)
        label = " · ".join(str(info[k]) for k in ("EventName", "SessionName", "Year")
                                if info.get(k))

    return dict(A=A, B=B, grid=g, length=length,
                delta=A["g"]["t"] - B["g"]["t"],      # below zero: A ahead
                dv=A["g"]["v"] - B["g"]["v"],          # above zero: A faster
                corners=corners, by_corner=by_corner, label=label)


# =============================================================== analysis

PANELS = {"Delta": "delta", "Speed": "speed", "Speed diff": "dv",
          "Throttle": "thr", "Brake": "brk", "Gear": "gear", "RPM": "rpm",
          "Corners": "corners"}
TITLES = {v: k for k, v in PANELS.items()}


def _peaks(y, n=3, sep=25):
    """Indices of the n largest |y| values, at least `sep` samples apart."""
    a = np.abs(np.asarray(y, float))
    out = []
    for i in np.argsort(a)[::-1]:
        if not np.isfinite(a[i]) or a[i] <= 0:
            break
        if all(abs(int(i) - j) >= sep for j in out):
            out.append(int(i))
        if len(out) == n:
            break
    return sorted(out)


def _brake_points(D, look=320.0):
    """Where each driver first gets on the brakes before each corner."""
    g, out = D["grid"], []
    for lbl, cd, _ in D["by_corner"]:
        win = (g >= cd - look) & (g <= cd)
        if win.sum() < 4:
            continue
        hits = []
        for X in (D["A"], D["B"]):
            b = X["g"]["brk"][win]
            hits.append(float(g[win][int(np.argmax(b > 5))]) if (b > 5).any() else None)
        if None not in hits:
            out.append((lbl, hits[0], hits[1]))
    return out


def _nearest(D, dist, tol=260.0):
    """Label of the corner within `tol` metres of a distance, or ''."""
    if not D["corners"]:
        return ""
    lbl, cd = min(D["corners"], key=lambda c: abs(c[1] - dist))
    return lbl if abs(cd - dist) < tol else ""


def _owner(D, dist):
    """Index of the corner whose stretch of track a distance falls in."""
    cd = np.array([c[1] for c in D["corners"]])
    return int(np.searchsorted((cd[:-1] + cd[1:]) / 2, dist))


def positions(D, t):
    """Each car's distance, channels and heading at time t (seconds from the line)."""
    out = []
    for X in (D["A"], D["B"]):
        d = float(np.interp(min(t, X["t"][-1]), X["t"], X["d"]))
        ch = {k: float(np.interp(d, X["d"], X[k]))
              for k in ("v", "thr", "brk", "gear", "rpm", "x", "y", "hx", "hy")}
        out.append(dict(d=d, ang=float(np.arctan2(ch["hy"], ch["hx"])), **ch))
    return out


def corner_facts(D, cd, before=260.0, after=160.0):
    """Brake point, apex (lowest) speed and exit speed of each car around one corner."""
    g = D["grid"]
    pre = (g >= cd - before) & (g <= cd)
    win = (g >= cd - before) & (g <= cd + after)
    out = []
    for X in (D["A"], D["B"]):
        b = X["g"]["brk"][pre]
        out.append(dict(
            brake=float(g[pre][np.argmax(b > 5)]) if (b > 5).any() else None,
            apex=float(X["g"]["v"][win].min()) if win.any() else float("nan"),
            exit=float(np.interp(min(cd + after, D["length"]), g, X["g"]["v"]))))
    return out


def decided(D, n=3):
    """The n corners that moved the gap most, each with a short reason."""
    out = []
    for lbl, cd, dt in sorted(D["by_corner"], key=lambda c: -abs(c[2]))[:n]:
        fa, fb = corner_facts(D, cd)
        me, other = (fa, fb) if dt < 0 else (fb, fa)
        why = []
        if me["brake"] is not None and other["brake"] is not None \
                and abs(me["brake"] - other["brake"]) >= 3:
            why.append(f"brakes {abs(me['brake'] - other['brake']):.0f} m "
                       + ("later" if me["brake"] > other["brake"] else "earlier"))
        why.append(f"apex {me['apex'] - other['apex']:+.0f} km/h")
        why.append(f"exit {me['exit'] - other['exit']:+.0f} km/h")
        out.append(dict(corner=lbl, distance=cd, ms=abs(dt) * 1000, why=", ".join(why),
                        who=D["A"]["code"] if dt < 0 else D["B"]["code"],
                        col=A_COL if dt < 0 else B_COL))
    return out


def ribbon_rows(D):
    """(label, A minus B along the lap, substantial-difference edge) for each ribbon row."""
    g, A, B = D["grid"], D["A"]["g"], D["B"]["g"]
    gain = -np.gradient(D["delta"], g) * 1e5               # ms per 100 m; above 0: A gaining
    gain = np.convolve(gain, np.ones(7) / 7, mode="same")  # smooth over ~40 m
    edge = {r[0]: r[3] for r in LIVE_ROWS}
    return [("time gained", gain, GAIN_EDGE),
            ("speed", D["dv"], edge["speed"]),
            ("throttle", A["thr"] - B["thr"], edge["throttle"]),
            ("brake", A["brk"] - B["brk"], edge["brake"]),
            ("gear", A["gear"] - B["gear"], edge["gear"])]


def context(D, key, n=3):
    """Explanatory lines and discrepancy flags for one panel."""
    g, A, B = D["grid"], D["A"], D["B"]
    a, b = A["code"], B["code"]
    lines, flags = [], []

    def near(dist):
        lbl = _nearest(D, dist)
        return f" near T{lbl}" if lbl else ""

    def mark(i, val, text, a_if_positive=True):
        """text is a template with {who} and {v} (the size of the difference)."""
        who = a if (val > 0) == a_if_positive else b
        flags.append((float(g[i]), text.format(who=who, v=abs(val)) + near(g[i]),
                      A_COL if who == a else B_COL))

    if key in ("speed", "dv"):
        dv = D["dv"]
        ia, ib = int(np.argmax(A["g"]["v"])), int(np.argmax(B["g"]["v"]))
        share = float((dv > 0).mean() * 100)
        lines += [f"Top speed   {a} {A['g']['v'][ia]:.0f} km/h at {g[ia]:.0f} m   "
                  f"{b} {B['g']['v'][ib]:.0f} km/h at {g[ib]:.0f} m",
                  f"Slowest point   {a} {A['g']['v'].min():.0f} km/h   "
                  f"{b} {B['g']['v'].min():.0f} km/h",
                  f"{a} is faster over {share:.0f}% of the lap distance, "
                  f"{b} over {100 - share:.0f}%",
                  "A big speed gap on a straight is usually worth less time than "
                  "a small one in a slow corner."]
        for i in _peaks(dv, n):
            mark(i, dv[i], "{who} +{v:.0f} km/h")

    elif key == "delta":
        dt = D["delta"]
        grad = np.gradient(dt, g) * 100_000.0            # ms per 100 m
        i = int(np.argmax(np.abs(dt)))
        lines += [f"Final gap   {dt[-1]:+.3f} s   ({a if dt[-1] <= 0 else b} quicker)",
                  f"Biggest gap   {dt[i]:+.3f} s at {g[i]:.0f} m{near(g[i])}",
                  f"Lead in accumulated time changes hands "
                  f"{int((np.diff(np.sign(dt)) != 0).sum())} times",
                  "Read the slope, not the height: flags mark where time changes "
                  "hands fastest."]
        for j in _peaks(grad, n):
            mark(j, grad[j], "{who} gains {v:.0f} ms per 100 m", a_if_positive=False)

    elif key == "thr":
        diff = A["g"]["thr"] - B["g"]["thr"]
        lines += [f"Full throttle   {a} {(A['g']['thr'] > 95).mean() * 100:.1f}% of the lap"
                  f"   {b} {(B['g']['thr'] > 95).mean() * 100:.1f}%",
                  f"Mean throttle   {a} {A['g']['thr'].mean():.1f}%   "
                  f"{b} {B['g']['thr'].mean():.1f}%",
                  "Throttle differences are mostly about who gets back to power "
                  "first on corner exit."]
        for i in _peaks(diff, n):
            mark(i, diff[i], "{who} +{v:.0f}% throttle")

    elif key == "brk":
        diff = A["g"]["brk"] - B["g"]["brk"]
        lines.append(f"On the brakes   {a} {(A['g']['brk'] > 5).mean() * 100:.1f}% of the lap"
                     f"   {b} {(B['g']['brk'] > 5).mean() * 100:.1f}%")
        bp = _brake_points(D)
        if bp:
            later_a = sum(1 for _, pa, pb in bp if pa > pb)
            lines.append(f"Brakes later   {a} at {later_a} of {len(bp)} corners, "
                         f"{b} at {len(bp) - later_a}")
            lbl, pa, pb = max(bp, key=lambda r: abs(r[1] - r[2]))
            who = a if pa > pb else b
            lines.append(f"Biggest brake-point difference   {abs(pa - pb):.0f} m at "
                         f"T{lbl}, {who} later")
            flags.append((min(pa, pb), f"T{lbl} brake point, {who} later",
                          A_COL if who == a else B_COL))
        lines.append("A later brake point only pays if the exit speed survives it.")
        for i in _peaks(diff, max(1, n - len(flags))):
            mark(i, diff[i], "{who} +{v:.0f}% brake")

    elif key == "gear":
        diff = A["g"]["gear"] - B["g"]["gear"]
        lines += [f"In a different gear over {(np.abs(diff) >= 0.5).mean() * 100:.1f}% "
                  f"of the lap",
                  f"Gear range   {a} {A['g']['gear'].min():.0f}-{A['g']['gear'].max():.0f}"
                  f"   {b} {B['g']['gear'].min():.0f}-{B['g']['gear'].max():.0f}"]
        for i in _peaks(diff, n, sep=15):
            mark(i, diff[i], "{who} a gear higher")

    elif key == "rpm":
        diff = A["g"]["rpm"] - B["g"]["rpm"]
        lines += [f"Peak   {a} {A['g']['rpm'].max():,.0f} rpm   "
                  f"{b} {B['g']['rpm'].max():,.0f} rpm",
                  f"Mean   {a} {A['g']['rpm'].mean():,.0f} rpm   "
                  f"{b} {B['g']['rpm'].mean():,.0f} rpm"]
        for i in _peaks(diff, n):
            mark(i, diff[i], "{who} +{v:,.0f} rpm")

    elif key == "corners" and D["by_corner"]:
        ranked = sorted(enumerate(D["by_corner"]), key=lambda kv: -abs(kv[1][2]))
        total = sum(abs(c[2]) for c in D["by_corner"]) or 1.0
        lines.append("Biggest swings   " + "   ".join(
            f"T{c[0]} {c[2] * 1000:+.0f} ms" for _, c in ranked[:5]))
        top = ranked[0][1]
        lines.append(f"T{top[0]} alone holds {abs(top[2]) / total * 100:.0f}% of all the "
                     f"time that changes hands on this lap")
        lines.append("Each bar is the stretch of track nearest that corner, so the "
                     "bars add up exactly to the lap gap.")
        for i, (lbl, _, dt) in ranked[:n]:
            flags.append((float(i), f"T{lbl} {dt * 1000:+.0f} ms",
                          A_COL if dt < 0 else B_COL))

    return dict(title=TITLES.get(key, key), lines=lines, flags=flags)


# ================================================================ cars

def _shade(col, f):
    r, g, b = mpl.colors.to_rgb(col)
    target = 0.0 if f < 0 else 1.0
    k = abs(f)
    return (r + (target - r) * k, g + (target - g) * k, b + (target - b) * k)


# Simple top-down car for the track map, nose at +x, length 1.
_SIMPLE = [
    ("tyre", [(.14, .07), (.29, .07), (.29, .17), (.14, .17)]),
    ("tyre", [(.14, -.17), (.29, -.17), (.29, -.07), (.14, -.07)]),
    ("tyre", [(-.37, .08), (-.17, .08), (-.17, .19), (-.37, .19)]),
    ("tyre", [(-.37, -.19), (-.17, -.19), (-.17, -.08), (-.37, -.08)]),
    ("wing", [(.40, -.19), (.50, -.19), (.50, .19), (.40, .19)]),
    ("wing", [(-.50, -.17), (-.42, -.17), (-.42, .17), (-.50, .17)]),
    ("body", [(.40, -.03), (.40, .03), (.11, .06), (-.14, .085),
              (-.42, .055), (-.42, -.055), (-.14, -.085), (.11, -.06)]),
]


# Detailed car for the magnified inset, from a top-down draw list whose
# nose points up at y=-155; converted to nose at +x, length 1.
def _detailed():
    L, YC = 324.0, -6.0

    def conv(pts):
        p = np.asarray(pts, float)
        return np.column_stack([-(p[:, 1] - YC) / L, p[:, 0] / L])

    def rect(x, y, w, h):
        return [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]

    def bar(p1, p2, w):
        (x1, y1), (x2, y2) = p1, p2
        dx, dy = x2 - x1, y2 - y1
        n = float(np.hypot(dx, dy)) or 1.0
        nx, ny = -dy / n * w / 2, dx / n * w / 2
        return [(x1 + nx, y1 + ny), (x2 + nx, y2 + ny), (x2 - nx, y2 - ny), (x1 - nx, y1 - ny)]

    def ellipse(x, y, w, h, k=26):
        t = np.linspace(0, 2 * np.pi, k, endpoint=False)
        return list(zip(x + w / 2 + w / 2 * np.cos(t), y + h / 2 + h / 2 * np.sin(t)))

    def arc(x, y, w, h, wd, k=22):
        cx, cy, rx, ry = x + w / 2, y + h / 2, w / 2, h / 2
        t = np.linspace(0, np.pi, k)
        outer = [(cx + (rx + wd / 2) * np.cos(u), cy - (ry + wd / 2) * np.sin(u)) for u in t]
        inner = [(cx + (rx - wd / 2) * np.cos(u), cy - (ry - wd / 2) * np.sin(u)) for u in t[::-1]]
        return outer + inner

    P = []
    add = lambda role, pts: P.append((role, conv(pts)))
    wheels = [(-86, -122, 24, 44), (62, -122, 24, 44), (-92, 92, 28, 48), (64, 92, 28, 48)]

    add("carbon", [(-68, -35), (68, -35), (76, 135), (-76, 135)])            # floor
    for wx, wy, ww, wh in wheels:                                            # suspension
        hub = (wx + ww * .5, wy + wh * .5)
        add("carbon_lt", bar((-14, wy + wh * .35), hub, 3))
        add("carbon_lt", bar((14, wy + wh * .35), hub, 3))
    for wx, wy, ww, wh in wheels:
        add("tyre", rect(wx, wy, ww, wh))
    for wx, wy, ww, wh in wheels:
        add("carbon_lt", ellipse(wx + ww / 2 - 6, wy + wh / 2 - 6, 12, 12, 18))
    add("wing", rect(-66, 122, 12, 34))                                      # rear wing
    add("wing", rect(54, 122, 12, 34))
    add("body", rect(-54, 128, 108, 16))
    add("body_dk", rect(-54, 144, 108, 8))
    add("body", [(-26, -25), (-62, -15), (-66, 45), (-52, 110), (-22, 105)])  # sidepods
    add("body", [(26, -25), (62, -15), (66, 45), (52, 110), (22, 105)])
    add("body_dk", [(-58, 10), (-64, 45), (-52, 105), (-46, 45)])
    add("body_dk", [(58, 10), (64, 45), (52, 105), (46, 45)])
    add("body", [(-16, -95), (16, -95), (24, -10), (18, 125), (-18, 125), (-24, -10)])
    add("carbon", ellipse(-12, 8, 24, 22))                                   # airbox
    add("body", [(-10, -155), (10, -155), (18, -85), (-18, -85)])            # nose
    add("wing", bar((0, -152), (0, -88), 3))
    add("wing", [(-95, -162), (95, -162), (102, -142), (-102, -142)])        # front wing
    add("body", bar((-96, -152), (96, -152), 3))
    add("carbon_lt", rect(-104, -168, 8, 32))
    add("carbon_lt", rect(96, -168, 8, 32))
    add("carbon", ellipse(-14, -48, 28, 52))                                 # cockpit
    add("carbon_lt", arc(-16, -52, 32, 36, 5))                               # halo
    add("carbon_lt", bar((0, -52), (0, -34), 5))
    add("wing", ellipse(-10, -32, 20, 20, 22))                               # helmet
    add("visor", rect(-8, -27, 16, 6))
    return P


_DETAILED = _detailed()


class _Car:
    """A car drawn as one PolyCollection, moved and rotated each frame."""

    def __init__(self, ax, col, C, scale, detailed=False):
        parts = _DETAILED if detailed else _SIMPLE
        fill = {"body": col, "body_dk": _shade(col, -0.38), "wing": C["wing"],
                "tyre": C["tyre"], "carbon": C["carbon"], "carbon_lt": C["carbon_lt"],
                "visor": "#ffc300"}
        if not detailed:
            fill["wing"] = _shade(col, -0.35)
        self.base = [np.asarray(v, float) for _, v in parts]
        self.scale = scale
        self.poly = PolyCollection(self.base, facecolors=[fill[r] for r, _ in parts],
                                   edgecolors="none" if detailed else C["bg"],
                                   linewidths=0 if detailed else 0.9,
                                   zorder=8, animated=True)
        ax.add_collection(self.poly)

    def place(self, x, y, ang):
        c, s = np.cos(ang), np.sin(ang)
        R = np.array([[c, -s], [s, c]]) * self.scale
        self.poly.set_verts([v @ R.T + (x, y) for v in self.base])


def _draw_track(ax, D, C, bed=11.0, line=5.5, label_size=7.5, offset=0.055, sf=8):
    """Track outline coloured by speed advantage, corner labels and the S/F line."""
    A, g = D["A"], D["grid"]
    ax.set_aspect("equal")
    gx, gy = np.interp(g, A["d"], A["x"]), np.interp(g, A["d"], A["y"])
    span = max(np.ptp(gx), np.ptp(gy)) or 1.0

    ax.plot(gx, gy, color=C["ink3"], lw=bed, alpha=0.35, solid_capstyle="round", zorder=1)
    pts = np.column_stack([gx, gy]).reshape(-1, 1, 2)
    cap = float(np.clip(np.abs(D["dv"]).max(), 2.0, 25.0))
    lc = LineCollection(np.concatenate([pts[:-1], pts[1:]], axis=1), cmap=DIVERGE,
                        norm=TwoSlopeNorm(vcenter=0.0, vmin=-cap, vmax=cap),
                        lw=line, zorder=2)
    lc.set_array(D["dv"][:-1])
    ax.add_collection(lc)

    cx0, cy0 = (gx.min() + gx.max()) / 2, (gy.min() + gy.max()) / 2
    for lbl, dist in D["corners"]:
        px, py = np.interp(dist, A["d"], A["x"]), np.interp(dist, A["d"], A["y"])
        vx, vy = px - cx0, py - cy0
        n = np.hypot(vx, vy) or 1.0
        lx, ly = px + vx / n * span * offset, py + vy / n * span * offset
        ax.plot([px, lx], [py, ly], color=C["ink3"], lw=0.7, zorder=3)
        ax.text(lx, ly, lbl, color=C["ink2"], fontsize=label_size, ha="center",
                va="center", zorder=4, bbox=dict(boxstyle="circle,pad=0.22", fc=C["panel"],
                                                 ec=C["grid"], lw=0.8))
    ax.plot(gx[0], gy[0], "s", ms=sf, color=C["ink"], zorder=5)
    return gx, gy, span


# ============================================================== dashboard

class Dashboard:
    """The comparison figure. frame(t) redraws only the parts that move."""

    def __init__(self, D, theme="dark", width=14.0, dpi=90):
        self.D, self.C = D, THEMES[theme]
        self.tmax = max(D["A"]["lap_time"], D["B"]["lap_time"])
        self.dyn, self.markers, self.dials = [], [], []
        with mpl.style.context("default"):
            self.fig = Figure(figsize=(width, width * 1.45), dpi=dpi,
                              facecolor=self.C["bg"])
            self.canvas = FigureCanvasAgg(self.fig)
            self._layout()
            self.canvas.draw()              # everything except the animated parts
        self.bg = self.canvas.copy_from_bbox(self.fig.bbox)

    # ---------------------------------------------------------- layout

    def _layout(self):
        D, fig = self.D, self.fig
        gs = GridSpec(5, 6, figure=fig, width_ratios=[1.65, 0.675, 0.675, 0.675, 0.675, 1.65],
                      height_ratios=[0.5, 6.7, 2.3, 2.0, 1.55],
                      hspace=0.30, wspace=0.34,
                      left=0.07, right=0.975, top=0.977, bottom=0.03)
        self._header(fig.add_subplot(gs[0, :]))
        self._dial(fig.add_subplot(gs[1, 0]), D["A"], A_COL, D["B"])
        self._dial(fig.add_subplot(gs[1, 5]), D["B"], B_COL, D["A"])
        # track on top, one close-up box per car underneath
        mid = gs[1, 1:5].subgridspec(2, 2, height_ratios=[4.1, 1.4], hspace=0.07, wspace=0.04)
        self._map(fig.add_subplot(mid[0, :]))
        self.big, self.big_txt = [], []
        self._car_box(fig.add_subplot(mid[1, 0]), D["A"], A_COL)
        self._car_box(fig.add_subplot(mid[1, 1]), D["B"], B_COL)
        self._won(fig.add_subplot(gs[2, 0:5]), fig.add_subplot(gs[2, 5]))
        self._ribbon(fig.add_subplot(gs[3, :]))
        self._corner_bars(fig.add_subplot(gs[4, :]))

    def _panel(self, ax):
        ax.set_facecolor(self.C["panel"])
        ax.set_xticks([]); ax.set_yticks([])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_color(self.C["grid"]); s.set_linewidth(0.8)

    def _chart(self, ax, ylabel, key=None):
        C = self.C
        ax.set_facecolor(C["panel"])
        for s in ax.spines.values():
            s.set_color(C["grid"]); s.set_linewidth(0.8)
        ax.tick_params(colors=C["ink3"], labelsize=8, length=3)
        ax.grid(True, color=C["grid"], lw=0.6)
        ax.set_axisbelow(True)
        ax.set_ylabel(ylabel, color=C["ink2"], fontsize=9)
        ax.set_xlim(0, self.D["length"])
        for lbl, dist in self.D["corners"]:
            ax.axvline(dist, color=C["grid"], lw=0.6, ls=":", zorder=0)
        self._car_lines(ax)

    def _car_lines(self, ax):
        """One vertical line per car that follows it along the lap."""
        pair = [ax.axvline(0, color=c, lw=1.6, alpha=0.9, zorder=6, animated=True)
                for c in (A_COL, B_COL)]
        self.markers.append(pair)
        self.dyn += pair

    def _title(self, ax, text):
        ax.set_title(text, color=self.C["ink2"], fontsize=9, loc="left", pad=6)

    # ---------------------------------------------------------- panels

    def _header(self, ax):
        D, C = self.D, self.C
        A, B = D["A"], D["B"]
        ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        gap = A["lap_time"] - B["lap_time"]
        win, win_col = (A["code"], A_COL) if gap <= 0 else (B["code"], B_COL)
        ax.text(0, 0.95, f"{A['code']}  vs  {B['code']}", color=C["ink"], fontsize=17,
                fontweight="bold", ha="left", va="top")
        ax.text(0, 0.25, D["label"] or "Fastest-lap comparison", color=C["ink2"],
                fontsize=10, ha="left", va="top")
        ax.text(0.44, 0.92, f"{A['code']}  {fmt_lap(A['lap_time'])}", color=A_COL,
                fontsize=13, ha="right", va="top", family="monospace")
        ax.text(0.44, 0.30, f"{B['code']}  {fmt_lap(B['lap_time'])}", color=B_COL,
                fontsize=13, ha="right", va="top", family="monospace")
        self.clock = ax.text(0.47, 0.62, "", color=C["ink2"], fontsize=11, ha="left",
                             va="center", family="monospace", animated=True)
        ax.text(1, 0.92, f"{abs(gap):.3f} s", color=C["ink"], fontsize=16,
                fontweight="bold", ha="right", va="top", family="monospace")
        ax.text(1, 0.30, f"{win} quicker", color=win_col, fontsize=10, ha="right", va="top")
        self.dyn.append(self.clock)

    def _dial(self, ax, X, col, R):
        """Speed dial for driver X, with figures compared against rival R."""
        C = self.C
        self._panel(ax)
        ax.set_xlim(-1.58, 1.58); ax.set_ylim(-4.48, 1.62); ax.set_aspect("equal")
        ax.set_anchor("N")                  # top-align with the track map
        a0, a1 = np.deg2rad(205), np.deg2rad(-25)
        th = np.linspace(a0, a1, 120)
        ax.plot(np.cos(th), np.sin(th), lw=11, color=C["grid"], solid_capstyle="round")
        arc, = ax.plot([], [], lw=11, color=col, solid_capstyle="round", animated=True)
        for v in range(0, 361, 60):
            a = a0 + (a1 - a0) * v / 360
            ax.plot([0.85 * np.cos(a), np.cos(a)], [0.85 * np.sin(a), np.sin(a)],
                    lw=1.2, color=C["ink3"])
            ax.text(1.17 * np.cos(a), 1.17 * np.sin(a), str(v), color=C["ink3"],
                    fontsize=8.5, ha="center", va="center")
        val = ax.text(0, -0.12, "", color=C["ink"], fontsize=34, fontweight="bold",
                      ha="center", va="center", family="monospace", animated=True)
        ax.text(0, -0.50, "km/h", color=C["ink3"], fontsize=10, ha="center", va="center")
        gear = ax.text(0, 0.44, "", color=C["ink"], fontsize=24, fontweight="bold",
                       ha="center", va="center", family="monospace", animated=True,
                       bbox=dict(boxstyle="round,pad=0.25", fc=C["bg"], ec=col, lw=1.6))

        # throttle bar on the left of the dial, brake bar on the right
        bars = {}
        for ch, x, colour, label in (("thr", -1.43, THR_COL, "THR"),
                                     ("brk", 1.43, BRK_COL, "BRK")):
            ax.add_patch(Rectangle((x - 0.07, -0.55), 0.14, 1.5, fc=C["grid"], ec="none"))
            bar = Rectangle((x - 0.07, -0.55), 0.14, 0.0, fc=colour, ec="none",
                            animated=True)
            ax.add_patch(bar)
            ax.text(x, -0.68, label, color=C["ink3"], fontsize=8, ha="center", va="center")
            bars[ch] = bar
        ax.text(0, 1.43, X["code"] + (f" · {X['compound']}" if X["compound"] else ""),
                color=col, fontsize=15, fontweight="bold", ha="center", va="center")

        mono = dict(family="monospace", va="center")
        rows, y = {}, -0.92

        def header(text):
            nonlocal y
            ax.text(-1.45, y, text, color=C["ink2"], fontsize=9, fontweight="bold",
                    ha="left", va="center")
            ax.plot([-1.45, 1.45], [y - 0.12, y - 0.12], color=C["grid"], lw=0.8)
            y -= 0.28

        def row(label, live):
            nonlocal y
            ax.text(-1.45, y, label, color=C["ink3"], fontsize=10, ha="left", va="center")
            cells = (ax.text(0.30, y, "", color=C["ink"], fontsize=11, ha="right",
                             animated=live, **mono),
                     ax.text(1.06, y, "", color=C["ink2"], fontsize=9.5, ha="right",
                             animated=live, **mono),
                     ax.text(1.32, y, "", color=C["ink3"], fontsize=11, ha="center",
                             animated=live, va="center"))
            y -= 0.245
            return cells

        header(f"Here, vs {R['code']} at this spot")
        for label, *_ in LIVE_ROWS:
            rows[label] = row(label, True)
        y -= 0.06
        header(f"Whole lap, vs {R['code']}")
        for label, fn, fmt, edge, better in LAP_ROWS:
            mine, theirs = float(fn(X)), float(fn(R))
            self._set_row(row(label, False), mine, theirs, fmt, edge, better, col)
        ax.text(0, y - 0.10, "▲ clearly ahead     ▼ clearly behind\n"
                "◆ clearly different     ≈ minimal", color=C["ink3"], fontsize=8,
                ha="center", va="center", linespacing=1.5)

        self.dials.append(dict(arc=arc, val=val, gear=gear, bars=bars, a0=a0, a1=a1,
                               rows=rows, X=X, R=R, col=col))
        self.dyn += ([arc, val, gear] + list(bars.values())
                     + [t for cells in rows.values() for t in cells])

    def _set_row(self, cells, mine, theirs, fmt, edge, better, col):
        value, delta, mark = cells
        diff = mine - theirs
        glyph = _edge(diff, edge, better)
        value.set_text(fmt.format(mine))
        delta.set_text(_signed(diff, fmt))
        mark.set_text(glyph)
        mark.set_color(col if glyph == "▲" else self.C["ink2"] if glyph in "▼◆"
                       else self.C["ink3"])
        mark.set_fontweight("bold" if glyph != "≈" else "normal")

    def _map(self, ax):
        D, C = self.D, self.C
        self._panel(ax)
        gx, gy, span = _draw_track(ax, D, C)
        ax.set_xlim(gx.min() - 0.12 * span, gx.max() + 0.12 * span)
        ax.set_ylim(gy.min() - 0.12 * span, gy.max() + 0.12 * span)
        ax.set_title(f"Track position · line coloured by speed advantage "
                     f"· {D['length']:.0f} m", color=C["ink2"], fontsize=9, pad=7)
        self.cars = [_Car(ax, col, C, span * 0.10) for col in (A_COL, B_COL)]
        self.dyn += [c.poly for c in self.cars]

    def _car_box(self, ax, X, col):
        """Close-up of one car, turning with its heading, with gear and speed."""
        C = self.C
        self._panel(ax)
        # equal scale in x and y, filling the box: car sits at the left, text right
        pos = ax.get_position()
        fw, fh = self.fig.get_size_inches()
        ratio = (pos.width * fw) / (pos.height * fh)
        ax.set_ylim(-0.62, 0.62)
        ax.set_xlim(-0.62, -0.62 + 1.24 * ratio)
        car = _Car(ax, col, C, 0.88, detailed=True)    # stays within 0.55 of centre
        ax.text(0.62, 0.30, X["code"], color=col, fontsize=15, fontweight="bold",
                ha="left", va="center")
        txt = ax.text(0.62, -0.16, "", color=C["ink"], fontsize=11, ha="left", va="center",
                      linespacing=1.6, family="monospace", animated=True)
        self.big.append(car)
        self.big_txt.append(txt)
        self.dyn += [car.poly, txt]

    def _won(self, ax, tx):
        """The gap along the lap, with sector bands and the biggest moments named."""
        D, C, g = self.D, self.C, self.D["grid"]
        A, B, dt = D["A"], D["B"], D["delta"]
        self._chart(ax, "gap  [s]")
        lo, hi = min(float(dt.min()), 0.0), max(float(dt.max()), 0.0)
        span = (hi - lo) or 0.1
        ax.set_ylim(lo - 0.15 * span, hi + 0.45 * span)      # headroom for sector labels

        if A["sectors"] and B["sectors"]:
            ends = [0.0, *np.cumsum(A["sectors"])[:2], A["lap_time"]]
            edges = [float(np.interp(t, A["g"]["t"], g)) for t in ends]
            for i in range(3):
                x0, x1 = edges[i], edges[i + 1]
                dd = A["sectors"][i] - B["sectors"][i]
                if i % 2 == 0:
                    ax.axvspan(x0, x1, color=C["grid"], alpha=0.5, zorder=0, lw=0)
                ax.text((x0 + x1) / 2, 0.93,
                        f"S{i + 1}   {A['code'] if dd <= 0 else B['code']} {abs(dd):.3f} s",
                        transform=ax.get_xaxis_transform(), ha="center", va="center",
                        color=A_COL if dd <= 0 else B_COL, fontsize=10, fontweight="bold")

        ax.plot(g, dt, color=C["ink"], lw=2, zorder=3)
        ax.fill_between(g, dt, 0, where=dt <= 0, color=A_COL, alpha=0.28, interpolate=True)
        ax.fill_between(g, dt, 0, where=dt >= 0, color=B_COL, alpha=0.28, interpolate=True)
        ax.axhline(0, color=C["ink3"], lw=1)
        ax.text(0.005, 0.04, f"below the line: {A['code']} ahead · above: {B['code']} ahead",
                transform=ax.transAxes, color=C["ink3"], fontsize=8)
        top = decided(D)
        for m in top:
            y = float(np.interp(m["distance"], g, dt))
            ax.annotate(f"T{m['corner']}", xy=(m["distance"], y),
                        xytext=(0, -16 if m["who"] == A["code"] else 13),
                        textcoords="offset points", ha="center", va="center", color=C["ink"],
                        fontsize=9, fontweight="bold", zorder=7,
                        arrowprops=dict(arrowstyle="-", color=C["ink3"], lw=0.8))
        self._title(ax, "Where the lap was won · the gap between the two cars along the lap")

        tx.axis("off")
        tx.text(0, 1.0, "What decided it", color=C["ink"], fontsize=11, fontweight="bold",
                va="top", transform=tx.transAxes)
        if not top:
            tx.text(0, 0.84, "No corner positions for this session", color=C["ink3"],
                    fontsize=9, va="top", transform=tx.transAxes)
        for i, m in enumerate(top):
            y = 0.84 - i * 0.29
            tx.text(0, y, f"T{m['corner']}  ·  {m['who']} +{m['ms']:.0f} ms", color=m["col"],
                    fontsize=10.5, fontweight="bold", va="top", transform=tx.transAxes)
            tx.text(0, y - 0.1, m["why"], color=C["ink2"], fontsize=9, va="top",
                    transform=tx.transAxes)

    def _ribbon(self, ax):
        """One strip per channel along the lap, coloured by who is higher there."""
        D, C, L = self.D, self.C, self.D["length"]
        A, B = D["A"]["code"], D["B"]["code"]
        rows = ribbon_rows(D)
        base = np.array(to_rgb(C["panel"]))
        ca, cb = np.array(to_rgb(A_COL)), np.array(to_rgb(B_COL))
        img = np.empty((len(rows), len(D["grid"]), 3))
        for r, (_, diff, edge) in enumerate(rows):
            size = np.abs(diff)
            k = np.where(size >= edge, 0.45 + 0.55 * np.clip((size - edge) / (2 * edge), 0, 1),
                         0.0)                                   # stronger colour, bigger gap
            img[r] = base + (np.where(diff[:, None] > 0, ca, cb) - base) * k[:, None]
        ax.imshow(img, aspect="auto", extent=(0, L, len(rows) - 0.5, -0.5),
                  interpolation="nearest", zorder=1)
        for r in range(1, len(rows)):
            ax.axhline(r - 0.5, color=C["bg"], lw=3, zorder=2)
        for s in ax.spines.values():
            s.set_color(C["grid"]); s.set_linewidth(0.8)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([r[0] for r in rows], color=C["ink2"], fontsize=9.5)
        ax.tick_params(colors=C["ink3"], labelsize=8, length=0)
        ax.set_xlim(0, L)
        for lbl, cd in D["corners"]:
            ax.axvline(cd, color=C["ink3"], lw=0.6, ls=":", alpha=0.7, zorder=3)
            ax.text(cd, -0.62, f"T{lbl}", color=C["ink3"], fontsize=7.5, ha="center",
                    va="bottom")
        self._car_lines(ax)
        ax.annotate(f"Who has the edge, metre by metre · teal = {A} higher, "
                    f"orange = {B} higher, blank = about the same, stronger colour = "
                    f"bigger gap · top row: who is gaining time there",
                    xy=(0, 1), xycoords="axes fraction", xytext=(0, 17),
                    textcoords="offset points", color=C["ink2"], fontsize=9, va="bottom",
                    ha="left")

    def _corner_bars(self, ax):
        D, C = self.D, self.C
        ax.set_facecolor(C["panel"])
        for s in ax.spines.values():
            s.set_color(C["grid"]); s.set_linewidth(0.8)
        ax.tick_params(colors=C["ink3"], labelsize=8, length=3)
        ax.grid(True, axis="y", color=C["grid"], lw=0.6)
        ax.set_axisbelow(True)
        ax.set_ylabel("time delta  [ms]", color=C["ink2"], fontsize=9)
        if not D["by_corner"]:
            ax.text(0.5, 0.5, "No corner positions for this session", color=C["ink3"],
                    ha="center", va="center", transform=ax.transAxes)
            ax.set_xticks([]); ax.set_yticks([])
            return
        vals = np.array([c[2] for c in D["by_corner"]]) * 1000
        ax.bar(range(len(vals)), vals, width=0.6,
               color=[A_COL if v < 0 else B_COL for v in vals])
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels([f"T{c[0]}" for c in D["by_corner"]], fontsize=7.5)
        ax.axhline(0, color=C["ink3"], lw=1)
        for x, _, col in context(D, "corners")["flags"]:
            ax.plot([x], [1.0], "v", ms=6.5, color=col, mec="none", clip_on=False,
                    zorder=9, transform=ax.get_xaxis_transform())
        self._title(ax, f"Time gained and lost by corner · {D['A']['code']} takes "
                        f"{abs(vals[vals < 0].sum()):.0f} ms, gives back "
                        f"{vals[vals > 0].sum():.0f} ms · bars add up to the lap gap; "
                        f"below zero {D['A']['code']} quicker")

    # ---------------------------------------------------------- motion

    def state(self, t):
        """Each car's position and channels at time t (seconds from the line)."""
        return positions(self.D, t)

    def _clock_text(self, t, sA, sB):
        A, B = self.D["A"], self.D["B"]
        if t >= self.tmax:
            gap = A["lap_time"] - B["lap_time"]
            return f"lap complete · {A['code'] if gap <= 0 else B['code']} by {abs(gap):.3f} s"
        if abs(sA["d"] - sB["d"]) < 0.5:
            return f"t {t:5.1f} s · level"
        lead, trail = (A, sB) if sA["d"] > sB["d"] else (B, sA)
        interval = t - float(np.interp(trail["d"], lead["d"], lead["t"]))
        return (f"t {t:5.1f} s · {lead['code']} ahead by "
                f"{abs(sA['d'] - sB['d']):.0f} m ({interval:.2f} s)")

    def _update(self, t):
        sA, sB = self.state(t)
        for s, dial, car, big, txt in zip((sA, sB), self.dials, self.cars, self.big,
                                          self.big_txt):
            frac = float(np.clip(s["v"] / 360.0, 0, 1))
            th = np.linspace(dial["a0"], dial["a0"] + (dial["a1"] - dial["a0"]) * frac, 120)
            dial["arc"].set_data(np.cos(th), np.sin(th))
            dial["val"].set_text(f"{s['v']:.0f}")
            dial["gear"].set_text(f"{s['gear']:.0f}")
            for ch, bar in dial["bars"].items():
                bar.set_height(1.5 * float(np.clip(s[ch], 0, 100)) / 100)
            R = dial["R"]
            for label, ch, fmt, edge, better in LIVE_ROWS:
                theirs = float(np.interp(s["d"], R["d"], R[ch]))   # rival, same spot
                mine = round(s[ch]) if ch == "gear" else s[ch]
                theirs = round(theirs) if ch == "gear" else theirs
                self._set_row(dial["rows"][label], mine, theirs, fmt, edge, better,
                              dial["col"])
            car.place(s["x"], s["y"], s["ang"])
            big.place(0.0, 0.0, s["ang"])
            txt.set_text(f"gear {s['gear']:.0f}\n{s['v']:.0f} km/h")
        for la, lb in self.markers:
            la.set_xdata([sA["d"], sA["d"]])
            lb.set_xdata([sB["d"], sB["d"]])
        self.clock.set_text(self._clock_text(t, sA, sB))
        return sA, sB

    def frame(self, t, quality=88):
        """JPEG bytes of the dashboard at time t."""
        with mpl.style.context("default"):
            self._update(t)
            self.canvas.restore_region(self.bg)
            for a in self.dyn:
                a.axes.draw_artist(a)
        rgb = np.asarray(self.canvas.buffer_rgba())[..., :3]
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="JPEG", quality=quality)
        return buf.getvalue()

    def save(self, path, t=0.0, dpi=150):
        """Write a still of the dashboard at time t."""
        with mpl.style.context("default"):
            self._update(t)
            self.fig.savefig(path, dpi=dpi, facecolor=self.C["bg"])


# ================================================================ detail

class Detail:
    """One panel enlarged, with flags labelled, context underneath, and both cars'
    current positions on the chart and on a small track map. frame() redraws only
    the parts that move."""

    CHANNEL = {"speed": "v", "thr": "thr", "brk": "brk", "gear": "gear", "rpm": "rpm"}

    def __init__(self, D, key, theme="dark", width=14.0, dpi=90):
        self.D, self.key, self.C = D, key, THEMES[theme]
        self.dyn = []
        with mpl.style.context("default"):
            self.fig = Figure(figsize=(width, width * 0.5), dpi=dpi, facecolor=self.C["bg"])
            self.canvas = FigureCanvasAgg(self.fig)
            self._layout()
            self.canvas.draw()
        self.bg = self.canvas.copy_from_bbox(self.fig.bbox)

    def _layout(self):
        D, C, key, fig = self.D, self.C, self.key, self.fig
        g, A, B = D["grid"], D["A"], D["B"]
        ctx = context(D, key)
        gs = GridSpec(2, 2, figure=fig, width_ratios=[3.0, 1.0], height_ratios=[3.1, 1.0],
                      hspace=0.30, wspace=0.05, left=0.06, right=0.985, top=0.88,
                      bottom=0.04)
        ax = fig.add_subplot(gs[0, 0])
        ax.set_facecolor(C["panel"])
        for s in ax.spines.values():
            s.set_color(C["grid"]); s.set_linewidth(0.8)
        ax.tick_params(colors=C["ink3"], labelsize=9)
        ax.grid(True, color=C["grid"], lw=0.6)
        ax.set_axisbelow(True)
        fig.text(0.06, 0.955, f"{ctx['title']} · {A['code']} vs {B['code']}",
                 color=C["ink"], fontsize=14, fontweight="bold", va="center")

        if key == "corners":
            vals = np.array([c[2] for c in D["by_corner"]]) * 1000
            ax.bar(range(len(vals)), vals, width=0.6,
                   color=[A_COL if v < 0 else B_COL for v in vals])
            ax.set_xticks(range(len(vals)))
            ax.set_xticklabels([f"T{c[0]}" for c in D["by_corner"]], fontsize=9)
            for i, v in enumerate(vals):
                ax.text(i, v, f"{v:+.0f}", color=C["ink2"], fontsize=8, ha="center",
                        va="bottom" if v >= 0 else "top")
            ax.set_ylabel("time delta  [ms]", color=C["ink2"])
        else:
            if key in ("delta", "dv"):
                y = D[key]
                ax.plot(g, y, color=C["ink"], lw=2)
                lo, hi = (y <= 0, y >= 0) if key == "delta" else (y >= 0, y <= 0)
                ax.fill_between(g, y, 0, where=lo, color=A_COL, alpha=0.25, interpolate=True)
                ax.fill_between(g, y, 0, where=hi, color=B_COL, alpha=0.25, interpolate=True)
                ax.axhline(0, color=C["ink3"], lw=0.8)
            else:
                ch = self.CHANNEL[key]
                draw = ax.step if key == "gear" else ax.plot
                kw = dict(where="post") if key == "gear" else {}
                draw(g, A["g"][ch], color=A_COL, lw=1.8, label=A["code"], **kw)
                draw(g, B["g"][ch], color=B_COL, lw=1.8, ls="--", label=B["code"], **kw)
                fig.legend(loc="upper left", bbox_to_anchor=(0.36, 0.99), ncol=2,
                           fontsize=10, frameon=False, labelcolor=C["ink2"])
            ax.set_xlim(0, D["length"])
            ax.set_xlabel("distance  [m]", color=C["ink2"])
            for lbl, dist in D["corners"]:
                ax.axvline(dist, color=C["grid"], lw=0.7, ls=":")
                ax.text(dist, 1.01, f"T{lbl}", transform=ax.get_xaxis_transform(),
                        color=C["ink3"], fontsize=7, ha="center", va="bottom")

        # flags: dotted, so they never look like the moving car markers
        for j, (x, lbl, col) in enumerate(ctx["flags"]):
            ax.axvline(x, color=col, lw=1.0, ls=(0, (2, 2)), alpha=0.8, zorder=5)
            ax.annotate(lbl, xy=(x, 0.9 - j * 0.11), xycoords=ax.get_xaxis_transform(),
                        color=C["bg"], fontsize=8.5, ha="center", va="center", zorder=10,
                        bbox=dict(boxstyle="round,pad=0.35", fc=col, ec="none"))

        # where each car is right now: a solid line, and a dot on its trace
        self.lines, self.dots = [], []
        if key != "corners" or D["by_corner"]:
            for col in (A_COL, B_COL):
                self.lines.append(ax.axvline(0, color=col, lw=2.2, zorder=7, animated=True))
                dot, = ax.plot([], [], "o", ms=9, color=col, mec=C["panel"], mew=1.6,
                               zorder=8, animated=True)
                self.dots.append(dot)
            self.dyn += self.lines + (self.dots if key != "corners" else [])

        # small track map with both cars
        m = fig.add_subplot(gs[0, 1])
        m.set_facecolor(C["panel"])
        m.set_xticks([]); m.set_yticks([])
        for s in m.spines.values():
            s.set_color(C["grid"]); s.set_linewidth(0.8)
        gx, gy, span = _draw_track(m, D, C, bed=7.0, line=3.4, label_size=6.5,
                                   offset=0.075, sf=6)
        m.set_xlim(gx.min() - 0.14 * span, gx.max() + 0.14 * span)
        m.set_ylim(gy.min() - 0.14 * span, gy.max() + 0.14 * span)
        self.cars = [_Car(m, col, C, span * 0.13) for col in (A_COL, B_COL)]
        self.readout = []
        for j, (X, col) in enumerate(((A, A_COL), (B, B_COL))):
            y = 1.13 - j * 0.075
            m.text(0.0, y, X["code"], transform=m.transAxes, color=col, fontsize=10,
                   fontweight="bold", ha="left", va="bottom")
            self.readout.append(m.text(0.17, y, "", transform=m.transAxes, color=C["ink"],
                                       fontsize=9.5, family="monospace", ha="left",
                                       va="bottom", animated=True))
        self.dyn += [c.poly for c in self.cars] + self.readout

        txt = fig.add_subplot(gs[1, :])
        txt.axis("off")
        for i, line in enumerate(ctx["lines"]):
            txt.text(0, 0.95 - i * 0.24, line, color=C["ink2"], fontsize=10, va="top",
                     transform=txt.transAxes)

    def _update(self, states):
        D, key = self.D, self.key
        for j, s in enumerate(states):
            if self.lines:
                if key == "corners":
                    x = _owner(D, s["d"]) + (-0.14 if j == 0 else 0.14)
                    self.lines[j].set_xdata([x, x])
                else:
                    self.lines[j].set_xdata([s["d"], s["d"]])
                    if key in self.CHANNEL:
                        val = s[self.CHANNEL[key]]
                        val = round(val) if key == "gear" else val
                    else:
                        val = float(np.interp(s["d"], D["grid"], D[key]))
                    self.dots[j].set_data([s["d"]], [val])
            self.cars[j].place(s["x"], s["y"], s["ang"])
            corner = _nearest(D, s["d"])
            self.readout[j].set_text(f"{s['d']:5,.0f} m  {('T' + corner) if corner else '':<4}"
                                     f" {s['v']:3.0f} km/h")

    def frame(self, states, quality=88):
        """JPEG bytes of the panel with the cars where `states` puts them."""
        with mpl.style.context("default"):
            self._update(states)
            self.canvas.restore_region(self.bg)
            for a in self.dyn:
                a.axes.draw_artist(a)
        rgb = np.asarray(self.canvas.buffer_rgba())[..., :3]
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="JPEG", quality=quality)
        return buf.getvalue()


# ==================================================================== UI

def duel(session=None, code_a=None, code_b=None, theme="dark", width=14.0, dpi=90,
         live=None):
    """Dashboard with season/event/session pickers, driver pickers and a play button.

    `live` is accepted so older calls keep working; playback is always on.
    """
    import ipywidgets as W
    from IPython.display import display

    st = dict(session=session, dash=None, detail=None, cache={}, quiet=False, step=8,
              dash_ms=0.0, detail_ms=0.0)
    wide = {"description_width": "62px"}

    year_dd = W.Dropdown(options=list(range(2018, 2027)), value=2026,
                         description="Season", style=wide, layout=W.Layout(width="160px"))
    event_dd = W.Dropdown(options=[], description="Event", style=wide,
                          layout=W.Layout(width="320px"))
    sess_dd = W.Dropdown(options=SESSIONS, value="Qualifying", description="Session",
                         style=wide, layout=W.Layout(width="230px"))
    load_btn = W.Button(description="Load session", layout=W.Layout(width="130px"))
    a_dd = W.Dropdown(options=[], description="Driver A", style=wide,
                      layout=W.Layout(width="250px"))
    b_dd = W.Dropdown(options=[], description="Driver B", style=wide,
                      layout=W.Layout(width="250px"))
    swap_btn = W.Button(description="Swap", layout=W.Layout(width="80px"))
    play = W.Play(value=0, min=0, max=100, step=8, interval=80, description="Play")
    slider = W.IntSlider(value=0, min=0, max=100, readout=False, continuous_update=True,
                         layout=W.Layout(width="460px"))
    W.jslink((play, "value"), (slider, "value"))
    speed_dd = W.Dropdown(options=[("½×", 0.5), ("1×", 1.0),
                                   ("2×", 2.0), ("4×", 4.0)],
                          value=1.0, description="Speed", style={"description_width": "44px"},
                          layout=W.Layout(width="120px"))
    clock = W.HTML()
    status = W.HTML()
    view = W.Image(format="jpeg", layout=W.Layout(width="100%"))
    detail_tb = W.ToggleButtons(options=["Off"] + list(PANELS), value="Off",
                                description="Expand", style={"button_width": "84px"})
    detail_img = W.Image(format="jpeg", layout=W.Layout(width="100%", display="none"))

    def say(msg, err=False):
        colour = "#c0392b" if err else "#7d8e9c"
        status.value = f"<span style='color:{colour};font-size:12px'>{msg}</span>"

    def tif1():
        import tif1 as module
        return module

    # ---------------------------------------------------------- pickers

    def fill_events(_=None, want=None):
        try:
            names = tif1().get_events(year_dd.value)["EventName"].tolist()
        except Exception as e:
            say(f"Could not list {year_dd.value} events: {e}", err=True)
            return
        st["quiet"] = True
        event_dd.options = names
        if want in names:
            event_dd.value = want
        st["quiet"] = False

    def load_session(_=None):
        if not event_dd.value:
            say("Pick an event first.", err=True)
            return
        load_btn.disabled = True
        say(f"Loading {year_dd.value} {event_dd.value} {sess_dd.value} … "
            f"the first pull of a session can take a minute.")
        try:
            s = tif1().get_session(year_dd.value, event_dd.value, sess_dd.value)
            s.laps
        except Exception as e:
            say(f"Could not load that session: {e}", err=True)
            load_btn.disabled = False
            return
        load_btn.disabled = False
        st["session"] = s
        st["cache"].clear()
        fill_drivers()

    def fill_drivers():
        laps = st["session"].laps
        table = pd.DataFrame({"Driver": np.asarray(laps["Driver"]),
                              "LapTime": np.asarray(laps["LapTime"])})
        best = (table[table["LapTime"].notna()]
                .groupby("Driver")["LapTime"].min().sort_values())
        if len(best) < 2:
            say("Fewer than two drivers set a time in this session.", err=True)
            return
        opts = [(f"{c}   {fmt_lap(_seconds(lt))}", c) for c, lt in best.items()]
        codes = list(best.index)
        a = code_a if code_a in codes else codes[0]
        b = code_b if code_b in codes and code_b != a else next(c for c in codes if c != a)
        st["quiet"] = True
        a_dd.options, b_dd.options = opts, opts
        a_dd.value, b_dd.value = a, b
        st["quiet"] = False
        rebuild()

    # ---------------------------------------------------------- dashboard

    def rebuild(_=None):
        if st["quiet"] or st["session"] is None:
            return
        a, b = a_dd.value, b_dd.value
        if not a or not b:
            return
        if a == b:
            say("Pick two different drivers.", err=True)
            return
        key = (id(st["session"]), a, b)
        if key not in st["cache"]:
            say(f"Loading telemetry for {a} and {b} …")
            try:
                st["cache"][key] = build(st["session"], a, b)
            except Exception as e:
                say(f"Could not build {a} vs {b}: {e}", err=True)
                return
        D = st["cache"][key]
        dash = Dashboard(D, theme=theme, width=width, dpi=dpi)
        st["dash_ms"] = timed(lambda: dash.frame(dash.tmax * 0.4))
        st["dash"] = dash
        play.playing = False
        st["quiet"] = True
        play.max = slider.max = int(np.ceil(dash.tmax * 100))
        slider.value = 0
        st["quiet"] = False
        show_detail()
        say(f"{D['A']['code']} vs {D['B']['code']} · {D['label'] or 'session'}")

    def timed(fn):
        """Milliseconds one call of fn takes (best of two)."""
        best = float("inf")
        for _ in range(2):
            t0 = time.perf_counter()
            fn()
            best = min(best, (time.perf_counter() - t0) * 1000)
        return best

    def tune():
        """Set the play rate from how long this machine takes to draw a frame."""
        play.interval = int(max(60, (st["dash_ms"] + st["detail_ms"]) * 1.4))
        st["step"] = max(1, round(play.interval / 10))       # slider runs in 1/100 s
        set_speed()

    def show_frame(_=None):
        dash = st["dash"]
        if dash is None or st["quiet"]:
            return
        t = slider.value / 100.0
        view.value = dash.frame(t)
        if st["detail"] is not None:
            detail_img.value = st["detail"].frame(positions(dash.D, t))
        clock.value = (f"<span style='font-family:monospace;font-size:13px'>"
                       f"{min(t, dash.tmax):6.2f} s / {dash.tmax:.2f} s</span>")

    def set_speed(_=None):
        play.step = max(1, round(st["step"] * speed_dd.value))

    def swap(_=None):
        st["quiet"] = True
        a_dd.value, b_dd.value = b_dd.value, a_dd.value
        st["quiet"] = False
        rebuild()

    def show_detail(_=None):
        dash = st["dash"]
        if dash is None:
            return
        key = PANELS.get(detail_tb.value)
        st["detail"], st["detail_ms"] = None, 0.0
        if key is None:
            detail_img.layout.display = "none"
        else:
            det = Detail(dash.D, key, theme=theme, width=width, dpi=dpi)
            st["detail_ms"] = timed(lambda: det.frame(positions(dash.D, dash.tmax * 0.4)))
            st["detail"] = det
            detail_img.layout.display = None
        tune()
        show_frame()

    # start from the session that was passed in, if any
    info = session_meta(session) if session is not None else {}
    if info.get("Year") in year_dd.options:
        year_dd.value = info["Year"]
    if info.get("SessionName") in SESSIONS:
        sess_dd.value = info["SessionName"]

    year_dd.observe(lambda c: fill_events(), "value")
    load_btn.on_click(load_session)
    a_dd.observe(rebuild, "value")
    b_dd.observe(rebuild, "value")
    swap_btn.on_click(swap)
    slider.observe(show_frame, "value")
    speed_dd.observe(set_speed, "value")
    detail_tb.observe(show_detail, "value")

    display(W.VBox([
        W.HBox([year_dd, event_dd, sess_dd, load_btn]),
        W.HBox([a_dd, b_dd, swap_btn]),
        W.HBox([play, slider, speed_dd, clock]),
        status, view, detail_tb, detail_img,
    ]))

    fill_events(want=info.get("EventName"))
    if session is not None:
        fill_drivers()
    else:
        say("Pick a season, event and session, then press Load session.")
