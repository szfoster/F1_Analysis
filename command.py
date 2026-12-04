"""command.py - the two-seat page: a command center and the driver's cockpit on one clock.

    import consistency, command
    C = consistency.collect(2024, "Monaco Grand Prix")
    command.build(C, "tracks/2024_monaco-grand-prix", session)            # every driver, quickest two first
    command.build(C, "tracks/2024_monaco-grand-prix", session, "LEC", "PIA")

Left, the command center: drop-downs for the driver in the seat and the one to compare with,
the map, speed and gap traces with a cursor that follows the lap, the corner coming up (how
the driver usually does it, how much it varies, what the other driver does), the what-ifs,
and the plan. Sending a what-if puts it in the plan; the plan panel then plays the lap 2,000
times: a corner in the plan comes off as often as the driver's own passes there already did
everything it asks, and when it doesn't, it goes like one of those other passes (timed from
its speed trace, scaled to that lap's official time). The rest of the lap goes as on the lap
the plan started from, or varies corner by corner like the driver's passes. It shows how often
the plan beats that lap, and the other driver.

The purple target car in the cockpit can drive the plan if everything comes off, one simulated
attempt (misses and all: it plays from the start, each plan corner's result shows on the wheel
after its apex and as a tick or cross on the map), the best official sectors, or nothing. A timer
at the top of the race screen and its name plate show its lap clock and how far ahead (▲) or
behind (▼, in red) it is. A fading trail on the road behind it is a visual guide (it drives the
seat driver's own path, ahead or behind in time). The wheel's delta reads against it, and each
instruction shows on the wheel display as the driver approaches its corner.

Above them, the sections: the lap, each sector, or each corner. Picking one shades it on the map
and on the track, zooms the traces in on it, shows both drivers' times through it (official sector
times for a sector) and the driver's own other passes, and plays it round and round with both cars
starting it together (untick that to keep the real gap). It also colours the road where the
driver's quick laps were faster than their slow ones (laps ranked by official sector time; green
faster, red slower, only where the difference is beyond 2.5 standard errors), with bars where the
quick and slow laps braked and got back on full throttle. All of it is measured: the line across
the road is not, since in this feed it didn't separate quick passes from slow ones.

A second tab, the simulated run, splits every attempt at the plan into the same pieces as the lap:
each sector and corner (or any stretch, say T5 to T8), with both drivers' actual times, the plan if
it all comes off, the typical attempt with its 8-in-10 range, and how often it beats the other
driver there. Up to three plans can be saved and compared over the stretch, and the what-ifs for
its corners can be sent from there. The main tab also has the two laps' throttle and brake.

Right, the driver: the 3D cockpit from trackmodel, with its own play bar driving both sides.
The cars are in their teams' colours with their race numbers (no team marks or logos).
"""
import json

import numpy as np

import trackmodel as tm
import whatif

__version__ = "0.4.1"


def build(C, folder, session, code=None, rival=None, drivers=None, W=None, height=900, save=True):
    """Build and show the two-seat page for every driver (or `drivers`); it is also saved in the
    track folder as command.html. `code` and `rival` are the two shown first (default: quickest two)."""
    meta, glb, folder = tm._source(folder)
    name = tm._session_meta(session).get("SessionName", "Qualifying")
    pool = list(drivers) if drivers else tm._best_codes(session, 40)
    for c in (code, rival):
        if c and c not in pool:
            pool.append(c)
    print(f"{len(pool)} drivers: laps on the replay clock ...")
    runs = []
    for c in pool:
        try:
            runs.append(tm._car_run(session, c, meta))
        except Exception as e:
            print(f"  {c}: left out of the replay ({e})")
    knots, lines = tm._anchors(runs)
    until = max(k[1][-1] for k in knots)
    frames = {r["code"]: tm._car_frames(r, k, until) for r, k in zip(runs, knots)}
    print("  ... and the what-ifs for each")
    exports = {}
    for i, c in enumerate(frames, 1):
        try:
            Wc = W if (W is not None and getattr(W, "code", None) == c) else whatif.build(C, c, session=name, quiet=True)
            exports[c] = whatif.export(Wc)
        except Exception as e:
            print(f"  {c}: no what-ifs ({e})")
        print(f"\r  {i}/{len(frames)} drivers", end="", flush=True)
    print()
    keep = [c for c in frames if c in exports]
    if len(keep) < 2:
        raise ValueError("fewer than two drivers could be set up")
    keep.sort(key=lambda c: frames[c]["lap"])
    code = code if code in keep else keep[0]
    rival = rival if rival in keep and rival != code else next(c for c in keep if c != code)
    line = np.asarray(meta["centreline"], float)
    every = max(1, len(line) // 700)
    c_every = max(1, int(round(4.0 / float(meta["step"]))))                  # the middle of the road every ~4 m, for the 3D band
    data = dict(frames={c: frames[c] for c in keep}, whatif={c: exports[c] for c in keep},
                drivers=[dict(code=c, team=frames[c].get("team") or "", lap=frames[c]["lap"],
                              number=frames[c].get("number")) for c in keep],
                code=code, rival=rival, Lmodel=len(line) * float(meta["step"]),
                outline=np.round(line[::every][:, [0, 2]], 1).tolist(), outline_step=every * float(meta["step"]),
                centre=np.round(line[::c_every], 2).tolist(), centre_step=c_every * float(meta["step"]),
                half=tm.WIDTH / 2, sector_lines=[round(float(D), 1) for D, _ in lines] if len(lines) == 2 else None,
                corners=[dict(label="T" + str(c["label"]), x=c["x"], z=c["z"]) for c in meta["corners"]],
                title=meta["title"])
    page = tm._page(meta, glb, [frames[code], frames[rival]], head=_HEAD,
                    body=_BODY.replace("__CC__", json.dumps(data)))
    if folder is not None and save:
        path = folder / "command.html"
        path.write_text(page, encoding="utf-8")
        print(f"saved {path} ({len(page) / 1e6:.1f} MB; open it in a browser for the full-size view)")
    return tm._iframe(page, height)


_HEAD = r"""<style>
  #seat{left:44vw}
  #ui{max-width:230px;font-size:11px;padding:7px 9px}
  #ui > .sub, #ui .row:has(#ex), #ui .row:has(#angled){display:none}
  #hud{min-width:0;width:calc(100% - 40px);max-width:600px}
  body.cockpit #hud{max-width:calc(100% - 290px)}
  #cc #cc-map{max-height:250px}
  #cc{position:fixed;left:0;top:0;bottom:0;width:44vw;overflow-y:auto;background:#0b1117;color:#dfe7ee;
      font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif;font-size:12px;
      box-sizing:border-box;padding:10px 12px 40px;border-right:1px solid #1f2a35}
  #cc h1{font-size:15px;margin:0 0 2px}
  #cc h2{font-size:11px;letter-spacing:.06em;text-transform:uppercase;color:#8aa0b4;margin:14px 0 6px;font-weight:700}
  #cc h2 span{text-transform:none;letter-spacing:0}
  #cc .muted{color:#8aa0b4} #cc .small{font-size:11px}
  #cc svg{display:block;width:100%;height:auto;background:#0f1720;border-radius:6px}
  #cc .row{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
  #cc .A{color:#14b8c6} #cc .B{color:#ff7a55} #cc .T{color:#b07cff}
  #cc table{border-collapse:collapse;width:100%;font-size:11.5px}
  #cc td,#cc th{padding:3px 5px;border-bottom:1px solid #1c2733;text-align:left;vertical-align:top}
  #cc th{color:#8aa0b4;font-weight:600}
  #cc td.num{text-align:right;font-family:ui-monospace,Menlo,monospace;white-space:nowrap}
  #cc button,#cc select{background:#1b2733;color:#e8eef4;border:1px solid #2d3f50;border-radius:5px;padding:2px 8px;
             font-size:11px;cursor:pointer;font-family:inherit}
  #cc select{font-size:12px;padding:3px 6px}
  #cc button.on{background:#7c4dff;border-color:#9b7bff}
  #cc button:disabled{opacity:.35;cursor:default}
  #cc .tag{font-size:10px;padding:0 5px;border-radius:7px;background:#1f2b37;color:#9fb3c6;margin-left:4px}
  #cc .real{background:#173a2a;color:#6fe3a5}
  #cc .bad{color:#ff8f8f} #cc .good{color:#6fe3a5}
  #cc .kpi{display:flex;gap:16px;flex-wrap:wrap}
  #cc .tabs{display:flex;gap:2px;margin:10px 0 2px;border-bottom:1px solid #2a3744}
  #cc .tabs button{border-radius:6px 6px 0 0;border-bottom:none;padding:5px 12px;font-size:12px;background:#121b24}
  #cc .tabs button.on{background:#1f2d3b;border-color:#3a4f63;color:#fff}
  #cc #cc-secbar{gap:4px} #cc #cc-secbar button{min-width:30px;padding:2px 6px}
  #cc #cc-secbar .gap{width:8px}
  #cc .kpi div{min-width:92px} #cc .kpi b{display:block;font-size:17px;font-family:ui-monospace,Menlo,monospace}
</style>"""

_BODY = r"""<div id="cc">
  <h1 id="cc-title"></h1>
  <div class="row" style="margin:6px 0 2px"><span class="A">Driver</span><select id="cc-a"></select>
    <span class="B">compare with</span><select id="cc-b"></select></div>
  <div class="muted small" id="cc-sub"></div>
  <div class="tabs"><button id="tab-cc" class="on">Command center</button><button id="tab-sim">Simulated run</button></div>
  <div id="cc-main">
  <h2>Section <span class="muted small">· picks out part of the track and plays it round and round</span></h2>
  <div class="row small" id="cc-secbar"></div>
  <div class="row small" style="margin-top:5px"><label class="muted" style="cursor:pointer"><input type="checkbox" id="cc-together" checked
    style="vertical-align:-2px"> both cars start the section together</label>
    <label class="muted" style="cursor:pointer;margin-left:10px"><input type="checkbox" id="cc-gainon" checked style="vertical-align:-2px">
    show where quick laps gain (colour on the road)</label></div>
  <div id="cc-section" style="margin-top:6px"></div>
  <h2>Lap</h2>
  <div class="kpi" id="cc-kpi"></div>
  <div class="muted small" id="cc-check" style="margin-top:6px"></div>
  <h2>Biggest gains on this lap <span class="muted small">· Send puts it in the plan</span></h2>
  <div id="cc-best"></div>
  <div class="muted small" style="margin-top:4px">Comes off: how often the driver's own passes there already did it. On average: sent on its
    own, misses included (a miss goes like one of their other passes), against this lap.</div>
  <h2>Plan sent to the driver</h2>
  <div class="row small" style="margin-bottom:6px"><span class="muted">Rest of the lap:</span><button id="r-base" class="on">as on this lap</button>
    <button id="r-vary">varies like their laps</button></div>
  <div id="cc-plan"></div>
  <h2>Target car</h2>
  <div class="row small"><button id="t-plan" class="on">If all come off</button><button id="t-try">A simulated attempt</button>
    <button id="t-ideal">Best sectors</button><button id="t-off">Off</button>
    <label class="muted" style="cursor:pointer;margin-left:6px"><input type="checkbox" id="t-trail" checked style="vertical-align:-2px"> trail behind it</label></div>
  <div class="small" id="cc-try" style="margin-top:5px"></div>
  <h2>Message to the driver</h2>
  <div class="row"><input id="cc-msg" maxlength="40" placeholder="e.g. BOX THIS LAP · PUSH NOW · TYRES OK"
      style="flex:1;min-width:180px;background:#0f1720;color:#e8eef4;border:1px solid #2d3f50;border-radius:5px;padding:4px 7px;font:inherit">
    <button id="cc-msg-send">Send now</button></div>
  <div class="muted small" style="margin-top:3px">Shows on the wheel for 10 seconds (send an empty box to take it off). Instructions in the plan show by themselves as the car approaches their corner.</div>
  <h2>Where they are <span class="muted small">· click to jump</span></h2>
  <svg id="cc-map"></svg>
  <h2>Speed <span class="muted small" id="cc-speed-key"></span></h2>
  <svg id="cc-speed"></svg>
  <h2>Throttle and brake <span class="muted small" id="cc-pedal-key"></span></h2>
  <svg id="cc-pedal"></svg>
  <h2>Where quick laps gain <span class="muted small" id="cc-gain-key"></span></h2>
  <svg id="cc-gain"></svg>
  <h2>Gap <span class="muted small" id="cc-gap-key"></span></h2>
  <svg id="cc-gap"></svg>
  <h2 id="cc-corner-h">Corner</h2>
  <div class="row small"><button id="cc-auto" class="on">Follow the car</button>
    <span class="muted">or click a corner on the map</span></div>
  <div id="cc-corner" style="margin-top:6px"></div>
  <h2>What-ifs for this corner</h2>
  <div class="muted small" style="margin-bottom:4px">If it comes off: from the speed trace, with the driver's own braking and
    acceleration. Done on: push laps where they were already that much better (session, tyre and track evolution taken out).</div>
  <div id="cc-options"></div>
  </div>
  <div id="cc-sim" style="display:none">
    <h2>Stretch of lap</h2>
    <div class="row small"><span class="muted">from</span><select id="sim-from"></select><span class="muted">to</span><select id="sim-to"></select>
      <span id="sim-quick" class="row" style="gap:4px;margin-left:6px"></span></div>
    <h2>Plans over this stretch <span class="muted small">· save the plan as it is, try something else, compare</span></h2>
    <div id="sim-compare"></div>
    <div class="row small" style="margin-top:6px"><button id="sim-save">Save the current plan</button></div>
    <h2>Try something here</h2>
    <div id="sim-options"></div>
    <h2>Corner by corner against the other driver</h2>
    <svg id="sim-bars"></svg>
    <h2>Every sector and corner</h2>
    <div id="sim-table"></div>
    <div class="muted small" id="sim-note" style="margin-top:6px"></div>
  </div>
</div>
<script type="module">
const CC = __CC__;
(function wait() {                     // the 3D view's script runs after this one: wait for it
  if (window.__viewer && window.__viewer.setCars) start(window.__viewer); else setTimeout(wait, 40);
})();
function start(V) {
const Lm = CC.Lmodel, $ = (id) => document.getElementById(id), NS = "http://www.w3.org/2000/svg";
function el(tag, attrs, parent, text) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (text !== undefined) e.textContent = text;
  if (parent) parent.appendChild(e);
  return e;
}
const fmt = (t) => { const m = Math.floor(t / 60); return m + ":" + (t - 60 * m).toFixed(3).padStart(6, "0"); };
const sgn = (x, d = 3) => (x > 0 ? "+" : x < 0 ? "−" : "±") + Math.abs(x).toFixed(d);
const pct = (x) => (x < 0.01 && x > 0 ? "<1" : Math.round(100 * x)) + "%";
function timeAt(c, d) {
  const D = c.d;
  if (d <= D[0]) return 0;
  if (d >= D[c.n - 1]) return (c.n - 1) * c.dt;
  let lo = 0, hi = c.n - 1;
  while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (D[mid] < d) lo = mid; else hi = mid; }
  return (lo + (d - D[lo]) / Math.max(D[hi] - D[lo], 1e-6)) * c.dt;
}
function rng(seed) { return () => { seed |= 0; seed = (seed + 0x6D2B79F5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }

// the two drivers on show, and everything that depends on them
let codeA, codeB, X, XB, A, B, Lr, toRef, STEP, OPTIONS = [];
const plan = new Map();
let targetMode = "plan", attempt = null, targetT = null;
const ci = (name) => X.corners.indexOf(name);

// ---------------------------------------------------------------- drop-downs
for (const id of ["cc-a", "cc-b"]) {
  $(id).innerHTML = CC.drivers.map((d) => `<option value="${d.code}">${d.code}${d.number ? " #" + d.number : ""} · ${d.team} · ${fmt(d.lap)}</option>`).join("");
}
$("cc-a").addEventListener("change", () => { let b = $("cc-b").value; if (b === $("cc-a").value) b = CC.drivers.find((d) => d.code !== $("cc-a").value).code; load($("cc-a").value, b); });
$("cc-b").addEventListener("change", () => { if ($("cc-b").value === codeA) { $("cc-b").value = codeB; return; } load(codeA, $("cc-b").value); });

// ---------------------------------------------------------------- map (the track is the same for everyone)
const MAP = (() => {
  const svg = $("cc-map"), P = CC.outline;
  const xs = P.map((p) => p[0]), zs = P.map((p) => p[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), z0 = Math.min(...zs), z1 = Math.max(...zs);
  const W = 300, pad = 12, sc = (W - 2 * pad) / Math.max(x1 - x0, z1 - z0);
  const H = Math.round((z1 - z0) * sc + 2 * pad);
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const px = (x) => pad + (x - x0) * sc, pz = (z) => pad + (z - z0) * sc;
  el("polyline", { points: P.map((p) => px(p[0]) + "," + pz(p[1])).join(" ") + " " + px(P[0][0]) + "," + pz(P[0][1]),
                   fill: "none", stroke: "#33414f", "stroke-width": 5, "stroke-linejoin": "round" }, svg);
  el("polyline", { points: P.map((p) => px(p[0]) + "," + pz(p[1])).join(" "), fill: "none", stroke: "#56687a", "stroke-width": 1 }, svg);
  const sec = el("polyline", { points: "", fill: "none", stroke: "#9b6bff", "stroke-width": 6, "stroke-linecap": "round",
                               "stroke-linejoin": "round", opacity: 0.85 }, svg);
  const heatG = el("g", {}, svg);
  const heat = (segs) => {                            // [[x1, z1, x2, z2, css colour], ...]
    heatG.innerHTML = "";
    for (const [x1, z1, x2, z2, c] of segs || [])
      el("line", { x1: px(x1), y1: pz(z1), x2: px(x2), y2: pz(z2), stroke: c, "stroke-width": 6, "stroke-linecap": "round" }, heatG);
  };
  const section = (d0, d1) => {                       // model metres; null clears
    if (d0 == null) { sec.setAttribute("points", ""); return; }
    const pts = [];
    P.forEach((p, i) => { const d = i * CC.outline_step; if (d >= d0 - 1e-6 && d <= d1 + 1e-6) pts.push(px(p[0]) + "," + pz(p[1])); });
    sec.setAttribute("points", pts.join(" "));
  };
  const labels = {};
  for (const c of CC.corners) {
    const t = el("text", { x: px(c.x), y: pz(c.z), fill: "#9fb3c6", "font-size": 9, "font-weight": 700,
                           "text-anchor": "middle", "dominant-baseline": "middle", style: "cursor:pointer" }, svg, c.label);
    t.addEventListener("click", (e) => { e.stopPropagation(); pickCorner(c.label, true); });
    labels[c.label] = t;
  }
  const dot = (fill) => el("circle", { r: 4.5, fill, stroke: "#0b1117", "stroke-width": 1.5 }, svg);
  const dots = { T: dot("#b07cff"), B: dot("#ff7a55"), A: dot("#14b8c6") };
  svg.addEventListener("click", (e) => {              // jump to the nearest point of the lap
    const r = svg.getBoundingClientRect(), mx = (e.clientX - r.left) / r.width * W, mz = (e.clientY - r.top) / r.height * H;
    let best = 0, bd = 1e18;
    for (let i = 0; i < A.n; i += 2) { const d = (px(A.x[i]) - mx) ** 2 + (pz(A.z[i]) - mz) ** 2; if (d < bd) { bd = d; best = i; } }
    V.seek(best * A.dt);
  });
  const badgeG = el("g", {}, svg);
  const badges = (parts) => {                         // ✓ or ✗ beside each plan corner for this attempt
    badgeG.innerHTML = "";
    for (const p of parts || []) {
      const c = CC.corners.find((q) => q.label === p.c);
      if (!c) continue;
      const x = px(c.x) + 10, y = pz(c.z) - 8;
      el("circle", { cx: x, cy: y, r: 6, fill: p.ok ? "#1f9d55" : "#c0392b", stroke: "#0b1117", "stroke-width": 1.2 }, badgeG);
      el("text", { x, y: y + 3.5, fill: "#fff", "font-size": 9, "font-weight": 700, "text-anchor": "middle" }, badgeG, p.ok ? "✓" : "✗");
    }
  };
  return { px, pz, dots, labels, section, heat, badges };
})();
function putDot(dot, s) { if (dot && s) { dot.setAttribute("cx", MAP.px(s.x)); dot.setAttribute("cy", MAP.pz(s.z)); } }

// ---------------------------------------------------------------- traces (distance on the reference line)
let XR = [0, 1];                         // the stretch of lap the traces show (reference metres)
const inXR = (s) => s >= XR[0] - 1e-6 && s <= XR[1] + 1e-6;
function trace(id, height, yLo, yHi, ticks, unit) {
  const svg = $(id), W = 600, l = 42, r = 8, t = 8, b = 40, H = height + 24;
  svg.innerHTML = "";
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const X_ = (s) => l + ((s - XR[0]) / (XR[1] - XR[0])) * (W - l - r), Y = (v) => t + (1 - (v - yLo) / (yHi - yLo)) * (H - t - b);
  const band = el("rect", { x: 0, y: t, width: 0, height: H - t - b, fill: "#7c4dff", opacity: 0.13 }, svg);
  for (const v of ticks) {
    el("line", { x1: l, x2: W - r, y1: Y(v), y2: Y(v), stroke: "#1e2a36", "stroke-width": 1 }, svg);
    el("text", { x: l - 4, y: Y(v) + 3.5, fill: "#7d91a5", "font-size": 9.5, "text-anchor": "end" }, svg, unit(v));
  }
  el("line", { x1: l, x2: W - r, y1: H - b, y2: H - b, stroke: "#2a3744", "stroke-width": 1 }, svg);
  const rows = [[], [], []];              // corner names under the axis, stepped down where they'd overlap
  X.corners.forEach((c, i) => {
    if (!inXR(X.apex[i])) return;
    const x = X_(X.apex[i]), w = 5.3 * c.length + 5;
    const room = rows.map((rw) => rw.length ? x - rw[rw.length - 1].x - (rw[rw.length - 1].w + w) / 2 : 1e9);
    let row = room.findIndex((g) => g >= 0);
    if (row < 0) row = room.indexOf(Math.max(...room));                  // all three crowded: the one with most room
    rows[row].push({ x, w });
    el("line", { x1: x, x2: x, y1: H - b, y2: H - b + 3 + 10 * row, stroke: "#3a4a5a", "stroke-width": 1 }, svg);
    el("text", { x, y: H - b + 12 + 10 * row, fill: "#7d91a5", "font-size": 8.5, "text-anchor": "middle" }, svg, c);
  });
  if (SEC) for (const g of [SEC.s0, SEC.s1])          // the section's ends
    el("line", { x1: X_(g), x2: X_(g), y1: t, y2: H - b, stroke: "#9b6bff", "stroke-width": 1.2, "stroke-dasharray": "3 3" }, svg);
  const cursor = el("line", { y1: t, y2: H - b, stroke: "#e8eef4", "stroke-width": 1, opacity: 0.7 }, svg);
  svg.onclick = (e) => {
    const rr = svg.getBoundingClientRect(), s = XR[0] + ((e.clientX - rr.left) / rr.width * W - l) / (W - l - r) * (XR[1] - XR[0]);
    V.seek(timeAt(A, Math.max(0, s / toRef)));
  };
  const clamp = (x) => Math.min(Math.max(x, l), W - r);
  return { svg, X_, Y, band, cursor, clamp, line: (pts, stroke, w, dash) => el("polyline", {
    points: pts.filter(([s_]) => inXR(s_)).map(([s_, v]) => X_(s_).toFixed(1) + "," + Y(v).toFixed(1)).join(" "), fill: "none", stroke,
    "stroke-width": w || 1.6, "stroke-dasharray": dash || "" }, svg) };
}
const smooth = (a, h) => a.map((_, i) => { let s = 0, n = 0;     // position timestamps shiver: smooth over ~50 m
  for (let j = Math.max(0, i - h); j <= Math.min(a.length - 1, i + h); j++) { s += a[j]; n++; } return s / n; });
let SP, GP, GRID, tA, GRID_T, tAT, gapT = null, gapAt0 = 0, i0 = 0;
function drawTraces() {
  XR = SEC ? [Math.max(0, SEC.s0 - Math.max(60, 0.15 * (SEC.s1 - SEC.s0))), Math.min(Lr, SEC.s1 + Math.max(60, 0.15 * (SEC.s1 - SEC.s0)))] : [0, Lr];
  const shown = (arr) => arr.filter((_, i) => inXR(i * STEP));
  const vmax = Math.max(...shown(X.v), ...shown(XB.v)), vmin = Math.min(...shown(X.v), ...shown(XB.v));
  SP = trace("cc-speed", 170, Math.floor(vmin / 50) * 50, Math.ceil(vmax / 50) * 50,
             [100, 150, 200, 250, 300, 350].filter((v) => v >= vmin - 50 && v <= vmax + 50), (v) => v);
  SP.line(XB.v.map((v, i) => [i * STEP, v]), "#ff7a55", 1.3);
  SP.line(X.v.map((v, i) => [i * STEP, v]), "#14b8c6", 1.6);
  drawPedals();
  drawGainTrace();
  $("cc-speed-key").innerHTML = `· km/h · <span class="A">${codeA}</span> · <span class="B">${codeB}</span>`;
  GRID = []; for (let d = 0; d <= Lm; d += STEP) GRID.push(d);
  tA = GRID.map((d) => timeAt(A, d));
  GRID_T = []; for (let d = 0; d <= Lm + 400; d += STEP) GRID_T.push(d);      // 400 m past the line
  tAT = GRID_T.map((d) => timeAt(A, d));
  const raw = smooth(GRID.map((d, i) => tA[i] - timeAt(B, d)), 5);
  i0 = SEC ? Math.min(GRID.length - 1, Math.round(SEC.s0 / toRef / STEP)) : 0;
  gapAt0 = SEC ? raw[i0] : 0;                        // in a section, the gap counts from its start
  const gapB = raw.map((g) => g - gapAt0);
  const gmax = Math.max(SEC ? 0.02 : 0.1, ...gapB.filter((_, i) => inXR(GRID[i] * toRef)).map(Math.abs));
  GP = trace("cc-gap", 130, -gmax * 1.15, gmax * 1.15, [-gmax, 0, gmax].map((g) => Math.round(g * 1000) / 1000), (v) => sgn(v, SEC ? 3 : 2));
  GP.line(GRID.map((d, i) => [d * toRef, gapB[i]]), "#ff7a55", 1.6);
  gapT = null;
  $("cc-gap-key").innerHTML = `· s · above zero: <span class="A">${codeA}</span> behind <span class="B">${codeB}</span> · <span class="T">the target</span>` +
    (SEC ? ` · counted from the start of ${SEC.name}` : "");
}

// ---------------------------------------------------------------- the driver's own passes through each corner
// each row: apex speed (km/h, + faster), brake point and full throttle (m, - later / earlier) and time
// through the corner (s, + slower), all against this lap; one row per push lap
const meets = (o, r) => !o.cond || (r[o.cond[0]] != null && o.cond[1] * r[o.cond[0]] >= o.cond[2] - 1e-9);
function pool(c, rows) {               // the passes that can say whether these instructions came off
  const P = (X.passes || {})[c];
  if (!P) return null;
  const out = [];
  P.rows.forEach((r, i) => { if (r[3] != null && rows.every((o) => !o.cond || r[o.cond[0]] != null)) out.push({ r, lap: P.laps[i] }); });
  return out.length >= 4 ? out : null;
}
function cornerStats(c, rows) {        // how often all of `rows` came off on the same pass, and the passes that didn't
  const P = pool(c, rows);
  if (!P) return null;
  const hit = P.filter((x) => rows.every((o) => meets(o, x.r))), miss = P.filter((x) => !rows.every((o) => meets(o, x.r)));
  return { n: P.length, k: hit.length, p: (hit.length + 0.5) / (P.length + 1), miss: miss.length ? miss : P };
}
function optionChance(o) {             // [chance, "k of n laps"] for one instruction on its own
  const S = cornerStats(o.corner, [o]);
  if (S) return [S.p, `${S.k} of ${S.n} laps`];
  return [o.p, o.done];
}

// ---------------------------------------------------------------- what-ifs, including matching the other driver
function rivalOptions() {
  const out = [];
  for (const c of X.corners) {
    const g = (X.apex_grid || {})[c], mine = X.base_min[c], theirs = XB.base_min[c];
    if (!g || mine == null || theirs == null || (X.why || {})[c]) continue;
    const d = Math.round((theirs - mine) * 10) / 10;
    if (d < 1 || d > g.d[g.d.length - 1]) continue;
    let k = 0; while (k < g.d.length - 2 && g.d[k + 1] < d) k++;
    const gain = g.g[k] + (g.g[k + 1] - g.g[k]) * (d - g.d[k]) / (g.d[k + 1] - g.d[k]);
    const unit = X.options.find((o) => o.corner === c && o.change === "+1 km/h at the apex");
    if (!unit || gain <= 0.001) continue;
    const o = { id: `${c}:rival's apex:${codeB}`, corner: c, lever: "rival's apex", change: `${codeB}'s apex speed (+${d.toFixed(1)} km/h)`,
                gain: Math.round(gain * 1000) / 1000, feasible: true, note: "", cond: [0, 1, d], p: null, done: "no data",
                lo: unit.lo, cum: unit.cum.map((x) => x * gain / unit.gain) };
    [o.p, o.done] = optionChance(o);
    out.push(o);
  }
  return out;
}

// ---------------------------------------------------------------- the plan: what it saves, and how often
function gainAt(s, rows) {             // seconds saved by reference distance s
  let g = 0;
  for (const o of rows || plan.values()) {
    const i = Math.floor(s / STEP) - o.lo;
    if (i >= 0) g += o.cum[Math.min(i, o.cum.length - 1)] * (o.scale ?? 1);
  }
  return g;
}
function ramp(c, cost) {               // time lost through a corner, spread along it (for the target car)
  const i = ci(c), lo = Math.floor(X.gates[i] / STEP), hi = Math.max(lo + 1, Math.floor(X.gates[i + 1] / STEP));
  const cum = []; for (let j = 1; j <= hi - lo; j++) cum.push(cost * j / (hi - lo));
  return { lo, cum, scale: -1 };
}
let rest = "base";                     // the rest of the lap: "base" as on this lap, "vary" like their passes
function play(r, rows = [...plan.values()], restMode = rest) {     // one attempt at a plan
  const parts = [], curves = [];
  const corners = [...new Set(rows.map((o) => o.corner))];
  let delta = 0, restDelta = 0;
  for (const c of corners) {
    const here = rows.filter((o) => o.corner === c), S = cornerStats(c, here);
    if (S) {
      if (r() < S.p) {
        for (const o of here) { delta -= o.gain; curves.push(o); }
        parts.push({ c, ok: true, here: here.map((o) => [o, true]) });
      } else {                           // it goes like one of their passes that didn't come off
        const x = S.miss[Math.floor(r() * S.miss.length)];
        delta += x.r[3]; curves.push(ramp(c, x.r[3]));
        parts.push({ c, ok: false, here: here.map((o) => [o, meets(o, x.r)]), cost: x.r[3], lap: x.lap });
      }
    } else {                             // no passes to go on: each comes off at its own chance, a miss costs nothing
      const res = here.map((o) => [o, r() < (o.p != null ? o.p : 0.5)]);
      for (const [o, ok] of res) if (ok) { delta -= o.gain; curves.push(o); }
      parts.push({ c, ok: res.every((x) => x[1]), here: res, unknown: true });
    }
  }
  if (restMode === "vary") for (const c of X.corners) {
    if (corners.includes(c)) continue;
    const P = (X.passes || {})[c];
    if (!P || !P.rows.length) continue;
    const x = P.rows[Math.floor(r() * P.rows.length)];
    if (x[3] == null) continue;
    restDelta += x[3]; curves.push(ramp(c, x[3]));
  }
  return { delta: delta + restDelta, plan: delta, rest: restDelta, parts, curves };
}
function simulate(n) {
  const r = rng(12345), laps = [];
  for (let i = 0; i < n; i++) laps.push(X.lap_time + play(r).delta);
  return laps.sort((a, b) => a - b);
}
function histogram(laps, marks) {      // marks: { t, c, label, dash, core }; core marks always fit on the axis
  const W = 600, H = 172, l = 14, rgt = 14, t = 40, b = 24, n = laps.length;
  const q = (f) => laps[Math.min(n - 1, Math.max(0, Math.floor(f * n)))];
  let lo = Math.min(q(0.005), ...marks.filter((m) => m.core).map((m) => m.t));
  let hi = Math.max(q(0.995), ...marks.filter((m) => m.core).map((m) => m.t));
  const pad = Math.max(0.02, 0.08 * (hi - lo));
  for (const m of marks) if (!m.core && m.t > lo - 0.3 * (hi - lo) - pad && m.t < hi + 0.3 * (hi - lo) + pad) { lo = Math.min(lo, m.t); hi = Math.max(hi, m.t); }
  lo -= pad; hi += pad;
  const bins = 40, w = (hi - lo) / bins, cnt = new Array(bins).fill(0);
  for (const x of laps) cnt[Math.min(bins - 1, Math.max(0, Math.floor((x - lo) / w)))]++;
  const top = Math.max(...cnt), X_ = (x) => l + (x - lo) / (hi - lo) * (W - l - rgt), base = H - b;
  let svg = `<svg viewBox="0 0 ${W} ${H}">`;
  cnt.forEach((c, i) => { if (c) svg += `<rect x="${X_(lo + i * w) + 1}" y="${t + (base - t) * (1 - c / top)}" width="${Math.max(X_(lo + w) - X_(lo) - 2, 1)}" height="${(base - t) * c / top}" rx="2" fill="#5b6b7c"/>`; });
  // the time axis
  const span = hi - lo, step = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2].find((s_) => span / s_ <= 7) || 5;
  const dp = step < 0.01 ? 3 : step < 0.1 ? 2 : 1;
  svg += `<line x1="${l}" x2="${W - rgt}" y1="${base}" y2="${base}" stroke="#33414f"/>`;
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) {
    const m_ = Math.floor(v / 60), sec = (v - 60 * m_).toFixed(dp).padStart(dp + 3, "0");
    svg += `<line x1="${X_(v)}" x2="${X_(v)}" y1="${base}" y2="${base + 4}" stroke="#56687a"/>` +
      `<text x="${X_(v)}" y="${base + 15}" fill="#7d91a5" font-size="9.5" text-anchor="middle">${m_}:${sec}</text>`;
  }
  const placed = [];
  for (const m of marks.slice().sort((p, q_) => p.t - q_.t)) {
    const off = m.t < lo ? -1 : m.t > hi ? 1 : 0;          // off the axis: a flag at that edge instead of a line
    const text = off ? (off < 0 ? "◀ " : "") + `${m.label} ${fmt(m.t)}` + (off > 0 ? " ▶" : "") : m.label;
    const x = off < 0 ? l : off > 0 ? W - rgt : X_(m.t), wd = 6 * text.length + 8;
    const at = off < 0 ? l + wd / 2 : off > 0 ? W - rgt - wd / 2 : Math.min(Math.max(x, wd / 2), W - wd / 2);
    let row = 0; while (row < 2 && placed.some((p) => p.row === row && Math.abs(p.at - at) < (p.w + wd) / 2)) row++;
    placed.push({ at, w: wd, row });
    const y = 10 + 11 * row;
    if (!off) svg += `<line x1="${x}" x2="${x}" y1="${t - 6}" y2="${base}" stroke="${m.c}" stroke-width="2" ${m.dash ? 'stroke-dasharray="4 3"' : ""}/>`;
    svg += `<text x="${at}" y="${y}" fill="${m.c}" font-size="10" text-anchor="middle">${text}</text>`;
  }
  return svg + "</svg>";
}
function renderPlan() {
  const rows = [...plan.values()];
  let total = 0;
  for (const o of rows) total += o.gain;
  kpis(total);
  for (const k of ["base", "vary"]) $("r-" + k).classList.toggle("on", rest === k);
  $("r-base").textContent = "as on lap " + X.lap;
  if (!rows.length) { $("cc-plan").innerHTML = '<div class="muted">Nothing sent yet. Send a what-if from the biggest gains above, or from a corner below.</div>'; return; }
  const laps = simulate(2000), n = laps.length, q = (f) => laps[Math.min(n - 1, Math.floor(f * n))];
  const beatA = laps.filter((x) => x < X.lap_time).length / n, beatB = laps.filter((x) => x < XB.lap_time).length / n;
  const mean = laps.reduce((a, b) => a + b, 0) / n;
  const corners = [...new Set(rows.map((o) => o.corner))];
  const joint = corners.map((c) => { const here = rows.filter((o) => o.corner === c); return { c, here, S: cornerStats(c, here) }; });
  const unknown = joint.filter((j) => !j.S).map((j) => j.c);
  const ratio = X.check.lap_vs_corners;
  $("cc-plan").innerHTML = `<table><tr><th>Corner</th><th>Instruction</th><th class="num">Gain</th><th class="num">Done on</th><th class="num">Comes off</th><th></th></tr>` +
    rows.map((o) => { const [p, done] = optionChance(o);
      return `<tr><td>${o.corner}</td><td>${o.change}</td><td class="num">${sgn(-o.gain)} s</td>` +
        `<td class="num">${done}</td><td class="num">${p != null ? pct(p) : "?"}</td><td><button data-id="${o.id}">×</button></td></tr>`; }).join("") +
    joint.filter((j) => j.here.length > 1 && j.S).map((j) => `<tr><td>${j.c}</td><td class="muted">all ${j.here.length} on the same pass</td><td></td>` +
      `<td class="num">${j.S.k} of ${j.S.n} laps</td><td class="num">${pct(j.S.p)}</td><td></td></tr>`).join("") + `</table>
    <div class="small" style="margin:8px 0 4px">Played 2,000 times:</div>
    ${histogram(laps, [{ t: X.lap_time, c: "#14b8c6", label: codeA + " lap " + X.lap, core: true }, { t: XB.lap_time, c: "#ff7a55", label: codeB },
                       { t: X.lap_time - total, c: "#b07cff", label: "all come off", dash: true, core: true }])}
    <div class="kpi" style="margin-top:8px">
      <div><span class="muted small">beats ${codeA}'s lap ${X.lap}</span><b class="${beatA >= 0.5 ? "good" : "bad"}">${pct(beatA)}</b></div>
      <div><span class="muted small">beats ${codeB}</span><b class="${beatB >= 0.5 ? "good" : "bad"}">${pct(beatB)}</b></div>
      <div><span class="muted small">typical lap</span><b>${fmt(q(0.5))}</b></div>
      <div><span class="muted small">on average</span><b>${sgn(mean - X.lap_time)} s</b></div>
      <div><span class="muted small">if all come off</span><b class="T">${sgn(-total)} s</b></div>
    </div>
    <div class="muted small">8 in 10 attempts land between ${fmt(q(0.1))} and ${fmt(q(0.9))}. In each attempt, a corner in the plan comes off
      as often as ${codeA}'s own passes there already did all it asks ("comes off"); when it doesn't, the corner goes like one of
      those other passes, timed from its speed trace (scaled to that lap's official time). ${rest === "vary" ?
      `The rest of the lap goes, corner by corner, like one of ${codeA}'s passes there.` : `The rest of the lap goes as on lap ${X.lap}.`}
      ${ratio != null ? `Corners are drawn independently; on ${codeA}'s laps, whole laps vary ${ratio.toFixed(2)}× as much as independent corners would.` : ""}
      ${unknown.length ? ` Not enough passes at ${unknown.join(", ")}: there each instruction comes off at its own chance and a miss costs nothing.` : ""}</div>`;
  for (const b of $("cc-plan").querySelectorAll("button[data-id]"))
    b.addEventListener("click", () => { plan.delete(b.dataset.id); changed(); });
}
for (const k of ["base", "vary"]) $("r-" + k).addEventListener("click", () => { rest = k; attempt = null; renderPlan(); updateTarget(); renderSim(); });
function kpis(planGain) {
  const items = [[codeA, fmt(X.lap_time), "A"], [codeB, fmt(XB.lap_time), "B"]];
  if (X.ideal) items.push([codeA + " best sectors", fmt(X.ideal.time), "T"]);
  items.push(["if all come off", planGain > 0 ? fmt(X.lap_time - planGain) : "—", "T"]);
  $("cc-kpi").innerHTML = items.map(([k, v, c]) => `<div><span class="muted small">${k}</span><b class="${c}">${v}</b></div>`).join("");
}

// ---------------------------------------------------------------- the target car
function idealAt(s) {
  const T = X.ideal.t, f = s / STEP - 1;
  if (f <= 0) return T[0] * Math.max(s, 0) / STEP;
  if (f >= T.length - 1) return T[T.length - 1] + (f - (T.length - 1)) * (T[T.length - 1] - T[T.length - 2]);
  const i = Math.floor(f);
  return T[i] + (T[i + 1] - T[i]) * (f - i);
}
function updateTarget() {
  if (gapT) { gapT.remove(); gapT = null; }
  let t = null;
  if (targetMode === "plan" && plan.size) t = GRID_T.map((d, i) => tAT[i] - gainAt(d * toRef));
  if (targetMode === "try" && plan.size) {
    if (!attempt) attempt = play(Math.random);
    t = GRID_T.map((d, i) => tAT[i] - gainAt(d * toRef, attempt.curves));
    $("cc-try").innerHTML = "This attempt: " + attempt.parts.map((p) => p.ok ?
      `<span class="good">${p.c} ✓ ${p.here.map(([o]) => o.change).join(", ")}</span>` :
      `<span class="bad">${p.c} ✗</span> ${p.here.map(([o, ok]) => `<span class="${ok ? "good" : "bad"}">${o.change} ${ok ? "✓" : "✗"}</span>`).join(", ")}` +
        (p.unknown ? "" : ` <span class="muted">(went like ${p.lap}: ${sgn(p.cost)} s)</span>`)).join(" · ") +
      (rest === "vary" ? ` · <span class="muted">rest of the lap ${sgn(attempt.rest)} s</span>` : "") +
      ` → <b>${fmt(X.lap_time + attempt.delta)}</b> <button id="t-again">Try again</button>`;
    $("t-again").onclick = () => { attempt = null; updateTarget(); watchFromStart(); };
  } else $("cc-try").innerHTML = targetMode === "try" ? '<span class="muted">Send something first.</span>' : "";
  if (targetMode === "ideal" && X.ideal) t = GRID_T.map((d) => idealAt(d * toRef));
  targetT = t;
  if (t) {
    for (let i = 1; i < t.length; i++) t[i] = Math.max(t[i], t[i - 1] + 1e-4);
    V.setTarget({ t, step: STEP, label: "TARGET", title: { plan: "if all come off", try: "a simulated attempt", ideal: "best sectors" }[targetMode] });
    const t0g = SEC ? tA[i0] - t[i0] : 0;
    gapT = GP.line(GRID.map((d, i) => [d * toRef, tA[i] - t[i] - t0g]), "#b07cff", 1.6, "4 3");
  } else V.setTarget(null);
  MAP.dots.T.style.display = t ? "" : "none";
  MAP.badges(targetMode === "try" && attempt ? attempt.parts : null);
  for (const k of ["plan", "try", "ideal", "off"]) $("t-" + k).classList.toggle("on", k === targetMode);
}
for (const k of ["plan", "try", "ideal", "off"]) $("t-" + k).addEventListener("click", () => { targetMode = k; attempt = null; updateTarget(); if (k === "try") watchFromStart(); });
function watchFromStart() {               // play the attempt from the start of the lap, or of the section picked
  V.seek(V.state.loop ? V.state.loop.t0 : 0); V.play(true);
}
$("t-trail").addEventListener("change", () => V.setTrail({ on: $("t-trail").checked }));   // a visual guide: it runs on the seat driver's own path

// ---------------------------------------------------------------- the corner card and the option tables
const LEVERS = [["apex_kmh", "apex speed", "km/h", 1], ["brake_m", "brake point", "m before apex", 0],
                ["full_m", "full throttle", "m after apex", 0], ["exit_kmh", "exit speed", "km/h", 1]];
let corner = null, auto = true;
function pickCorner(name, byHand) {
  if (byHand) { auto = false; $("cc-auto").classList.remove("on"); }
  if (name === corner && !byHand) return;
  corner = name;
  renderCorner();
}
$("cc-auto").addEventListener("click", () => { auto = true; $("cc-auto").classList.add("on"); });
function renderCorner() {
  const i = ci(corner);
  $("cc-corner-h").textContent = "Corner " + corner;
  for (const [k, t] of Object.entries(MAP.labels)) t.setAttribute("fill", k === corner ? "#c9a8ff" : "#9fb3c6");
  for (const T of [SP, PD, GP, GN]) { if (!T) continue; const x0 = T.clamp(T.X_(X.gates[i])), x1 = T.clamp(T.X_(X.gates[i + 1]));
                              T.band.setAttribute("x", x0); T.band.setAttribute("width", Math.max(0, x1 - x0)); }
  const ca = (X.consistency[codeA] || {})[corner] || {}, cb = (XB.consistency[codeB] || {})[corner] || {};
  $("cc-corner").innerHTML = `<div class="small muted" style="margin-bottom:4px">slowest point on these laps: <span class="A">${codeA} ${(X.base_min[corner] ?? NaN).toFixed(1)}</span>
    · <span class="B">${codeB} ${(XB.base_min[corner] ?? NaN).toFixed(1)}</span> km/h</div><table>
    <tr><th></th><th class="num">${codeA} usually</th><th class="num">varies by</th><th class="num">noise</th><th class="num">${codeB} usually</th></tr>` +
    LEVERS.map(([k, name, unit, dp]) => {
      const a = ca[k], b = cb[k];
      if (!a) return "";
      return `<tr><td>${name} <span class="muted small">${unit}</span></td><td class="num">${a.typical.toFixed(dp)}</td>
        <td class="num">±${a.spread.toFixed(dp)}${a.real ? '<span class="tag real">real</span>' : '<span class="tag">noise</span>'}</td>
        <td class="num muted">${a.noise.toFixed(dp)}</td><td class="num">${b ? b.typical.toFixed(dp) : ""}</td></tr>`;
    }).join("") + `</table>`;
  const opts = OPTIONS.filter((o) => o.corner === corner).sort((p, q) => q.gain - p.gain);
  const why = (X.why || {})[corner];
  $("cc-options").innerHTML = !opts.length ? `<div class="muted">No what-ifs at ${corner}${why ? ": " + why : ""}.</div>` :
    `<table><tr><th>Instruction</th><th class="num">If it comes off</th><th class="num">Done on</th><th class="num">Comes off</th><th class="num">On average</th><th></th></tr>` +
    opts.map((o) => optionRow(o, false)).join("") + `</table>`;
  wire($("cc-options"));
}
function onAverage(o) {                // sent on its own: what it saves on average, misses included
  const S = cornerStats(o.corner, [o]);
  if (!S) return null;
  return -S.p * o.gain + (1 - S.p) * S.miss.reduce((a, x) => a + x.r[3], 0) / S.miss.length;
}
function optionRow(o, withCorner) {
  const [p, done] = optionChance(o), avg = onAverage(o);
  return `<tr>${withCorner ? `<td>${o.corner}</td>` : ""}<td>${o.change}${o.feasible ? "" : `<div class="small bad">${o.note}</div>`}</td>
    <td class="num">${sgn(-o.gain)} s</td><td class="num">${done}</td><td class="num">${p != null ? pct(p) : "?"}</td>
    <td class="num ${avg != null && avg < 0 ? "good" : ""}">${avg != null ? sgn(avg) + " s" : "?"}</td>
    <td><button data-id="${o.id}" class="${plan.has(o.id) ? "on" : ""}" ${o.feasible ? "" : "disabled"}>${plan.has(o.id) ? "Sent" : "Send"}</button></td></tr>`;
}
function wire(box) {
  for (const b of box.querySelectorAll("button[data-id]")) b.addEventListener("click", () => {
    const o = OPTIONS.find((x) => x.id === b.dataset.id);
    const was = plan.has(o.id);
    for (const [id, p] of plan) if (p.corner === o.corner && (p.lever === o.lever ||
        (p.lever.includes("apex") && o.lever.includes("apex")))) plan.delete(id);   // one apex speed / brake / throttle per corner
    if (!was) plan.set(o.id, o);
    changed();
  });
}
function renderBest() {
  const top = OPTIONS.filter((o) => o.feasible).sort((p, q) => q.gain - p.gain).slice(0, 10);
  $("cc-best").innerHTML = !top.length ? '<div class="muted">No feasible what-ifs on this lap.</div>' :
    `<table><tr><th>Corner</th><th>Instruction</th><th class="num">If it comes off</th><th class="num">Done on</th><th class="num">Comes off</th><th class="num">On average</th><th></th></tr>` +
    top.map((o) => optionRow(o, true)).join("") + `</table>`;
  wire($("cc-best"));
}
function changed() { attempt = null; renderBest(); renderCorner(); renderPlan(); updateTarget(); renderSim(); }

let manual = null;
$("cc-msg-send").addEventListener("click", () => {
  const text = $("cc-msg").value.trim();
  manual = text ? { text: text.toUpperCase(), until: performance.now() + 10000 } : null;      // an empty box takes the message off
});
$("cc-msg").addEventListener("keydown", (e) => { if (e.key === "Enter") $("cc-msg-send").click(); e.stopPropagation(); });

// ---------------------------------------------------------------- where quick laps gain on slow ones (all measured)
// laps ranked by their official sector time; quickest third against slowest third, speed every 5 m
const GAIN_SIG = 2.5;                    // standard errors; with no real difference about 1 point in 40 gets past it
function gainPoints(s0, s1) {
  const out = [];
  for (const S of (X.gains && X.gains.sectors) || [])
    S.d.forEach((d, i) => { const s = (S.lo + i) * S.step; if (s >= s0 && s <= s1) out.push({ s, d, se: S.se[i], k: S.k }); });
  return out.sort((a, b) => a.s - b.s);
}
const sigOf = (p) => Math.abs(p.d) > GAIN_SIG * p.se;
function heatColour(d) {                 // green where the quick laps were faster, red slower; stronger with size
  const t = 0.35 + 0.65 * Math.min(1, Math.abs(d) / 8);
  const lo = d > 0 ? [0.10, 0.35, 0.22] : [0.40, 0.14, 0.14], hi = d > 0 ? [0.24, 0.92, 0.48] : [1.0, 0.36, 0.36];
  return lo.map((v, j) => v + (hi[j] - v) * t);
}
const css = (c) => `rgb(${c.map((v) => Math.round(255 * v)).join(",")})`;
function centreAt(d) {                   // the middle of the road at model distance d
  const n = CC.centre.length, f = d / CC.centre_step, i = Math.floor(f), u = f - i;
  const a = CC.centre[((i % n) + n) % n], b = CC.centre[(((i + 1) % n) + n) % n];
  return [a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u, a[2] + (b[2] - a[2]) * u];
}
function acrossAt(d) {
  const a = centreAt(d - 3), b = centreAt(d + 3), dx = b[0] - a[0], dz = b[2] - a[2], l = Math.hypot(dx, dz) || 1;
  return [-dz / l, dx / l];
}
const sectorOf = (c) => { const i = ci(c), mid = (X.gates[i] + X.gates[i + 1]) / 2;
  const b = [0, ...((CC.sector_lines || []).map((d) => d * toRef)), Lr];
  for (let k = 0; k < 3; k++) if (mid >= b[k] && mid < b[k + 1]) return k; return 2; };
let GN = null;
function drawGainTrace() {
  const pts = gainPoints(XR[0], XR[1]);
  if (!pts.length) { $("cc-gain").innerHTML = ""; $("cc-gain-key").textContent = "· not enough push laps to compare"; GN = null; return; }
  const hi = Math.max(2, ...pts.map((p) => p.d + GAIN_SIG * p.se)), lo = Math.min(-2, ...pts.map((p) => p.d - GAIN_SIG * p.se));
  const top = Math.ceil(Math.max(hi, -lo)), ticks = [-top, 0, top];
  GN = trace("cc-gain", 120, -top * 1.05, top * 1.05, ticks, (v) => (v > 0 ? "+" : "") + v);
  const by = {};                         // one band and line per sector (they are separate comparisons)
  for (const p of pts) (by[p.k] = by[p.k] || []).push(p);
  for (const run of Object.values(by)) {
    const up = run.map((p) => GN.X_(p.s).toFixed(1) + "," + GN.Y(p.d + GAIN_SIG * p.se).toFixed(1));
    const dn = run.slice().reverse().map((p) => GN.X_(p.s).toFixed(1) + "," + GN.Y(p.d - GAIN_SIG * p.se).toFixed(1));
    el("polygon", { points: up.concat(dn).join(" "), fill: "#8aa0b4", opacity: 0.16 }, GN.svg);
    GN.line(run.map((p) => [p.s, p.d]), "#cfd8e3", 1.4);
    for (let i = 0; i < run.length - 1; i++) {      // coloured where it is beyond the noise
      const a = run[i], b = run[i + 1];
      if (sigOf(a) && sigOf(b) && Math.sign(a.d) === Math.sign(b.d))
        el("line", { x1: GN.X_(a.s), y1: GN.Y(a.d), x2: GN.X_(b.s), y2: GN.Y(b.d), stroke: css(heatColour(a.d)), "stroke-width": 3 }, GN.svg);
    }
  }
  el("line", { x1: GN.X_(XR[0]), x2: GN.X_(XR[1]), y1: GN.Y(0), y2: GN.Y(0), stroke: "#56687a", "stroke-width": 1 }, GN.svg);
  const S = (X.gains.sectors || []).filter((q) => pts.some((p) => p.k === q.k));
  $("cc-gain-key").innerHTML = `· km/h, ${codeA}'s quickest third of laps minus slowest third, by official sector time ` +
    S.map((q) => `(S${q.k + 1}: ${q.third} of ${q.n} laps each, ${q.time.toFixed(3)} s apart)`).join(" ") + ` · grey band: ±${GAIN_SIG} standard errors`;
}
function drawGainOverlay() {
  if (!SEC || !$("cc-gainon").checked) { V.setOverlay(null); MAP.heat(null); return; }
  const pts = gainPoints(SEC.s0, SEC.s1), strips = [], segs = [];
  let run = [];
  const flush = () => { if (run.length >= 2) strips.push({ pts: run.map((p) => centreAt(p.s / toRef)), colours: run.map((p) => heatColour(p.d)), half: CC.half * 0.85 }); run = []; };
  pts.forEach((p, i) => {
    const prev = pts[i - 1];
    if (sigOf(p) && (!run.length || (Math.sign(p.d) === Math.sign(run[run.length - 1].d) && prev && prev.k === p.k))) run.push(p);
    else { flush(); if (sigOf(p)) run.push(p); }
    if (prev && sigOf(prev) && sigOf(p) && prev.k === p.k && Math.sign(prev.d) === Math.sign(p.d)) {
      const a = centreAt(prev.s / toRef), b = centreAt(p.s / toRef);
      segs.push([a[0], a[2], b[0], b[2], css(heatColour(p.d))]);
    }
  });
  flush();
  const bars = [];                       // where the quick and the slow laps braked and were back on full throttle
  const corners = X.corners.filter((c, i) => { const mid = (X.gates[i] + X.gates[i + 1]) / 2; return mid >= SEC.s0 && mid <= SEC.s1; });
  for (const c of corners) {
    const m = (X.gains.marks || {})[c] || {}, ap = X.apex[ci(c)];
    for (const [key, sgn_, colour] of [["brake_m", -1, 0xff4d4d], ["full_m", 1, 0x49b6ff]]) {
      const v = m[key];
      if (!v || v.fast == null) continue;
      for (const [which, op, w] of [["fast", 1, 0.5], ["slow", 0.35, 0.3]]) {
        const d = (ap + sgn_ * v[which]) / toRef;
        bars.push({ p: centreAt(d), dir: acrossAt(d), half: CC.half, colour, opacity: op, width: w });
      }
    }
  }
  V.setOverlay({ strips, bars });
  MAP.heat(segs);
}
$("cc-gainon").addEventListener("change", () => { drawGainOverlay(); renderSection(); });
function gainTable() {                   // per corner in the section: braking, apex speed, full throttle, quick against slow
  const corners = X.corners.filter((c, i) => { const mid = (X.gates[i] + X.gates[i + 1]) / 2; return mid >= SEC.s0 && mid <= SEC.s1; });
  const cell = (v, unit, good, words) => {
    if (!v) return '<td class="muted">—</td>';
    const real = Math.abs(v.diff) > GAIN_SIG * v.se, w = words(v.diff);
    return `<td class="${real ? (good(v.diff) ? "good" : "bad") : "muted"}">${real ? w : "no measurable difference"}` +
      `<span class="muted small"> (${v.diff > 0 ? "+" : ""}${v.diff.toFixed(1)} ±${v.se.toFixed(1)} ${unit})</span></td>`;
  };
  const rows = corners.map((c) => {
    const m = (X.gains.marks || {})[c] || {};
    return `<tr><td>${c}</td>` +
      cell(m.brake_m, "m", (d) => d < 0, (d) => `${Math.abs(d).toFixed(0)} m ${d < 0 ? "later" : "earlier"}`) +
      cell(m.apex_kmh, "km/h", (d) => d > 0, (d) => `${d > 0 ? "+" : "−"}${Math.abs(d).toFixed(1)} km/h`) +
      cell(m.full_m, "m", (d) => d < 0, (d) => `${Math.abs(d).toFixed(0)} m ${d < 0 ? "earlier" : "later"}`) + "</tr>";
  }).join("");
  const ks = [...new Set(corners.map(sectorOf))].map((k) => (X.gains.sectors || []).find((q) => q.k === k)).filter(Boolean);
  if (!ks.length) return "";
  return `<div class="small" style="margin:8px 0 3px"><b>${codeA}'s quick laps against slow laps</b> <span class="muted">· ranked by official ` +
    ks.map((q) => `S${q.k + 1} time, quickest ${q.third} against slowest ${q.third} of ${q.n}, ${q.time.toFixed(3)} s apart`).join("; ") + `</span></div>
    <table><tr><th>Quick laps</th><th>braked</th><th>apex speed</th><th>full throttle</th></tr>${rows}</table>
    <div class="muted small" style="margin-top:3px">On the road: green where the quick laps were faster by more than the noise, red where slower;
      red bars where they braked, blue where they were back on full throttle (solid: quick laps, faint: slow laps).
      "No measurable difference" means within ${GAIN_SIG} standard errors.</div>`;
}

// ---------------------------------------------------------------- sections: a sector or a corner, played round and round
let SEC = null;
function sections() {
  const out = [];
  if (CC.sector_lines) {
    const b = [0, ...CC.sector_lines.map((d) => d * toRef), Lr];
    for (let k = 0; k < 3; k++) out.push({ name: "S" + (k + 1), kind: "sector", k, s0: b[k], s1: b[k + 1] });
  }
  X.corners.forEach((c, i) => out.push({ name: c, kind: "corner", i, s0: X.gates[i], s1: X.gates[i + 1] }));
  return out;
}
function renderSecBar() {
  const list = sections();
  $("cc-secbar").innerHTML = `<button data-sec="Lap" class="${SEC ? "" : "on"}">Lap</button><span class="gap"></span>` +
    list.filter((x) => x.kind === "sector").map((x) => `<button data-sec="${x.name}" class="${SEC && SEC.name === x.name ? "on" : ""}">${x.name}</button>`).join("") +
    `<span class="gap"></span>` +
    list.filter((x) => x.kind === "corner").map((x) => `<button data-sec="${x.name}" class="${SEC && SEC.name === x.name ? "on" : ""}">${x.name}</button>`).join("");
  for (const b of $("cc-secbar").querySelectorAll("button")) b.addEventListener("click", () => pickSection(b.dataset.sec));
}
$("cc-together").addEventListener("change", () => pickSection(SEC ? SEC.name : "Lap"));
function vAt(c, d) {                    // speed where a car reached distance d (model metres)
  const f = Math.min(timeAt(c, d) / c.dt, c.n - 1.001), i = Math.floor(f);
  return c.v[i] + (c.v[i + 1] - c.v[i]) * (f - i);
}
function vRange(c, d0, d1) {
  const i0 = Math.floor(timeAt(c, d0) / c.dt), i1 = Math.ceil(timeAt(c, d1) / c.dt);
  let lo = 1e9, hi = -1e9;
  for (let i = Math.max(0, i0); i <= Math.min(c.n - 1, i1); i++) { lo = Math.min(lo, c.v[i]); hi = Math.max(hi, c.v[i]); }
  return [lo, hi];
}
function pickSection(name) {
  SEC = name === "Lap" ? null : sections().find((x) => x.name === name) || null;
  renderSecBar();
  if (!SEC) {
    V.setSection(null); V.setLoop(null); V.setOffset(1, 0); MAP.section(null);
  } else {
    const d0 = SEC.s0 / toRef, d1 = SEC.s1 / toRef;
    const pts = [];
    for (let i = Math.floor(d0 / CC.centre_step); i <= Math.ceil(d1 / CC.centre_step); i++) pts.push(CC.centre[i % CC.centre.length]);
    V.setSection({ pts, half: CC.half });
    MAP.section(d0, d1);
    const a0 = timeAt(A, d0), a1 = timeAt(A, d1), b0 = timeAt(B, d0), b1 = timeAt(B, d1);
    const off = $("cc-together").checked ? b0 - a0 : 0;
    V.setOffset(1, off);
    V.setLoop({ t0: a0 - 2.0, t1: Math.max(a1, b1 - off) + 1.5 });
    V.seek(Math.max(0, a0 - 2.0)); V.play(true);
    if (SEC.kind === "corner") pickCorner(SEC.name, true);
  }
  drawTraces(); renderCorner(); updateTarget(); renderSection(); drawGainOverlay();
}
function renderSection() {
  if (!SEC) { $("cc-section").innerHTML = '<div class="muted small">Pick a sector or a corner to watch just that part, with both drivers\' times through it.</div>'; return; }
  const d0 = SEC.s0 / toRef, d1 = SEC.s1 / toRef;
  const row = (c, code, cls) => {
    const off = SEC.kind === "sector" && c.sectors && c.sectors[SEC.k] != null && c.pinned;
    const t = off ? c.sectors[SEC.k] : timeAt(c, d1) - timeAt(c, d0), [lo, hi] = vRange(c, d0, d1);
    return { t, html: `<tr><td class="${cls}">${code}</td><td class="num">${t.toFixed(3)} s</td><td class="num">${Math.round(vAt(c, d0))}</td>` +
      `<td class="num">${Math.round(lo)}</td><td class="num">${Math.round(hi)}</td><td class="num">${Math.round(vAt(c, d1))}</td></tr>` };
  };
  const ra = row(A, codeA, "A"), rb = row(B, codeB, "B"), dd = ra.t - rb.t;
  let own = "";
  if (SEC.kind === "sector") {                     // the driver's other push laps in this session: official sector times
    const all = (X.sector_laps || []).map((l) => [l.lap, l.sectors[SEC.k]]).filter((x) => x[1] != null).sort((p, q) => p[1] - q[1]);
    const mine = all.findIndex((x) => x[0] === X.lap);
    if (all.length > 1) own = `${codeA}'s ${all.length} push laps in ${X.session}: quickest ${SEC.name} ${all[0][1].toFixed(3)} s (lap ${all[0][0]}), ` +
      `slowest ${all[all.length - 1][1].toFixed(3)} s; this lap's is ${mine >= 0 ? ordinal(mine + 1) + " quickest" : "not among them"}` +
      (mine > 0 ? `, ${(all[mine][1] - all[0][1]).toFixed(3)} s off the best` : "") + ". Official times.";
  } else {                                         // every push-lap pass through this corner over the weekend, against this lap
    const P = (X.passes || {})[SEC.name];
    if (P && P.rows.length > 1) {
      const t = P.rows.map((r) => r[3]).filter((x) => x != null).sort((p, q) => p - q), rank = t.filter((x) => x < -1e-6).length;
      own = `${codeA}'s ${t.length} push-lap passes here over the weekend (session and track evolution taken out): quickest ${sgn(t[0])} s, ` +
        `slowest ${sgn(t[t.length - 1])} s against this lap, which was ${ordinal(rank + 1)} quickest. From the speed trace, scaled to each lap's official time.`;
    }
  }
  $("cc-section").innerHTML = `<div class="small" style="margin-bottom:4px"><b>${SEC.name}</b> <span class="muted">· ${Math.round(SEC.s1 - SEC.s0)} m ·
      ${SEC.kind === "sector" ? "official sector times" : "times from the replay (speed trace, pinned to the official splits)"}</span></div>
    <table><tr><th></th><th class="num">time</th><th class="num">in km/h</th><th class="num">slowest</th><th class="num">fastest</th><th class="num">out</th></tr>${ra.html}${rb.html}</table>
    <div class="small" style="margin-top:4px"><span class="A">${codeA}</span> ${dd <= 0 ? "gains" : "loses"} <b>${Math.abs(dd).toFixed(3)} s</b> to
      <span class="B">${codeB}</span> in ${SEC.name}.</div>
    ${own ? `<div class="muted small" style="margin-top:3px">${own}</div>` : ""}${gainTable()}`;
}
const ordinal = (n) => n + (n % 10 === 1 && n % 100 !== 11 ? "st" : n % 10 === 2 && n % 100 !== 12 ? "nd" : n % 10 === 3 && n % 100 !== 13 ? "rd" : "th");

// ---------------------------------------------------------------- throttle and brake on these two laps
let PD = null;
function drawPedals() {
  PD = trace("cc-pedal", 130, -42, 104, [0, 50, 100], (v) => (v >= 0 ? v + "%" : ""));
  const lapEnd = (c) => Math.min(c.n - 1, Math.round(c.lap / c.dt) + 1);
  const pts = (c) => { const out = []; for (let i = 0; i <= lapEnd(c); i++) out.push([c.d[i] * toRef, c.thr[i]]); return out; };
  PD.line(pts(B), "#ff7a55", 1.3);
  PD.line(pts(A), "#14b8c6", 1.6);
  [[A, "#14b8c6", -9], [B, "#ff7a55", -27]].forEach(([c, colour, y]) => {   // braking: a bar under the throttle, one row per driver
    let i0 = null;
    for (let i = 0; i <= lapEnd(c) + 1; i++) {
      const on = i <= lapEnd(c) && c.brk[i] > 10;
      if (on && i0 === null) i0 = i;
      if (!on && i0 !== null) {
        const s0 = Math.max(XR[0], c.d[i0] * toRef), s1 = Math.min(XR[1], c.d[i - 1] * toRef);
        if (s1 > s0) el("rect", { x: PD.X_(s0), y: PD.Y(y + 6), width: Math.max(1, PD.X_(s1) - PD.X_(s0)), height: PD.Y(y - 6) - PD.Y(y + 6), fill: colour, opacity: 0.85, rx: 1.5 }, PD.svg);
        i0 = null;
      }
    }
  });
  el("text", { x: 38, y: PD.Y(-18) + 3, fill: "#7d91a5", "font-size": 9, "text-anchor": "end" }, PD.svg, "brake");
  $("cc-pedal-key").innerHTML = `· throttle %, and a bar where each driver brakes · <span class="A">${codeA}</span> · <span class="B">${codeB}</span>`;
}

// ---------------------------------------------------------------- the simulated run, corner by corner
// every attempt from the plan panel, split into the same pieces as the lap: what the driver would do
// through each corner and sector, against the other driver's actual lap
let simRange = null, saved = [], simCache = new Map();
const bounds = () => {                    // the lap cut at every corner's gates and at the sector lines (reference metres)
  const sec = (CC.sector_lines || []).map((d) => d * toRef);
  return [...new Set([...X.gates, ...sec].map((s) => Math.round(s * 10) / 10))].sort((p, q) => p - q);
};
function runPlan(rows, restMode, n) {     // gains up to every bound: [attempt][bound], plus if they all come off
  const key = rows.map((o) => o.id).join("|") + "#" + restMode + "#" + n;
  if (simCache.has(key)) return simCache.get(key);
  const Bd = bounds(), r = rng(12345), att = [];
  for (let i = 0; i < n; i++) { const p = play(r, rows, restMode); att.push(Bd.map((s) => gainAt(s, p.curves))); }
  const out = { Bd, att, all: Bd.map((s) => gainAt(s, rows)) };
  simCache.set(key, out);
  return out;
}
function stretch(s0, s1, sim, k) {        // one stretch of lap: actual times, the plan if it all comes off, the attempts
  const i0 = sim.Bd.findIndex((s) => Math.abs(s - s0) < 0.2), i1 = sim.Bd.findIndex((s) => Math.abs(s - s1) < 0.2);
  const asDriven = (c) => (k != null && c.pinned && c.sectors && c.sectors[k] != null ? c.sectors[k]      // a sector: the official time
                                                                                    : timeAt(c, s1 / toRef) - timeAt(c, s0 / toRef));
  const a = asDriven(A), b = asDriven(B);
  const all = a - (sim.all[i1] - sim.all[i0]);
  const t = sim.att.map((g) => a - (g[i1] - g[i0])).sort((p, q) => p - q), n = t.length;
  const q = (f) => t[Math.min(n - 1, Math.floor(f * n))];
  return { a, b, all, med: q(0.5), lo: q(0.1), hi: q(0.9), beat: t.filter((x) => x < b - 1e-9).length / n };
}
function pieces() {                       // the lap, the sectors, each corner, in reference metres
  const out = [{ name: "Lap", s0: 0, s1: Lr, kind: "lap" }];
  for (const S of sections()) out.push({ name: S.name, s0: S.s0, s1: S.s1, kind: S.kind, k: S.k });
  return out;
}
function rangeOf() {                      // the stretch picked on this tab
  const P = pieces();
  if (!simRange) return P[0];
  if (simRange.name) return P.find((p) => p.name === simRange.name) || P[0];
  const i0 = ci(simRange.from), i1 = ci(simRange.to);
  const a = Math.min(i0, i1), b = Math.max(i0, i1);
  return { name: X.corners[a] + (a === b ? "" : "–" + X.corners[b]), s0: X.gates[a], s1: X.gates[b + 1], kind: "range", a, b };
}
const gapCell = (g, d = 3) => `<td class="num ${g > 0.0005 ? "bad" : g < -0.0005 ? "good" : ""}">${sgn(g, d)}</td>`;
const planLabel = (rows) => rows.length ? rows.map((o) => `${o.corner} ${o.change}`).join(" · ") : "nothing sent";
function renderSim() {
  if ($("cc-sim").style.display === "none") return;
  const rows = [...plan.values()], sim = runPlan(rows, rest, 2000), R = rangeOf();
  // the stretch picker
  $("sim-from").innerHTML = X.corners.map((c) => `<option>${c}</option>`).join("");
  $("sim-to").innerHTML = X.corners.map((c) => `<option>${c}</option>`).join("");
  if (R.kind === "range") { $("sim-from").value = X.corners[R.a]; $("sim-to").value = X.corners[R.b]; }
  else { const inside = X.corners.filter((c, i) => X.apex[i] >= R.s0 && X.apex[i] <= R.s1); $("sim-from").value = inside[0] || X.corners[0]; $("sim-to").value = inside[inside.length - 1] || X.corners[X.corners.length - 1]; }
  for (const b of $("sim-quick").querySelectorAll("button")) b.classList.toggle("on", R.kind !== "range" && R.name === b.dataset.r);
  // plans side by side over the stretch
  const lines = [["As driven", null], ["Current plan", { rows, rest }], ...saved.map((p) => [p.name, p])];
  const kR = R.kind === "sector" ? R.k : null;
  const asDriven = stretch(R.s0, R.s1, sim, kR);
  $("sim-compare").innerHTML = `<div class="small" style="margin-bottom:4px"><b>${R.name}</b> <span class="muted">· ${codeA} ${asDriven.a.toFixed(3)} s,
      ${codeB} ${asDriven.b.toFixed(3)} s as driven · gaps are ${codeA} minus ${codeB}: + ${codeA} slower</span></div>
    <table><tr><th>Plan</th><th class="num">all come off</th><th class="num">typical attempt</th><th class="num">8 in 10</th><th class="num">beats ${codeB}</th><th></th></tr>` +
    lines.map(([name, p]) => {
      if (!p) return `<tr><td>As driven</td>${gapCell(asDriven.a - asDriven.b)}<td class="num muted">—</td><td class="num muted">—</td><td class="num muted">${asDriven.a < asDriven.b ? "yes" : "no"}</td><td></td></tr>`;
      const S = stretch(R.s0, R.s1, runPlan(p.rows, p.rest, 2000), kR);
      return `<tr><td>${name}<div class="muted small">${planLabel(p.rows)}${p.rest === "vary" ? " · rest of the lap varies" : ""}</div></td>` +
        gapCell(S.all - S.b) + gapCell(S.med - S.b) + `<td class="num">${sgn(S.lo - S.b)} to ${sgn(S.hi - S.b)}</td>` +
        `<td class="num ${S.beat >= 0.5 ? "good" : "bad"}">${pct(S.beat)}</td>` +
        (p === lines[1][1] ? "<td></td>" : `<td><button data-load="${name}">Load</button> <button data-drop="${name}">×</button></td>`) + "</tr>";
    }).join("") + "</table>";
  for (const b of $("sim-compare").querySelectorAll("button[data-load]")) b.addEventListener("click", () => {
    const p = saved.find((x) => x.name === b.dataset.load);
    plan.clear(); for (const o of p.rows) plan.set(o.id, o);
    rest = p.rest; changed();
  });
  for (const b of $("sim-compare").querySelectorAll("button[data-drop]")) b.addEventListener("click", () => {
    saved = saved.filter((x) => x.name !== b.dataset.drop); renderSim();
  });
  $("sim-save").disabled = saved.length >= 3 || !rows.length;
  $("sim-save").textContent = saved.length >= 3 ? "Three saved: remove one to save more" : "Save the current plan";
  // corner by corner over the stretch: the bars
  const inR = X.corners.map((c, i) => ({ c, i })).filter(({ i }) => X.apex[i] >= R.s0 - 1e-6 && X.apex[i] <= R.s1 + 1e-6);
  const per = inR.map(({ c, i }) => ({ c, ...stretch(X.gates[i], X.gates[i + 1], sim) }));
  drawBars(per);
  // and the table: every sector and corner, the stretch's own rows lit up
  const P = pieces();
  const rowsHtml = [R.kind === "range" ? { ...R, name: R.name + " (picked)" } : null, ...P].filter(Boolean).map((p) => {
    const S = stretch(p.s0, p.s1, sim, p.kind === "sector" ? p.k : null);
    const lit = p.kind === "range" || (p.s0 >= R.s0 - 1e-6 && p.s1 <= R.s1 + 1e-6 && p.kind === "corner") || p.name === R.name;
    return `<tr style="${lit ? "background:#16212c" : ""}"><td>${p.kind === "corner" ? "&nbsp;&nbsp;" : ""}${p.name}</td>` +
      `<td class="num">${S.a.toFixed(3)}</td><td class="num">${S.b.toFixed(3)}</td>${gapCell(S.a - S.b)}` +
      `${gapCell(S.all - S.b)}${gapCell(S.med - S.b)}<td class="num">${sgn(S.lo - S.b, 2)} to ${sgn(S.hi - S.b, 2)}</td>` +
      `<td class="num ${S.beat >= 0.5 ? "good" : "bad"}">${pct(S.beat)}</td></tr>`;
  }).join("");
  $("sim-table").innerHTML = `<table><tr><th></th><th class="num A">${codeA}</th><th class="num B">${codeB}</th><th class="num">gap</th>
      <th class="num">plan: all come off</th><th class="num">typical attempt</th><th class="num">8 in 10</th><th class="num">beats ${codeB}</th></tr>${rowsHtml}</table>`;
  $("sim-note").innerHTML = `Times in seconds; gaps are ${codeA} minus ${codeB} (+ = ${codeA} slower). Sector times as driven are official; corner times
    are from the replay (the speed trace pinned to the official splits), so they add up to the lap but can differ from the official sector
    times by a few thousandths. The plan and the attempts are the plan panel's: ${codeA}'s
    instructions come off as often as ${codeA}'s own passes say, misses go like one of ${codeA}'s other passes, and the rest of the lap
    ${rest === "vary" ? "varies like their laps" : "goes as on lap " + X.lap}. A gain is counted where it happens, so a faster exit shows partly in the
    next corner's stretch. ${codeB}'s lap stays as driven.`;
  // what can be sent for corners in the stretch
  const opts = OPTIONS.filter((o) => o.feasible && inR.some(({ c }) => c === o.corner)).sort((p, q) => q.gain - p.gain).slice(0, 8);
  $("sim-options").innerHTML = !opts.length ? '<div class="muted">No what-ifs for these corners.</div>' :
    `<table><tr><th>Corner</th><th>Instruction</th><th class="num">If it comes off</th><th class="num">Done on</th><th class="num">Comes off</th><th class="num">On average</th><th></th></tr>` +
    opts.map((o) => optionRow(o, true)).join("") + "</table>";
  wire($("sim-options"));
}
function drawBars(per) {
  const svg = $("sim-bars"), W = 600, H = 190, l = 42, r = 8, t = 10, b = 40;
  svg.innerHTML = ""; svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  if (!per.length) return;
  const vals = per.flatMap((p) => [p.a - p.b, p.lo - p.b, p.hi - p.b]);
  const m = Math.max(0.02, ...vals.map(Math.abs)) * 1.12;
  const Y = (v) => t + (1 - (v + m) / (2 * m)) * (H - t - b), slot = (W - l - r) / per.length, bw = Math.min(26, slot * 0.5);
  for (const v of [-m / 1.12, 0, m / 1.12]) {
    el("line", { x1: l, x2: W - r, y1: Y(v), y2: Y(v), stroke: v === 0 ? "#56687a" : "#1e2a36", "stroke-width": 1 }, svg);
    el("text", { x: l - 4, y: Y(v) + 3.5, fill: "#7d91a5", "font-size": 9.5, "text-anchor": "end" }, svg, sgn(Math.round(v * 1000) / 1000, 3));
  }
  per.forEach((p, k) => {
    const x = l + slot * (k + 0.5), g = p.a - p.b;
    el("rect", { x: x - bw / 2, y: Math.min(Y(0), Y(g)), width: bw, height: Math.max(1, Math.abs(Y(g) - Y(0))), rx: 2,
                 fill: g > 0 ? "#ff7a55" : "#14b8c6", opacity: 0.85 }, svg);
    el("line", { x1: x + bw / 2 + 5, x2: x + bw / 2 + 5, y1: Y(p.lo - p.b), y2: Y(p.hi - p.b), stroke: "#b07cff", "stroke-width": 2 }, svg);
    el("circle", { cx: x + bw / 2 + 5, cy: Y(p.med - p.b), r: 3.6, fill: "#b07cff", stroke: "#0b1117", "stroke-width": 1.2 }, svg);
    const row = per.length > 14 && k % 2 ? 1 : 0;
    el("text", { x, y: H - b + 13 + 10 * row, fill: "#9fb3c6", "font-size": 9, "text-anchor": "middle" }, svg, p.c);
  });
  el("text", { x: l, y: H - 6, fill: "#7d91a5", "font-size": 9.5 }, svg,
     `bars: ${codeA} minus ${codeB} as driven (orange: ${codeB} quicker, cyan: ${codeA} quicker) · purple: typical attempt and 8 in 10`);
}
function showTab(which) {
  $("cc-main").style.display = which === "sim" ? "none" : "";
  $("cc-sim").style.display = which === "sim" ? "" : "none";
  $("tab-cc").classList.toggle("on", which !== "sim"); $("tab-sim").classList.toggle("on", which === "sim");
  if (which === "sim") { if (!simRange && SEC) simRange = { name: SEC.name }; renderSim(); }
}
$("tab-cc").addEventListener("click", () => showTab("cc"));
$("tab-sim").addEventListener("click", () => showTab("sim"));
$("sim-from").addEventListener("change", () => { simRange = { from: $("sim-from").value, to: $("sim-to").value }; renderSim(); });
$("sim-to").addEventListener("change", () => { simRange = { from: $("sim-from").value, to: $("sim-to").value }; renderSim(); });
$("sim-quick").innerHTML = ["Lap", "S1", "S2", "S3"].map((k) => `<button data-r="${k}">${k}</button>`).join("");
for (const b of $("sim-quick").querySelectorAll("button")) b.addEventListener("click", () => { simRange = { name: b.dataset.r }; renderSim(); });
$("sim-save").addEventListener("click", () => {
  const rows = [...plan.values()];
  if (!rows.length || saved.length >= 3) return;
  const name = ["Plan A", "Plan B", "Plan C"].find((n) => !saved.some((p) => p.name === n));
  saved.push({ name, rows, rest });
  renderSim();
});

// ---------------------------------------------------------------- switching drivers
function load(a, b) {
  saved = []; simCache = new Map(); simRange = null;      // saved plans belong to one driver
  codeA = a; codeB = b;
  $("cc-a").value = a; $("cc-b").value = b;
  X = CC.whatif[a]; XB = CC.whatif[b]; A = CC.frames[a]; B = CC.frames[b];
  Lr = X.L; toRef = Lr / Lm; STEP = X.step;
  V.setCars([A, B]);
  plan.clear(); attempt = null; corner = null;
  OPTIONS = X.options.concat(rivalOptions());
  $("cc-title").textContent = CC.title + " · " + X.session;
  $("cc-sub").innerHTML = `<span class="A">${a}</span> lap ${X.lap} against <span class="B">${b}</span> lap ${XB.lap}` +
    " · command center (left) and driver (right) on one clock";
  const ch = X.check;
  $("cc-check").textContent = ch.sector_sd != null ?
    `Check against the official timing: with each lap's speed scale corrected to its official time, speed alone reproduces the ` +
    `difference in a sector between two of ${a}'s laps to ±${ch.sector_sd.toFixed(3)} s. Real differences smaller than that ` +
    `can't be told apart; what-if gains rest on the model's assumptions.` : "";
  $("t-ideal").disabled = !X.ideal;
  const keep = SEC ? SEC.name : "Lap";
  SEC = null;
  drawTraces();
  pickCorner(X.corners[0], false);
  renderBest(); renderPlan();
  pickSection(keep);                       // the same section for the new pair
  renderSim();
}

// ---------------------------------------------------------------- every frame
let lastMsg = null;
function frame() {
  const a = V.cars[0] && V.cars[0].s, b = V.cars[1] && V.cars[1].s;
  if (a) {
    putDot(MAP.dots.A, a); putDot(MAP.dots.B, b);
    if (window.__targetCar && window.__targetCar.s) putDot(MAP.dots.T, { x: window.__targetCar.car.position.x, z: window.__targetCar.car.position.z });
    const s = Math.min(a.d, Lm) * toRef;
    for (const T of [SP, PD, GP, GN]) { if (!T) continue; const x = T.X_(s); T.cursor.setAttribute("x1", x); T.cursor.setAttribute("x2", x); T.cursor.setAttribute("opacity", inXR(s) ? 0.7 : 0); }
    if (auto) pickCorner(X.corners.find((c, i) => X.gates[i + 1] > s) || X.corners[X.corners.length - 1], false);
    let msg = null, colour = null;                 // an instruction as the driver approaches its corner
    for (const o of plan.values()) {
      const ap = X.apex[ci(o.corner)];
      if (s > ap - 350 && s < ap + 30) msg = (o.corner + " · " + o.change).toUpperCase();
    }
    if (targetMode === "try" && attempt) for (const p of attempt.parts) {    // then, after the apex, how it went this time
      const ap = X.apex[ci(p.c)];
      if (s >= ap + 30 && s < ap + 260) {
        const gain = p.here.reduce((a_, [o]) => a_ + o.gain, 0);
        msg = p.ok ? `${p.c} ✓ CAME OFF ${sgn(-gain)} S` : p.unknown ? `${p.c} ✗ DIDN'T COME OFF` : `${p.c} ✗ MISSED ${sgn(p.cost)} S · LIKE ${p.lap}`;
        colour = p.ok ? "#1f9d55" : "#c0392b";
      }
    }
    if (manual && performance.now() < manual.until) { msg = manual.text; colour = null; } else manual = null;
    if (msg !== lastMsg) { V.setMessage(msg, colour || undefined); lastMsg = msg; }
  }
  requestAnimationFrame(frame);
}
load(CC.code, CC.rival);
if (V.setRubber) V.setRubber(Object.values(CC.frames));     // the rubbered-in line from every driver's lap
if (V.cars.length) V.setMode("cockpit");
window.__cc = { plan, get X() { return X; }, get XB() { return XB; }, get OPTIONS() { return OPTIONS; }, get attempt() { return attempt; },
                get targetT() { return targetT; }, get codes() { return [codeA, codeB]; }, cornerStats, get rest() { return rest; }, STEP: () => STEP, toRef: () => toRef,
                updateTarget, pickCorner, gainAt, load, simulate, play, pickSection, get section() { return SEC; }, gainPoints, histogram,
                showTab, runPlan, stretch, get saved() { return saved; } };
requestAnimationFrame(frame);
}
</script>"""
