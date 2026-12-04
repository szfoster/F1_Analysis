# F1 Qualifying Telemetry Analysis

Lap-by-lap comparison of Formula 1 qualifying telemetry, built around a single
question: **where on a circuit does one driver actually gain time on another, and
is that gap real or just noise?**

Built for SAL 606 (Machine Learning for Sport Analytics using Python, Syracuse
University) and extended well past the assignment into a set of reusable tools
for reading a lap.

**Live demo:** https://szfoster.github.io/F1_Analysis/

---

## The core method

A lap time difference tells you *who* was faster. It tells you nothing about
*where*, and raw telemetry can't answer it either — two drivers sample speed at
different points along the track, so their traces can't be subtracted directly.

The fix is to model speed as a smooth function of distance:

1. Pull both drivers' fastest qualifying laps.
2. Fit a generalized additive model (`pygam` `LinearGAM`, 500 splines) of speed
   against lap distance for driver two.
3. Predict that model at driver one's distance samples, putting both drivers on
   a common distance basis.
4. Take the difference and map it back onto the circuit geometry as a spatial
   delta — a colour-mapped line showing exactly which corners and straights the
   gap was built in.

Worked example in the repo: **2024 Monaco Grand Prix qualifying, Alonso vs.
Piastri**, with a second comparison for Leclerc vs. Piastri.

---

## What's in here

| File | What it does |
|---|---|
| `Module_5_Assignment.ipynb` | The core GAM comparison, end to end. Start here. |
| `lapduel.py` | Two-driver lap comparison dashboard — speed, throttle, brake traces side by side. |
| `trackmodel.py` | Builds a 3D circuit from telemetry and renders a replay viewer: team-coloured cars, multiple camera modes including a cockpit view, ghost car, sector splits, and throttle/brake "pedal ribbons" traced along the racing line. Circuit surroundings come from OpenStreetMap. |
| `consistency.py` | Per-corner repeatability — brake point, apex speed, full-throttle point, exit speed — measured against the noise floor of the data feed itself, so a "difference" is only reported when it exceeds what the telemetry can actually resolve. |
| `whatif.py` | Speed-trace what-if simulator: adjust a driver's trace through a section and see the resulting time delta. |
| `command.py` | Combined two-seat page — driver dropdowns, Monte Carlo lap planning, simulated run comparison. |
| `tracks/` | Rendered output for 2024 Monaco, plus the cached session CSVs used by `consistency.py`. |

### A note on what the data can and can't support

`consistency.py` was written to test per-corner driver repeatability. Running it
against this feed showed that **corner times and lateral racing line are not
measurable at this sampling resolution** — the variation between laps sits below
the noise floor. That's reported in the tool rather than papered over, and it's
the reason the consistency metrics are limited to the four longitudinal markers
above.

---

## Running it

```bash
git clone https://github.com/szfoster/F1_Analysis.git
cd F1_Analysis
pip install -r requirements.txt
jupyter lab Module_5_Assignment.ipynb
```

The standalone tools are run directly, e.g. `python trackmodel.py`. Rendered
output lands in `tracks/<year>_<event>/`.

---

## Data and attribution

Telemetry comes from **[tif1](https://github.com/TracingInsights)**, a
FastF1-compatible library that reads cached session data published by
**TracingInsights**. No F1 account or paid API access is required. tif1 is used
here because FastF1's live timing endpoints moved behind a paywall in October
2026; the API surface is close enough that code written against FastF1 ports
with minimal changes.

This project builds on:

- **[tif1 / TracingInsights](https://github.com/TracingInsights)** — session
  telemetry and timing data
- **[FastF1](https://github.com/theOehrly/Fast-F1)** — the API design tif1
  mirrors, and the reference implementation for F1 telemetry work in Python
- **[pyGAM](https://github.com/dswah/pyGAM)** — generalized additive models
- **[OpenStreetMap](https://www.openstreetmap.org/copyright)** contributors —
  buildings, water, and terrain context in the 3D circuit models
  (© OpenStreetMap contributors, ODbL)
- **[three.js](https://threejs.org/)** — 3D rendering in the replay viewer

Thanks to Dr. Justin Ehrlich (SAL 606) for feedback on the 3D replay work.

---

## Disclaimer

Unofficial and unaffiliated. This is an independent analysis project with no
connection to Formula 1, the FIA, or any team. F1, FORMULA ONE, and related
marks are trademarks of Formula One Licensing B.V. Telemetry is used here for
non-commercial research and education.

## License

See [LICENSE](LICENSE).
