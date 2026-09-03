<p align="center">
  <img src="img/logo.jpeg" alt="Optimal Velocity logo" width="96">
</p>

# Optimal Velocity — a physics-based track driving coach (proof of concept)

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![test](https://github.com/alkzoupas/optimal-velocity-analysis/actions/workflows/test.yml/badge.svg)](https://github.com/alkzoupas/optimal-velocity-analysis/actions/workflows/test.yml)

[![Animated demo: onboard footage, corner coaching, and track-position playback](media/optimal-velocity-preview.gif)](media/optimal-velocity-demo.mp4)

<sub>37-second project overview using a real Sonoma lap. Coaching and time-loss
figures are reference-relative estimates.</sub>

Bring a lap you actually drove at **Sonoma Raceway**, and this tool tells you —
corner by corner — where you left time on the table: *carry more speed through
Turn 2 exit*, *brake earlier into Turn 7*, and how many seconds each habit
costs per lap. Everything runs locally on your machine with plain Python — no
accounts, no cloud, your data never leaves your computer.

It works by computing a **minimum-time speed profile along a prescribed track
line** (a "reference lap", conditional on that line and on simplified measured
vehicle limits). The forward/backward velocity solver is inspired by
[Velenis & Tsiotras](https://doi.org/10.1109/ACC.2005.1470174). Your recorded
laps are then compared against that profile point by point and rolled up into
per-corner coaching calls with a time-loss budget.

The dashboard plays a lap back — against dashcam footage when you have it, or
on an animated **track map** when you don't — with a live coaching banner,
speed/throttle/RPM gauges, a "vs reference" clock, a corner-review list sorted
by time lost, and a view of the streaming pipeline making each decision.

> **Status: proof of concept & testing ground.** One track (Sonoma Raceway),
> one generic reference profile. We're looking for real-world sessions from
> other drivers, cars, and eventually tracks — see
> [Help us test it](#help-us-test-it).

## Quickstart

Requirements: **Python 3.10+**, a browser. Nothing to install — the whole
pipeline is standard-library Python. (`ffmpeg` is needed only if you want
video clips cut from your own footage.)

```bash
git clone https://github.com/alkzoupas/optimal-velocity-analysis.git
cd optimal-velocity-analysis
python3 demo/serve.py
```

Open <http://localhost:8765>. The bundled demo loads immediately: one real lap
at Sonoma (2014 Porsche 911 Carrera, 200-treadwear tires — the best lap of the
session, with onboard video and the full coaching overlay) kept small on
purpose so the repo stays lightweight to clone. Upload your own session (see
below) to see multiple laps and track-map playback for laps without video.
Click **ⓘ How this works** in the page header for a guided tour.

> Use `demo/serve.py`, not `python -m http.server` — the built-in server
> doesn't support HTTP Range requests, which breaks video seeking, and it
> can't run the analysis endpoint.

By default the server binds to `127.0.0.1` only (local machine only) and
rejects any analyze request whose Host/Origin doesn't match; pass
`--host 0.0.0.0` (or another address) if you deliberately want it reachable
from other devices on your network — this also turns that same-origin check
off, since a LAN client can't satisfy it anyway.

## Analyze your own session

Click **⬆ Analyze your session** in the dashboard header and upload:

1. **A session export** (required) — either of:
   - a **[TrackAttack](https://www.trackattack.app/) session JSON export** (best: includes lap annotations,
     OBD channels, and phone IMU for the g-force panel), or
   - a **CSV** with at least time, latitude, longitude, and speed columns
     (headers are matched tolerantly — `Time`, `UTC`, `lat`/`Latitude`,
     `lon`/`lng`/`Longitude`, `Speed (MPH)`, `speed_kph`, … all work, and
     speed units are inferred). Laps are detected automatically from the GPS
     trace crossing the start/finish line — no lap markers needed. Optional
     `throttle`/`rpm` columns light up those gauges.
2. **A video of the session** (optional) — any format ffmpeg can read. The
   server cuts one clip per lap. If the video doesn't start exactly when the
   telemetry does, enter the **sync offset** (seconds of video already elapsed
   when telemetry starts). Without a video, laps play on the track map with
   all the same overlays.

The session must be driven at **Sonoma Raceway** (GP layout) — that's the only
reference we ship today. Everything is processed locally by the same server
that serves the page.

The upload path is analysis-only: it uses the checked-in Sonoma line, speed
profile, and corner zones. It does not fetch map data, extract game assets,
recalibrate a vehicle, or regenerate a racing line. Those operations are
separate development commands described below and in
[DATA_SOURCES.md](DATA_SOURCES.md).

Uploaded analysis is written under the ignored `demo/.runtime/` directory;
the checked-in demo data and video are never replaced. Stop the server and
delete `demo/.runtime/` to return to the bundled lap.

## What the coaching means

- **carry more speed** — you were below the reference speed through this section;
  there was time to be found (the throttle %, when OBD is present, often
  shows why).
- **slow earlier** — you were above the reference entering here; braking a touch
  sooner usually makes the whole corner faster.
- **on target** — nothing to change.
- The **time-loss budget** ranks corners by seconds lost per lap — long
  sweepers often bleed more time through small sustained deficits than the
  dramatic corners do.

Honest caveats: phone GPS is ~1 sample per second, so treat the numbers as a
**ranking, not exact tenths**. Advice is confidence-gated and is most
meaningful for patterns that repeat across laps. The bundled reference profile
was calibrated from measured data of one specific car — for now, read it as
"a well-driven sports car on 200TW tires", not as your car's limit. An
uploaded session is compared against that same **generic reference** (we
don't know your car), and the dashboard labels it as such with a badge in
the header — treat its calls as directional hints, not absolute truth.

The model is deliberately small. Curvature is estimated from neighboring
samples on a resampled line; the speed solver uses constant lateral and braking
limits, a low-speed acceleration ceiling, an optional `1/v` power roll-off,
and an optional road-grade term. It does not model banking, aero/downforce,
load transfer, tire temperature or degradation, weather, traffic, controls,
or driver risk. Its "optimal" result is therefore optimal only inside this
discrete prescribed-path model, not a proof of the globally fastest real lap.

Phone-IMU axes assume TrackAttack's `Normal` sensor alignment. JSON uploads
with accelerometer samples and another declared alignment are rejected rather
than displaying misleading g-forces; GPS/OBD-only analysis does not depend on
phone orientation. The offline `mount-plausibility` command checks whether the
mount appears rigid and whether longitudinal/lateral motion agrees with speed
and heading. By default, that diagnostic excludes failing laps from the pooled
IMU acceleration percentiles used for vehicle calibration (GPS-derived power
and maximum speed remain independent); it is not automatic support for an
arbitrary or moving phone mount.

## How it works (short version)

![Performance-data overlay: apex speed vector, friction circle, and time delta against the reference](img/banner.jpeg)

```
offline reference preparation:
track line ─→ curvature + vehicle limits ─→ speed profile ─→ corner zones
                                                        │
demo/runtime analysis:                                  │
your GPS/OBD samples ─→ project onto reference ──┘
          │                    └→ compare ─→ confidence gate
          └→ lap detection                         └→ coaching + time budget
```

There is no machine learning here — every call is deterministic physics,
geometry, and statistics, explainable down to the math.

- `optvel/` — the pure-Python package. Runtime pieces cover CSV/TrackAttack
  import, lap detection, projection, comparison, coaching, and demo-bundle
  generation. Development pieces cover track acquisition/alignment, vehicle
  calibration, prescribed-path velocity optimization, experimental racing-line
  search, zone generation, and bundle export. `optimal_velocity.py` is the CLI
  (`python3 optimal_velocity.py --help` lists every command).
- `data/reference/` — the Sonoma reference: racing line, optimal profile,
  named corner zones, and the exported reference bundle.
- `demo/` — the dashboard (static HTML/JS/CSS) and `serve.py` (static files
  + the `/api/analyze` endpoint).
- `tests/` — the unit/golden/conformance suite: `python3 -m unittest discover tests`

## Reproducibility and data provenance

The Python pipeline and its tests are reproducible from this repository. The
checked-in Sonoma reference is a **versioned demo artifact**, not currently a
clean-room, end-to-end reproducible dataset: its path geometry was derived
from the external `rt_sonoma v1.1` Assetto Corsa mod, obtained from the
[Assetto World Sonoma Raceway Long Circuit listing](https://www.assettoworld.com/track/sonoma-raceway-long-circuit),
which credits the **Reboot Team**, and aligned to an author-recorded GPS lap.
The listing does not display a mod-specific redistribution license, so treat
the reference CSV/JSON files as provisional and do not redistribute them
independently until permission or a replacement source resolves that status.

Vehicle limits were derived from author-recorded GPS/OBD/IMU telemetry; zones,
speed profiles, and the exported bundle were generated by this code. Exact
sources, commands, limitations, and media notes are recorded in
[DATA_SOURCES.md](DATA_SOURCES.md). That file also separates the MIT-licensed
code from data and media whose terms differ or remain unresolved.

The prescribed-path velocity solver is an original, practical discrete
implementation inspired by E. Velenis and P. Tsiotras, “Optimal Velocity
Profile Generation for Given Acceleration Limits: Theoretical Analysis,”
*Proceedings of the 2005 American Control Conference*, pp. 1478–1483,
[doi:10.1109/ACC.2005.1470174](https://doi.org/10.1109/ACC.2005.1470174).
This citation describes the velocity-profile idea, not the separate curvature
estimator, corner-zone heuristics, mount checks, coaching rules, or experimental
coordinate-descent racing-line search in this repository.

## Help us test it

This is exactly what the proof of concept is for — if you try it, we'd love
to hear how it went. [Open an issue](../../issues) with:

- **Your car** (year/model, tires) — so we can build a proper reference
  profile for it instead of the generic one.
- **Your track** — Sonoma is the only track wired up today, but the pipeline
  is track-agnostic: it needs a racing line and a reference profile per track.
- **A session export** that behaved strangely (CSV headers we didn't map,
  laps that didn't split right, sync issues) — real-world exports are the
  test cases we can't make up ourselves.

> **Privacy note:** a raw TrackAttack export contains a precise GPS trace
> (down to your exact garage/home location on the out-lap) and device
> identifiers. Strip those fields or otherwise reconsider before attaching
> a session export to a public issue.

## License

The source code is MIT-licensed — see [LICENSE](LICENSE). Data and media have
separate provenance and may not be covered by the MIT license; see
[DATA_SOURCES.md](DATA_SOURCES.md).
