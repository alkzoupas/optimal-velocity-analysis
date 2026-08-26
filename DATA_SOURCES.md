# Data sources and third-party notices

This document records where the repository's non-code artifacts came from.
It is intentionally conservative: an unknown license is not treated as
permission.

## Source code and algorithms

The source code in `optvel/`, `demo/`, `tests/`, and `optimal_velocity.py` is
copyright Alkiviadis Zoupas and released under the repository's MIT license.

The prescribed-path velocity-profile solver is a practical discrete
implementation inspired by:

> E. Velenis and P. Tsiotras, “Optimal Velocity Profile Generation for Given
> Acceleration Limits: Theoretical Analysis,” Proceedings of the 2005 American
> Control Conference, pp. 1478–1483.
> https://doi.org/10.1109/ACC.2005.1470174

The implementation is original project code rather than a copy of the paper's
source code. The citation applies to the minimum-time velocity-profile concept;
it does not cover this project's three-point curvature estimate, grade handling,
zone heuristics, phone-mount checks, coaching rules, or the separate
coordinate-descent racing-line search.

## Sonoma reference geometry

The checked-in Sonoma path originated from a local archive named
`rt_sonoma v1.1`, obtained from Assetto World's
[Sonoma Raceway Long Circuit listing](https://www.assettoworld.com/track/sonoma-raceway-long-circuit).
The listing credits the **Reboot Team**. The development tools in
`optvel/assetto.py` extracted the mod's side and groove coordinates, aligned
them to an author-recorded TrackAttack GPS lap, and emitted the geographic
groove line. The optimizer then generated the resampled and optimal profiles
from that line.

Affected artifacts include at least:

- `data/reference/sonoma_gp_reference_grooveline_geo.csv`
- `data/reference/sonoma_gp_reference_resampled.csv`
- `data/reference/sonoma_gp_reference_optimal.csv`
- `data/reference/sonoma_gp_aspirational_optimal.csv`
- `data/reference/sonoma_gp_bundle.json`
- Generated `demo/data/track.json` geometry

The source listing was checked on 2026-08-26. It identifies the creator but
does not display a mod-specific license granting redistribution or reuse of
derived geometry. [Assetto World's general terms](https://www.assettoworld.com/legal)
also do not supply that missing permission. These artifacts therefore have
**unresolved redistribution status** and are not asserted to be covered by
this repository's MIT license.
Replace them with a clearly licensed or independently surveyed path, or obtain
permission, before treating the repository as fully redistributable.

These Assetto extraction, alignment, and racing-line commands are offline
development tooling. Starting `demo/serve.py` or uploading a session never
reads an Assetto installation and never invokes these commands; runtime analysis
uses the already-generated reference artifacts listed above.

## OpenStreetMap development path

`optvel/osm.py` can fetch an alternative Sonoma centerline from OpenStreetMap.
OpenStreetMap data is © OpenStreetMap contributors and available under the
Open Data Commons Open Database License (ODbL) 1.0:
https://www.openstreetmap.org/copyright

The repository does not include a raw Overpass/OpenStreetMap response. Any
future checked-in artifact generated from that command must preserve the
required attribution and comply with the ODbL.

## Vehicle calibration, telemetry, and conformance data

The vehicle calibration, bundled demo telemetry, and conformance inputs were
derived from recordings made by the project author. Publication copies are
reduced and sanitized: they retain the on-track measurements needed by the
demo and tests while removing unrelated device, media-library, session, and
visit-time identifiers.

TrackAttack is the source application's name and JSON format. This project is
not affiliated with or endorsed by TrackAttack.

Phone-IMU interpretation assumes TrackAttack's `Normal` sensor alignment. The
`mount-plausibility` diagnostic estimates a session gravity vector and, per
valid lap, checks whether longitudinal acceleration agrees with speed changes
and lateral acceleration agrees with heading-derived centripetal motion. By
default `calibrate-vehicle` excludes failing laps from its pooled IMU
acceleration percentiles; GPS-derived specific power and maximum speed still
use all valid laps. `--no-mount-gate` is an explicit opt-out. This is a
data-quality check, not a claim that arbitrary phone orientations or a mount
that moves during a session can be corrected reliably.

## Images and video

- `demo/videos/lap6.mp4` is an author-supplied onboard lap clip.
- `img/dashboard.png` is a screenshot of this project.
- `img/banner.jpeg` and `img/logo.jpeg` were generated with a Google
  generative-image tool and retain their C2PA/SynthID provenance metadata.

These media files are included for the repository demonstration. They are not
asserted to be licensed under MIT; obtain permission before reusing them
outside this repository.

## Regenerating derived artifacts

The public runtime and repository-only analysis paths can be exercised with:

```bash
python3 -m unittest discover tests
python3 optimal_velocity.py --help
python3 demo/serve.py
```

The current Sonoma reference cannot be regenerated from repository contents
alone because the external mod source is intentionally not included. The CLI
help for `extract-assetto-layout`, `align-assetto-to-trackattack`, `optimize`,
`detect-reference-zones`, and `export-reference-bundle` describes the stages.
Once a redistributable path source is selected, this section should be replaced
with exact commands, source version/hash, and generated-file checksums.

`optimize` computes a velocity profile on the path supplied to it; it does not
choose a racing line. `optimize-racing-line` is a distinct experimental,
coordinate-descent development tool that requires aligned track boundaries.
The model uses a friction ellipse, constant braking/lateral limits, a low-speed
acceleration cap, optional specific-power roll-off, a speed cap, and optional
grade. It does not model banking, aero/downforce, load transfer, tire state,
weather, traffic, controls, or stochastic driver behavior, so generated times
are model outputs rather than real-world lap-time guarantees.
