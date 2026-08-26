# Contributing

Thanks for helping improve Optimal Velocity. The project is a proof of concept,
so focused fixes with tests are more useful than broad rewrites.

## Development setup

The runtime uses only the Python standard library. For development, install
Ruff and mypy (`python3 -m pip install ruff mypy`), then run:

```bash
python3 -m unittest discover tests
ruff check .
mypy
```

Run the demo with `python3 demo/serve.py` and open
<http://localhost:8765>. `ffmpeg` is optional and needed only for real video
transcoding.

The demo upload endpoint is intentionally an analysis path: it consumes the
checked-in Sonoma reference and writes generated output under ignored
`demo/.runtime/`. Track acquisition/alignment, mount and vehicle calibration,
velocity optimization, racing-line search, zone detection, and reference-bundle
export are offline development workflows. Keep that boundary explicit when
adding dependencies or changing defaults; serving the demo must not silently
fetch or regenerate reference data.

## Pull requests

- Keep each change narrow and explain the behavior it changes.
- Add regression coverage for fixes and update conformance fixtures only when
  the live-chain contract intentionally changes.
- Preserve units in variable and column names (`_m`, `_mps`, `_s`, `_kph`).
- Describe an optimizer result as conditional on its prescribed line and model
  limits. The Velenis–Tsiotras citation applies to the velocity-profile concept,
  not every geometry, calibration, racing-line, or coaching component.
- Treat phone-mount plausibility as a calibration data-quality gate. Do not
  imply that it makes arbitrary or moving mounts safe to interpret, and retain
  the `Normal`-alignment guard for TrackAttack accelerometer data.
- Do not commit local Graft/Codex/Claude configuration or generated runtime
  bundles.
- Run the full test, lint, and type-check commands shown above.

## Telemetry privacy

Never attach an unreviewed TrackAttack export, CSV logger dump, or video to a
public issue or pull request. Such files can reveal a home/garage location,
exact visit times, device identifiers, media-library identifiers, and people
or license plates. Reduce a reproduction to synthetic or explicitly sanitized
data whenever possible.

## Data provenance

New track geometry, calibration data, images, and video must include their
source, version, author, license, and generation steps. Do not derive data from
a commercial game, map, or track mod unless its terms clearly allow the
intended redistribution. See `DATA_SOURCES.md` for the current inventory.
