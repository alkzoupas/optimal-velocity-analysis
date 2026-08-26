"""Command-line interface: argument parser and entry point."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .geometry import build_track, distance_xy
from .optimizer import (
    optimize_velocity,
    read_track_csv,
    write_optimal_csv,
    write_track_csv,
)
from .osm import fetch_sonoma
from .assetto import (
    extract_assetto_layout,
    align_assetto_to_trackattack,
    search_assetto_racing_line,
)
from .trackattack import (
    load_trackattack,
    summarize_trackattack,
    write_trackattack_telemetry,
)
from .imu import calibrate_vehicle, print_mount_plausibility
from .comparison import (
    compare_telemetry,
    compare_trackattack_json,
)
from .zones import (
    summarize_comparison_zones,
    detect_reference_zones,
    summarize_comparison_reference_zones,
    label_reference_zones,
)
from .coaching import (
    coaching_report,
    batch_analyze_trackattack,
)
from .streaming import replay_trackattack
from .demo import build_demo, export_corner_clips
from .raceline import optimize_racing_line
from .live import replay_trackattack_raw
from .conformance import export_conformance_fixtures
from .bundle import export_reference_bundle


def cmd_optimize(args: argparse.Namespace) -> None:
    points, elevations = read_track_csv(args.track)
    if args.no_grade:
        elevations = None
    track = build_track(points, args.spacing_m, elevations)
    rows = optimize_velocity(
        track,
        accel_mps2=args.accel_mps2,
        brake_mps2=args.brake_mps2,
        lateral_mps2=args.lateral_mps2,
        max_speed_mps=args.max_speed_kph / 3.6,
        iterations=args.iterations,
        accel_power_mps3=args.accel_power_mps3,
    )
    write_track_csv(args.resampled_track, track)
    write_optimal_csv(args.output, rows)
    lap_time = rows[0]["lap_time_s"] if rows else 0.0
    length = track[-1].s_m + distance_xy((track[-1].x_m, track[-1].y_m), (track[0].x_m, track[0].y_m))
    print(f"track length: {length:.1f} m")
    if elevations is not None:
        grades = [p.grade for p in track]
        print(
            f"grade-aware: elevation {min(elevations):.1f}..{max(elevations):.1f} m, "
            f"grade {min(grades)*100:.1f}%..{max(grades)*100:.1f}%"
        )
    else:
        print("grade-aware: no (no elevation_m column or --no-grade)")
    print(f"optimal lap time: {lap_time:.3f} s")
    print(f"wrote optimal profile to {args.output}")


_DESCRIPTION = (
    "Analyze laps against a precomputed, prescribed-path speed reference. "
    "The interactive demo needs only the bundled reference and uploaded telemetry; "
    "reference generation, racing-line experiments, and IMU/phone-mount calibration "
    "are offline development tools."
)

_EPILOG = """Pipeline boundaries:
  demo/runtime: serve demo/serve.py, upload telemetry, compare, coach
  reference generation: optimize, detect-reference-zones, export-reference-bundle
  optional calibration: calibrate-vehicle, mount-plausibility

The velocity optimizer takes an already chosen path. It estimates curvature from
that path and applies a discrete friction-ellipse model inspired by Velenis and
Tsiotras; it does not discover a racing line unless the separate experimental
optimize-racing-line command is used.
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=_DESCRIPTION,
        epilog=_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--debug", action="store_true", help="print full tracebacks instead of one-line errors")
    sub = parser.add_subparsers(dest="command", required=True)

    fetch = sub.add_parser("fetch-sonoma", help="fetch and assemble a Sonoma Raceway centerline from OSM "
                            "(development tool: needs live network access to the Overpass API; the demo "
                            "and analyze pipeline never call this, and no raw OSM response is checked in)")
    fetch.add_argument("--output", type=Path, default=Path("data/sonoma_centerline.csv"))
    fetch.add_argument("--raw-output", type=Path, default=Path("data/sonoma_osm_raw.json"))
    fetch.set_defaults(func=lambda args: fetch_sonoma(args.output, args.raw_output))

    opt = sub.add_parser(
        "optimize",
        help="offline: compute a speed profile along an already chosen track path",
    )
    opt.add_argument("--track", type=Path, default=Path("data/reference/sonoma_gp_reference_grooveline_geo.csv"))
    opt.add_argument("--output", type=Path, default=Path("data/reference/sonoma_gp_reference_optimal.csv"))
    opt.add_argument("--resampled-track", type=Path, default=Path("data/reference/sonoma_gp_reference_resampled.csv"))
    opt.add_argument("--spacing-m", type=float, default=5.0)
    opt.add_argument("--accel-mps2", type=float, default=6.0,
                     help="low-speed (traction-limited) forward accel ceiling")
    opt.add_argument("--accel-power-mps3", type=float, default=0.0,
                     help="specific power [m^2/s^3] for the high-speed 1/v accel roll-off; "
                          "0 keeps a constant accel limit")
    opt.add_argument("--brake-mps2", type=float, default=9.0)
    opt.add_argument("--lateral-mps2", type=float, default=10.0)
    opt.add_argument("--max-speed-kph", type=float, default=260.0)
    opt.add_argument("--iterations", type=int, default=16)
    opt.add_argument("--no-grade", action="store_true",
                     help="ignore the track's elevation_m column (flat-track model)")
    opt.set_defaults(func=cmd_optimize)

    cmp_parser = sub.add_parser("compare", help="compare telemetry CSV against an optimal profile")
    cmp_parser.add_argument("--optimal", type=Path, default=Path("data/reference/sonoma_gp_reference_optimal.csv"))
    cmp_parser.add_argument("--telemetry", type=Path, required=True)
    cmp_parser.add_argument("--output", type=Path, default=Path("data/telemetry_comparison.csv"))
    cmp_parser.add_argument("--guard-band-m", type=float, default=50.0)
    cmp_parser.set_defaults(
        func=lambda args: compare_telemetry(args.optimal, args.telemetry, args.output, args.guard_band_m)
    )

    summary = sub.add_parser("summarize-trackattack", help="summarize a TrackAttack JSON export")
    summary.add_argument("json_file", type=Path)
    summary.set_defaults(func=lambda args: summarize_trackattack(args.json_file))

    importer = sub.add_parser("import-trackattack", help="extract TrackAttack JSON GPS samples to telemetry CSV")
    importer.add_argument("json_file", type=Path)
    importer.add_argument("--lap", type=int, default=None, help="lap number to extract; omit for all laps")
    importer.add_argument("--output", type=Path, default=Path("data/trackattack_telemetry.csv"))
    importer.set_defaults(
        func=lambda args: write_trackattack_telemetry(load_trackattack(args.json_file), args.output, args.lap)
    )

    json_cmp = sub.add_parser("compare-trackattack", help="compare a TrackAttack JSON lap against an optimal profile")
    json_cmp.add_argument("json_file", type=Path)
    json_cmp.add_argument("--optimal", type=Path, default=Path("data/reference/sonoma_gp_reference_optimal.csv"))
    json_cmp.add_argument("--lap", type=int, default=None, help="lap number; default is best_lap from the file")
    json_cmp.add_argument("--output", type=Path, default=Path("data/trackattack_comparison.csv"))
    json_cmp.add_argument("--guard-band-m", type=float, default=50.0)
    json_cmp.set_defaults(
        func=lambda args: compare_trackattack_json(
            args.json_file, args.optimal, args.output, args.lap, args.guard_band_m
        )
    )

    assetto = sub.add_parser("extract-assetto-layout", help="extract Assetto Corsa layout side/groove CSVs "
                              "(dev/offline tool: needs a local Assetto Corsa install plus the specific "
                              "rt_sonoma track mod at --track-dir, neither of which ships in this repo — "
                              "this was a one-time step to derive the checked-in data/reference/ files; "
                              "the demo and analyze pipeline never call this)")
    assetto.add_argument(
        "--track-dir",
        type=Path,
        default=Path("rt_sonoma v1.1/content/tracks/rt_sonoma"),
    )
    assetto.add_argument("--layout", default="long", help="layout folder, e.g. long, indy, nascar, wtcc")
    assetto.add_argument("--output-dir", type=Path, default=Path("data/assetto"))
    assetto.set_defaults(func=lambda args: extract_assetto_layout(args.track_dir, args.layout, args.output_dir))

    align = sub.add_parser("align-assetto-to-trackattack", help="fit Assetto local layout coordinates to GPS "
                            "(dev/offline tool: needs the same local Assetto Corsa content as "
                            "extract-assetto-layout — see that command's help)")
    align.add_argument("json_file", type=Path)
    align.add_argument(
        "--track-dir",
        type=Path,
        default=Path("rt_sonoma v1.1/content/tracks/rt_sonoma"),
    )
    align.add_argument("--layout", default="long")
    align.add_argument("--lap", type=int, default=None, help="lap number; default is TrackAttack best_lap")
    align.add_argument("--line", choices=["groove", "center"], default="groove")
    align.add_argument("--samples", type=int, default=240)
    align.add_argument("--output-dir", type=Path, default=Path("data/assetto_aligned"))
    align.set_defaults(
        func=lambda args: align_assetto_to_trackattack(
            args.json_file,
            args.track_dir,
            args.layout,
            args.output_dir,
            args.lap,
            args.line,
            args.samples,
        )
    )

    search = sub.add_parser("search-assetto-racing-line", help="search candidate lines inside aligned Assetto "
                             "boundaries (dev/offline tool: consumes align-assetto-to-trackattack's output — "
                             "see that command's help for the external Assetto Corsa dependency)")
    search.add_argument("--aligned-dir", type=Path, default=Path("data/assetto_aligned"))
    search.add_argument("--layout", default="long")
    search.add_argument("--output-dir", type=Path, default=Path("data/racing_line_search"))
    search.add_argument("--samples", type=int, default=500)
    search.add_argument("--spacing-m", type=float, default=5.0)
    search.add_argument("--accel-mps2", type=float, default=3.0)
    search.add_argument("--brake-mps2", type=float, default=7.0)
    search.add_argument("--lateral-mps2", type=float, default=11.0)
    search.add_argument("--max-speed-kph", type=float, default=170.0)
    search.add_argument("--iterations", type=int, default=16)
    search.add_argument("--margin", type=float, default=0.08, help="minimum fractional distance from each boundary")
    search.set_defaults(
        func=lambda args: search_assetto_racing_line(
            args.aligned_dir,
            args.layout,
            args.output_dir,
            args.samples,
            args.spacing_m,
            args.accel_mps2,
            args.brake_mps2,
            args.lateral_mps2,
            args.max_speed_kph,
            args.iterations,
            args.margin,
        )
    )

    raceline = sub.add_parser("optimize-racing-line",
                              help="optimize the lateral racing line across the aligned Assetto track width "
                              "(coordinate descent on lap time) — dev/offline tool, same external Assetto "
                              "Corsa dependency as align-assetto-to-trackattack")
    raceline.add_argument("--aligned-dir", type=Path, default=Path("data/assetto_aligned"))
    raceline.add_argument("--layout", default="long")
    raceline.add_argument("--output-dir", type=Path, default=Path("data/raceline"))
    raceline.add_argument("--control-points", type=int, default=160, help="lateral control alphas around the lap (~every 25 m)")
    raceline.add_argument("--samples", type=int, default=1600, help="dense line stations the controls interpolate to")
    raceline.add_argument("--spacing-m", type=float, default=5.0)
    raceline.add_argument("--accel-mps2", type=float, default=5.7)
    raceline.add_argument("--accel-power-mps3", type=float, default=88.0)
    raceline.add_argument("--brake-mps2", type=float, default=7.0)
    raceline.add_argument("--lateral-mps2", type=float, default=11.0)
    raceline.add_argument("--max-speed-kph", type=float, default=166.0)
    raceline.add_argument("--margin-m", type=float, default=1.2, help="minimum distance from each boundary, metres (half car width + slop)")
    raceline.add_argument("--iterations", type=int, default=12, help="velocity-optimizer passes per evaluation")
    raceline.add_argument("--smooth-radius", type=int, default=3, help="circular smoothing radius on the dense alphas")
    raceline.add_argument("--init", choices=["groove", "center"], default="groove")
    raceline.set_defaults(
        func=lambda args: optimize_racing_line(
            args.aligned_dir,
            args.layout,
            args.output_dir,
            args.control_points,
            args.samples,
            args.spacing_m,
            args.accel_mps2,
            args.accel_power_mps3,
            args.brake_mps2,
            args.lateral_mps2,
            args.max_speed_kph,
            args.margin_m,
            args.iterations,
            args.smooth_radius,
            args.init,
        )
    )

    zones = sub.add_parser("summarize-zones", help="aggregate comparison CSV into distance-zone coaching summaries")
    zones.add_argument("--comparison", type=Path, required=True)
    zones.add_argument("--output", type=Path, required=True)
    zones.add_argument("--zone-length-m", type=float, default=250.0)
    zones.add_argument("--min-confidence", choices=["low", "medium", "high"], default="medium")
    zones.set_defaults(
        func=lambda args: summarize_comparison_zones(
            args.comparison,
            args.output,
            args.zone_length_m,
            args.min_confidence,
        )
    )

    ref_zones = sub.add_parser("detect-reference-zones", help="detect entry/corner/exit zones from reference curvature")
    ref_zones.add_argument("--optimal", type=Path, default=Path("data/reference/sonoma_gp_reference_optimal.csv"))
    ref_zones.add_argument("--output", type=Path, default=Path("data/reference/sonoma_gp_auto_zones.csv"))
    ref_zones.add_argument("--curvature-percentile", type=float, default=0.75)
    ref_zones.add_argument("--min-corner-length-m", type=float, default=25.0)
    ref_zones.add_argument("--entry-m", type=float, default=120.0)
    ref_zones.add_argument("--exit-m", type=float, default=150.0)
    ref_zones.add_argument("--merge-gap-m", type=float, default=80.0, help="merge curvature blobs closer than this into one corner")
    ref_zones.set_defaults(
        func=lambda args: detect_reference_zones(
            args.optimal,
            args.output,
            args.curvature_percentile,
            args.min_corner_length_m,
            args.entry_m,
            args.exit_m,
            args.merge_gap_m,
        )
    )

    ref_summary = sub.add_parser("summarize-reference-zones", help="summarize comparison CSV by reference zones")
    ref_summary.add_argument("--comparison", type=Path, required=True)
    ref_summary.add_argument("--zones", type=Path, default=Path("data/reference/sonoma_gp_auto_zones.csv"))
    ref_summary.add_argument("--output", type=Path, required=True)
    ref_summary.add_argument("--min-confidence", choices=["low", "medium", "high"], default="medium")
    ref_summary.set_defaults(
        func=lambda args: summarize_comparison_reference_zones(
            args.comparison,
            args.zones,
            args.output,
            args.min_confidence,
        )
    )

    batch = sub.add_parser("batch-analyze-trackattack", help="compare and zone-summarize multiple TrackAttack JSON files")
    batch.add_argument("json_files", type=Path, nargs="+")
    batch.add_argument("--optimal", type=Path, default=Path("data/reference/sonoma_gp_reference_optimal.csv"))
    batch.add_argument("--output-dir", type=Path, default=Path("data/batch_analysis"))
    batch.add_argument("--zone-length-m", type=float, default=250.0)
    batch.add_argument("--min-confidence", choices=["low", "medium", "high"], default="medium")
    batch.add_argument("--max-lap-time-s", type=float, default=140.0)
    batch.add_argument("--guard-band-m", type=float, default=50.0)
    batch.add_argument("--reference-zones", type=Path, default=None)
    batch.set_defaults(
        func=lambda args: batch_analyze_trackattack(
            args.json_files,
            args.optimal,
            args.output_dir,
            args.zone_length_m,
            args.min_confidence,
            args.max_lap_time_s,
            args.guard_band_m,
            args.reference_zones,
        )
    )
    calib = sub.add_parser(
        "calibrate-vehicle",
        help="offline: estimate optimizer limits from phone IMU sessions (not used by demo uploads)",
    )
    calib.add_argument("json_files", type=Path, nargs="+")
    calib.add_argument("--output", type=Path, default=Path("data/reference/vehicle_calibration.csv"))
    calib.add_argument("--all-samples", action="store_true", help="use the whole session, not just valid-lap windows")
    calib.add_argument("--lateral-pct", type=float, default=0.99)
    calib.add_argument("--accel-pct", type=float, default=0.95)
    calib.add_argument("--brake-pct", type=float, default=0.95)
    calib.add_argument("--power-pct", type=float, default=0.6,
                       help="percentile of full-throttle a*v used for the specific-power Pspec")
    calib.add_argument("--no-mount-gate", action="store_true",
                       help="pool IMU percentiles from all valid laps, even implausible-mount ones")
    calib.set_defaults(
        func=lambda args: calibrate_vehicle(
            args.json_files,
            args.output,
            not args.all_samples,
            args.lateral_pct,
            args.accel_pct,
            args.brake_pct,
            args.power_pct,
            not args.no_mount_gate,
        )
    )

    mount = sub.add_parser(
        "mount-plausibility",
        help="offline calibration diagnostic for phone IMU mounting (not used by demo uploads)",
    )
    mount.add_argument("json_files", type=Path, nargs="+")
    mount.add_argument("--output", type=Path, default=None, help="optional JSON path for the verdicts")
    mount.set_defaults(func=lambda args: print_mount_plausibility(args.json_files, args.output))

    label_zones = sub.add_parser("label-reference-zones", help="join auto reference zones to corner labels by station")
    label_zones.add_argument("--zones", type=Path, default=Path("data/reference/sonoma_gp_auto_zones.csv"))
    label_zones.add_argument("--labels", type=Path, default=Path("data/reference/sonoma_gp_corner_labels.csv"))
    label_zones.add_argument("--output", type=Path, default=Path("data/reference/sonoma_gp_auto_zones_labeled.csv"))
    label_zones.set_defaults(
        func=lambda args: label_reference_zones(args.zones, args.labels, args.output)
    )

    demo = sub.add_parser(
        "build-demo",
        help="offline: publish a preprocessed dashboard bundle from a recorded session",
    )
    demo.add_argument("json_file", type=Path)
    demo.add_argument("--optimal", type=Path, default=Path("data/reference/sonoma_gp_reference_optimal.csv"))
    demo.add_argument("--reference-zones", type=Path, default=Path("data/reference/sonoma_gp_auto_zones.csv"))
    demo.add_argument("--labels", type=Path, default=Path("data/reference/sonoma_gp_auto_zones_labeled.csv"))
    demo.add_argument("--videos-dir", type=Path, default=Path("data/videos"))
    demo.add_argument("--output-dir", type=Path, default=Path("demo"))
    demo.add_argument("--laps", type=str, default=None, help="comma-separated lap numbers (default: all valid)")
    demo.add_argument("--min-confidence", choices=["low", "medium", "high"], default="medium")
    demo.add_argument("--guard-band-m", type=float, default=50.0)
    demo.add_argument("--no-video", action="store_true", help="regenerate data only, skip transcoding")
    demo.add_argument("--height", type=int, default=720)
    demo.add_argument("--aspirational", type=Path, default=Path("data/reference/sonoma_gp_aspirational_optimal.csv"),
                      help="car-capability optimal profile; adds the 'car' speed line + 'vs car' clock when the file exists")
    demo.set_defaults(
        func=lambda args: build_demo(
            args.json_file,
            args.optimal,
            args.reference_zones,
            args.labels,
            args.videos_dir,
            args.output_dir,
            [int(x) for x in args.laps.split(",")] if args.laps else None,
            args.min_confidence,
            args.guard_band_m,
            not args.no_video,
            args.height,
            args.aspirational,
        )
    )

    clips = sub.add_parser("export-corner-clips", help="export a standalone video clip per corner phase for post-lap review")
    clips.add_argument("json_file", type=Path)
    clips.add_argument("--optimal", type=Path, default=Path("data/reference/sonoma_gp_reference_optimal.csv"))
    clips.add_argument("--reference-zones", type=Path, default=Path("data/reference/sonoma_gp_auto_zones.csv"))
    clips.add_argument("--labels", type=Path, default=Path("data/reference/sonoma_gp_auto_zones_labeled.csv"))
    clips.add_argument("--videos-dir", type=Path, default=Path("data/videos"))
    clips.add_argument("--output-dir", type=Path, default=Path("data/corner_clips"))
    clips.add_argument("--laps", type=str, default=None, help="comma-separated lap numbers (default: all valid)")
    clips.add_argument("--lead-in-s", type=float, default=3.0, help="seconds of footage before the zone start")
    clips.add_argument("--run-out-s", type=float, default=2.0, help="seconds of footage after the zone end")
    clips.add_argument("--min-confidence", choices=["low", "medium", "high"], default="medium")
    clips.add_argument("--guard-band-m", type=float, default=50.0)
    clips.add_argument("--actionable-only", action="store_true",
                       help="export only corners with actionable advice (skip 'on target')")
    clips.add_argument("--phases", type=str, default=None,
                       help="comma-separated phases to keep, e.g. entry,exit (default: all)")
    clips.add_argument("--no-video", action="store_true", help="write manifest only, skip transcoding")
    clips.add_argument("--height", type=int, default=720)
    clips.set_defaults(
        func=lambda args: export_corner_clips(
            args.json_file,
            args.optimal,
            args.reference_zones,
            args.labels,
            args.videos_dir,
            args.output_dir,
            [int(x) for x in args.laps.split(",")] if args.laps else None,
            args.lead_in_s,
            args.run_out_s,
            args.min_confidence,
            args.guard_band_m,
            args.actionable_only,
            [p.strip() for p in args.phases.split(",")] if args.phases else None,
            args.height,
            not args.no_video,
        )
    )

    replay = sub.add_parser("replay-trackattack", help="stream a TrackAttack lap through the incremental zone-event coach")
    replay.add_argument("json_file", type=Path)
    replay.add_argument("--optimal", type=Path, default=Path("data/reference/sonoma_gp_reference_optimal.csv"))
    replay.add_argument("--reference-zones", type=Path, default=Path("data/reference/sonoma_gp_auto_zones.csv"))
    replay.add_argument("--labels", type=Path, default=Path("data/reference/sonoma_gp_auto_zones_labeled.csv"))
    replay.add_argument("--lap", type=int, default=None, help="lap number (default: all valid laps)")
    replay.add_argument("--min-confidence", choices=["low", "medium", "high"], default="medium")
    replay.add_argument("--guard-band-m", type=float, default=50.0)
    replay.add_argument("--output", type=Path, default=None, help="write all zone events as JSONL")
    replay.set_defaults(
        func=lambda args: replay_trackattack(
            args.json_file,
            args.optimal,
            args.reference_zones,
            args.labels,
            args.lap,
            args.min_confidence,
            args.guard_band_m,
            args.output,
        )
    )

    raw = sub.add_parser("replay-trackattack-raw",
                         help="replay the RAW location stream (no lap annotations) through the live gate/tracker/coach and report parity")
    raw.add_argument("json_file", type=Path)
    raw.add_argument("--optimal", type=Path, default=Path("data/reference/sonoma_gp_reference_optimal.csv"))
    raw.add_argument("--reference-zones", type=Path, default=Path("data/reference/sonoma_gp_auto_zones.csv"))
    raw.add_argument("--labels", type=Path, default=Path("data/reference/sonoma_gp_auto_zones_labeled.csv"))
    raw.add_argument("--min-confidence", choices=["low", "medium", "high"], default="medium")
    raw.add_argument("--guard-band-m", type=float, default=50.0)
    raw.add_argument("--output", type=Path, default=None, help="write live zone events as JSONL")
    raw.add_argument("--estimate", action="store_true",
                     help="run the SampleEstimator front end (gap bridging + outlier guard) before the tracker")
    raw.set_defaults(
        func=lambda args: replay_trackattack_raw(
            args.json_file,
            args.optimal,
            args.reference_zones,
            args.labels,
            args.min_confidence,
            args.guard_band_m,
            args.output,
            args.estimate,
        )
    )

    conformance = sub.add_parser("export-conformance",
                                 help="export self-contained conformance fixtures (inputs + expected live-chain outputs) for the on-device port")
    conformance.add_argument("json_files", type=Path, nargs="+")
    conformance.add_argument("--optimal", type=Path, default=Path("data/reference/sonoma_gp_reference_optimal.csv"))
    conformance.add_argument("--reference-zones", type=Path, default=Path("data/reference/sonoma_gp_auto_zones.csv"))
    conformance.add_argument("--labels", type=Path, default=Path("data/reference/sonoma_gp_auto_zones_labeled.csv"))
    conformance.add_argument("--output-dir", type=Path, default=Path("tests/conformance"))
    conformance.add_argument("--min-confidence", choices=["low", "medium", "high"], default="medium")
    conformance.add_argument("--guard-band-m", type=float, default=50.0)
    conformance.set_defaults(
        func=lambda args: export_conformance_fixtures(
            args.json_files,
            args.optimal,
            args.reference_zones,
            args.labels,
            args.output_dir,
            args.guard_band_m,
            args.min_confidence,
        )
    )

    bundle = sub.add_parser("export-reference-bundle",
                            help="export the per-track reference bundle (line + optimal + zones + labels + vehicle profiles) as one versioned JSON")
    bundle.add_argument("--optimal", type=Path, default=Path("data/reference/sonoma_gp_reference_optimal.csv"))
    bundle.add_argument("--reference-zones", type=Path, default=Path("data/reference/sonoma_gp_auto_zones.csv"))
    bundle.add_argument("--labels", type=Path, default=Path("data/reference/sonoma_gp_auto_zones_labeled.csv"))
    bundle.add_argument("--resampled", type=Path, default=Path("data/reference/sonoma_gp_reference_resampled.csv"))
    bundle.add_argument("--aspirational", type=Path, default=Path("data/reference/sonoma_gp_aspirational_optimal.csv"))
    bundle.add_argument("--output", type=Path, default=Path("data/reference/sonoma_gp_bundle.json"))
    bundle.add_argument("--track-name", default="Sonoma Raceway GP (long)")
    bundle.add_argument("--track-id", default="sonoma_gp")
    bundle.set_defaults(
        func=lambda args: export_reference_bundle(
            args.optimal,
            args.reference_zones,
            args.labels,
            args.resampled,
            args.aspirational,
            args.output,
            args.track_name,
            args.track_id,
        )
    )

    report = sub.add_parser("coaching-report", help="render human-readable coaching from a reference-zone aggregate")
    report.add_argument("--aggregate", type=Path, default=Path("data/batch_analysis_reference/reference_zone_aggregate.csv"))
    report.add_argument("--labels", type=Path, default=Path("data/reference/sonoma_gp_auto_zones_labeled.csv"))
    report.add_argument("--output", type=Path, default=None)
    report.add_argument("--min-confidence", choices=["low", "medium", "high"], default="medium")
    report.add_argument("--optimal", type=Path, default=Path("data/reference/sonoma_gp_reference_optimal.csv"))
    report.add_argument("--aspirational", type=Path, default=Path("data/reference/sonoma_gp_aspirational_optimal.csv"),
                        help="car-capability optimal profile; adds a 'Car potential' section when the file exists")
    report.set_defaults(
        func=lambda args: coaching_report(
            args.aggregate,
            args.labels,
            args.output,
            args.min_confidence,
            args.optimal,
            args.aspirational,
        )
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.func(args)
        return 0
    except Exception as exc:
        if args.debug:
            raise
        print(f"error: {exc}", file=sys.stderr)
        return 1
