#!/usr/bin/env python3
"""Compute a prescribed-path optimal velocity lap and compare telemetry.

This implements the practical discrete form of Velenis and Tsiotras,
"Optimal Velocity Profile Generation for Given Acceleration Limits."
The optimizer assumes the path geometry is fixed and spends the available
friction ellipse between lateral and longitudinal acceleration.

Compatibility shim: all tooling now lives in the ``optvel`` package.
This file re-exports every public and private name so that existing
``import optimal_velocity as ov`` callers and ``python3 optimal_velocity.py
<cmd>`` invocations continue to work without modification.
"""

from __future__ import annotations

# geometry
from optvel.geometry import (
    EARTH_M_PER_DEG_LAT,
    EARTH_M_PER_DEG_LON,
    G_MPS2,
    GeoPoint,
    TrackPoint,
    projection_origin,
    project,
    unproject,
    distance_xy,
    cumulative_distance,
    _unique_neighbor_indices,
    remove_duplicate_neighbors,
    is_closed,
    resample_closed,
    curvature_from_three,
    build_track,
    circular_smooth,
    signed_curvatures,
    fit_similarity_transform,
    apply_similarity_xy,
    interpolate_xy_by_fraction,
    way_length,
    percentile,
    interp_at,
)

# optimizer
from optvel.optimizer import (
    available_longitudinal_accel,
    drive_accel_limit,
    optimize_velocity,
    write_optimal_csv,
    load_optimal,
    read_track_csv,
    write_track_csv,
    write_geo_csv,
)

# osm
from optvel.osm import (
    SONOMA_BBOX,
    OVERPASS_ENDPOINTS,
    overpass_query,
    fetch_overpass_json,
    fetch_osm_map_json,
    should_use_way,
    assemble_way_chain,
    fetch_sonoma,
)

# assetto
from optvel.assetto import (
    AssettoPoint,
    read_assetto_csv,
    write_assetto_csv,
    assetto_path_length,
    _sort_assetto,
    _sample_assetto_presorted,
    sample_assetto_by_fraction,
    write_assetto_preview_svg,
    assetto_xy,
    assetto_centerline_from_sides,
    fit_assetto_to_real_lap,
    write_aligned_assetto_geo_csv,
    align_assetto_to_trackattack,
    extract_assetto_layout,
    read_aligned_geo_csv,
    sample_aligned_geo,
    candidate_from_boundaries,
    write_candidate_line,
    evaluate_candidate_line,
    search_assetto_racing_line,
)

# trackattack
from optvel.trackattack import (
    load_trackattack,
    check_sensor_alignment,
    has_accelerometer_data,
    TELEMETRY_FIELDS,
    nearest_time_value,
    iter_trackattack_samples,
    write_trackattack_telemetry,
    summarize_trackattack,
    selected_lap,
    trackattack_lap_path,
    sample_real_lap_xy,
    safe_name,
)

# imu
from optvel.imu import (
    _mean,
    gravity_corrected_motion,
    specific_power_samples,
    calibrate_vehicle,
    extract_lap_motion,
)

# comparison
from optvel.comparison import (
    MAX_HORIZONTAL_ACCURACY_M,
    reference_lap_length,
    reference_cumulative_time,
    index_by_station,
    nearest_optimal,
    nearest_optimal_by_phase,
    _nearest_in_circular_window,
    nearest_optimal_by_station,
    station_delta_m,
    reference_speed_window,
    raw_coaching_hint,
    confidence_for_match,
    apply_neighbor_consistency,
    reference_origin,
    compute_sample_comparison,
    compare_telemetry,
    compare_trackattack_json,
    compute_lap_rows,
    driver_elapsed_track,
    driver_pass_tracks,
    driver_path_ratio,
    zone_time_delta_s,
)

# zones
from optvel.zones import (
    confidence_rank,
    summarize_comparison_zones,
    _speed_max_index,
    _speed_max_index_circular,
    detect_reference_zones,
    load_reference_zones,
    FULL_THROTTLE_PCT,
    summarize_rows_for_advice,
    summarize_comparison_reference_zones,
    label_reference_zones,
    PHASE_NAMES,
    load_zone_corner_names,
)

# coaching
from optvel.coaching import (
    zone_meta_confidence,
    build_coaching_report,
    format_coaching_line,
    ACTIONABLE_ADVICE,
    _REAL_SIGNAL_ADVICE,
    dominant_real_advice,
    aspirational_zone_gaps,
    coaching_report,
    batch_analyze_trackattack,
)

# raceline
from optvel.raceline import (
    presample_boundary,
    boundary_widths,
    line_from_alphas,
    dense_alphas,
    project_alphas,
    RacelineProblem,
    coordinate_descent,
    write_raceline_geo_csv,
    write_raceline_overlay_svg,
    optimize_racing_line,
)

# streaming
from optvel.streaming import (
    absorb_zone_blips,
    StreamingCoach,
    format_zone_event,
    replay_trackattack,
    lap_zone_events,
)

# demo
from optvel.demo import (
    _video_for_session,
    _transcode_clip,
    _slug,
    _unwrap_stations,
    _spine_time,
    _clip_coaching_line,
    build_demo,
    export_corner_clips,
)

# live
from optvel.live import (
    GPS_PATH_PREMIUM,
    StartFinishGate,
    LiveLapTracker,
    LiveSessionCoach,
    replay_trackattack_raw,
)

# estimator
from optvel.estimator import (
    ESTIMATOR_CONFIG,
    SampleEstimator,
)

# conformance
from optvel.conformance import (
    FIXTURE_VERSION,
    compute_expected,
    export_conformance_fixture,
    export_conformance_fixtures,
)

# bundle
from optvel.bundle import (
    BUNDLE_VERSION,
    ACHIEVABLE_LIMITS,
    ASPIRATIONAL_LIMITS,
    LIVE_CONFIG,
    build_reference_bundle,
    export_reference_bundle,
    load_reference_bundle,
)

# cli
from optvel.cli import (
    cmd_optimize,
    build_parser,
    main,
)


if __name__ == "__main__":
    raise SystemExit(main())
