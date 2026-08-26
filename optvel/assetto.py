"""Assetto Corsa layout reading, alignment to GPS, and racing-line search."""

from __future__ import annotations

import bisect
import csv
import math
from dataclasses import dataclass
from pathlib import Path

from .geometry import (
    GeoPoint,
    apply_similarity_xy,
    build_track,
    circular_smooth,
    distance_xy,
    fit_similarity_transform,
    signed_curvatures,
    unproject,
)
from .optimizer import (
    optimize_velocity,
    write_optimal_csv,
    write_track_csv,
)


@dataclass(frozen=True)
class AssettoPoint:
    x_m: float
    y_m: float
    z_m: float
    lap_fraction: float


def read_assetto_csv(path: Path) -> list[AssettoPoint]:
    """Read Assetto Corsa's raw, headerless (x, y, z, lap_fraction) layout export.

    NOTE — asymmetric with `write_assetto_csv` by design: this reads the
    engine's own export format (``side_l.csv`` / ``side_r.csv`` /
    ``groveline.csv``, no header, columns x,y,z,lap_fraction), while the
    writer below produces a self-describing header CSV (columns
    lap_fraction,x_m,y_m,z_m) for downstream tools that parse by column name
    with a `csv.DictReader`-based loader (and the checked-in
    `data/assetto/assetto_long_grooveline.csv`). The two are not
    meant to round-trip through each other's exact column order; this reader
    tolerates a leading header row (skipped if its first field doesn't parse
    as a float) so it can also read the writer's output when needed, but the
    column order it returns is always (x, y, z, lap_fraction).
    """
    points = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        cols_raw = line.split(",")
        try:
            cols = [float(v) for v in cols_raw]
        except ValueError:
            continue  # header row (e.g. write_assetto_csv's output) — skip it
        if len(cols) < 4:
            raise ValueError(f"{path} contains a row with fewer than 4 columns")
        points.append(AssettoPoint(cols[0], cols[1], cols[2], cols[3]))
    return points


def write_assetto_csv(path: Path, points: list[AssettoPoint]) -> None:
    """Write a self-describing (lap_fraction, x_m, y_m, z_m) CSV with a header.

    NOTE — asymmetric with `read_assetto_csv` by design: this format targets
    header-based downstream consumers that read by column name, rather than
    round-tripping through `read_assetto_csv`'s positional, headerless
    format. See that function's docstring for the full rationale.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["lap_fraction", "x_m", "y_m", "z_m"])
        for p in points:
            writer.writerow([p.lap_fraction, p.x_m, p.y_m, p.z_m])


def assetto_path_length(points: list[AssettoPoint]) -> float:
    if len(points) < 2:
        return 0.0
    total = 0.0
    for a, b in zip(points, points[1:]):
        total += math.sqrt((b.x_m - a.x_m) ** 2 + (b.y_m - a.y_m) ** 2 + (b.z_m - a.z_m) ** 2)
    first, last = points[0], points[-1]
    total += math.sqrt((first.x_m - last.x_m) ** 2 + (first.y_m - last.y_m) ** 2 + (first.z_m - last.z_m) ** 2)
    return total


def _sort_assetto(points: list[AssettoPoint]) -> tuple[list[AssettoPoint], list[float]]:
    """Return (sorted-by-lap_fraction copy, parallel fraction list).

    Separating the sort lets callers that call sample_assetto_by_fraction many
    times sort once and reuse the result via _sample_assetto_presorted.
    """
    ordered = sorted(points, key=lambda p: p.lap_fraction)
    fracs = [p.lap_fraction for p in ordered]
    return ordered, fracs


def _sample_assetto_presorted(
    ordered: list[AssettoPoint], fracs: list[float], fraction: float
) -> AssettoPoint:
    """O(log n) interpolation over a pre-sorted polyline.

    ``ordered`` and ``fracs`` must be the outputs of ``_sort_assetto``.
    Behavior is identical to ``sample_assetto_by_fraction`` including the
    wraparound branch (fraction outside [first, last] in the sorted list).
    """
    fraction = fraction % 1.0
    # bisect_right gives the index of the first point whose fraction is
    # strictly greater than `fraction`; the segment we want is [i-1, i].
    i = bisect.bisect_right(fracs, fraction)
    if 1 <= i <= len(fracs) - 1:
        a, b = ordered[i - 1], ordered[i]
        span = max(b.lap_fraction - a.lap_fraction, 1e-12)
        t = (fraction - a.lap_fraction) / span
        return AssettoPoint(
            a.x_m + t * (b.x_m - a.x_m),
            a.y_m + t * (b.y_m - a.y_m),
            a.z_m + t * (b.z_m - a.z_m),
            fraction,
        )
    # Wraparound: fraction is before the first point or after the last —
    # interpolate across the seam (last → first with the fraction range
    # extended by 1.0 to handle the circular lap boundary).
    a, b = ordered[-1], ordered[0]
    span = max((b.lap_fraction + 1.0) - a.lap_fraction, 1e-12)
    t = ((fraction + (1.0 if fraction < a.lap_fraction else 0.0)) - a.lap_fraction) / span
    return AssettoPoint(
        a.x_m + t * (b.x_m - a.x_m),
        a.y_m + t * (b.y_m - a.y_m),
        a.z_m + t * (b.z_m - a.z_m),
        fraction,
    )


def sample_assetto_by_fraction(points: list[AssettoPoint], fraction: float) -> AssettoPoint:
    """Interpolate an AssettoPoint polyline at the given lap fraction.

    Public API preserved for external callers.  For hot loops, sort once with
    ``_sort_assetto`` and call ``_sample_assetto_presorted`` directly.
    """
    if not points:
        raise ValueError("cannot sample an empty Assetto polyline")
    ordered, fracs = _sort_assetto(points)
    return _sample_assetto_presorted(ordered, fracs, fraction)


def write_assetto_preview_svg(path: Path, groups: dict[str, list[AssettoPoint]]) -> None:
    all_points = [p for points in groups.values() for p in points]
    min_x = min(p.x_m for p in all_points)
    max_x = max(p.x_m for p in all_points)
    min_z = min(p.z_m for p in all_points)
    max_z = max(p.z_m for p in all_points)
    width = 1200
    height = 700
    margin = 30
    scale = min((width - 2 * margin) / max(max_x - min_x, 1), (height - 2 * margin) / max(max_z - min_z, 1))

    def pt(p: AssettoPoint) -> str:
        x = margin + (p.x_m - min_x) * scale
        y = height - margin - (p.z_m - min_z) * scale
        return f"{x:.2f},{y:.2f}"

    colors = {"left": "#d62728", "right": "#1f77b4", "groove": "#111111", "center": "#2ca02c"}
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
    ]
    for name, points in groups.items():
        stroke = colors.get(name, "#666")
        poly = " ".join(pt(p) for p in points)
        lines.append(
            f'<polyline points="{poly}" fill="none" stroke="{stroke}" stroke-width="2" '
            f'stroke-linecap="round" stroke-linejoin="round"/>'
        )
    lines.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def assetto_xy(point: AssettoPoint) -> tuple[float, float]:
    return point.x_m, point.z_m


def assetto_centerline_from_sides(
    left: list[AssettoPoint], right: list[AssettoPoint], count: int = 1000
) -> list[AssettoPoint]:
    # Sort once per side rather than once per sample query.
    l_ord, l_fracs = _sort_assetto(left)
    r_ord, r_fracs = _sort_assetto(right)
    center = []
    for i in range(count):
        fraction = i / count
        l = _sample_assetto_presorted(l_ord, l_fracs, fraction)
        r = _sample_assetto_presorted(r_ord, r_fracs, fraction)
        center.append(
            AssettoPoint(
                (l.x_m + r.x_m) * 0.5,
                (l.y_m + r.y_m) * 0.5,
                (l.z_m + r.z_m) * 0.5,
                fraction,
            )
        )
    return center


def fit_assetto_to_real_lap(
    assetto_line: list[AssettoPoint],
    real_fractions: list[float],
    real_xy: list[tuple[float, float]],
    reverse: bool = False,
) -> dict[str, float]:
    best: dict[str, float] | None = None
    best_offset = 0.0

    # Sort once; all shifted_source calls reuse the pre-sorted list via
    # _sample_assetto_presorted (O(log n) per query vs O(n log n) before).
    ordered, fracs = _sort_assetto(assetto_line)

    def shifted_source(offset: float) -> list[tuple[float, float]]:
        src = []
        for fraction in real_fractions:
            assetto_fraction = (offset - fraction if reverse else fraction + offset) % 1.0
            src.append(assetto_xy(_sample_assetto_presorted(ordered, fracs, assetto_fraction)))
        return src

    for step in range(1000):
        offset = step / 1000.0
        transform = fit_similarity_transform(shifted_source(offset), real_xy)
        if best is None or transform["rmse_m"] < best["rmse_m"]:
            best = transform
            best_offset = offset

    for step in range(-50, 51):
        offset = (best_offset + step / 100_000.0) % 1.0
        transform = fit_similarity_transform(shifted_source(offset), real_xy)
        if best is None or transform["rmse_m"] < best["rmse_m"]:
            best = transform
            best_offset = offset

    assert best is not None
    best["lap_fraction_offset"] = best_offset
    best["reverse"] = 1.0 if reverse else 0.0
    return best


def write_aligned_assetto_geo_csv(
    path: Path, points: list[AssettoPoint], transform: dict[str, float], origin: GeoPoint
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "lap_fraction",
                "lat",
                "lon",
                "elevation_m",
                "assetto_x_m",
                "assetto_y_m",
                "assetto_z_m",
                "real_x_m",
                "real_y_m",
            ]
        )
        for p in points:
            x, y = apply_similarity_xy(p.x_m, p.z_m, transform["a"], transform["b"], transform["tx"], transform["ty"])
            geo = unproject(x, y, origin)
            writer.writerow([p.lap_fraction, geo.lat, geo.lon, p.y_m, p.x_m, p.y_m, p.z_m, x, y])


def read_aligned_geo_csv(path: Path) -> list[dict[str, float]]:
    with path.open(newline="") as f:
        rows = []
        for row in csv.DictReader(f):
            rows.append(
                {
                    "lap_fraction": float(row["lap_fraction"]),
                    "lat": float(row["lat"]),
                    "lon": float(row["lon"]),
                    "elevation_m": float(row.get("elevation_m") or 0.0),
                }
            )
    if not rows:
        raise ValueError(f"{path} did not contain any aligned geometry rows")
    return sorted(rows, key=lambda r: r["lap_fraction"])


def sample_aligned_geo(rows: list[dict[str, float]], fraction: float) -> dict[str, float]:
    fraction = fraction % 1.0
    for a, b in zip(rows, rows[1:]):
        if a["lap_fraction"] <= fraction <= b["lap_fraction"]:
            span = max(b["lap_fraction"] - a["lap_fraction"], 1e-12)
            t = (fraction - a["lap_fraction"]) / span
            return {
                "lap_fraction": fraction,
                "lat": a["lat"] + t * (b["lat"] - a["lat"]),
                "lon": a["lon"] + t * (b["lon"] - a["lon"]),
                "elevation_m": a["elevation_m"] + t * (b["elevation_m"] - a["elevation_m"]),
            }
    a, b = rows[-1], rows[0]
    span = max((b["lap_fraction"] + 1.0) - a["lap_fraction"], 1e-12)
    shifted = fraction + (1.0 if fraction < a["lap_fraction"] else 0.0)
    t = (shifted - a["lap_fraction"]) / span
    return {
        "lap_fraction": fraction,
        "lat": a["lat"] + t * (b["lat"] - a["lat"]),
        "lon": a["lon"] + t * (b["lon"] - a["lon"]),
        "elevation_m": a["elevation_m"] + t * (b["elevation_m"] - a["elevation_m"]),
    }


def candidate_from_boundaries(
    left_rows: list[dict[str, float]],
    right_rows: list[dict[str, float]],
    alphas: list[float],
) -> list[GeoPoint]:
    points = []
    for i, alpha in enumerate(alphas):
        fraction = i / len(alphas)
        l = sample_aligned_geo(left_rows, fraction)
        r = sample_aligned_geo(right_rows, fraction)
        points.append(
            GeoPoint(
                l["lat"] + alpha * (r["lat"] - l["lat"]),
                l["lon"] + alpha * (r["lon"] - l["lon"]),
            )
        )
    return points


def write_candidate_line(path: Path, points: list[GeoPoint], alphas: list[float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["lap_fraction", "lat", "lon", "right_fraction"])
        for i, (point, alpha) in enumerate(zip(points, alphas)):
            writer.writerow([i / len(points), point.lat, point.lon, alpha])


def evaluate_candidate_line(
    points: list[GeoPoint],
    spacing_m: float,
    accel_mps2: float,
    brake_mps2: float,
    lateral_mps2: float,
    max_speed_kph: float,
    iterations: int,
) -> tuple[float, float, list, list[dict[str, float]]]:
    track = build_track(points, spacing_m)
    rows = optimize_velocity(
        track,
        accel_mps2=accel_mps2,
        brake_mps2=brake_mps2,
        lateral_mps2=lateral_mps2,
        max_speed_mps=max_speed_kph / 3.6,
        iterations=iterations,
    )
    lap_time = rows[0]["lap_time_s"] if rows else float("inf")
    length = track[-1].s_m + distance_xy((track[-1].x_m, track[-1].y_m), (track[0].x_m, track[0].y_m))
    return lap_time, length, track, rows


def search_assetto_racing_line(
    aligned_dir: Path,
    layout: str,
    output_dir: Path,
    samples: int,
    spacing_m: float,
    accel_mps2: float,
    brake_mps2: float,
    lateral_mps2: float,
    max_speed_kph: float,
    iterations: int,
    margin: float,
) -> None:
    left_rows = read_aligned_geo_csv(aligned_dir / f"assetto_{layout}_left_boundary_geo.csv")
    right_rows = read_aligned_geo_csv(aligned_dir / f"assetto_{layout}_right_boundary_geo.csv")
    groove_path = aligned_dir / f"assetto_{layout}_grooveline_geo.csv"
    groove_rows = read_aligned_geo_csv(groove_path) if groove_path.exists() else []

    output_dir.mkdir(parents=True, exist_ok=True)
    base_alphas = [0.5 for _ in range(samples)]
    center_points = candidate_from_boundaries(left_rows, right_rows, base_alphas)
    curvatures = circular_smooth(signed_curvatures(center_points), radius=max(1, samples // 200), passes=2)
    abs_curvatures = [abs(k) for k in curvatures]
    nonzero = sorted(k for k in abs_curvatures if k > 1e-6)
    base_scale = nonzero[len(nonzero) // 2] if nonzero else 0.01

    candidates: list[tuple[str, list[GeoPoint], list[float]]] = [("center", center_points, base_alphas)]
    for alpha in [0.15, 0.25, 0.35, 0.65, 0.75, 0.85]:
        alphas = [alpha for _ in range(samples)]
        candidates.append((f"constant_{alpha:.2f}", candidate_from_boundaries(left_rows, right_rows, alphas), alphas))
    if groove_rows:
        groove_points = [GeoPoint(row["lat"], row["lon"]) for row in groove_rows]
        candidates.append(("assetto_groove", groove_points, [0.5 for _ in groove_points]))

    for gain in [0.15, 0.25, 0.35, 0.43]:
        for scale_mult in [0.5, 1.0, 1.8, 3.0]:
            scale = max(base_scale * scale_mult, 1e-5)
            raw = [0.5 - gain * math.tanh(k / scale) for k in curvatures]
            for smooth_radius in [max(1, samples // 160), max(2, samples // 80), max(3, samples // 40)]:
                alphas = circular_smooth(raw, smooth_radius, passes=2)
                alphas = [min(1.0 - margin, max(margin, alpha)) for alpha in alphas]
                name = f"curvature_gain{gain:.2f}_scale{scale_mult:.1f}_smooth{smooth_radius}"
                candidates.append((name, candidate_from_boundaries(left_rows, right_rows, alphas), alphas))

    summary_rows = []
    best = None
    for idx, (name, points, alphas) in enumerate(candidates):
        lap_time, length, track, rows = evaluate_candidate_line(
            points,
            spacing_m,
            accel_mps2,
            brake_mps2,
            lateral_mps2,
            max_speed_kph,
            iterations,
        )
        summary = {
            "rank": 0,
            "candidate": name,
            "lap_time_s": lap_time,
            "length_m": length,
            "avg_right_fraction": sum(alphas) / len(alphas),
            "min_right_fraction": min(alphas),
            "max_right_fraction": max(alphas),
        }
        summary_rows.append((summary, points, alphas, track, rows))
        if best is None or lap_time < best[0]["lap_time_s"]:
            best = (summary, points, alphas, track, rows)
        print(f"{idx + 1:02d}/{len(candidates)} {name}: {lap_time:.3f} s, {length:.1f} m")

    ranked = sorted(summary_rows, key=lambda item: item[0]["lap_time_s"])
    with (output_dir / f"assetto_{layout}_racing_line_candidates.csv").open("w", newline="") as f:
        fields = [
            "rank",
            "candidate",
            "lap_time_s",
            "length_m",
            "avg_right_fraction",
            "min_right_fraction",
            "max_right_fraction",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for rank, (summary, _, _, _, _) in enumerate(ranked, start=1):
            summary["rank"] = rank
            writer.writerow(summary)

    assert best is not None
    best_summary, best_points, best_alphas, best_track, best_rows = ranked[0]
    write_candidate_line(output_dir / f"assetto_{layout}_best_racing_line_geo.csv", best_points, best_alphas)
    write_track_csv(output_dir / f"assetto_{layout}_best_racing_line_resampled.csv", best_track)
    write_optimal_csv(output_dir / f"assetto_{layout}_best_racing_line_optimal.csv", best_rows)
    print("best candidate:")
    print(f"  {best_summary['candidate']}")
    print(f"  lap time: {best_summary['lap_time_s']:.3f} s")
    print(f"  length: {best_summary['length_m']:.1f} m")
    print(f"wrote racing-line search outputs to {output_dir}")


def align_assetto_to_trackattack(
    json_path: Path,
    track_dir: Path,
    layout: str,
    output_dir: Path,
    lap_number: int | None,
    line: str,
    samples: int,
) -> None:
    from .trackattack import load_trackattack, trackattack_lap_path, sample_real_lap_xy
    data = load_trackattack(json_path)
    left = read_assetto_csv(track_dir / layout / "data" / "side_l.csv")
    right = read_assetto_csv(track_dir / layout / "data" / "side_r.csv")
    groove_path = track_dir / layout / "data" / "groveline.csv"
    groove = read_assetto_csv(groove_path) if groove_path.exists() else []
    center = assetto_centerline_from_sides(left, right, 1000)
    if line == "groove":
        if not groove:
            raise ValueError(f"{layout} has no groveline.csv")
        assetto_line = groove
    elif line == "center":
        assetto_line = center
    else:
        raise ValueError("--line must be groove or center")

    lap_points, lap_fractions, origin, lap = trackattack_lap_path(data, lap_number)
    real_fractions, real_xy = sample_real_lap_xy(lap_points, lap_fractions, origin, samples)
    forward = fit_assetto_to_real_lap(assetto_line, real_fractions, real_xy, reverse=False)
    reverse = fit_assetto_to_real_lap(assetto_line, real_fractions, real_xy, reverse=True)
    transform = forward if forward["rmse_m"] <= reverse["rmse_m"] else reverse

    import json
    output_dir.mkdir(parents=True, exist_ok=True)
    write_aligned_assetto_geo_csv(output_dir / f"assetto_{layout}_left_boundary_geo.csv", left, transform, origin)
    write_aligned_assetto_geo_csv(output_dir / f"assetto_{layout}_right_boundary_geo.csv", right, transform, origin)
    write_aligned_assetto_geo_csv(output_dir / f"assetto_{layout}_centerline_geo.csv", center, transform, origin)
    if groove:
        write_aligned_assetto_geo_csv(output_dir / f"assetto_{layout}_grooveline_geo.csv", groove, transform, origin)

    report = {
        "layout": layout,
        "alignment_line": line,
        "lap_number": lap["lap_number"],
        "lap_time_s": lap["lap_time"],
        "lap_distance_m": lap["distance"],
        "samples": samples,
        "origin": {"lat": origin.lat, "lon": origin.lon},
        "transform": transform,
    }
    (output_dir / f"assetto_{layout}_alignment_report.json").write_text(json.dumps(report, indent=2))
    print(f"layout: {layout}")
    print(f"lap: {lap['lap_number']} ({float(lap['lap_time']):.3f} s)")
    print(f"line used: {line}")
    print(f"scale: {transform['scale']:.6f}")
    print(f"rotation: {transform['rotation_deg']:.3f} deg")
    print(f"fraction offset: {transform['lap_fraction_offset']:.6f}")
    print(f"reverse: {bool(transform['reverse'])}")
    print(
        f"alignment error: rmse {transform['rmse_m']:.2f} m, "
        f"mean {transform['mean_error_m']:.2f} m, max {transform['max_error_m']:.2f} m"
    )
    print(f"wrote aligned Assetto geo files to {output_dir}")


def extract_assetto_layout(track_dir: Path, layout: str, output_dir: Path) -> None:
    layout_dir = track_dir / layout / "data"
    left = read_assetto_csv(layout_dir / "side_l.csv")
    right = read_assetto_csv(layout_dir / "side_r.csv")
    groove_path = layout_dir / "groveline.csv"
    groove = read_assetto_csv(groove_path) if groove_path.exists() else []

    output_dir.mkdir(parents=True, exist_ok=True)
    write_assetto_csv(output_dir / f"assetto_{layout}_left_boundary.csv", left)
    write_assetto_csv(output_dir / f"assetto_{layout}_right_boundary.csv", right)
    if groove:
        write_assetto_csv(output_dir / f"assetto_{layout}_grooveline.csv", groove)

    samples = []
    for i in range(1000):
        frac = i / 1000.0
        l = sample_assetto_by_fraction(left, frac)
        r = sample_assetto_by_fraction(right, frac)
        width = math.sqrt((l.x_m - r.x_m) ** 2 + (l.y_m - r.y_m) ** 2 + (l.z_m - r.z_m) ** 2)
        samples.append((frac, l, r, width))

    with (output_dir / f"assetto_{layout}_width_profile.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "lap_fraction",
                "left_x_m",
                "left_y_m",
                "left_z_m",
                "right_x_m",
                "right_y_m",
                "right_z_m",
                "width_m",
            ]
        )
        for frac, l, r, width in samples:
            writer.writerow([frac, l.x_m, l.y_m, l.z_m, r.x_m, r.y_m, r.z_m, width])

    center = [
        AssettoPoint(
            (l.x_m + r.x_m) * 0.5,
            (l.y_m + r.y_m) * 0.5,
            (l.z_m + r.z_m) * 0.5,
            frac,
        )
        for frac, l, r, _ in samples
    ]
    write_assetto_csv(output_dir / f"assetto_{layout}_centerline.csv", center)
    preview_groups = {"left": left, "right": right, "center": center}
    if groove:
        preview_groups["groove"] = groove
    write_assetto_preview_svg(output_dir / f"assetto_{layout}_preview.svg", preview_groups)

    widths = [width for _, _, _, width in samples]
    print(f"layout: {layout}")
    print(f"left boundary: {len(left)} points, length {assetto_path_length(left):.1f} m")
    print(f"right boundary: {len(right)} points, length {assetto_path_length(right):.1f} m")
    if groove:
        print(f"grooveline: {len(groove)} points, length {assetto_path_length(groove):.1f} m")
    print(f"sampled centerline: {len(center)} points")
    print(f"width: avg {sum(widths)/len(widths):.2f} m, min {min(widths):.2f} m, max {max(widths):.2f} m")
    print(f"wrote Assetto extracted files to {output_dir}")
