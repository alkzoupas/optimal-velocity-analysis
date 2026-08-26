"""Lateral racing-line optimizer across the Assetto track width.

The experimental candidate search (``search-assetto-racing-line``) tried a
handful of hand-shaped offset lines and never beat the mod's grooveline. This
module replaces it with a real optimizer: the line is parameterized by control
alphas (0 = left boundary, 1 = right) at evenly spaced lap fractions,
densified by periodic linear interpolation plus circular smoothing, and the
paper velocity optimizer's lap time is minimized directly by coordinate
descent with shrinking steps. Elevation is blended from the boundaries so the
inner velocity solve stays grade-aware.

The boundaries are presampled once at the dense fractions — that turns each
candidate evaluation into a cheap lerp + ``build_track`` + ``optimize_velocity``
(~10 ms), which is what makes thousands of local moves affordable.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

from .geometry import (
    GeoPoint,
    build_track,
    circular_smooth,
    distance_xy,
    project,
    projection_origin,
)
from .optimizer import optimize_velocity, write_optimal_csv, write_track_csv
from .assetto import read_aligned_geo_csv, sample_aligned_geo


def presample_boundary(rows: list[dict[str, float]], samples: int) -> list[dict[str, float]]:
    """Sample an aligned boundary at ``samples`` even lap fractions, once."""
    return [sample_aligned_geo(rows, i / samples) for i in range(samples)]


def boundary_widths(left: list[dict[str, float]], right: list[dict[str, float]]) -> list[float]:
    """Track width per dense station, in metres (for alpha margins)."""
    if not left or len(left) != len(right):
        raise ValueError("boundaries must be non-empty and have matching sample counts")
    pts = [GeoPoint(r["lat"], r["lon"]) for r in left + right]
    origin = projection_origin(pts)
    widths = []
    for l, r in zip(left, right):
        lx = project(GeoPoint(l["lat"], l["lon"]), origin)
        rx = project(GeoPoint(r["lat"], r["lon"]), origin)
        widths.append(distance_xy(lx, rx))
    return widths


def line_from_alphas(
    left: list[dict[str, float]],
    right: list[dict[str, float]],
    alphas: list[float],
) -> tuple[list[GeoPoint], list[float]]:
    """Blend presampled boundaries into a line (+elevations) at given alphas."""
    if not left or len(left) != len(right) or len(left) != len(alphas):
        raise ValueError("left, right, and alpha arrays must have matching non-zero lengths")
    points = []
    elevations = []
    for l, r, a in zip(left, right, alphas):
        points.append(GeoPoint(l["lat"] + a * (r["lat"] - l["lat"]),
                               l["lon"] + a * (r["lon"] - l["lon"])))
        elevations.append(l["elevation_m"] + a * (r["elevation_m"] - l["elevation_m"]))
    return points, elevations


def dense_alphas(ctrl: list[float], samples: int, smooth_radius: int) -> list[float]:
    """Periodic linear interpolation of control alphas to ``samples`` stations,
    lightly smoothed so control-point kinks don't inject fake curvature."""
    if not ctrl:
        raise ValueError("at least one raceline control value is required")
    if any(not math.isfinite(value) for value in ctrl):
        raise ValueError("raceline control values must be finite")
    if samples < 1:
        raise ValueError("samples must be positive")
    if smooth_radius < 0:
        raise ValueError("smooth_radius must be non-negative")
    n = len(ctrl)
    out = []
    for i in range(samples):
        t = i / samples * n
        j = int(t) % n
        frac = t - int(t)
        out.append(ctrl[j] + frac * (ctrl[(j + 1) % n] - ctrl[j]))
    return circular_smooth(out, smooth_radius, passes=1) if smooth_radius > 0 else out


def project_alphas(
    left: list[dict[str, float]],
    right: list[dict[str, float]],
    line_rows: list[dict[str, float]],
    n_ctrl: int,
) -> list[float]:
    """Alpha of an existing line (e.g. the grooveline) at ``n_ctrl`` control
    fractions: the scalar projection of (line−left) onto (right−left)."""
    pts = [GeoPoint(r["lat"], r["lon"]) for r in left + right]
    origin = projection_origin(pts)
    out = []
    for i in range(n_ctrl):
        f = i / n_ctrl
        l = sample_aligned_geo(left, f)
        r = sample_aligned_geo(right, f)
        g = sample_aligned_geo(line_rows, f)
        lx = project(GeoPoint(l["lat"], l["lon"]), origin)
        rx = project(GeoPoint(r["lat"], r["lon"]), origin)
        gx = project(GeoPoint(g["lat"], g["lon"]), origin)
        dx, dy = rx[0] - lx[0], rx[1] - lx[1]
        d2 = dx * dx + dy * dy
        alpha = ((gx[0] - lx[0]) * dx + (gx[1] - lx[1]) * dy) / d2 if d2 > 1e-12 else 0.5
        out.append(min(1.0, max(0.0, alpha)))
    return out


class RacelineProblem:
    """Evaluation context: presampled boundaries, margins, vehicle limits."""

    def __init__(
        self,
        left_rows: list[dict[str, float]],
        right_rows: list[dict[str, float]],
        samples: int,
        spacing_m: float,
        accel_mps2: float,
        accel_power_mps3: float,
        brake_mps2: float,
        lateral_mps2: float,
        max_speed_kph: float,
        margin_m: float,
        iterations: int,
        smooth_radius: int,
    ) -> None:
        if not left_rows or not right_rows:
            raise ValueError("left and right boundaries must be non-empty")
        if samples < 3:
            raise ValueError("raceline needs at least 3 dense samples")
        if not math.isfinite(spacing_m) or spacing_m <= 0:
            raise ValueError("spacing_m must be a finite positive number")
        if not math.isfinite(margin_m) or margin_m < 0:
            raise ValueError("margin_m must be finite and non-negative")
        if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 1:
            raise ValueError("iterations must be a positive integer")
        if smooth_radius < 0:
            raise ValueError("smooth_radius must be non-negative")
        self.left = presample_boundary(left_rows, samples)
        self.right = presample_boundary(right_rows, samples)
        self.widths = boundary_widths(self.left, self.right)
        if any(not math.isfinite(width) or width <= 1e-6 for width in self.widths):
            raise ValueError("track boundaries must have finite positive width")
        if any(2.0 * margin_m > width + 1e-9 for width in self.widths):
            raise ValueError("margin_m cannot exceed half the track width")
        self.samples = samples
        self.spacing_m = spacing_m
        self.accel_mps2 = accel_mps2
        self.accel_power_mps3 = accel_power_mps3
        self.brake_mps2 = brake_mps2
        self.lateral_mps2 = lateral_mps2
        self.max_speed_mps = max_speed_kph / 3.6
        self.margin_m = margin_m
        self.iterations = iterations
        self.smooth_radius = smooth_radius
        self.evals = 0

    def clamp_ctrl(self, ctrl: list[float]) -> list[float]:
        """Clamp control alphas to the margin at their dense stations."""
        if not ctrl:
            raise ValueError("at least one raceline control value is required")
        if any(not math.isfinite(value) for value in ctrl):
            raise ValueError("raceline control values must be finite")
        n = len(ctrl)
        out = []
        for i, a in enumerate(ctrl):
            w = self.widths[int(i / n * self.samples) % self.samples]
            m = self.margin_m / w
            out.append(min(1.0 - m, max(m, a)))
        return out

    def dense_for_ctrl(self, ctrl: list[float]) -> list[float]:
        """Densify controls and enforce the metre margin at every station."""
        dense = dense_alphas(ctrl, self.samples, self.smooth_radius)
        out = []
        for alpha, width in zip(dense, self.widths):
            margin_alpha = self.margin_m / width
            out.append(min(1.0 - margin_alpha, max(margin_alpha, alpha)))
        return out

    def lap_time(self, ctrl: list[float]) -> float:
        self.evals += 1
        alphas = self.dense_for_ctrl(ctrl)
        points, elevations = line_from_alphas(self.left, self.right, alphas)
        track = build_track(points, self.spacing_m, elevations)
        rows = optimize_velocity(
            track,
            accel_mps2=self.accel_mps2,
            brake_mps2=self.brake_mps2,
            lateral_mps2=self.lateral_mps2,
            max_speed_mps=self.max_speed_mps,
            iterations=self.iterations,
            accel_power_mps3=self.accel_power_mps3,
        )
        return rows[0]["lap_time_s"]

    def solve(self, ctrl: list[float]) -> tuple[list, list[dict[str, float]], list[float]]:
        """Full artifacts for a control vector: (track, optimal rows, dense alphas)."""
        alphas = self.dense_for_ctrl(ctrl)
        points, elevations = line_from_alphas(self.left, self.right, alphas)
        track = build_track(points, self.spacing_m, elevations)
        rows = optimize_velocity(
            track,
            accel_mps2=self.accel_mps2,
            brake_mps2=self.brake_mps2,
            lateral_mps2=self.lateral_mps2,
            max_speed_mps=self.max_speed_mps,
            iterations=self.iterations,
            accel_power_mps3=self.accel_power_mps3,
        )
        return track, rows, alphas


def _windowed_move(ctrl: list[float], center: int, width: int, delta: float) -> list[float]:
    """Add a cosine-tapered bump of half-width ``width`` around ``center``
    (periodic). ``width >= len(ctrl)`` shifts the whole line uniformly."""
    n = len(ctrl)
    out = list(ctrl)
    if width >= n:
        return [a + delta for a in out]
    for off in range(-width, width + 1):
        taper = 0.5 * (1.0 + math.cos(math.pi * off / (width + 1)))
        out[(center + off) % n] += delta * taper
    return out


def coordinate_descent(
    problem: RacelineProblem,
    ctrl: list[float],
    steps: list[float],
    max_sweeps: int = 6,
    min_gain_s: float = 1e-4,
    log=print,
) -> tuple[list[float], float]:
    """Multi-scale descent on the control alphas with shrinking steps.

    Single-point moves cannot improve a line whose deficit is regional — moving
    one control point adds local curvature that cancels the gain (on a circular
    annulus, per-point descent is exactly stuck). So each sweep tries
    cosine-tapered window moves from half-lap width down to single points; the
    step size then shrinks. The objective (velocity-optimizer lap time) is
    global, so every trial is a full solve — affordable at ~10 ms a solve.
    """
    n = len(ctrl)
    widths = []
    w = n // 2
    while w >= 1:
        widths.append(w)
        w //= 2
    ctrl = problem.clamp_ctrl(ctrl)
    best = problem.lap_time(ctrl)
    for step in steps:
        for sweep in range(max_sweeps):
            sweep_gain = 0.0
            for width in widths:
                stride = max(1, width // 2)
                for center in range(0, n, stride):
                    for delta in (step, -step):
                        trial = problem.clamp_ctrl(_windowed_move(ctrl, center, width, delta))
                        if max(abs(a - b) for a, b in zip(trial, ctrl)) < 1e-9:
                            continue
                        t = problem.lap_time(trial)
                        if t < best - min_gain_s:
                            sweep_gain += best - t
                            best = t
                            ctrl = trial
                            break
            log(f"  step {step:.3f} sweep {sweep + 1}: {best:.3f} s (gain {sweep_gain:.3f} s, {problem.evals} evals)")
            if sweep_gain < min_gain_s * 10:
                break
    return ctrl, best


def write_raceline_geo_csv(
    path: Path,
    left: list[dict[str, float]],
    right: list[dict[str, float]],
    alphas: list[float],
) -> None:
    """Write the optimized line in the aligned-geo format (consumable by
    ``optimize --track``: lat, lon, elevation_m), plus its alpha per station."""
    points, elevations = line_from_alphas(left, right, alphas)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["lap_fraction", "lat", "lon", "elevation_m", "right_fraction"])
        n = len(points)
        for i, (p, e, a) in enumerate(zip(points, elevations, alphas)):
            writer.writerow([i / n, p.lat, p.lon, e, a])


def write_raceline_overlay_svg(
    path: Path,
    left: list[dict[str, float]],
    right: list[dict[str, float]],
    groove: list[dict[str, float]],
    line_points: list[GeoPoint],
) -> None:
    """Boundaries (grey), grooveline (black dashed), optimized line (violet)."""
    all_geo = [GeoPoint(r["lat"], r["lon"]) for r in left + right]
    origin = projection_origin(all_geo)
    width, height, margin = 1200, 700, 30

    def to_xy(points: list[GeoPoint]) -> list[tuple[float, float]]:
        return [project(p, origin) for p in points]

    groups = {
        "left": to_xy([GeoPoint(r["lat"], r["lon"]) for r in left]),
        "right": to_xy([GeoPoint(r["lat"], r["lon"]) for r in right]),
        "groove": to_xy([GeoPoint(r["lat"], r["lon"]) for r in groove]) if groove else [],
        "optimized": to_xy(line_points),
    }
    xs = [x for pts in groups.values() for x, _ in pts]
    ys = [y for pts in groups.values() for _, y in pts]
    scale = min((width - 2 * margin) / max(max(xs) - min(xs), 1.0),
                (height - 2 * margin) / max(max(ys) - min(ys), 1.0))

    def poly(pts: list[tuple[float, float]], closed: bool) -> str:
        if closed and pts:
            pts = pts + [pts[0]]
        return " ".join(f"{margin + (x - min(xs)) * scale:.2f},{height - margin - (y - min(ys)) * scale:.2f}"
                        for x, y in pts)

    styles = {
        "left": 'stroke="#9aa0aa" stroke-width="1.5"',
        "right": 'stroke="#9aa0aa" stroke-width="1.5"',
        "groove": 'stroke="#111111" stroke-width="1.5" stroke-dasharray="6,5"',
        "optimized": 'stroke="#7c5cff" stroke-width="2.5"',
    }
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
    ]
    for name, pts in groups.items():
        if pts:
            out.append(f'<polyline points="{poly(pts, closed=True)}" fill="none" {styles[name]} '
                       f'stroke-linecap="round" stroke-linejoin="round"/>')
    out.append('<text x="40" y="40" font-family="sans-serif" font-size="16" fill="#111">'
               'dashed = Assetto grooveline, violet = optimized racing line</text>')
    out.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out))


def optimize_racing_line(
    aligned_dir: Path,
    layout: str,
    output_dir: Path,
    control_points: int,
    samples: int,
    spacing_m: float,
    accel_mps2: float,
    accel_power_mps3: float,
    brake_mps2: float,
    lateral_mps2: float,
    max_speed_kph: float,
    margin_m: float,
    iterations: int,
    smooth_radius: int,
    init: str,
) -> None:
    left_rows = read_aligned_geo_csv(aligned_dir / f"assetto_{layout}_left_boundary_geo.csv")
    right_rows = read_aligned_geo_csv(aligned_dir / f"assetto_{layout}_right_boundary_geo.csv")
    groove_path = aligned_dir / f"assetto_{layout}_grooveline_geo.csv"
    groove_rows = read_aligned_geo_csv(groove_path) if groove_path.exists() else []

    problem = RacelineProblem(
        left_rows, right_rows, samples, spacing_m,
        accel_mps2, accel_power_mps3, brake_mps2, lateral_mps2, max_speed_kph,
        margin_m, iterations, smooth_radius,
    )

    if init == "groove" and groove_rows:
        ctrl = project_alphas(left_rows, right_rows, groove_rows, control_points)
        init_name = "grooveline"
    else:
        ctrl = [0.5] * control_points
        init_name = "centerline"
    ctrl = problem.clamp_ctrl(ctrl)

    start_time = problem.lap_time(ctrl)
    groove_time = None
    if groove_rows:
        groove_points = [GeoPoint(r["lat"], r["lon"]) for r in groove_rows]
        groove_elev = [r["elevation_m"] for r in groove_rows]
        groove_track = build_track(groove_points, spacing_m, groove_elev)
        groove_opt = optimize_velocity(
            groove_track, accel_mps2=accel_mps2, brake_mps2=brake_mps2,
            lateral_mps2=lateral_mps2, max_speed_mps=max_speed_kph / 3.6,
            iterations=iterations, accel_power_mps3=accel_power_mps3,
        )
        groove_time = groove_opt[0]["lap_time_s"]
        print(f"grooveline (same limits, grade-aware): {groove_time:.3f} s")
    print(f"start ({init_name} init, {control_points} control points, margin {margin_m} m): {start_time:.3f} s")

    steps = [0.16, 0.08, 0.04, 0.02]
    ctrl, best = coordinate_descent(problem, ctrl, steps)

    track, rows, alphas = problem.solve(ctrl)
    length = track[-1].s_m + distance_xy((track[-1].x_m, track[-1].y_m), (track[0].x_m, track[0].y_m))

    output_dir.mkdir(parents=True, exist_ok=True)
    geo_path = output_dir / f"assetto_{layout}_optimized_raceline_geo.csv"
    write_raceline_geo_csv(geo_path, problem.left, problem.right, alphas)
    write_track_csv(output_dir / f"assetto_{layout}_optimized_raceline_resampled.csv", track)
    write_optimal_csv(output_dir / f"assetto_{layout}_optimized_raceline_optimal.csv", rows)
    line_points, _ = line_from_alphas(problem.left, problem.right, alphas)
    write_raceline_overlay_svg(
        output_dir / f"assetto_{layout}_optimized_raceline_overlay.svg",
        problem.left, problem.right, groove_rows, line_points,
    )

    print(f"optimized racing line: {best:.3f} s over {length:.1f} m ({problem.evals} evaluations)")
    if groove_time is not None:
        print(f"vs grooveline: {best - groove_time:+.3f} s")
    print(f"wrote racing line to {geo_path}")
