"""Geometry helpers: projection, track building, curvature, resampling, transforms."""

from __future__ import annotations

import math
from dataclasses import dataclass


EARTH_M_PER_DEG_LAT = 110_540.0
EARTH_M_PER_DEG_LON = 111_320.0
G_MPS2 = 9.80665


@dataclass(frozen=True)
class GeoPoint:
    lat: float
    lon: float


@dataclass(frozen=True)
class TrackPoint:
    s_m: float
    lat: float
    lon: float
    x_m: float
    y_m: float
    curvature_1pm: float
    # Elevation and signed grade (rise/run in the direction of travel; >0 =
    # uphill). Zero when the source track has no elevation data, which
    # reproduces the old flat-track behavior everywhere.
    elevation_m: float = 0.0
    grade: float = 0.0


def projection_origin(points: list[GeoPoint]) -> GeoPoint:
    if not points:
        raise ValueError("cannot compute a projection origin from empty points")
    if any(not (math.isfinite(p.lat) and math.isfinite(p.lon)) for p in points):
        raise ValueError("projection points must have finite latitude and longitude")
    return GeoPoint(
        sum(p.lat for p in points) / len(points),
        sum(p.lon for p in points) / len(points),
    )


def project(point: GeoPoint, origin: GeoPoint) -> tuple[float, float]:
    lat0 = math.radians(origin.lat)
    x = (point.lon - origin.lon) * EARTH_M_PER_DEG_LON * math.cos(lat0)
    y = (point.lat - origin.lat) * EARTH_M_PER_DEG_LAT
    return x, y


def unproject(x: float, y: float, origin: GeoPoint) -> GeoPoint:
    lat0 = math.radians(origin.lat)
    return GeoPoint(
        origin.lat + y / EARTH_M_PER_DEG_LAT,
        origin.lon + x / (EARTH_M_PER_DEG_LON * math.cos(lat0)),
    )


def distance_xy(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(b[0] - a[0], b[1] - a[1])


def cumulative_distance(xy: list[tuple[float, float]]) -> list[float]:
    s = [0.0]
    for a, b in zip(xy, xy[1:]):
        s.append(s[-1] + distance_xy(a, b))
    return s


def _unique_neighbor_indices(points: list[GeoPoint], min_m: float = 0.2) -> list[int]:
    """Indices of points kept by the duplicate-neighbor filter (see
    remove_duplicate_neighbors); returned as indices so parallel per-point
    values (e.g. elevation) can be filtered in sync."""
    if not points:
        return []
    origin = projection_origin(points)
    kept = [0]
    last_xy = project(points[0], origin)
    for i, p in enumerate(points[1:], start=1):
        xy = project(p, origin)
        if distance_xy(last_xy, xy) >= min_m:
            kept.append(i)
            last_xy = xy
    if len(kept) > 2 and distance_xy(
        project(points[kept[0]], origin), project(points[kept[-1]], origin)
    ) < min_m:
        kept.pop()
    return kept


def remove_duplicate_neighbors(points: list[GeoPoint], min_m: float = 0.2) -> list[GeoPoint]:
    return [points[i] for i in _unique_neighbor_indices(points, min_m)]


def is_closed(points: list[GeoPoint]) -> bool:
    if len(points) < 3:
        return False
    origin = projection_origin(points)
    return distance_xy(project(points[0], origin), project(points[-1], origin)) < 8.0


def resample_closed(
    points: list[GeoPoint], spacing_m: float, values: list[float] | None = None
) -> tuple[list[GeoPoint], list[float] | None]:
    """Resample a closed track at even arc-length spacing.

    ``values`` is an optional per-point scalar (e.g. elevation) resampled along
    the same arc-length targets; returns (points, values-or-None).
    """
    if not math.isfinite(spacing_m) or spacing_m <= 0:
        raise ValueError("spacing_m must be a finite positive number")
    if values is not None and len(values) != len(points):
        raise ValueError("values must contain exactly one entry per point")
    if values is not None and any(not math.isfinite(value) for value in values):
        raise ValueError("values must be finite")
    keep = _unique_neighbor_indices(points)
    clean = [points[i] for i in keep]
    vals = [values[i] for i in keep] if values is not None else None
    if len(clean) < 3:
        raise ValueError("track needs at least 3 unique points")
    origin = projection_origin(clean)
    xy = [project(p, origin) for p in clean]
    # Always close with the exact first point. ``is_closed`` deliberately
    # allows a small endpoint gap for noisy source data, but omitting that gap
    # here made the final resampled segment longer than every other segment.
    xy.append(xy[0])
    if vals is not None:
        vals = vals + [vals[0]]
    s = cumulative_distance(xy)
    total = s[-1]
    count = max(8, int(round(total / spacing_m)))
    targets = [i * total / count for i in range(count)]
    out: list[GeoPoint] = []
    out_vals: list[float] = []
    j = 0
    for target in targets:
        while j + 1 < len(s) and s[j + 1] < target:
            j += 1
        seg = max(s[j + 1] - s[j], 1e-9)
        t = (target - s[j]) / seg
        x = xy[j][0] + t * (xy[j + 1][0] - xy[j][0])
        y = xy[j][1] + t * (xy[j + 1][1] - xy[j][1])
        out.append(unproject(x, y, origin))
        if vals is not None:
            out_vals.append(vals[j] + t * (vals[min(j + 1, len(vals) - 1)] - vals[j]))
    return out, (out_vals if vals is not None else None)


def curvature_from_three(
    a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]
) -> float:
    ab = distance_xy(a, b)
    bc = distance_xy(b, c)
    ca = distance_xy(c, a)
    denom = ab * bc * ca
    if denom < 1e-9:
        return 0.0
    twice_area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    return 2.0 * twice_area / denom


def circular_smooth(values: list[float], radius: int, passes: int = 1) -> list[float]:
    if radius <= 0:
        return list(values)
    out = list(values)
    n = len(out)
    for _ in range(passes):
        old = out
        out = []
        for i in range(n):
            total = 0.0
            count = 0
            for j in range(i - radius, i + radius + 1):
                total += old[j % n]
                count += 1
            out.append(total / count)
    return out


def build_track(
    points: list[GeoPoint], spacing_m: float, elevations: list[float] | None = None
) -> list[TrackPoint]:
    sampled, elevs = resample_closed(points, spacing_m, elevations)
    origin = projection_origin(sampled)
    xy = [project(p, origin) for p in sampled]
    xy_closed = xy + [xy[0]]
    s = cumulative_distance(xy_closed)[:-1]
    n = len(sampled)
    # Signed grade in the direction of travel (rise/run), circular central
    # difference, lightly smoothed: 5 m stations make raw differences noisy
    # while real road grade changes over tens of metres.
    grades = [0.0] * n
    if elevs is not None:
        seg = [distance_xy(xy[i], xy[(i + 1) % n]) for i in range(n)]
        raw = []
        for i in range(n):
            run = max(seg[(i - 1) % n] + seg[i], 1e-9)
            raw.append((elevs[(i + 1) % n] - elevs[(i - 1) % n]) / run)
        grades = circular_smooth(raw, radius=2, passes=1)
    out: list[TrackPoint] = []
    for i, p in enumerate(sampled):
        kappa = curvature_from_three(xy[(i - 1) % n], xy[i], xy[(i + 1) % n])
        out.append(
            TrackPoint(
                s[i], p.lat, p.lon, xy[i][0], xy[i][1], kappa,
                elevation_m=elevs[i] if elevs is not None else 0.0,
                grade=grades[i],
            )
        )
    return out


def signed_curvatures(points: list[GeoPoint]) -> list[float]:
    origin = projection_origin(points)
    xy = [project(p, origin) for p in points]
    return [
        curvature_from_three(xy[(i - 1) % len(xy)], xy[i], xy[(i + 1) % len(xy)])
        for i in range(len(xy))
    ]


def fit_similarity_transform(
    src: list[tuple[float, float]], dst: list[tuple[float, float]]
) -> dict[str, float]:
    if len(src) != len(dst) or len(src) < 2:
        raise ValueError("similarity transform needs matching point lists with at least 2 points")
    sx = sum(p[0] for p in src) / len(src)
    sy = sum(p[1] for p in src) / len(src)
    dx = sum(p[0] for p in dst) / len(dst)
    dy = sum(p[1] for p in dst) / len(dst)
    denom = 0.0
    real = 0.0
    imag = 0.0
    for (x, y), (u, v) in zip(src, dst):
        x -= sx
        y -= sy
        u -= dx
        v -= dy
        denom += x * x + y * y
        real += u * x + v * y
        imag += v * x - u * y
    if denom < 1e-12:
        raise ValueError("cannot fit transform to degenerate source points")
    a = real / denom
    b = imag / denom
    tx = dx - (a * sx - b * sy)
    ty = dy - (b * sx + a * sy)
    errors = []
    for source, target in zip(src, dst):
        x, y = apply_similarity_xy(source[0], source[1], a, b, tx, ty)
        errors.append(math.hypot(x - target[0], y - target[1]))
    return {
        "a": a,
        "b": b,
        "tx": tx,
        "ty": ty,
        "scale": math.hypot(a, b),
        "rotation_deg": math.degrees(math.atan2(b, a)),
        "rmse_m": math.sqrt(sum(e * e for e in errors) / len(errors)),
        "mean_error_m": sum(errors) / len(errors),
        "max_error_m": max(errors),
    }


def apply_similarity_xy(x: float, y: float, a: float, b: float, tx: float, ty: float) -> tuple[float, float]:
    return tx + a * x - b * y, ty + b * x + a * y


def interpolate_xy_by_fraction(
    points: list[tuple[float, float]], fractions: list[float], target_fraction: float
) -> tuple[float, float]:
    target_fraction = target_fraction % 1.0
    if not points:
        raise ValueError("cannot interpolate empty path")
    for i in range(len(points) - 1):
        f0 = fractions[i]
        f1 = fractions[i + 1]
        if f0 <= target_fraction <= f1:
            t = (target_fraction - f0) / max(f1 - f0, 1e-12)
            return (
                points[i][0] + t * (points[i + 1][0] - points[i][0]),
                points[i][1] + t * (points[i + 1][1] - points[i][1]),
            )
    return points[-1]


def way_length(points: list[GeoPoint]) -> float:
    if len(points) < 2:
        return 0.0
    origin = projection_origin(points)
    xy = [project(p, origin) for p in points]
    return sum(distance_xy(a, b) for a, b in zip(xy, xy[1:]))


def percentile(values: list[float], pct: float) -> float:
    """Compute the linear-interpolated percentile of a list of values.

    Uses the "linear" quantile method: rank = (n-1)*pct, interpolates linearly
    between ordered[floor(rank)] and ordered[ceil(rank)].

    Args:
        values: List of numeric values.
        pct: Percentile to compute, clamped to [0, 1].

    Returns:
        The interpolated percentile value, or 0.0 if values is empty.
    """
    if not values:
        return 0.0
    pct = max(0.0, min(1.0, pct))  # Clamp pct to [0, 1]
    ordered = sorted(values)
    n = len(ordered)
    if n == 1:
        return ordered[0]
    rank = (n - 1) * pct
    lo = int(rank)
    hi = min(lo + 1, n - 1)
    frac = rank - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def interp_at(xs: list[float], ys: list[float], x: float) -> float | None:
    """Linear interpolation of ys over monotonically increasing xs. None if out of range."""
    if not xs or x < xs[0] or x > xs[-1]:
        return None
    lo, hi = 0, len(xs) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if xs[mid] < x:
            lo = mid + 1
        else:
            hi = mid
    if xs[lo] == x or lo == 0:
        return ys[lo]
    x0, x1 = xs[lo - 1], xs[lo]
    y0, y1 = ys[lo - 1], ys[lo]
    if x1 == x0:
        return y1
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
