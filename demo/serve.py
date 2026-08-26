#!/usr/bin/env python3
"""The proof-of-concept web server: static demo page + session analysis.

Serves the ``demo/`` dashboard with HTTP Range support (Python's built-in
``python -m http.server`` ignores Range requests, which makes the HTML5
``<video>`` non-seekable), and handles ``POST /api/analyze`` — a multipart
upload of a TrackAttack session export (JSON or CSV) plus an optional video
file.  The upload is run through the coaching pipeline and the dashboard
data under the ignored ``demo/.runtime`` directory (+ per-lap clips when a
video and ffmpeg are available) is rebuilt and overlaid on the bundled demo.

Usage (from anywhere):

    python3 demo/serve.py [port]                # default port 8765, loopback only
    python3 demo/serve.py [port] --host 0.0.0.0 # opt in to non-loopback binds

It always serves the directory this file lives in. Delete ``demo/.runtime``
to return to the bundled demo session; tracked assets are never overwritten.
"""

from __future__ import annotations

import argparse
import contextlib
import http.server
import io
import json
import math
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path
from urllib.parse import urlsplit

DEMO_DIR = Path(__file__).resolve().parent
ROOT = DEMO_DIR.parent
sys.path.insert(0, str(ROOT))

UPLOADS = ROOT / "uploads"
REFERENCE = ROOT / "data" / "reference"
MAX_VIDEO_BYTES = 8 * 1024**3
MAX_SESSION_CSV_BYTES = 64 * 1024**2
MAX_SESSION_JSON_BYTES = 128 * 1024**2
# Multipart overhead plus one session and one video. Session limits are
# enforced per part below, independently of the much larger video allowance.
MAX_UPLOAD_BYTES = MAX_VIDEO_BYTES + MAX_SESSION_JSON_BYTES + 1024**2

DEFAULT_HOST = "127.0.0.1"
_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
# Host/Origin header values accepted for POST /api/analyze — checked only
# while GUARD_ENABLED (see below). Note the Host header names the request's
# *destination*, not the page that issued it, so it alone can't stop a
# malicious page's cross-origin POST from a real browser; the Origin check
# below covers that.
ALLOWED_HOSTS = {"localhost", "127.0.0.1", "::1"}
# Disabled entirely — not just widened — when the operator passes an
# explicit non-loopback --host: a LAN client sends `Host: 192.168.x.x:port`
# and no Origin header at all, which the guard can never satisfy, so leaving
# it on would 403 every legitimate request in that mode. Opting into LAN
# exposure via --host is itself the trust decision.
GUARD_ENABLED = True

MAX_FIELD_BYTES = 64 * 1024  # cap per text field (non-file multipart parts)
MAX_PARTS = 32  # cap total multipart parts (fields + files) per request
MAX_PART_HEADER_BYTES = 16 * 1024  # cap a single part's header block
# Total wall-clock deadline for one analyze request's body: the 60 s socket
# timeout only stops IDLE clients — a slow-drip client (1 byte/59 s) would
# otherwise hold the analysis lock indefinitely.
MAX_REQUEST_SECONDS = 30 * 60
# Body bytes we'll politely drain on a rejected (403/409) request to keep a
# keep-alive connection in sync; anything larger gets the connection closed
# instead so a rejected slow-drip body can't occupy a thread.
MAX_DRAIN_BYTES = 1024 * 1024

# Serializes the (destructive-if-unsynchronized) analyze-and-rebuild step so
# only one request rebuilds the demo bundle at a time.
_analyze_lock = threading.Lock()


class _GuardRejected(Exception):
    """POST /api/analyze refused by the Host/Origin guard (403)."""


# ---------------------------------------------------------------------------
# Minimal streaming multipart/form-data parser (the stdlib ``cgi`` module is
# gone in Python 3.13).  Reads the request body in chunks and spools file
# parts straight to disk so a multi-GB video never sits in memory.
# ---------------------------------------------------------------------------

def _parse_part_headers(raw: bytes) -> dict[str, str]:
    headers: dict[str, str] = {}
    for line in raw.split(b"\r\n"):
        if b":" in line:
            k, v = line.split(b":", 1)
            headers[k.decode("latin-1").strip().lower()] = v.decode("latin-1").strip()
    return headers


def _disposition_params(value: str) -> dict[str, str]:
    params: dict[str, str] = {}
    for piece in value.split(";"):
        piece = piece.strip()
        if "=" in piece:
            k, v = piece.split("=", 1)
            params[k.strip().lower()] = v.strip().strip('"')
    return params


def parse_multipart_to_disk(stream, boundary: bytes, content_length: int,
                            dest_dir: Path,
                            deadline: float | None = None) -> tuple[dict[str, str], dict[str, Path]]:
    """Parse multipart/form-data from ``stream`` into (fields, files).

    File parts are written to ``dest_dir`` under their (sanitized) client
    filename; text parts are returned decoded.  Only reads
    ``content_length`` bytes from the stream.

    Text fields are capped at ``MAX_FIELD_BYTES`` and the total part count
    at ``MAX_PARTS`` — file parts stream straight to disk and are
    unaffected by either cap.
    """
    fields: dict[str, str] = {}
    files: dict[str, Path] = {}
    delim = b"\r\n--" + boundary
    remaining = content_length
    buf = b""
    CHUNK = 256 * 1024
    part_count = 0

    # read1 (one underlying recv, ≥1 byte or EOF) instead of read (blocks
    # until the full count): a buffered read(256 KB) would sit inside one
    # blocking call for the whole slow-drip body and the deadline below
    # would never be re-checked. Falls back to read for streams
    # without read1.
    read_some = getattr(stream, "read1", stream.read)

    def fill(n: int) -> None:
        nonlocal buf, remaining
        while len(buf) < n and remaining > 0:
            # The wall-clock deadline complements the socket idle timeout,
            # which can't stop
            # a client that trickles a byte at a time.
            if deadline is not None and time.monotonic() > deadline:
                raise TimeoutError("upload exceeded the request deadline")
            chunk = read_some(min(CHUNK, remaining))
            if not chunk:
                break
            remaining -= len(chunk)
            buf += chunk

    # position after the first boundary line
    fill(len(boundary) + 8)
    first = b"--" + boundary
    idx = buf.find(first)
    if idx < 0:
        raise ValueError("malformed multipart body: opening boundary not found")
    buf = buf[idx + len(first):]

    while True:
        fill(4)
        if buf.startswith(b"--"):
            break  # closing boundary
        if buf.startswith(b"\r\n"):
            buf = buf[2:]
        part_count += 1
        if part_count > MAX_PARTS:
            raise ValueError(f"too many multipart parts (max {MAX_PARTS})")
        # part headers end at the first blank line
        while b"\r\n\r\n" not in buf:
            if len(buf) > MAX_PART_HEADER_BYTES:
                raise ValueError("multipart part headers too large")
            before = len(buf)
            fill(len(buf) + CHUNK)
            if len(buf) == before:
                raise ValueError("malformed multipart body: unterminated part headers")
        head, buf = buf.split(b"\r\n\r\n", 1)
        # Enforce the cap on the actual header block too — the in-loop check
        # above only fires when the terminator hasn't arrived yet, so a large
        # header landing inside the first 256 KB read would otherwise slip
        # through.
        if len(head) > MAX_PART_HEADER_BYTES:
            raise ValueError("multipart part headers too large")
        headers = _parse_part_headers(head)
        params = _disposition_params(headers.get("content-disposition", ""))
        name = params.get("name", "")
        filename = params.get("filename")

        if filename:
            safe = os.path.basename(filename).replace("..", "_") or "upload.bin"
            out_path = dest_dir / safe
            if name == "session":
                suffix = Path(safe).suffix.lower()
                file_limit = (MAX_SESSION_CSV_BYTES if suffix == ".csv"
                              else MAX_SESSION_JSON_BYTES)
            elif name == "video":
                file_limit = MAX_VIDEO_BYTES
            else:
                file_limit = MAX_FIELD_BYTES
            file_bytes = 0

            def write_file(chunk: bytes) -> None:
                nonlocal file_bytes
                file_bytes += len(chunk)
                if file_bytes > file_limit:
                    label = name or "unnamed"
                    raise ValueError(
                        f"{label} file too large (max {file_limit // 1024**2} MiB)")
                out.write(chunk)

            with out_path.open("wb") as out:
                while True:
                    idx = buf.find(delim)
                    if idx >= 0:
                        write_file(buf[:idx])
                        buf = buf[idx + len(delim):]
                        break
                    # keep a boundary-length tail so a delimiter split across
                    # chunks is never missed
                    keep = len(delim) + 4
                    if len(buf) > keep:
                        write_file(buf[:-keep])
                        buf = buf[-keep:]
                    before = len(buf)
                    fill(len(buf) + CHUNK)
                    if len(buf) == before:
                        raise ValueError("malformed multipart body: unterminated file part")
            if name:
                files[name] = out_path
        else:
            while True:
                idx = buf.find(delim)
                if idx >= 0:
                    value = buf[:idx]
                    buf = buf[idx + len(delim):]
                    break
                # cap memory use for a field whose delimiter never shows up
                # (or that's simply larger than allowed) before growing buf
                # further
                if len(buf) > MAX_FIELD_BYTES + len(delim):
                    raise ValueError(
                        f"form field {name!r} too large (max {MAX_FIELD_BYTES} bytes)")
                before = len(buf)
                fill(len(buf) + CHUNK)
                if len(buf) == before:
                    raise ValueError("malformed multipart body: unterminated field part")
            if len(value) > MAX_FIELD_BYTES:
                raise ValueError(
                    f"form field {name!r} too large (max {MAX_FIELD_BYTES} bytes)")
            if name:
                fields[name] = value.decode("utf-8", "replace")
    return fields, files


# ---------------------------------------------------------------------------
# Analysis: uploaded session (JSON or CSV) + optional video -> demo bundle
# ---------------------------------------------------------------------------

RUNTIME_DIR = DEMO_DIR / ".runtime"
STAGING = RUNTIME_DIR / ".staging"
# Transaction journal for the bundle swap: written atomically
# (temp + os.replace) before the first mutation and removed only after the
# backup dirs are gone. It records a phase — "active" (enforce the OLD
# bundle on recovery) or "commit" (the LIVE bundle is final; backups are
# disposable) — plus the old/new clip name sets, so recovery can reproduce
# the exact old state regardless of where a swap, an in-process rollback,
# or a previous recovery died. A bare presence bit was tried first and is
# provably insufficient: it cannot distinguish "rollback required" from
# "committed, cleanup pending", and a crash mid-rollback breaks any
# directory-shape heuristic because undo moves consume the backups.
SWAP_MARKER = RUNTIME_DIR / ".swap-in-progress"


def _write_marker(payload: dict) -> None:
    SWAP_MARKER.parent.mkdir(parents=True, exist_ok=True)
    tmp = SWAP_MARKER.with_name(SWAP_MARKER.name + ".tmp")
    tmp.write_text(json.dumps(payload))
    os.replace(tmp, SWAP_MARKER)


def _recover_stale_backup() -> None:
    """Finish an interrupted ``_atomic_swap`` from a previous run.

    ``demo/.data.bak`` existing means a previous swap didn't complete (crash,
    kill -9, power loss) — we always restore the OLD bundle from the backups
    rather than trying to guess whether the interrupted swap had actually
    finished: rerunning an analysis is cheap, a broken dashboard is not.
    Called at server startup and at the top of every ``_atomic_swap``, before
    either backup is touched.
    """
    bundle_dir = SWAP_MARKER.parent
    backup_data = bundle_dir / ".data.bak"
    backup_videos = bundle_dir / ".videos.bak"
    data_dir = bundle_dir / "data"
    videos_dir = bundle_dir / "videos"
    if not SWAP_MARKER.exists():
        # With no open transaction, any leftover backup dir is pre-marker
        # debris or external interference — backups are always removed
        # before the marker is. Restoring it would resurrect the previous
        # session's footage next to the committed bundle: discard.
        for stale in (backup_data, backup_videos):
            if stale.exists():
                print(f"discarding stale swap leftover {stale.name} (no open transaction)")
                shutil.rmtree(stale, ignore_errors=True)
        return

    try:
        state = json.loads(SWAP_MARKER.read_text())
    except (ValueError, OSError):
        state = {}

    if state.get("phase") == "commit":
        # The live bundle (new on a successful swap, old after a successful
        # in-process rollback) is final — only the cleanup was interrupted.
        # Restoring anything here would corrupt a complete bundle, so
        # just finish discarding.
        print("finishing a committed bundle swap — discarding backups")
        shutil.rmtree(backup_data, ignore_errors=True)
        shutil.rmtree(backup_videos, ignore_errors=True)
        SWAP_MARKER.unlink(missing_ok=True)
        return

    # Phase "active" (or an unreadable marker): enforce the OLD bundle
    # exactly, using the journaled clip sets — restore every old clip that
    # is still stashed (overwriting a half-installed new collision), and
    # remove every purely-new clip that made it into the live dir. This is
    # idempotent: the marker survives until the end, so a
    # recovery that itself dies simply re-runs.
    print("recovering from an interrupted bundle swap — restoring the previous bundle")
    videos_dir.mkdir(exist_ok=True)
    if backup_data.exists():
        if data_dir.exists():
            shutil.rmtree(data_dir, ignore_errors=True)
        shutil.move(str(backup_data), str(data_dir))
    old_clips = state.get("old")
    new_clips = state.get("new") or []
    if old_clips is None:
        # Unreadable journal: restore whatever the backup holds, delete
        # nothing (conservative — never risk deleting an old clip).
        old_clips = (sorted(p.name for p in backup_videos.iterdir() if p.is_file())
                     if backup_videos.exists() else [])
        new_clips = []
    for name in old_clips:
        src = backup_videos / name
        if src.exists():
            dest = videos_dir / name
            if dest.exists():
                dest.unlink()
            shutil.move(str(src), str(dest))
    for name in set(new_clips) - set(old_clips):
        (videos_dir / name).unlink(missing_ok=True)
    shutil.rmtree(backup_videos, ignore_errors=True)
    SWAP_MARKER.unlink(missing_ok=True)


def _atomic_swap(staging_dir: Path) -> None:
    """Swap a freshly-built ``staging_dir`` into the active bundle directory.

    The live bundle (runtime ``data`` and ``videos/lap*.mp4`` clips) is
    moved aside into throwaway backups, the staged replacements are moved
    into their place, and only then are the backups discarded. Every move
    here is a same-filesystem rename; the whole sequence — including the
    stash phase, not just the swap-in phase — is journaled as it happens, so
    an exception at any point rolls back everything done so far instead of
    leaving a half-migrated bundle. The backups are deleted only once
    the swap (or, on failure, the rollback) has fully succeeded; if the
    rollback itself fails partway, the backups are left in place for
    ``_recover_stale_backup`` to finish the job on the next attempt or server
    restart.

    Readers hitting GET during the brief window between the stash and the
    swap-in can see a momentarily-missing demo/data (or, without this fix, a
    partial one) — accepted PoC tolerance: open file descriptors
    survive a POSIX rename, so an in-flight read isn't corrupted, and the
    worst case for a fresh request is a single spurious 404 to retry. This
    is a distinct, narrow, un-crashed race from the persistent leftover-.bak
    interrupted-swap recovery scenario described above.
    """
    _recover_stale_backup()

    bundle_dir = SWAP_MARKER.parent
    bundle_dir.mkdir(parents=True, exist_ok=True)
    data_dir = bundle_dir / "data"
    videos_dir = bundle_dir / "videos"
    videos_dir.mkdir(exist_ok=True)
    staged_data = staging_dir / "data"
    staged_videos = staging_dir / "videos"

    backup_data = bundle_dir / ".data.bak"
    backup_videos = bundle_dir / ".videos.bak"

    # Open the transaction: journal the phase and the exact
    # old/new clip sets before the first mutation, so recovery can rebuild
    # the old state no matter where this function (or its rollback) dies.
    _write_marker({
        "phase": "active",
        "old": sorted(p.name for p in videos_dir.glob("lap*.mp4")),
        "new": sorted(p.name for p in staged_videos.glob("lap*.mp4")),
    })

    undo: list = []
    try:
        # Every undo is registered immediately after its own successful move
        # (never after a whole loop): a failure on move N must roll back
        # moves 1..N-1 individually, or the success-path backup deletion
        # below would destroy the only copy of the already-stashed files.
        if data_dir.exists():
            shutil.move(str(data_dir), str(backup_data))
            undo.append(lambda: shutil.move(str(backup_data), str(data_dir)))

        backup_videos.mkdir(exist_ok=True)
        for clip in sorted(videos_dir.glob("lap*.mp4")):
            shutil.move(str(clip), str(backup_videos / clip.name))
            undo.append(lambda n=clip.name: shutil.move(
                str(backup_videos / n), str(videos_dir / n)))

        shutil.move(str(staged_data), str(data_dir))
        undo.append(lambda: shutil.rmtree(data_dir, ignore_errors=True))

        for clip in sorted(staged_videos.glob("lap*.mp4")):
            shutil.move(str(clip), str(videos_dir / clip.name))
            undo.append(lambda n=clip.name: (videos_dir / n).unlink(missing_ok=True))
    except Exception:
        try:
            for step in reversed(undo):
                step()
        except Exception:
            # The restore itself failed partway through — leave the backups
            # AND the marker in place: the next
            # _recover_stale_backup() call restores the old bundle instead
            # of the failure leaving demo/data missing or broken.
            raise
        # Rollback succeeded: the previous bundle is fully back in place —
        # mark the transaction committed BEFORE discarding backups, so a
        # crash in this window is finished as cleanup, not re-rolled-back
        # against already-consumed backups.
        _write_marker({"phase": "commit"})
        shutil.rmtree(backup_data, ignore_errors=True)
        shutil.rmtree(backup_videos, ignore_errors=True)
        SWAP_MARKER.unlink(missing_ok=True)
        raise
    else:
        # New bundle fully installed: commit first, then discard — a crash
        # between these steps must NOT be treated as rollback-required
        # because that would create a mixed bundle.
        _write_marker({"phase": "commit"})
        shutil.rmtree(backup_data, ignore_errors=True)
        shutil.rmtree(backup_videos, ignore_errors=True)
        SWAP_MARKER.unlink(missing_ok=True)


def _finite_latlon(record: object) -> tuple[float, float] | None:
    """Return finite ``(lat, lon)`` floats from a coordinate-bearing dict, or None.

    Rejects a record whose ``latitude``/``longitude`` don't parse as floats
    (garbage string, missing key) AND one that parses but is non-finite
    (``"NaN"``, ``inf``) — the latter matters because ``NaN > 5.0`` is False,
    so an unguarded NaN distance would silently bypass the geofence instead
    of failing it.
    """
    if not isinstance(record, dict):
        return None
    try:
        lat = float(record.get("latitude"))
        lon = float(record.get("longitude"))
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(lat) and math.isfinite(lon)):
        return None
    return lat, lon


def _sonoma_geofence_reason(data: dict) -> str | None:
    """Return None if the session's start looks like Sonoma Raceway, else why not.

    The CSV import path already geofences implicitly (a CSV that never
    crosses the Sonoma start/finish gate produces zero laps and raises on
    its own); a TrackAttack JSON carries its own lap annotations, so a
    session recorded at some other track would otherwise sail straight
    through and get compared against the Sonoma reference regardless.

    Telemetry wins over ``lap_data.course`` metadata: the course
    fields are user/app-editable session metadata, not a measurement — stale
    or hand-edited Sonoma course info on a non-Sonoma recording would
    otherwise sail past a metadata-first check. When any fixes among the
    first ~10 parse to a complete, finite ``(lat, lon)`` pair (a garbage
    or NaN value in either axis drops that whole fix rather than combining a
    valid axis from one record with an invalid one from another), the
    per-axis median over those valid pairs is used, to resist a single
    cold-GPS-fix outlier at the very start of a recording; course metadata
    (itself validated the same way) is consulted only when zero fixes yield
    a valid pair.
    """
    from optvel.comparison import reference_origin
    from optvel.geometry import GeoPoint, project
    from optvel.optimizer import load_optimal

    locations = data.get("sensor_data", {}).get("location") or []
    valid_pairs = [pair for pair in (_finite_latlon(loc) for loc in locations[:10])
                   if pair is not None]

    start_coord = None
    if valid_pairs:
        lats = sorted(p[0] for p in valid_pairs)
        lons = sorted(p[1] for p in valid_pairs)
        start_coord = (lats[len(lats) // 2], lons[len(lons) // 2])
    else:
        # No fix in the first ~10 yielded a valid pair — fall back to the
        # session's own course metadata (also validated) rather than giving
        # up the check entirely.
        course = data.get("lap_data", {}).get("course") or {}
        meta = course.get("start_coordinate") or course.get("coordinate")
        start_coord = _finite_latlon(meta)

    if start_coord is None:
        return None  # no valid coordinate anywhere to check — let the rest of the pipeline judge

    optimal = load_optimal(REFERENCE / "sonoma_gp_reference_optimal.csv")
    origin = reference_origin(optimal)
    x, y = project(GeoPoint(start_coord[0], start_coord[1]), origin)
    dist_km = math.hypot(x, y) / 1000.0
    # Reject unless provably within range: a non-finite distance
    # (which shouldn't arise from already-finite inputs, but this is the
    # last line of defense) must fail closed, not silently pass a
    # `dist_km > 5.0` comparison that's False for NaN.
    if not (dist_km <= 5.0):
        return ("this session doesn't look like Sonoma Raceway (start "
                f"~{dist_km:.0f} km from the track) — only Sonoma is supported today")
    return None


def analyze_upload(session_path: Path, video_path: Path | None,
                   video_offset_s: float | None, speed_unit: str = "auto") -> dict:
    from optvel.demo import build_demo_from_data
    from optvel.optimizer import load_optimal
    from optvel.trackattack import (
        check_sensor_alignment,
        has_accelerometer_data,
        load_trackattack,
    )

    warnings: list[str] = []
    suffix = session_path.suffix.lower()
    if suffix not in {".csv", ".json"}:
        raise ValueError("session file must be a .csv or .json export")
    session_limit = MAX_SESSION_CSV_BYTES if suffix == ".csv" else MAX_SESSION_JSON_BYTES
    if session_path.stat().st_size > session_limit:
        raise ValueError(f"session file too large (max {session_limit // 1024**2} MiB)")
    if video_path is not None and video_path.stat().st_size > MAX_VIDEO_BYTES:
        raise ValueError(f"video file too large (max {MAX_VIDEO_BYTES // 1024**3} GiB)")
    if suffix == ".csv":
        from optvel.csvimport import load_csv_session
        optimal = load_optimal(REFERENCE / "sonoma_gp_reference_optimal.csv")
        data = load_csv_session(session_path, optimal, speed_unit)
        warnings.append(
            "CSV import: laps were detected from the GPS trace by the "
            "start/finish gate (no lap annotations in a CSV).")
    else:
        data = load_trackattack(session_path)
        if has_accelerometer_data(data):
            try:
                check_sensor_alignment(data, session_path.name)
            except ValueError as exc:
                raise ValueError(str(exc)) from exc
        geofence_reason = _sonoma_geofence_reason(data)
        if geofence_reason:
            raise ValueError(geofence_reason)

    # Video sync: an explicit offset wins; otherwise the JSON's own
    # video_data.events (the TrackAttack-recorded video case); otherwise
    # assume the video starts when the telemetry does.
    video_t0_ms = None
    if video_path is not None:
        locations = data.get("sensor_data", {}).get("location", [])
        session_t0 = float(locations[0]["time"]) if locations else 0.0
        if video_offset_s is not None:
            video_t0_ms = session_t0 - video_offset_s * 1000.0
        elif not data.get("video_data", {}).get("events"):
            video_t0_ms = session_t0
            warnings.append(
                "Video sync: assumed the video starts exactly when the "
                "telemetry does — use the sync-offset field if the overlay "
                "runs ahead of or behind the footage.")
        if shutil.which("ffmpeg") is None:
            warnings.append("ffmpeg was not found — skipping video clips; "
                            "laps will play in track-map mode.")
            video_path = None

    # Build the replacement bundle into a scratch directory first — never
    # touch the live demo/data or demo/videos until the build has fully
    # succeeded and validated. Recreate the staging dir fresh so a
    # previous failed/aborted attempt never leaks into this one.
    shutil.rmtree(STAGING, ignore_errors=True)
    STAGING.mkdir(parents=True)
    try:
        pipeline_notes: list[str] = []
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            build_demo_from_data(
                data, session_path,
                REFERENCE / "sonoma_gp_reference_optimal.csv",
                REFERENCE / "sonoma_gp_auto_zones.csv",
                REFERENCE / "sonoma_gp_auto_zones_labeled.csv",
                ROOT / "data" / "videos",
                STAGING,
                None, "medium", 50.0,
                video_path is not None, 720,
                # The bundled aspirational profile is the demo car's spec sheet —
                # meaningless for someone else's car, so uploads get reference-only.
                None,
                video_path=video_path,
                video_t0_ms=video_t0_ms,
                notes=pipeline_notes,
            )
        log = buf.getvalue()
        print(log, end="")
        warnings.extend(pipeline_notes)

        index_path = STAGING / "data" / "index.json"
        index = json.loads(index_path.read_text())
        if not index["laps"]:
            raise ValueError(
                "no valid laps came out of the analysis — the session may not "
                "contain complete Sonoma laps. Pipeline log:\n" + log)

        # Uploaded sessions are compared against a reference
        # calibrated from ONE specific car (the bundled demo's), not the
        # uploader's — mark the bundle as such before it ever goes live, so
        # the dashboard can show a persistent caveat instead of presenting
        # the same certainty as the bundled (car-matched) demo session. The
        # CLI-built bundled demo's index has no such key; its absence means
        # "calibrated demo" everywhere this is read.
        index["reference"] = "generic"
        index_path.write_text(json.dumps(index))

        # Only now, with a fully-built and validated bundle in hand, replace
        # the live one — and atomically enough that a failure here restores
        # the previous bundle rather than leaving a broken one live.
        _atomic_swap(STAGING)
    finally:
        shutil.rmtree(STAGING, ignore_errors=True)

    with_video = sum(1 for l in index["laps"] if l.get("video"))
    return {
        "ok": True,
        "session": index["session"],
        "laps": len(index["laps"]),
        "laps_with_video": with_video,
        "warnings": warnings,
    }


class RangeHTTPRequestHandler(http.server.SimpleHTTPRequestHandler):
    # Without an idle-connection timeout, a slow or stalled client
    # mid-upload holds _analyze_lock (or the connection) forever. Applied by
    # BaseHTTPRequestHandler.setup() via socket.settimeout(); a lapse raises
    # TimeoutError, handled explicitly in do_POST for a clean 408.
    timeout = 60

    def translate_path(self, path: str) -> str:
        """Serve generated uploads from the ignored runtime bundle.

        Until the first successful upload, normal ``demo/data`` and
        ``demo/videos`` assets remain the bundled public demo. Afterwards,
        only those two URL trees are overlaid from ``demo/.runtime``; source
        assets in the working tree are never replaced or staged by accident.
        """
        static_path = super().translate_path(path)
        request_path = urlsplit(path).path
        parts = [part for part in request_path.split("/") if part not in {"", "."}]
        if not parts or parts[0] not in {"data", "videos"} or ".." in parts:
            return static_path
        runtime_root = SWAP_MARKER.parent.resolve()
        candidate = (runtime_root.joinpath(*parts)).resolve()
        if candidate.is_relative_to(runtime_root) and (runtime_root / parts[0]).exists():
            return str(candidate)
        return static_path

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    @staticmethod
    def _host_only(header: str) -> str:
        header = header.strip()
        if header.startswith("["):  # IPv6 literal, e.g. "[::1]:8765"
            return header[1:header.find("]")].lower()
        if ":" in header:  # "host:port"
            return header.rsplit(":", 1)[0].lower()
        return header.lower()

    def _guard_reason(self) -> str | None:
        """Reason to reject this POST, or ``None`` if it's allowed.

        Skipped entirely when ``GUARD_ENABLED`` is False (an explicit
        non-loopback ``--host`` — the operator opted into LAN exposure).
        Otherwise checks both headers: Host names the request's
        destination and blocks blind same-host requests from other
        processes/tools; Origin (sent by browsers on cross-origin fetches,
        absent for curl/non-browser clients) names the *initiating* page and
        is what actually stops a malicious page's cross-origin POST, which
        the Host check alone cannot.
        """
        if not GUARD_ENABLED:
            return None
        host_header = self.headers.get("Host", "")
        if self._host_only(host_header) not in ALLOWED_HOSTS:
            return f"unexpected Host header {host_header!r}"
        origin_header = self.headers.get("Origin")
        if origin_header:
            origin_host = (urlsplit(origin_header).hostname or "").lower()
            if origin_host not in ALLOWED_HOSTS:
                return f"unexpected Origin header {origin_header!r}"
        return None

    def _drain_or_close(self, length: int) -> None:
        """Keep a rejected request's connection usable — or give up on it.

        A small body is drained so keep-alive stays in sync; a large one is
        not worth reading (a slow-drip body could occupy this thread for
        hours) — mark the connection to close after the response.
        Even the small drain is bounded by a 10 s wall-clock budget with
        read1-sized reads, so a sub-1 MB body trickled a byte at a time
        can't pin the thread either — over budget, just close.
        """
        if 0 < length <= MAX_DRAIN_BYTES:
            drain_deadline = time.monotonic() + 10.0
            read_some = getattr(self.rfile, "read1", self.rfile.read)
            remaining = length
            # Tighten the socket timeout for the drain: a fully
            # silent client would otherwise sit inside read1 until the 60 s
            # handler timeout, making the 10 s budget a fiction. Restored
            # afterwards — the response still has to be written.
            conn = getattr(self, "connection", None)
            prev_timeout = conn.gettimeout() if conn is not None else None
            if conn is not None:
                conn.settimeout(2.0)
            try:
                while remaining > 0:
                    if time.monotonic() > drain_deadline:
                        self.close_connection = True
                        return
                    chunk = read_some(min(64 * 1024, remaining))
                    if not chunk:
                        break
                    remaining -= len(chunk)
            except Exception:
                self.close_connection = True
            finally:
                if conn is not None:
                    conn.settimeout(prev_timeout)
        elif length > 0:
            self.close_connection = True

    def do_POST(self):
        if self.path.split("?")[0] != "/api/analyze":
            self._send_json(404, {"ok": False, "error": "unknown endpoint"})
            return
        acquired = False
        request_dir: Path | None = None
        length = 0
        try:
            # Content-Length is attacker-controlled; a non-numeric value
            # must surface as a clean 400, not an unhandled traceback.
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                raise ValueError("invalid Content-Length header") from None

            reason = self._guard_reason()
            if reason is not None:
                self._drain_or_close(length)
                raise _GuardRejected(reason)

            if length <= 0:
                raise ValueError("empty request body")
            if length > MAX_UPLOAD_BYTES:
                raise ValueError("upload too large — trim the session or video first")
            ctype = self.headers.get("Content-Type", "")
            m = re.search(r'boundary="?([^";]+)"?', ctype)
            if "multipart/form-data" not in ctype or not m:
                raise ValueError("expected a multipart/form-data upload")

            # Serialize the analyze-and-rebuild step: a concurrent
            # request is refused up front rather than racing the bundle
            # swap or piling up staged builds.
            acquired = _analyze_lock.acquire(blocking=False)
            if not acquired:
                self._drain_or_close(length)
                self._send_json(409, {
                    "ok": False,
                    "error": "an analysis is already running — retry when it finishes",
                })
                return

            UPLOADS.mkdir(exist_ok=True)
            request_dir = Path(tempfile.mkdtemp(dir=UPLOADS))
            fields, files = parse_multipart_to_disk(
                self.rfile, m.group(1).encode("latin-1"), length, request_dir,
                deadline=time.monotonic() + MAX_REQUEST_SECONDS)
            session_file = files.get("session")
            if session_file is None:
                raise ValueError("no session file in the upload — attach your "
                                 "TrackAttack export (.json or .csv)")
            offset_raw = (fields.get("video_offset") or "").strip()
            offset = float(offset_raw) if offset_raw else None
            speed_unit = (fields.get("speed_unit") or "auto").strip().lower()
            result = analyze_upload(session_file, files.get("video"), offset, speed_unit)
            self._send_json(200, result)
        except _GuardRejected as exc:
            self._send_json(403, {"ok": False, "error": f"refused: {exc}"})
        except TimeoutError:
            # Idle too long or over the total request deadline — respond
            # before BaseHTTPRequestHandler's own
            # TimeoutError catch silently drops the connection. The unread
            # body remainder makes the connection unusable for keep-alive.
            self.close_connection = True
            self._send_json(408, {
                "ok": False,
                "error": "request timed out — body idle or over the "
                         f"{MAX_REQUEST_SECONDS // 60}-minute deadline",
            })
        except (ValueError, KeyError) as exc:
            self._send_json(400, {"ok": False, "error": str(exc)})
        except Exception as exc:  # keep the server alive on pipeline bugs
            traceback.print_exc()
            self._send_json(500, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        finally:
            if acquired:
                _analyze_lock.release()
            # Uploaded originals are only needed for the duration of the
            # analysis; clips are already transcoded into the bundle.
            if request_dir is not None:
                shutil.rmtree(request_dir, ignore_errors=True)

    def end_headers(self):
        """Override to add no-cache headers for HTML/CSS/JS/JSON files."""
        # Get the path without query string
        path_without_query = self.path.split('?')[0]
        # Send no-cache for HTML, CSS, JS, JSON, and the root path. JSON is
        # included because demo/data/index.json (and the per-lap
        # data/lap*.json) are re-fetched by the same URL after an upload
        # rebuilds the bundle — without this a browser's heuristic freshness
        # caching can serve the stale pre-upload index.json (old lap count,
        # missing the "generic" reference marker/badge). .mp4 clips are
        # deliberately left cacheable — they're large and content-addressed
        # by lap number, and Range support already handles seeking.
        if (path_without_query.endswith('.html') or
            path_without_query.endswith('.css') or
            path_without_query.endswith('.js') or
            path_without_query.endswith('.json') or
            path_without_query == '/'):
            self.send_header('Cache-Control', 'no-cache')
        super().end_headers()

    def copyfile(self, source, outputfile):
        remaining = getattr(self, "_range_remaining", None)
        if remaining is None:
            return super().copyfile(source, outputfile)
        while remaining > 0:
            chunk = source.read(min(64 * 1024, remaining))
            if not chunk:
                break
            outputfile.write(chunk)
            remaining -= len(chunk)

    def send_head(self):
        self._range_remaining = None
        rng = self.headers.get("Range")
        if not rng:
            return super().send_head()
        m = re.match(r"bytes=(\d*)-(\d*)\s*$", rng)
        if not m or (not m.group(1) and not m.group(2)):
            return super().send_head()

        path = self.translate_path(self.path)
        try:
            f = open(path, "rb")
        except OSError:
            self.send_error(404, "File not found")
            return None
        try:
            size = os.fstat(f.fileno()).st_size
            if m.group(1):
                start = int(m.group(1))
                end = int(m.group(2)) if m.group(2) else size - 1
            else:  # suffix range: bytes=-N
                start = max(0, size - int(m.group(2)))
                end = size - 1
            end = min(end, size - 1)
            if start > end or start >= size:
                self.send_error(416, "Requested Range Not Satisfiable")
                f.close()
                return None
            self.send_response(206)
            self.send_header("Content-Type", self.guess_type(path))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Content-Length", str(end - start + 1))
            self.end_headers()
            f.seek(start)
            self._range_remaining = end - start + 1
            return f
        except Exception:
            f.close()
            raise


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Serve the demo dashboard and POST /api/analyze.")
    parser.add_argument("port", nargs="?", type=int, default=8765,
                        help="port to listen on (default: 8765)")
    parser.add_argument("--host", default=None,
                        help=f"bind address (default: {DEFAULT_HOST}, loopback "
                             "only — pass e.g. 0.0.0.0 to expose it on the LAN)")
    return parser.parse_args(argv)


def main() -> int:
    global GUARD_ENABLED
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    _recover_stale_backup()  # finish any swap an earlier run did not complete
    args = _parse_args(sys.argv[1:])
    host = args.host if args.host else DEFAULT_HOST
    if args.host and args.host.lower() not in _LOOPBACK_HOSTS:
        # A deliberate non-loopback bind means remote clients send
        # `Host: 192.168.x.x:port` (never the literal bind value as seen
        # from the server) and no Origin header at all — the guard could
        # never be satisfied, so it's disabled outright rather than
        # widened: the operator's choice of --host *is* the trust decision
        # for LAN exposure.
        GUARD_ENABLED = False
        print(f"warning: --host {args.host} disables the Host/Origin guard "
              "on POST /api/analyze (LAN exposure mode)")
    elif args.host:
        ALLOWED_HOSTS.add(args.host.lower())
    server = http.server.ThreadingHTTPServer((host, args.port), RangeHTTPRequestHandler)
    print(f"serving {os.getcwd()} with Range support at http://{host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
