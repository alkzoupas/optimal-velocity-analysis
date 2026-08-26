"""Fault-injection tests for demo/serve.py's bundle swap and multipart caps.

These exist because two review rounds showed the swap's failure paths are
where static review keeps being wrong: the tests fail a rename mid-sequence
and assert the live bundle survives byte-for-byte. Also covers interrupted-
swap recovery (including an orphaned .videos.bak), the part-header size cap
on both arrival patterns, and the wall-clock upload deadline.
"""

from __future__ import annotations

import copy
import importlib.util
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location("poc_serve", ROOT / "demo" / "serve.py")
serve = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(serve)


class SwapFixture(unittest.TestCase):
    """A fake demo/ tree: live bundle + staged replacement, in a temp dir."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        tmp = Path(self._tmp.name)
        self.demo = tmp / "demo"
        (self.demo / "data").mkdir(parents=True)
        (self.demo / "data" / "index.json").write_text("OLD-INDEX")
        (self.demo / "videos").mkdir()
        (self.demo / "videos" / "lap1.mp4").write_text("OLD-CLIP-1")
        (self.demo / "videos" / "lap2.mp4").write_text("OLD-CLIP-2")
        self.staging = tmp / "staging"
        (self.staging / "data").mkdir(parents=True)
        (self.staging / "data" / "index.json").write_text("NEW-INDEX")
        (self.staging / "videos").mkdir()
        (self.staging / "videos" / "lap8.mp4").write_text("NEW-CLIP-8")
        (self.staging / "videos" / "lap9.mp4").write_text("NEW-CLIP-9")
        self._orig_demo_dir = serve.DEMO_DIR
        self._orig_marker = serve.SWAP_MARKER
        serve.DEMO_DIR = self.demo
        # SWAP_MARKER is derived from DEMO_DIR at import time — repoint it
        # or the tests would write transaction markers into the real repo.
        serve.SWAP_MARKER = self.demo / ".swap-in-progress"
        self._orig_move = shutil.move

    def tearDown(self):
        serve.DEMO_DIR = self._orig_demo_dir
        serve.SWAP_MARKER = self._orig_marker
        shutil.move = self._orig_move
        self._tmp.cleanup()

    def fail_move_when(self, needle: str):
        """Make shutil.move raise once the destination path contains needle."""
        orig = self._orig_move

        def move(src, dst, *a, **kw):
            if needle in str(dst):
                raise OSError(f"injected failure moving to {dst}")
            return orig(src, dst, *a, **kw)

        shutil.move = move

    def assert_old_bundle_intact(self):
        self.assertEqual((self.demo / "data" / "index.json").read_text(), "OLD-INDEX")
        clips = sorted(p.name for p in (self.demo / "videos").glob("*.mp4"))
        self.assertEqual(clips, ["lap1.mp4", "lap2.mp4"])
        self.assertEqual((self.demo / "videos" / "lap1.mp4").read_text(), "OLD-CLIP-1")
        self.assertEqual((self.demo / "videos" / "lap2.mp4").read_text(), "OLD-CLIP-2")
        self.assertFalse((self.demo / ".data.bak").exists())
        self.assertFalse((self.demo / ".videos.bak").exists())
        self.assertFalse((self.demo / ".swap-in-progress").exists())


class TestAtomicSwapRollback(SwapFixture):
    def test_happy_swap_replaces_bundle(self):
        serve._atomic_swap(self.staging)
        self.assertEqual((self.demo / "data" / "index.json").read_text(), "NEW-INDEX")
        clips = sorted(p.name for p in (self.demo / "videos").glob("*.mp4"))
        self.assertEqual(clips, ["lap8.mp4", "lap9.mp4"])
        self.assertFalse((self.demo / ".data.bak").exists())
        self.assertFalse((self.demo / ".videos.bak").exists())

    def test_failure_mid_stash_restores_everything(self):
        # Clip 1 stashes fine, then stashing clip 2 fails; clip 1 must
        # come back and the backups must not eat it.
        self.fail_move_when(".videos.bak/lap2.mp4")
        with self.assertRaises(OSError):
            serve._atomic_swap(self.staging)
        self.assert_old_bundle_intact()

    def test_failure_mid_new_clip_restores_everything(self):
        # New clip lap8 lands, lap9 fails — lap8 must be removed and the
        # old bundle fully restored.
        self.fail_move_when("videos/lap9.mp4")
        with self.assertRaises(OSError):
            serve._atomic_swap(self.staging)
        self.assert_old_bundle_intact()

    def test_failure_moving_new_data_restores_everything(self):
        # fail only the staged-data -> demo/data move (a bare path needle
        # would also match the data-stash move to .data.bak)
        orig = self._orig_move

        def move(src, dst, *a, **kw):
            if str(dst) == str(self.demo / "data") and "staging" in str(src):
                raise OSError("injected failure on staged data move")
            return orig(src, dst, *a, **kw)

        shutil.move = move
        with self.assertRaises(OSError):
            serve._atomic_swap(self.staging)
        self.assert_old_bundle_intact()


class TestRecovery(SwapFixture):
    def _marker(self, phase="active", old=None, new=None):
        import json
        payload = {"phase": phase}
        if phase == "active":
            payload["old"] = old if old is not None else ["lap1.mp4", "lap2.mp4"]
            payload["new"] = new if new is not None else ["lap8.mp4", "lap9.mp4"]
        (self.demo / ".swap-in-progress").write_text(json.dumps(payload))

    def test_interrupted_swap_prefers_old_bundle(self):
        # Crash mid-install: data + one clip stashed, new data in place.
        self._marker()
        (self.demo / ".data.bak").mkdir()
        shutil.move(str(self.demo / "data" / "index.json"),
                    str(self.demo / ".data.bak" / "index.json"))
        (self.demo / "data" / "index.json").write_text("HALF-NEW")
        (self.demo / ".videos.bak").mkdir()
        shutil.move(str(self.demo / "videos" / "lap1.mp4"),
                    str(self.demo / ".videos.bak" / "lap1.mp4"))
        serve._recover_stale_backup()
        self.assertEqual((self.demo / "data" / "index.json").read_text(), "OLD-INDEX")
        self.assertEqual((self.demo / "videos" / "lap1.mp4").read_text(), "OLD-CLIP-1")
        self.assertFalse((self.demo / ".data.bak").exists())
        self.assertFalse((self.demo / ".videos.bak").exists())
        self.assertFalse((self.demo / ".swap-in-progress").exists())

    def test_active_crash_removes_noncolliding_new_clip(self):
        # All old clips are stashed and new lap8 is installed before
        # crash. Recovery must restore lap1/lap2 AND remove lap8 — old data
        # next to new-session footage is a privacy bug, not clutter.
        self._marker()
        (self.demo / ".data.bak").mkdir()
        shutil.move(str(self.demo / "data" / "index.json"),
                    str(self.demo / ".data.bak" / "index.json"))
        (self.demo / "data" / "index.json").write_text("HALF-NEW")
        (self.demo / ".videos.bak").mkdir()
        for n in ("lap1.mp4", "lap2.mp4"):
            shutil.move(str(self.demo / "videos" / n),
                        str(self.demo / ".videos.bak" / n))
        (self.demo / "videos" / "lap8.mp4").write_text("NEW-CLIP-8")
        serve._recover_stale_backup()
        self.assert_old_bundle_intact()
        self.assertFalse((self.demo / "videos" / "lap8.mp4").exists())

    def test_commit_phase_crash_keeps_new_bundle(self):
        # The swap is fully installed and .data.bak is already gone, but
        # crash before .videos.bak deletion. Recovery must NOT restore old
        # clips into the committed new bundle — just discard.
        self._marker(phase="commit")
        (self.demo / "data" / "index.json").write_text("NEW-INDEX")
        for n in ("lap1.mp4", "lap2.mp4"):
            (self.demo / "videos" / n).unlink()
        (self.demo / "videos" / "lap8.mp4").write_text("NEW-CLIP-8")
        (self.demo / ".videos.bak").mkdir()
        (self.demo / ".videos.bak" / "lap1.mp4").write_text("OLD-CLIP-1")
        serve._recover_stale_backup()
        self.assertEqual((self.demo / "data" / "index.json").read_text(), "NEW-INDEX")
        self.assertEqual((self.demo / "videos" / "lap8.mp4").read_text(), "NEW-CLIP-8")
        self.assertFalse((self.demo / "videos" / "lap1.mp4").exists())
        self.assertFalse((self.demo / ".videos.bak").exists())
        self.assertFalse((self.demo / ".swap-in-progress").exists())

    def test_open_transaction_old_clips_win_collisions(self):
        # Half-installed new clip colliding with a stashed old one: the old
        # bundle wins.
        self._marker(new=["lap1.mp4"])
        (self.demo / ".videos.bak").mkdir()
        shutil.move(str(self.demo / "videos" / "lap1.mp4"),
                    str(self.demo / ".videos.bak" / "lap1.mp4"))
        (self.demo / "videos" / "lap1.mp4").write_text("HALF-NEW-1")
        serve._recover_stale_backup()
        self.assertEqual((self.demo / "videos" / "lap1.mp4").read_text(), "OLD-CLIP-1")
        self.assertFalse((self.demo / ".swap-in-progress").exists())

    def test_stash_phase_crash_keeps_unstashed_old_clip(self):
        # Crash while stashing: lap1 stashed, lap2 still live, nothing new
        # installed yet. lap2 must survive; lap1 comes back.
        self._marker()
        (self.demo / ".videos.bak").mkdir()
        shutil.move(str(self.demo / "videos" / "lap1.mp4"),
                    str(self.demo / ".videos.bak" / "lap1.mp4"))
        serve._recover_stale_backup()
        self.assert_old_bundle_intact()

    def test_unreadable_marker_restores_conservatively(self):
        # Corrupt journal: restore whatever the backup holds, delete nothing.
        (self.demo / ".swap-in-progress").write_text("not json{")
        (self.demo / ".videos.bak").mkdir()
        shutil.move(str(self.demo / "videos" / "lap1.mp4"),
                    str(self.demo / ".videos.bak" / "lap1.mp4"))
        serve._recover_stale_backup()
        self.assert_old_bundle_intact()

    def test_orphaned_backup_without_marker_is_discarded(self):
        # No marker means the last swap committed. Leftover backup dirs
        # must be discarded, never restored.
        (self.demo / ".videos.bak").mkdir()
        (self.demo / ".videos.bak" / "lap1.mp4").write_text("STALE-OLD-1")
        (self.demo / ".videos.bak" / "lap7.mp4").write_text("STALE-OLD-7")
        serve._recover_stale_backup()
        self.assertEqual((self.demo / "videos" / "lap1.mp4").read_text(), "OLD-CLIP-1")
        self.assertFalse((self.demo / "videos" / "lap7.mp4").exists())
        self.assertFalse((self.demo / ".videos.bak").exists())

    def test_marker_without_backups_just_closes_transaction(self):
        self._marker(old=[], new=[])
        serve._recover_stale_backup()
        self.assertEqual((self.demo / "data" / "index.json").read_text(), "OLD-INDEX")
        self.assertFalse((self.demo / ".swap-in-progress").exists())

    def test_no_backups_is_a_no_op(self):
        serve._recover_stale_backup()
        self.assertEqual((self.demo / "data" / "index.json").read_text(), "OLD-INDEX")


def _multipart_body(header_filler: bytes = b"") -> tuple[bytes, bytes]:
    boundary = b"BOUNDARY123"
    head = b'Content-Disposition: form-data; name="note"'
    if header_filler:
        head += b"\r\nX-Filler: " + header_filler
    body = (b"--" + boundary + b"\r\n" + head + b"\r\n\r\n"
            + b"hello" + b"\r\n--" + boundary + b"--\r\n")
    return boundary, body


class TestMultipartCapsAndDeadline(unittest.TestCase):
    def _parse(self, boundary, body, **kw):
        with tempfile.TemporaryDirectory() as td:
            return serve.parse_multipart_to_disk(
                io.BytesIO(body), boundary, len(body), Path(td), **kw)

    def test_small_header_parses(self):
        boundary, body = _multipart_body()
        fields, files = self._parse(boundary, body)
        self.assertEqual(fields, {"note": "hello"})
        self.assertEqual(files, {})

    def test_header_cap_enforced_even_within_first_chunk(self):
        # A 20 KB header block that arrives complete inside the first
        # 256 KB read must still be rejected.
        boundary, body = _multipart_body(header_filler=b"A" * (20 * 1024))
        with self.assertRaises(ValueError) as ctx:
            self._parse(boundary, body)
        self.assertIn("headers too large", str(ctx.exception))

    def test_deadline_expiry_raises_timeout(self):
        boundary, body = _multipart_body()
        import time as _time
        with self.assertRaises(TimeoutError):
            self._parse(boundary, body, deadline=_time.monotonic() - 1.0)

    def test_slow_drip_body_hits_deadline_mid_read(self):
        # A client trickling one byte per simulated 10 seconds must trip the
        # deadline BETWEEN bytes — the parser must use read1-sized reads so
        # a single buffered read can't block through the whole body.
        import types

        boundary, body = _multipart_body()

        class Drip:
            """1 byte per read1; each byte advances the fake clock 10 s."""
            def __init__(self, data, clock):
                self.data, self.pos, self.clock = data, 0, clock
            def read1(self, n):
                if self.pos >= len(self.data):
                    return b""
                self.clock[0] += 10.0
                b = self.data[self.pos:self.pos + 1]
                self.pos += 1
                return b
            def read(self, n):  # must NOT be used when read1 exists
                raise AssertionError("parser used blocking read() on a drip stream")

        clock = [0.0]
        orig_time = serve.time
        serve.time = types.SimpleNamespace(monotonic=lambda: clock[0])
        try:
            with tempfile.TemporaryDirectory() as td:
                with self.assertRaises(TimeoutError):
                    serve.parse_multipart_to_disk(
                        Drip(body, clock), boundary, len(body), Path(td),
                        deadline=25.0)  # trips after ~3 dripped bytes
        finally:
            serve.time = orig_time
        self.assertLess(clock[0], len(body) * 10.0,
                        "deadline should fire long before the body finishes")


class TestDrainBudget(unittest.TestCase):
    def _fake_handler(self, rfile, timeouts):
        import types
        h = serve.RangeHTTPRequestHandler.__new__(serve.RangeHTTPRequestHandler)
        h.rfile = rfile
        h.close_connection = False
        h.connection = types.SimpleNamespace(
            gettimeout=lambda: 60.0, settimeout=lambda t: timeouts.append(t))
        return h

    def test_slow_drip_drain_gives_up_within_budget(self):
        # A client trickling bytes (never idle, never finished) must
        # exhaust the 10 s wall-clock budget, not drain half a megabyte.
        import types
        clock = [0.0]
        orig_time = serve.time
        serve.time = types.SimpleNamespace(monotonic=lambda: clock[0])

        class Drip:
            def read1(self, n):
                clock[0] += 3.0
                return b"A"
            read = read1

        timeouts: list = []
        h = self._fake_handler(Drip(), timeouts)
        try:
            h._drain_or_close(512 * 1024)
        finally:
            serve.time = orig_time
        self.assertTrue(h.close_connection)
        self.assertLessEqual(clock[0], 15.0,
                             "drain should stop ~10 s in, not per-byte forever")
        self.assertEqual(timeouts[0], 2.0)    # tightened for the drain
        self.assertEqual(timeouts[-1], 60.0)  # and restored afterwards

    def test_oversized_body_is_never_drained(self):
        reads: list = []

        class Recorder:
            def read1(self, n):
                reads.append(n)
                return b""
            read = read1

        h = self._fake_handler(Recorder(), [])
        h._drain_or_close(serve.MAX_DRAIN_BYTES + 1)
        self.assertTrue(h.close_connection)
        self.assertEqual(reads, [])


class TestNoCacheHeaders(unittest.TestCase):
    """JSON responses must get Cache-Control: no-cache like HTML/CSS/JS.

    Without this, a browser's heuristic freshness caching can serve a
    stale, pre-upload demo/data/index.json (old lap count, no "generic"
    reference marker) after analyze_upload rebuilds the bundle. Video clips
    (.mp4) are deliberately left cacheable.
    """

    def _fake_handler(self, path: str):
        h = serve.RangeHTTPRequestHandler.__new__(serve.RangeHTTPRequestHandler)
        h.path = path
        h.request_version = "HTTP/1.1"
        h.wfile = io.BytesIO()
        # Normally created lazily by send_response()/send_header(); the
        # no-cache-skipped (e.g. .mp4) path never calls send_header, so
        # end_headers()'s own use of it needs it pre-seeded here.
        h._headers_buffer = []
        return h

    def test_index_json_gets_no_cache(self):
        h = self._fake_handler("/data/index.json")
        h.end_headers()
        self.assertIn(b"Cache-Control: no-cache", h.wfile.getvalue())

    def test_lap_json_with_query_string_gets_no_cache(self):
        h = self._fake_handler("/data/lap1.json?v=3")
        h.end_headers()
        self.assertIn(b"Cache-Control: no-cache", h.wfile.getvalue())

    def test_mp4_clip_stays_cacheable(self):
        h = self._fake_handler("/videos/lap6.mp4")
        h.end_headers()
        self.assertNotIn(b"Cache-Control", h.wfile.getvalue())

    def test_html_css_js_and_root_still_get_no_cache(self):
        for path in ("/", "/index.html", "/style.css", "/app.js"):
            h = self._fake_handler(path)
            h.end_headers()
            self.assertIn(b"Cache-Control: no-cache", h.wfile.getvalue(), path)


class TestSonomaGeofence(unittest.TestCase):
    """A TrackAttack JSON session recorded far from Sonoma must be flagged.

    The CSV import path already geofences implicitly (a CSV whose GPS trace
    never crosses the Sonoma start/finish gate produces zero laps and raises
    on its own), but a TrackAttack JSON carries its own lap annotations and
    would otherwise sail straight through analyze_upload's JSON branch and
    get compared against the Sonoma reference regardless of where it was
    actually driven.
    """

    @classmethod
    def setUpClass(cls):
        cls.session = json.loads((ROOT / "demo" / "session.json").read_text())

    def test_unshifted_bundled_session_passes(self):
        self.assertIsNone(serve._sonoma_geofence_reason(self.session))

    def test_session_shifted_one_degree_latitude_is_rejected(self):
        # +1 degree latitude is ~111 km — comfortably past the 5 km gate.
        shifted = copy.deepcopy(self.session)
        course = shifted["lap_data"]["course"]
        for key in ("coordinate", "start_coordinate"):
            if course.get(key):
                course[key]["latitude"] += 1.0
        for loc in shifted["sensor_data"]["location"]:
            loc["latitude"] += 1.0
        reason = serve._sonoma_geofence_reason(shifted)
        self.assertIsNotNone(reason)
        self.assertIn("Sonoma", reason)
        self.assertIn("km", reason)

    def test_falls_back_to_location_median_when_course_missing(self):
        # No lap_data.course.start_coordinate/coordinate at all: the check
        # falls back to telemetry (the median of the first ~10 GPS fixes)
        # instead of skipping the geofence outright.
        data = {
            "lap_data": {"course": {}},
            "sensor_data": {"location": [
                {"latitude": self.session["sensor_data"]["location"][0]["latitude"] + 5.0,
                 "longitude": self.session["sensor_data"]["location"][0]["longitude"]},
            ]},
        }
        reason = serve._sonoma_geofence_reason(data)
        self.assertIsNotNone(reason)

    def test_no_coordinate_anywhere_does_not_raise(self):
        # Nothing to check against — the geofence must not itself crash;
        # the rest of the pipeline is left to judge the session.
        data = {"lap_data": {"course": {}}, "sensor_data": {"location": []}}
        self.assertIsNone(serve._sonoma_geofence_reason(data))

    def test_telemetry_wins_over_stale_sonoma_course_metadata(self):
        # Course metadata is session-level metadata (user/app-editable),
        # not a measurement. Stale or hand-edited Sonoma course info left on
        # a non-Sonoma recording must not let it through — the actual GPS
        # fixes decide.
        tampered = copy.deepcopy(self.session)
        for loc in tampered["sensor_data"]["location"][:10]:
            loc["latitude"] += 1.0
        # lap_data.course is untouched and still says Sonoma.
        reason = serve._sonoma_geofence_reason(tampered)
        self.assertIsNotNone(reason)
        self.assertIn("Sonoma", reason)

    def test_telemetry_wins_over_wrong_course_metadata_the_other_way(self):
        # Symmetric case: real Sonoma telemetry with bogus/foreign course
        # metadata must still pass — telemetry decides either direction.
        tampered = copy.deepcopy(self.session)
        course = tampered["lap_data"]["course"]
        for key in ("coordinate", "start_coordinate"):
            if course.get(key):
                course[key]["latitude"] += 1.0
        self.assertIsNone(serve._sonoma_geofence_reason(tampered))

    def test_single_outlier_fix_does_not_flip_the_median(self):
        # A single bad cold-GPS-fix at the very start of a Sonoma recording
        # must not trip the geofence — the median of the first ~10 fixes
        # resists exactly this.
        tampered = copy.deepcopy(self.session)
        tampered["sensor_data"]["location"][0]["latitude"] += 1.0
        self.assertIsNone(serve._sonoma_geofence_reason(tampered))

    # --- Input validation on the telemetry median ---

    def test_garbage_string_latitude_is_skipped_not_fatal(self):
        # A garbage (unparseable) latitude in one of the first ~10 fixes
        # used to raise inside float() — the whole fix must instead be
        # dropped, and a real Sonoma session with one bad reading still
        # passes using its remaining valid fixes.
        tampered = copy.deepcopy(self.session)
        tampered["sensor_data"]["location"][0]["latitude"] = "unknown"
        self.assertIsNone(serve._sonoma_geofence_reason(tampered))

    def test_all_nan_fixes_with_far_metadata_still_rejects(self):
        # A NaN latitude used to produce a NaN distance, and `NaN > 5.0` is
        # False — the old code would then return None (pass) for a session
        # that never actually proved it was near Sonoma. Every NaN fix must
        # be dropped, falling back to (validated) course metadata; when that
        # metadata is itself far away, the session must be rejected, not
        # silently pass.
        tampered = copy.deepcopy(self.session)
        for loc in tampered["sensor_data"]["location"][:10]:
            loc["latitude"] = float("nan")
        course = tampered["lap_data"]["course"]
        for key in ("coordinate", "start_coordinate"):
            if course.get(key):
                course[key]["latitude"] += 1.0
        reason = serve._sonoma_geofence_reason(tampered)
        self.assertIsNotNone(reason)
        self.assertIn("Sonoma", reason)

    def test_all_nan_fixes_and_no_metadata_returns_none_not_a_false_pass(self):
        # Same all-NaN-fixes case, but with no course metadata to fall back
        # on either: this implementation's documented behavior is "nothing
        # anywhere to check" (None) — the same honest "can't tell" verdict
        # as no fixes and no metadata at all — never a false affirmative
        # "this is Sonoma" claim.
        data = {
            "lap_data": {"course": {}},
            "sensor_data": {"location": [
                {"latitude": float("nan"), "longitude": float("nan")}
                for _ in range(10)
            ]},
        }
        self.assertIsNone(serve._sonoma_geofence_reason(data))

    def test_mixed_valid_and_invalid_fixes_uses_only_valid_pairs(self):
        # A record with a garbage/non-finite axis must be dropped as a whole
        # pair, not have its still-parseable axis mixed with a different
        # record's value into a synthetic coordinate.
        tampered = copy.deepcopy(self.session)
        locs = tampered["sensor_data"]["location"]
        # Poison half of the first 10 fixes in different ways; the other
        # half are real, valid Sonoma fixes and should carry the median.
        locs[0]["latitude"] = "garbage"
        locs[1]["longitude"] = float("nan")
        locs[2]["latitude"] = None
        self.assertIsNone(serve._sonoma_geofence_reason(tampered))


class TestMultipartHostileInputs(unittest.TestCase):
    """Hostile multipart bodies: duplicate names, filename
    traversal attempts, odd dispositions, truncation, lying
    Content-Length, LF-only endings, trailing garbage, zero-byte files.
    """

    B = b"BOUNDARY123"

    def setUp(self):
        self._dirs = []

    def tearDown(self):
        for t in self._dirs:
            t.cleanup()

    def _parse(self, body, content_length=None, stream=None):
        t = tempfile.TemporaryDirectory()
        self._dirs.append(t)
        dest = Path(t.name)
        s = stream if stream is not None else io.BytesIO(body)
        fields, files = serve.parse_multipart_to_disk(
            s, self.B,
            len(body) if content_length is None else content_length,
            dest)
        return fields, files, dest, s

    def test_duplicate_field_names_last_wins(self):
        head = b'Content-Disposition: form-data; name="note"'
        body = (b"--" + self.B + b"\r\n" + head + b"\r\n\r\n" + b"first"
                + b"\r\n--" + self.B + b"\r\n" + head + b"\r\n\r\n" + b"second"
                + b"\r\n--" + self.B + b"--\r\n")
        fields, files, _dest, _ = self._parse(body)
        self.assertEqual(fields, {"note": "second"})
        self.assertEqual(files, {})

    def test_session_part_limit_is_independent_of_video_limit(self):
        def body(name, filename, payload):
            head = (f'Content-Disposition: form-data; name="{name}"; '
                    f'filename="{filename}"').encode()
            return (b"--" + self.B + b"\r\n" + head + b"\r\n\r\n" + payload
                    + b"\r\n--" + self.B + b"--\r\n")

        with mock.patch.object(serve, "MAX_SESSION_CSV_BYTES", 8), \
             mock.patch.object(serve, "MAX_VIDEO_BYTES", 64):
            with self.assertRaisesRegex(ValueError, "session file too large"):
                self._parse(body("session", "laps.csv", b"x" * 9))
            _fields, files, _dest, _stream = self._parse(
                body("video", "lap.mp4", b"x" * 9))
            self.assertEqual(files["video"].read_bytes(), b"x" * 9)

    def test_duplicate_filenames_second_part_overwrites_first(self):
        # File parts open dest/<basename> with "wb", so a colliding client
        # filename truncates the first upload in place; both names map to
        # the SAME path.
        h1 = b'Content-Disposition: form-data; name="f1"; filename="a.bin"'
        h2 = b'Content-Disposition: form-data; name="f2"; filename="a.bin"'
        body = (b"--" + self.B + b"\r\n" + h1 + b"\r\n\r\n" + b"AAAA"
                + b"\r\n--" + self.B + b"\r\n" + h2 + b"\r\n\r\n" + b"BBBB"
                + b"\r\n--" + self.B + b"--\r\n")
        fields, files, dest, _ = self._parse(body)
        self.assertEqual(files, {"f1": dest / "a.bin", "f2": dest / "a.bin"})
        self.assertEqual((dest / "a.bin").read_bytes(), b"BBBB")
        self.assertEqual(len(list(dest.iterdir())), 1)  # one file, not two

    def test_dotdot_filename_lands_inside_dest(self):
        head = (b'Content-Disposition: form-data; name="f"; '
                b'filename="../../evil.bin"')
        body = (b"--" + self.B + b"\r\n" + head + b"\r\n\r\n" + b"EVIL"
                + b"\r\n--" + self.B + b"--\r\n")
        _fields, files, dest, _ = self._parse(body)
        self.assertEqual(files, {"f": dest / "evil.bin"})
        self.assertTrue((dest / "evil.bin").is_file())
        self.assertFalse((dest.parent / "evil.bin").exists())

    def test_absolute_filename_lands_inside_dest(self):
        head = (b'Content-Disposition: form-data; name="f"; '
                b'filename="/etc/passwd"')
        body = (b"--" + self.B + b"\r\n" + head + b"\r\n\r\n" + b"ROOT"
                + b"\r\n--" + self.B + b"--\r\n")
        _fields, files, dest, _ = self._parse(body)
        self.assertEqual(files, {"f": dest / "passwd"})
        self.assertTrue((dest / "passwd").is_file())

    def test_backslash_filename_lands_inside_dest_posix(self):
        # POSIX (CI = ubuntu/macos): backslash is an ordinary filename
        # character, so basename() keeps the whole string and only the
        # ".." -> "_" substitution applies.
        head = (b'Content-Disposition: form-data; name="f"; '
                b'filename="..\\win.bin"')
        body = (b"--" + self.B + b"\r\n" + head + b"\r\n\r\n" + b"WIN"
                + b"\r\n--" + self.B + b"--\r\n")
        _fields, files, dest, _ = self._parse(body)
        self.assertEqual(files, {"f": dest / "_\\win.bin"})
        self.assertTrue((dest / "_\\win.bin").is_file())
        self.assertFalse((dest / "win.bin").exists())

    def test_empty_filename_is_treated_as_text_field(self):
        # `if filename:` is falsy for "", so the part takes the text-field
        # branch: registered under its name, and no file is created.
        head = b'Content-Disposition: form-data; name="note"; filename=""'
        body = (b"--" + self.B + b"\r\n" + head + b"\r\n\r\n" + b"hello"
                + b"\r\n--" + self.B + b"--\r\n")
        fields, files, dest, _ = self._parse(body)
        self.assertEqual(fields, {"note": "hello"})
        self.assertEqual(files, {})
        self.assertEqual(list(dest.iterdir()), [])

    def test_filename_without_name_writes_unregistered_file(self):
        # The bytes ARE spooled to dest/<basename>, but `if name:` is false
        # so files == {} — an orphan file on disk. The caller rmtrees the
        # uploads dir, so it's harmless.
        head = b'Content-Disposition: form-data; filename="orphan.bin"'
        body = (b"--" + self.B + b"\r\n" + head + b"\r\n\r\n" + b"ORPHAN"
                + b"\r\n--" + self.B + b"--\r\n")
        fields, files, dest, _ = self._parse(body)
        self.assertEqual(fields, {})
        self.assertEqual(files, {})
        self.assertEqual((dest / "orphan.bin").read_bytes(), b"ORPHAN")

    def test_part_with_neither_param_is_skipped(self):
        head = b"Content-Disposition: form-data"
        body = (b"--" + self.B + b"\r\n" + head + b"\r\n\r\n" + b"????"
                + b"\r\n--" + self.B + b"--\r\n")
        fields, files, dest, _ = self._parse(body)
        self.assertEqual(fields, {})
        self.assertEqual(files, {})

    def test_missing_content_disposition_is_skipped(self):
        head = b"X-Whatever: 1"
        body = (b"--" + self.B + b"\r\n" + head + b"\r\n\r\n" + b"zzz"
                + b"\r\n--" + self.B + b"--\r\n")
        fields, files, _dest, _ = self._parse(body)
        self.assertEqual(fields, {})
        self.assertEqual(files, {})

    def test_quoted_name_with_semicolon_truncates_at_semicolon(self):
        # _disposition_params splits on ";" before honoring quotes, so
        # name="a;b" registers as "a" (the b" piece has no "=" and is
        # dropped). Pins the quirk as defined behavior.
        head = b'Content-Disposition: form-data; name="a;b"'
        body = (b"--" + self.B + b"\r\n" + head + b"\r\n\r\n" + b"v"
                + b"\r\n--" + self.B + b"--\r\n")
        fields, _files, _dest, _ = self._parse(body)
        self.assertEqual(fields, {"a": "v"})

    def test_unquoted_filename_and_unknown_params(self):
        head = (b'Content-Disposition: form-data; name="f"; '
                b'weird="x"; filename=raw.bin')
        body = (b"--" + self.B + b"\r\n" + head + b"\r\n\r\n" + b"RAW"
                + b"\r\n--" + self.B + b"--\r\n")
        _fields, files, dest, _ = self._parse(body)
        self.assertEqual(files, {"f": dest / "raw.bin"})
        self.assertEqual((dest / "raw.bin").read_bytes(), b"RAW")

    def test_truncated_file_part_raises_with_partial_bytes_on_disk(self):
        # EOF inside the file loop raises ValueError ("unterminated file
        # part"). Bytes beyond the retained boundary-length tail were
        # already spooled to disk; assert the range, not the exact count
        # (it depends on the boundary length). Caller cleans the dir.
        head = (b'Content-Disposition: form-data; name="f"; '
                b'filename="big.bin"')
        body = (b"--" + self.B + b"\r\n" + head + b"\r\n\r\n" + b"X" * 64)
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td)
            with self.assertRaises(ValueError) as ctx:
                serve.parse_multipart_to_disk(
                    io.BytesIO(body), self.B, len(body), dest)
            self.assertIn("unterminated file part", str(ctx.exception))
            leftover = dest / "big.bin"
            self.assertTrue(leftover.is_file())
            size = leftover.stat().st_size
            self.assertGreater(size, 0)  # partial bytes WERE spooled
            self.assertLess(size, 64)    # ...but not all (tail retained)

    def test_truncated_field_part_raises(self):
        head = b'Content-Disposition: form-data; name="note"'
        body = (b"--" + self.B + b"\r\n" + head + b"\r\n\r\n" + b"hel")
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError) as ctx:
                serve.parse_multipart_to_disk(
                    io.BytesIO(body), self.B, len(body), Path(td))
            self.assertIn("unterminated field part", str(ctx.exception))

    def test_content_length_shorter_than_stream_leaves_tail_unread(self):
        # fill() is budgeted by remaining = content_length; the trailing
        # stream bytes are never read.
        valid = (b"--" + self.B + b"\r\n"
                 + b'Content-Disposition: form-data; name="note"' + b"\r\n\r\n"
                 + b"hello" + b"\r\n--" + self.B + b"--\r\n")
        tail = b"GARBAGE" * 20
        fields, files, _dest, s = self._parse(
            valid, content_length=len(valid), stream=io.BytesIO(valid + tail))
        self.assertEqual(fields, {"note": "hello"})
        self.assertEqual(files, {})
        self.assertEqual(s.read(), tail)  # still unread after parsing

    def test_content_length_longer_than_body_still_parses(self):
        # The parser terminates at the closing boundary and never verifies
        # it consumed exactly `content_length` bytes, so a COMPLETE body
        # with a too-long Content-Length parses fine (a real (minor) parser
        # quirk, not asserted as a bug here — just pinned as current
        # behavior).
        body = (b"--" + self.B + b"\r\n"
                + b'Content-Disposition: form-data; name="note"' + b"\r\n\r\n"
                + b"hello" + b"\r\n--" + self.B + b"--\r\n")
        fields, _files, _dest, _ = self._parse(body, content_length=len(body) + 50)
        self.assertEqual(fields, {"note": "hello"})

    def test_lf_only_line_endings_raise(self):
        # The header terminator is b"\r\n\r\n", which an LF-only body never
        # contains, so it dies with ValueError ("unterminated part
        # headers").
        body = (b"--" + self.B + b"\n"
                + b'Content-Disposition: form-data; name="note"\n'
                + b"\n" + b"hello\n" + b"--" + self.B + b"--\n")
        with self.assertRaises(ValueError):
            self._parse(body)

    def test_data_after_closing_boundary_is_ignored(self):
        # The main loop breaks on b"--" right after the final boundary;
        # bytes after "--BOUNDARY--" are never examined.
        body = (b"--" + self.B + b"\r\n"
                + b'Content-Disposition: form-data; name="note"' + b"\r\n\r\n"
                + b"hello" + b"\r\n--" + self.B + b"--\r\n"
                + b"TRAILING-GARBAGE")
        fields, files, _dest, _ = self._parse(body)
        self.assertEqual(fields, {"note": "hello"})
        self.assertEqual(files, {})

    def test_zero_byte_file_part(self):
        head = (b'Content-Disposition: form-data; name="f"; '
                b'filename="empty.bin"')
        body = (b"--" + self.B + b"\r\n" + head + b"\r\n\r\n"
                + b"\r\n--" + self.B + b"--\r\n")
        _fields, files, dest, _ = self._parse(body)
        self.assertEqual(files, {"f": dest / "empty.bin"})
        self.assertTrue((dest / "empty.bin").is_file())
        self.assertEqual((dest / "empty.bin").stat().st_size, 0)


class TestRuntimeBundleIsolation(unittest.TestCase):
    def test_swap_writes_ignored_runtime_without_touching_bundled_demo(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            demo = root / "demo"
            runtime = demo / ".runtime"
            staging = runtime / ".staging"
            (demo / "data").mkdir(parents=True)
            (demo / "videos").mkdir()
            (demo / "data" / "index.json").write_text("BUNDLED")
            (staging / "data").mkdir(parents=True)
            (staging / "videos").mkdir()
            (staging / "data" / "index.json").write_text("UPLOADED")
            old_marker = serve.SWAP_MARKER
            try:
                serve.SWAP_MARKER = runtime / ".swap-in-progress"
                serve._atomic_swap(staging)
            finally:
                serve.SWAP_MARKER = old_marker
            self.assertEqual((demo / "data" / "index.json").read_text(), "BUNDLED")
            self.assertEqual((runtime / "data" / "index.json").read_text(), "UPLOADED")


if __name__ == "__main__":
    unittest.main()
