"""Real-HTTP integration tests for demo/serve.py: analyze
happy path, failure leaves the previous bundle intact, concurrent-409,
Range requests, no-cache headers, unknown-endpoint 404, CSV-only upload
never invokes transcode, and keep-alive survives a rejected body.

Runs the real RangeHTTPRequestHandler on an ephemeral loopback port
against a temp fixture demo/ tree (DEMO_DIR/STAGING/SWAP_MARKER/UPLOADS
all repointed, and cwd chdir'd into it like main() does for static
serving) so nothing here touches the checked-in demo bundle. The
reference CSVs under data/reference/ are read directly (read-only, real
geofence/pipeline math) using the bundled session's own GPS trace as a
known-good Sonoma CSV — same round-trip pattern as test_csvimport.py.
"""

from __future__ import annotations

import csv
import http.client
import http.server
import importlib.util
import io
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location("poc_serve_http", ROOT / "demo" / "serve.py")
serve = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(serve)

SESSION_JSON = ROOT / "demo" / "session.json"


def _session_csv_bytes() -> bytes:
    """A Sonoma CSV built from the bundled session's own GPS trace —
    produces multiple valid laps under the real start/finish gate."""
    session = json.loads(SESSION_JSON.read_text())
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["Time", "Latitude", "Longitude", "Speed (m/s)"])
    for s in session["sensor_data"]["location"]:
        writer.writerow([s["time"], s["latitude"], s["longitude"], s.get("speed", "")])
    return buf.getvalue().encode()


def _tiny_unusable_csv_bytes() -> bytes:
    """Two GPS samples: not enough for the pipeline to produce a lap.
    Fails inside load_csv_session before any bundle mutation — a cheap,
    reliable failure case for the rollback-invariant test."""
    return (b"Time,Latitude,Longitude,Speed (m/s)\r\n"
            b"0,38.1615,-122.4547,10\r\n"
            b"1,38.1616,-122.4548,10\r\n")


def _multipart(fields: dict, files: dict) -> tuple[bytes, bytes]:
    """Build a multipart/form-data body. files: name -> (filename, content)."""
    boundary = b"----poctestboundary7f3a"
    parts = []
    for name, value in fields.items():
        parts.append(
            b"--" + boundary + b"\r\n"
            + f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode()
            + value.encode() + b"\r\n")
    for name, (filename, content) in files.items():
        parts.append(
            b"--" + boundary + b"\r\n"
            + f'Content-Disposition: form-data; name="{name}"; filename="{filename}"\r\n\r\n'.encode()
            + content + b"\r\n")
    parts.append(b"--" + boundary + b"--\r\n")
    return boundary, b"".join(parts)


class ServerFixture(unittest.TestCase):
    """A real RangeHTTPRequestHandler bound to an ephemeral loopback port,
    serving a temp fixture demo/ tree isolated from the checked-in repo.
    """

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        tmp = Path(self._tmp.name)
        self.demo = tmp / "demo"
        (self.demo / "data").mkdir(parents=True)
        self.b0_bytes = json.dumps(
            {"session": "B0", "reference_lap_time_s": 1.0,
             "aspirational_lap_time_s": None, "laps": []}).encode()
        (self.demo / "data" / "index.json").write_bytes(self.b0_bytes)
        (self.demo / "videos").mkdir()
        (tmp / "uploads").mkdir()

        self._orig_demo_dir = serve.DEMO_DIR
        self._orig_staging = serve.STAGING
        self._orig_marker = serve.SWAP_MARKER
        self._orig_uploads = serve.UPLOADS
        self._orig_guard = serve.GUARD_ENABLED
        self._orig_cwd = os.getcwd()
        serve.DEMO_DIR = self.demo
        serve.STAGING = self.demo / ".staging"
        serve.SWAP_MARKER = self.demo / ".swap-in-progress"
        serve.UPLOADS = tmp / "uploads"
        serve.GUARD_ENABLED = True
        # main() chdir's into demo/ before serving — static-file resolution
        # (translate_path) is cwd-relative, so match that here too.
        os.chdir(self.demo)

        self.server = http.server.ThreadingHTTPServer(
            ("127.0.0.1", 0), serve.RangeHTTPRequestHandler)
        self.port = self.server.server_address[1]
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=5)
        os.chdir(self._orig_cwd)
        serve.DEMO_DIR = self._orig_demo_dir
        serve.STAGING = self._orig_staging
        serve.SWAP_MARKER = self._orig_marker
        serve.UPLOADS = self._orig_uploads
        serve.GUARD_ENABLED = self._orig_guard
        self._tmp.cleanup()

    def _conn(self) -> http.client.HTTPConnection:
        return http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)

    def _post_analyze(self, fields=None, files=None, conn=None, path="/api/analyze"):
        boundary, body = _multipart(fields or {}, files or {})
        own_conn = conn is None
        c = conn or self._conn()
        headers = {
            "Content-Type": f"multipart/form-data; boundary={boundary.decode()}",
            "Content-Length": str(len(body)),
        }
        c.request("POST", path, body=body, headers=headers)
        resp = c.getresponse()
        data = resp.read()
        if own_conn:
            c.close()
        return resp, data


class TestAnalyzeHappyPath(ServerFixture):
    def test_happy_csv_analyze_end_to_end(self):
        resp, data = self._post_analyze(
            files={"session": ("session.csv", _session_csv_bytes())})
        self.assertEqual(resp.status, 200)
        payload = json.loads(data)
        self.assertTrue(payload["ok"])
        self.assertGreater(payload["laps"], 0)

        index_bytes = (self.demo / "data" / "index.json").read_bytes()
        index = json.loads(index_bytes)
        self.assertGreater(len(index["laps"]), 0)
        self.assertNotEqual(index_bytes, self.b0_bytes)
        self.assertFalse((self.demo / ".data.bak").exists())
        self.assertFalse((self.demo / ".videos.bak").exists())
        self.assertFalse((self.demo / ".swap-in-progress").exists())
        # CSV-only upload, no video attached: the swap still replaces the
        # whole videos/ dir with the (empty) staged one, so no clips.
        self.assertEqual(
            sorted(p.name for p in (self.demo / "videos").glob("lap*.mp4")), [])


class TestAnalyzeFailureLeavesBundleIntact(ServerFixture):
    def test_analyze_failure_leaves_previous_bundle_intact(self):
        resp, data = self._post_analyze(
            files={"session": ("tiny.csv", _tiny_unusable_csv_bytes())})
        self.assertEqual(resp.status, 400)
        payload = json.loads(data)
        self.assertFalse(payload["ok"])
        self.assertEqual((self.demo / "data" / "index.json").read_bytes(), self.b0_bytes)
        self.assertFalse((self.demo / ".data.bak").exists())
        self.assertFalse((self.demo / ".videos.bak").exists())
        self.assertFalse((self.demo / ".swap-in-progress").exists())


class TestConcurrentAnalyze(ServerFixture):
    def test_concurrent_second_post_returns_409(self):
        # Wrap the real analyze_upload so thread A holds the lock (which
        # do_POST acquires before this call) until we've confirmed thread
        # B was rejected — makes the race deterministic instead of hoping
        # a fast real analysis outlasts a second thread's request.
        release_a = threading.Event()
        entered_a = threading.Event()
        real_analyze_upload = serve.analyze_upload

        def slow_analyze_upload(*a, **kw):
            entered_a.set()
            release_a.wait(timeout=5)
            return real_analyze_upload(*a, **kw)

        results = {}

        def run_a():
            with mock.patch.object(serve, "analyze_upload", side_effect=slow_analyze_upload):
                resp, data = self._post_analyze(
                    files={"session": ("session.csv", _session_csv_bytes())})
                results["a"] = (resp.status, json.loads(data))

        thread_a = threading.Thread(target=run_a)
        thread_a.start()
        self.assertTrue(entered_a.wait(timeout=5), "thread A never entered analyze_upload")

        resp_b, data_b = self._post_analyze(
            files={"session": ("session.csv", _session_csv_bytes())})
        self.assertEqual(resp_b.status, 409)
        self.assertFalse(json.loads(data_b)["ok"])

        release_a.set()
        thread_a.join(timeout=10)
        self.assertEqual(results["a"][0], 200)
        self.assertTrue(results["a"][1]["ok"])

        index = json.loads((self.demo / "data" / "index.json").read_bytes())
        self.assertGreater(len(index["laps"]), 0)  # A's session landed, not B0
        self.assertFalse((self.demo / ".swap-in-progress").exists())


class TestRangeRequests(ServerFixture):
    def setUp(self):
        super().setUp()
        (self.demo / "videos" / "lap1.mp4").write_bytes(b"0123456789" * 8)

    def test_range_request_returns_206(self):
        conn = self._conn()
        conn.request("GET", "/data/index.json", headers={"Range": "bytes=5-9"})
        resp = conn.getresponse()
        body = resp.read()
        conn.close()
        self.assertEqual(resp.status, 206)
        total = len(self.b0_bytes)
        self.assertEqual(resp.getheader("Content-Range"), f"bytes 5-9/{total}")
        self.assertEqual(resp.getheader("Content-Length"), "5")
        self.assertEqual(body, self.b0_bytes[5:10])

    def test_plain_get_without_range_returns_full_bytes(self):
        conn = self._conn()
        conn.request("GET", "/data/index.json")
        resp = conn.getresponse()
        body = resp.read()
        conn.close()
        self.assertEqual(resp.status, 200)
        self.assertEqual(body, self.b0_bytes)


class TestRuntimeOverlay(ServerFixture):
    def test_generated_data_and_video_override_bundled_assets(self):
        runtime = self.demo / ".runtime"
        (runtime / "data").mkdir(parents=True)
        (runtime / "videos").mkdir()
        runtime_index = b'{"session":"UPLOADED"}'
        (runtime / "data" / "index.json").write_bytes(runtime_index)
        (runtime / "videos" / "lap1.mp4").write_bytes(b"runtime-video")
        marker = serve.SWAP_MARKER
        serve.SWAP_MARKER = runtime / ".swap-in-progress"
        try:
            conn = self._conn()
            conn.request("GET", "/data/index.json")
            response = conn.getresponse()
            self.assertEqual(response.read(), runtime_index)
            self.assertEqual(response.status, 200)
            conn.close()

            conn = self._conn()
            conn.request("GET", "/videos/lap1.mp4", headers={"Range": "bytes=0-6"})
            response = conn.getresponse()
            self.assertEqual(response.read(), b"runtime")
            self.assertEqual(response.status, 206)
            conn.close()
        finally:
            serve.SWAP_MARKER = marker

        # The checked-in-style fixture remains untouched behind the overlay.
        self.assertEqual((self.demo / "data" / "index.json").read_bytes(), self.b0_bytes)


class TestNoCacheOverHTTP(ServerFixture):
    def setUp(self):
        super().setUp()
        (self.demo / "videos" / "lap1.mp4").write_bytes(b"0123456789" * 8)

    def test_index_json_carries_no_cache(self):
        for method in ("GET", "HEAD"):
            conn = self._conn()
            conn.request(method, "/data/index.json")
            resp = conn.getresponse()
            resp.read()
            conn.close()
            self.assertEqual(resp.status, 200)
            self.assertEqual(resp.getheader("Cache-Control"), "no-cache", method)

    def test_mp4_clip_is_not_marked_no_cache(self):
        conn = self._conn()
        conn.request("GET", "/videos/lap1.mp4")
        resp = conn.getresponse()
        resp.read()
        conn.close()
        self.assertEqual(resp.status, 200)
        self.assertIsNone(resp.getheader("Cache-Control"))


class TestUnknownEndpoint(ServerFixture):
    def test_unknown_api_post_returns_404(self):
        resp, data = self._post_analyze(
            files={"session": ("x.csv", b"x")}, path="/api/unknown")
        self.assertEqual(resp.status, 404)
        self.assertEqual(json.loads(data), {"ok": False, "error": "unknown endpoint"})
        self.assertEqual((self.demo / "data" / "index.json").read_bytes(), self.b0_bytes)


class TestCsvOnlyNeverTranscodes(ServerFixture):
    def test_csv_only_upload_never_invokes_transcode(self):
        import optvel.demo as demo_mod

        def _boom(*a, **kw):
            raise AssertionError("subprocess.run should never be called for a CSV-only upload")

        with mock.patch.object(demo_mod.subprocess, "run", side_effect=_boom):
            resp, data = self._post_analyze(
                files={"session": ("session.csv", _session_csv_bytes())})
        self.assertEqual(resp.status, 200)
        self.assertTrue(json.loads(data)["ok"])
        self.assertEqual(
            sorted(p.name for p in (self.demo / "videos").glob("lap*.mp4")), [])


class TestKeepAliveAfterRejection(ServerFixture):
    def test_keepalive_survives_a_409_with_small_body(self):
        # Acquire the lock directly rather than via a real in-flight
        # request — same observable 409 path, deterministic instead of
        # racy, and this test's own point is the connection behavior
        # after the rejection, not the concurrency itself (that's
        # TestConcurrentAnalyze's job).
        serve._analyze_lock.acquire()
        try:
            conn = self._conn()
            resp1, data1 = self._post_analyze(
                files={"session": ("tiny.csv", _tiny_unusable_csv_bytes())}, conn=conn)
            self.assertEqual(resp1.status, 409)
            self.assertFalse(json.loads(data1)["ok"])

            conn.request("GET", "/data/index.json")
            resp2 = conn.getresponse()
            body2 = resp2.read()
            conn.close()
            self.assertEqual(resp2.status, 200)
            self.assertEqual(body2, self.b0_bytes)
        finally:
            serve._analyze_lock.release()


if __name__ == "__main__":
    unittest.main()
