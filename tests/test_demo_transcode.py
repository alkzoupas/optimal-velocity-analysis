"""Tests for portable encoder detection in optvel/demo.py.

_transcode_clip used to hard-code ``-hwaccel videotoolbox`` +
``-c:v h264_videotoolbox`` (macOS-only): on any ffmpeg build without that
encoder every clip silently failed to transcode. These tests mock
``subprocess.run`` so they run on any platform regardless of what ffmpeg
(if any) is actually installed.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from optvel import demo  # noqa: E402


def _completed(returncode: int = 0, stdout: str = "", stderr: str = "") -> SimpleNamespace:
    return SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)


class TestEncoderProbe(unittest.TestCase):
    def setUp(self):
        # The probe result is cached per-process (module-level global) —
        # reset it before every test so each starts unprobed.
        demo._ENCODER_CACHE = None

    def tearDown(self):
        demo._ENCODER_CACHE = None

    def test_prefers_videotoolbox_when_available(self):
        encoders_listing = " V..... h264_videotoolbox   VideoToolbox H.264 Encoder\n" \
                            " V..... libx264            libx264 H.264\n"
        with mock.patch.object(demo.subprocess, "run",
                                return_value=_completed(stdout=encoders_listing)) as run:
            self.assertEqual(demo._probe_video_encoder(), "videotoolbox")
            run.assert_called_once()
            # Cached: a second call must not probe again.
            self.assertEqual(demo._probe_video_encoder(), "videotoolbox")
            run.assert_called_once()

    def test_falls_back_to_libx264_without_videotoolbox(self):
        encoders_listing = " V..... libx264            libx264 H.264\n"
        with mock.patch.object(demo.subprocess, "run",
                                return_value=_completed(stdout=encoders_listing)):
            self.assertEqual(demo._probe_video_encoder(), "libx264")

    def test_reports_none_when_neither_encoder_present(self):
        with mock.patch.object(demo.subprocess, "run",
                                return_value=_completed(stdout=" V..... mpeg4\n")):
            self.assertEqual(demo._probe_video_encoder(), "none")

    def test_missing_ffmpeg_reports_none(self):
        with mock.patch.object(demo.subprocess, "run", side_effect=FileNotFoundError()):
            self.assertEqual(demo._probe_video_encoder(), "none")


class TestTranscodeClip(unittest.TestCase):
    def setUp(self):
        demo._ENCODER_CACHE = None

    def tearDown(self):
        demo._ENCODER_CACHE = None

    def _run_with_encoder(self, encoders_listing: str, transcode_result: SimpleNamespace):
        """Mock subprocess.run: first call probes, second call transcodes."""
        calls: list[list[str]] = []

        def fake_run(cmd, **kwargs):
            calls.append(cmd)
            if "-encoders" in cmd:
                return _completed(stdout=encoders_listing)
            return transcode_result

        return calls, fake_run

    def test_videotoolbox_command_shape(self):
        calls, fake_run = self._run_with_encoder(
            " V..... h264_videotoolbox\n", _completed(returncode=0))
        with mock.patch.object(demo.subprocess, "run", side_effect=fake_run):
            ok = demo._transcode_clip(Path("src.mov"), Path("dst.mp4"), 1.0, 2.0, 720)
        self.assertTrue(ok)
        transcode_cmd = calls[-1]
        self.assertIn("-hwaccel", transcode_cmd)
        self.assertIn("videotoolbox", transcode_cmd)
        self.assertIn("h264_videotoolbox", transcode_cmd)
        self.assertNotIn("libx264", transcode_cmd)

    def test_libx264_fallback_command_shape_and_no_hwaccel(self):
        calls, fake_run = self._run_with_encoder(
            " V..... libx264\n", _completed(returncode=0))
        with mock.patch.object(demo.subprocess, "run", side_effect=fake_run):
            ok = demo._transcode_clip(Path("src.mov"), Path("dst.mp4"), 1.0, 2.0, 720)
        self.assertTrue(ok)
        transcode_cmd = calls[-1]
        self.assertNotIn("-hwaccel", transcode_cmd)
        self.assertIn("libx264", transcode_cmd)
        self.assertIn("-crf", transcode_cmd)
        self.assertNotIn("h264_videotoolbox", transcode_cmd)

    def test_no_encoder_fails_without_attempting_ffmpeg_and_notes_the_reason(self):
        with mock.patch.object(demo.subprocess, "run",
                                return_value=_completed(stdout=" V..... mpeg4\n")) as run:
            notes: list[str] = []
            ok = demo._transcode_clip(Path("src.mov"), Path("dst.mp4"), 1.0, 2.0, 720, notes)
        self.assertFalse(ok)
        # Only the probe ran — no doomed transcode subprocess attempt.
        self.assertEqual(run.call_count, 1)
        self.assertEqual(len(notes), 1)
        self.assertIn("encoder", notes[0])

    def test_transcode_failure_is_noted_once_per_message(self):
        calls, fake_run = self._run_with_encoder(
            " V..... libx264\n", _completed(returncode=1, stderr="boom\nlast line"))
        with mock.patch.object(demo.subprocess, "run", side_effect=fake_run):
            notes: list[str] = []
            ok = demo._transcode_clip(Path("src.mov"), Path("dst.mp4"), 1.0, 2.0, 720, notes)
            ok2 = demo._transcode_clip(Path("src.mov"), Path("dst2.mp4"), 1.0, 2.0, 720, notes)
        self.assertFalse(ok)
        self.assertFalse(ok2)
        self.assertIn("dst.mp4", notes[0])
        self.assertIn("dst2.mp4", notes[1])
        self.assertEqual(len(notes), 2)  # distinct messages both kept, no dedup loss

    def test_notes_param_optional_backward_compatible(self):
        # CLI callers (build_demo/export_corner_clips) don't pass notes.
        calls, fake_run = self._run_with_encoder(
            " V..... libx264\n", _completed(returncode=0))
        with mock.patch.object(demo.subprocess, "run", side_effect=fake_run):
            ok = demo._transcode_clip(Path("src.mov"), Path("dst.mp4"), 1.0, 2.0, 720)
        self.assertTrue(ok)

    def test_partial_output_is_deleted_on_ffmpeg_failure(self):
        # A failed ffmpeg run can still write a partial/corrupt output
        # file before erroring out. The caller's lap-index logic
        # (`clip_ok or clip_path.exists()`) would otherwise count that
        # leftover as a valid clip for the lap.
        with tempfile.TemporaryDirectory() as td:
            dst = Path(td) / "lap5.mp4"

            def fake_run(cmd, **kwargs):
                if "-encoders" in cmd:
                    return _completed(stdout=" V..... libx264\n")
                # Simulate ffmpeg writing a partial file before failing.
                dst.write_bytes(b"not a real mp4")
                return _completed(returncode=1, stderr="corrupt input\nfatal error")

            with mock.patch.object(demo.subprocess, "run", side_effect=fake_run):
                notes: list[str] = []
                ok = demo._transcode_clip(Path("src.mov"), dst, 1.0, 2.0, 720, notes)
            self.assertFalse(ok)
            self.assertFalse(dst.exists(), "partial output must be removed on failure")
            self.assertEqual(len(notes), 1)

    def test_no_encoder_case_never_touches_a_preexisting_clip(self):
        # The "no usable encoder" early-return path never starts
        # ffmpeg, so nothing new can exist at dst — a pre-existing file there
        # (e.g. the bundled demo's lap6.mp4, when a user without a working
        # encoder re-analyzes their own session) must SURVIVE untouched, not
        # get deleted as if it were a partial/corrupt output.
        with tempfile.TemporaryDirectory() as td:
            dst = Path(td) / "lap5.mp4"
            dst.write_bytes(b"a real pre-existing clip")
            with mock.patch.object(demo.subprocess, "run",
                                    return_value=_completed(stdout=" V..... mpeg4\n")):
                ok = demo._transcode_clip(Path("src.mov"), dst, 1.0, 2.0, 720)
            self.assertFalse(ok)
            self.assertTrue(dst.exists(), "no-encoder path must not delete a pre-existing clip")
            self.assertEqual(dst.read_bytes(), b"a real pre-existing clip")

    def test_ffmpeg_missing_never_touches_a_preexisting_clip(self):
        # Same reasoning for the FileNotFoundError (ffmpeg binary
        # itself missing) path — ffmpeg never ran, so a pre-existing dst
        # must survive rather than being deleted.
        with tempfile.TemporaryDirectory() as td:
            dst = Path(td) / "lap5.mp4"
            dst.write_bytes(b"a real pre-existing clip")

            def fake_run(cmd, **kwargs):
                if "-encoders" in cmd:
                    return _completed(stdout=" V..... libx264\n")
                raise FileNotFoundError("ffmpeg not on PATH")

            with mock.patch.object(demo.subprocess, "run", side_effect=fake_run):
                ok = demo._transcode_clip(Path("src.mov"), dst, 1.0, 2.0, 720)
            self.assertFalse(ok)
            self.assertTrue(dst.exists(), "ffmpeg-missing path must not delete a pre-existing clip")
            self.assertEqual(dst.read_bytes(), b"a real pre-existing clip")

    def test_successful_clip_is_left_in_place(self):
        # The cleanup must be failure-only — a real successful clip (or a
        # pre-existing one the CLI-bundled demo references) is never touched.
        with tempfile.TemporaryDirectory() as td:
            dst = Path(td) / "lap5.mp4"

            def fake_run(cmd, **kwargs):
                if "-encoders" in cmd:
                    return _completed(stdout=" V..... libx264\n")
                dst.write_bytes(b"a real clip")
                return _completed(returncode=0)

            with mock.patch.object(demo.subprocess, "run", side_effect=fake_run):
                ok = demo._transcode_clip(Path("src.mov"), dst, 1.0, 2.0, 720)
            self.assertTrue(ok)
            self.assertTrue(dst.exists())


if __name__ == "__main__":
    unittest.main()
