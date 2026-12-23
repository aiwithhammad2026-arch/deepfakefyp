"""Core backend tests: config sanitization, security helpers, database, PDF reports, video, metrics.

Run from the project root:
    .venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from backend import database
from backend.config import (
    DATA_DIR,
    MODELS_DIR,
    PROJECT_ROOT,
    Settings,
    display_path,
    get_settings,
    sanitize_error,
)
from backend.database import (
    clear_all_detections,
    count_detections,
    delete_detection,
    get_detection,
    get_stats,
    init_db,
    insert_detection,
    list_detections,
    update_explanation,
)
from backend.reports import delete_all_reports, generate_pdf_report
from backend.security import (
    LOGIN_LIMITER,
    RateLimiter,
    is_auth_configured,
    verify_app_password,
)


class _TempDBSettingsMixin:
    """Point backend.database at a throw-away SQLite file."""

    def setUp(self) -> None:  # noqa: D401
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        self.db_path = self.tmp_path / "test.db"
        self.settings = Settings(
            gemini_api_key=None,
            app_password=None,
            gemini_model="test-model",
            model_path=self.tmp_path / "best_model.pth",
            db_path=self.db_path,
            reports_dir=self.tmp_path / "reports",
        )
        self._patch = mock.patch.object(database, "get_settings", return_value=self.settings)
        self._patch.start()

    def tearDown(self) -> None:
        self._patch.stop()
        self._tmp.cleanup()


class ConfigAndSanitizeTests(unittest.TestCase):
    def test_display_path_inside_project_is_relative(self) -> None:
        shown = display_path(PROJECT_ROOT / "models" / "best_model.pth")
        self.assertEqual(shown, "models/best_model.pth")
        self.assertNotIn(":", shown)

    def test_display_path_outside_project_hides_host_dirs(self) -> None:
        shown = display_path(Path.home() / "secret-folder" / "file.pth")
        self.assertEqual(shown, "file.pth")
        self.assertNotIn("secret-folder", shown)

    def test_sanitize_error_strips_project_and_home_and_temp(self) -> None:
        temp = Path(tempfile.gettempdir())
        exc = RuntimeError(f"cannot open {PROJECT_ROOT / 'models' / 'x.pth'} or {temp / 'tmp1.avi'}")
        text = sanitize_error(exc)
        self.assertIn("RuntimeError", text)
        self.assertNotIn(str(PROJECT_ROOT), text)
        self.assertNotIn(str(Path.home()), text)
        self.assertNotIn(str(temp), text)
        self.assertIn("models", text)
        self.assertIn("x.pth", text)
        self.assertIn("tmp1.avi", text)
        self.assertIn("<temp>", text)

    def test_sanitize_error_string_and_truncation_and_newlines(self) -> None:
        self.assertEqual(sanitize_error("plain text"), "plain text")
        long_text = sanitize_error("x\n" * 1000, limit=60)
        self.assertLessEqual(len(long_text), 80)
        self.assertNotIn("\n", long_text)
        self.assertTrue(long_text.endswith("(truncated)"))

    def test_settings_exposes_no_secret_in_repr(self) -> None:
        s = Settings(
            gemini_api_key="super-secret-key",
            app_password="super-secret-pass",
            gemini_model="m",
            model_path=PROJECT_ROOT / "models" / "best_model.pth",
            db_path=DATA_DIR / "detections.db",
            reports_dir=DATA_DIR / "reports",
        )
        self.assertNotIn("super-secret-key", repr(s))
        self.assertNotIn("super-secret-pass", repr(s))
        self.assertTrue(s.gemini_configured)
        self.assertTrue(s.auth_configured)

    def test_runtime_limits_are_consistent(self) -> None:
        from backend.config import MAX_IMAGE_MB, MAX_VIDEO_MB
        from backend.video import DEFAULT_MAX_VIDEO_MB

        self.assertEqual(DEFAULT_MAX_VIDEO_MB, MAX_VIDEO_MB)
        self.assertEqual(MAX_VIDEO_MB, 25)
        config_toml = (PROJECT_ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
        # Streamlit has a single upload cap: it must equal the larger (video) limit.
        self.assertIn(f"maxUploadSize = {MAX_VIDEO_MB}", config_toml)
        self.assertGreaterEqual(MAX_VIDEO_MB, MAX_IMAGE_MB)


class SecurityTests(unittest.TestCase):
    def test_rate_limiter_sliding_window(self) -> None:
        limiter = RateLimiter(max_calls=2, window_seconds=10.0)
        self.assertTrue(limiter.allow("k", now=0.0))
        self.assertTrue(limiter.allow("k", now=1.0))
        self.assertFalse(limiter.allow("k", now=2.0))
        self.assertTrue(limiter.allow("other", now=2.0))
        self.assertTrue(limiter.allow("k", now=10.5))
        limiter.reset()
        self.assertTrue(limiter.allow("k", now=11.0))

    def test_rate_limiter_rejects_bad_config(self) -> None:
        with self.assertRaises(ValueError):
            RateLimiter(0, 10)
        with self.assertRaises(ValueError):
            RateLimiter(1, 0)

    def test_password_gate(self) -> None:
        with mock.patch.dict(os.environ, {"APP_PASSWORD": ""}, clear=False):
            self.assertFalse(is_auth_configured())
            self.assertTrue(verify_app_password("anything"))
        with mock.patch.dict(os.environ, {"APP_PASSWORD": "s3cret-pass"}, clear=False):
            self.assertTrue(is_auth_configured())
            self.assertTrue(verify_app_password("s3cret-pass"))
            self.assertFalse(verify_app_password("wrong"))
            self.assertFalse(verify_app_password(""))
            self.assertFalse(verify_app_password("s3cret-pass "))

    def test_gemini_configured_flag_never_returns_key(self) -> None:
        from backend.gemini_service import get_gemini_status

        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "AIza-fake-key-value"}, clear=False):
            status = get_gemini_status()
            self.assertTrue(status["configured"])
            self.assertNotIn("AIza-fake-key-value", json.dumps(status))
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False):
            self.assertFalse(get_gemini_status()["configured"])

    def test_login_limiter_is_shared_instance(self) -> None:
        self.assertEqual(LOGIN_LIMITER.max_calls, 5)


class DatabaseTests(_TempDBSettingsMixin, unittest.TestCase):
    def _record(self, **overrides):
        rec = {
            "media_type": "image",
            "filename": r"..\..\Users\someone\Pictures\face.jpg".replace("\\", "/"),
            "label": "Fake",
            "confidence": 91.5,
            "score_fake": 0.915,
            "model_name": "EfficientNetB0",
            "message": "note",
            "meta": {"face_detected": True},
        }
        rec.update(overrides)
        return rec

    def test_insert_sanitizes_filename_to_basename(self) -> None:
        rec_id = insert_detection(self._record())
        row = get_detection(rec_id)
        self.assertEqual(row["filename"], "face.jpg")
        self.assertEqual(row["meta"], {"face_detected": True})
        # Windows-style separators are also reduced to the base name.
        rec_id2 = insert_detection(self._record(filename=r"C:\Users\x\Pictures\other.png"))
        self.assertEqual(get_detection(rec_id2)["filename"], "other.png")
        # Empty filename falls back to "unknown".
        rec_id3 = insert_detection(self._record(filename=""))
        self.assertEqual(get_detection(rec_id3)["filename"], "unknown")

    def test_insert_handles_non_dict_and_non_serialisable_meta(self) -> None:
        rec_id = insert_detection(self._record(meta=["not", "a", "dict"]))
        self.assertIsInstance(get_detection(rec_id)["meta"], dict)
        rec_id2 = insert_detection(self._record(meta={"obj": object()}))
        self.assertIsInstance(get_detection(rec_id2)["meta"], dict)

    def test_crud_flow(self) -> None:
        self.assertEqual(get_stats()["total"], 0)
        empty = get_stats()
        self.assertIsNone(empty["avg_confidence"])
        self.assertIsNone(empty["last_analysis_at"])

        r1 = insert_detection(self._record(filename="a.jpg", label="Real", confidence=80.0))
        r2 = insert_detection(self._record(filename="b.mp4", media_type="video", label="Fake", confidence=90.0))
        self.assertEqual(count_detections(), 2)
        self.assertEqual(len(list_detections()), 2)

        self.assertTrue(update_explanation(r1, "explained"))
        self.assertEqual(get_detection(r1)["explanation"], "explained")
        self.assertFalse(update_explanation(9999, "nope"))

        stats = get_stats()
        self.assertEqual(stats["total"], 2)
        self.assertEqual(stats["real"], 1)
        self.assertEqual(stats["fake"], 1)
        self.assertEqual(stats["unavailable"], 0)
        self.assertAlmostEqual(stats["avg_confidence"], 85.0)
        self.assertEqual(stats["by_type"], {"image": 1, "video": 1})

        self.assertTrue(delete_detection(r1))
        self.assertFalse(delete_detection(r1))
        self.assertEqual(count_detections(), 1)

        self.assertEqual(clear_all_detections(), 1)
        self.assertEqual(count_detections(), 0)

    def test_like_search_escapes_wildcards(self) -> None:
        insert_detection(self._record(filename="my_photo%25.jpg"))
        insert_detection(self._record(filename="my_photoXX25.jpg"))
        insert_detection(self._record(filename="myXphoto%25.jpg"))
        self.assertEqual(count_detections(search="my_photo%"), 1)
        self.assertEqual(count_detections(search="%"), 2)
        self.assertEqual(count_detections(search="_"), 2)
        self.assertEqual(count_detections(search="photo%"), 2)
        self.assertEqual(count_detections(search="Xphoto%"), 1)
        self.assertEqual(count_detections(search="my_photo%"), 1)
        self.assertEqual(len(list_detections(search="my_photo%")), 1)
        self.assertEqual(list_detections(search="my_photo%")[0]["filename"], "my_photo%25.jpg")

    def test_filters_and_pagination(self) -> None:
        for i in range(5):
            insert_detection(
                self._record(filename=f"img{i}.jpg", label="Real" if i % 2 == 0 else "Fake", confidence=float(50 + i))
            )
        insert_detection(self._record(filename="clip.mp4", media_type="video", label="Unavailable", confidence=None))
        self.assertEqual(count_detections(media_type="Video"), 1)
        self.assertEqual(count_detections(media_type="video"), 1)
        self.assertEqual(count_detections(media_type="All"), 6)
        self.assertEqual(count_detections(label="Real"), 3)
        self.assertEqual(count_detections(label="Unavailable"), 1)
        page = list_detections(limit=2, offset=0)
        self.assertEqual(len(page), 2)
        self.assertEqual(list_detections(limit=2, offset=0), page)
        self.assertEqual(len(list_detections(limit=10, offset=4)), 2)
        self.assertEqual(clear_all_detections(), 6)

    def test_readonly_uri_check(self) -> None:
        from frontend.components.header import _check_db_readonly

        ok, msg = _check_db_readonly(self.db_path)
        self.assertFalse(ok)
        self.assertIn("not created", msg)
        init_db()
        ok, msg = _check_db_readonly(self.db_path)
        self.assertTrue(ok, msg)
        self.assertEqual(msg, "Database ready.")


class ReportTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        self.settings = Settings(
            gemini_api_key=None,
            app_password=None,
            gemini_model="test-model",
            model_path=self.tmp_path / "best_model.pth",
            db_path=self.tmp_path / "test.db",
            reports_dir=self.tmp_path / "reports",
        )
        self._patch = mock.patch("backend.reports.get_settings", return_value=self.settings)
        self._patch.start()

    def tearDown(self) -> None:
        self._patch.stop()
        self._tmp.cleanup()

    def test_pdf_with_long_values_and_special_characters(self) -> None:
        rec = {
            "id": 7,
            "created_at": "2026-01-02T03:04:05+00:00",
            "media_type": "image",
            "filename": "a" * 200 + " & <script>alert(1)</script>.jpg",
            "label": "Unavailable",
            "confidence": None,
            "score_fake": None,
            "model_name": "EfficientNetB0",
            "message": "Line one <b> & stuff\nLine two \x00 control",
            "explanation": "Explanation with <tags> & ampersand " * 3,
            "meta": {"long_list": ["x" * 100] * 30, "nested": {"k": "v"}, "n": 3, "ok": True},
        }
        ok, path, err = generate_pdf_report(rec)
        self.assertTrue(ok, err)
        self.assertEqual(err, None)
        p = Path(path)
        self.assertTrue(p.is_file())
        self.assertGreater(p.stat().st_size, 1000)
        self.assertEqual(p.read_bytes()[:5], b"%PDF-")

    def test_pdf_with_non_dict_meta(self) -> None:
        rec = {"id": 8, "media_type": "video", "filename": "clip.mp4", "label": "Real", "confidence": 88.0, "meta": ["a", "b"]}
        ok, path, err = generate_pdf_report(rec)
        self.assertTrue(ok, err)
        self.assertTrue(Path(path).is_file())

    def test_pdf_error_is_sanitized(self) -> None:
        rec = {"id": 9, "meta": {}}
        with mock.patch(
            "reportlab.platypus.SimpleDocTemplate",
            side_effect=RuntimeError(f"boom at {PROJECT_ROOT}/data/reports/x.pdf"),
        ), self.assertLogs("backend.reports", level="ERROR") as logs:
            ok, path, err = generate_pdf_report(rec)
        self.assertFalse(ok)
        self.assertEqual(path, "")
        self.assertNotIn(str(PROJECT_ROOT), err or "")
        self.assertIn("RuntimeError", err or "")
        self.assertTrue(any("PDF generation failed" in line for line in logs.output))

    def test_delete_all_reports_only_pdfs(self) -> None:
        reports_dir = Path(self.settings.reports_dir)
        reports_dir.mkdir(parents=True, exist_ok=True)
        (reports_dir / "a.pdf").write_bytes(b"%PDF-1.4")
        (reports_dir / "b.pdf").write_bytes(b"%PDF-1.4")
        (reports_dir / "keep.txt").write_text("keep", encoding="utf-8")
        self.assertEqual(delete_all_reports(), 2)
        self.assertTrue((reports_dir / "keep.txt").exists())
        self.assertEqual(delete_all_reports(), 0)


class VideoTests(unittest.TestCase):
    def test_validate_video_bytes(self) -> None:
        from backend.video import validate_video_bytes

        self.assertIn("Unsupported video format", validate_video_bytes(b"x", "a.exe") or "")
        self.assertIn("empty", validate_video_bytes(b"", "a.mp4") or "")
        self.assertIsNone(validate_video_bytes(b"small", "a.mp4"))
        big = b"0" * (25 * 1024 * 1024 + 1)
        err = validate_video_bytes(big, "a.mp4")
        self.assertIsNotNone(err)
        self.assertIn("25 MB", err or "")
        self.assertIsNone(validate_video_bytes(b"0" * (25 * 1024 * 1024), "a.mp4"))

    def test_sample_frames_corrupt_and_garbage(self) -> None:
        import cv2

        from backend.video import read_video_metadata, sample_frames

        garbage = b"not a real video" * 100
        previous_log_level = cv2.utils.logging.getLogLevel()
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)  # silence expected FFmpeg stderr noise
        try:
            res = sample_frames(garbage, "broken.mp4", max_frames=8)
            self.assertTrue(res["error"])
            self.assertEqual(res["frames"], [])
            meta = read_video_metadata(garbage, "broken.mp4")
            self.assertTrue(meta["error"])
        finally:
            cv2.utils.logging.setLogLevel(previous_log_level)

    def test_sample_frames_real_video(self) -> None:
        import cv2

        from backend.video import sample_frames

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clip.avi"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (160, 120))
            if not writer.isOpened():
                self.skipTest("MJPG VideoWriter not available in this OpenCV build")
            for i in range(30):
                frame = np.full((120, 160, 3), (i * 8) % 255, dtype=np.uint8)
                writer.write(frame)
            writer.release()
            data = path.read_bytes()

        res = sample_frames(data, "clip.avi", max_frames=6)
        self.assertIsNone(res["error"])
        self.assertEqual(len(res["frames"]), 6)
        self.assertEqual(len(res["indices"]), 6)
        self.assertEqual(res["meta"]["frame_count"], 30)
        self.assertAlmostEqual(res["meta"]["fps"], 10.0, places=1)
        self.assertAlmostEqual(res["meta"]["duration_seconds"], 3.0, places=1)
        for frame in res["frames"]:
            self.assertEqual(frame.shape, (120, 160, 3))
        self.assertEqual(res["indices"], sorted(res["indices"]))


class MetricsTests(unittest.TestCase):
    def test_binary_metrics_and_auc(self) -> None:
        from training.metrics import binary_metrics, roc_auc

        y = np.array([0, 0, 1, 1])
        s = np.array([0.1, 0.4, 0.35, 0.8])
        m = binary_metrics(y, s)
        self.assertEqual(m["confusion_matrix"], [[2, 0], [1, 1]])
        self.assertAlmostEqual(m["accuracy"], 0.75)
        self.assertAlmostEqual(m["precision"], 1.0)
        self.assertAlmostEqual(m["recall"], 0.5)
        self.assertAlmostEqual(m["auc"], 0.75)
        self.assertEqual(m["n_samples"], 4)
        self.assertIsNone(roc_auc(np.array([1, 1]), np.array([0.2, 0.3])))
        tied = binary_metrics(np.array([0, 1]), np.array([0.5, 0.5]))
        self.assertAlmostEqual(tied["auc"], 0.5)


if __name__ == "__main__":
    unittest.main()
