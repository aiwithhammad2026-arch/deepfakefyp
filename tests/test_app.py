"""Streamlit UI tests via streamlit.testing.v1.AppTest (real page render functions, real SQLite).

Run from the project root:
    .venv\\Scripts\\python.exe -m unittest tests.test_app -v
"""

from __future__ import annotations

import json
import os
import unittest
from pathlib import Path
from unittest import mock

from streamlit.testing.v1 import AppTest

from backend.config import PROJECT_ROOT
from backend.database import (
    clear_all_detections,
    get_detection,
    get_stats,
    insert_detection,
)
from backend.reports import delete_all_reports
from backend.security import LOGIN_LIMITER
from frontend.components.ui import badge, card, kv_row

METRICS_PATH = PROJECT_ROOT / "models" / "metrics.json"
WEIGHTS_PATH = PROJECT_ROOT / "models" / "best_model.pth"
APP_FILE = PROJECT_ROOT / "app.py"


def _text(at: AppTest) -> str:
    """Collect every rendered text/HTML value exposed by AppTest."""
    parts: list[str] = []
    for kind in (
        "html", "markdown", "caption", "text", "warning", "info", "error", "success",
        "code", "title", "header", "subheader", "toast", "json", "metric", "exception",
    ):
        el_list = at.get(kind)
        for el in el_list:
            value = getattr(el, "value", None)
            if value is None and kind == "exception":
                value = getattr(el, "message", None)
            if value is not None:
                parts.append(value if isinstance(value, str) else json.dumps(value, default=str))
    for df in at.dataframe:
        parts.append(str(df.value))
    return "\n".join(parts)


def _html_text(at: AppTest) -> str:
    return "\n".join(str(el.value) for el in at.html)


def _run_page(module_name: str) -> None:
    """Entry point executed inside AppTest; renders one page's render()."""
    import importlib

    from frontend.state import init_state

    init_state()
    importlib.import_module(module_name).render()


def _seed_records() -> tuple[int, int, int]:
    """Insert three deterministic records (real image, fake video, unavailable image)."""
    clear_all_detections()
    real_id = insert_detection(
        {
            "created_at": "2026-01-02T03:04:05+00:00",
            "media_type": "image",
            "filename": r"C:\Users\someone\Pictures\<img src=x onerror=alert(1)>.jpg",
            "label": "Real",
            "confidence": 93.2,
            "score_fake": 0.068,
            "model_name": "EfficientNetB0",
            "message": "Primary face detected and analyzed.",
            "meta": {"face_detected": True, "fallback_used": False, "input_size": 224,
                     "model_path": "models/best_model.pth", "filename": "<img src=x onerror=alert(1)>.jpg"},
        }
    )
    fake_id = insert_detection(
        {
            "created_at": "2026-01-02T04:05:06+00:00",
            "media_type": "video",
            "filename": "suspicious clip (" + "x" * 120 + ").mp4",
            "label": "Fake",
            "confidence": 88.8,
            "score_fake": 0.888,
            "model_name": "EfficientNetB0",
            "message": "Aggregated across 12 sampled frames (mean P(fake)=0.888, fake frames=10/12).",
            "meta": {"frames_sampled": 12, "frames_analyzed": 12, "fake_frame_ratio": 0.8333,
                     "fake_frame_count": 10, "duration_seconds": 4.2, "fallback_used": False},
        }
    )
    unavail_id = insert_detection(
        {
            "created_at": "2026-01-02T05:06:07+00:00",
            "media_type": "image",
            "filename": "broken.jpg",
            "label": "Unavailable",
            "confidence": None,
            "score_fake": None,
            "model_name": "EfficientNetB0",
            "message": "Corrupted or unreadable image file (UnidentifiedImageError).",
            "meta": {},
        }
    )
    return real_id, fake_id, unavail_id


def _assert_no_host_paths(test: unittest.TestCase, text: str) -> None:
    test.assertNotIn(str(PROJECT_ROOT), text)
    test.assertNotIn(str(Path.home()), text)
    test.assertNotIn("C:\\Users\\", text)
    test.assertNotIn("C:/Users/", text)


class AppTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self._env = mock.patch.dict(os.environ, {"APP_PASSWORD": "", "GEMINI_API_KEY": ""}, clear=False)
        self._env.start()
        LOGIN_LIMITER.reset()
        clear_all_detections()
        delete_all_reports()

    def tearDown(self) -> None:
        clear_all_detections()
        delete_all_reports()
        LOGIN_LIMITER.reset()
        self._env.stop()


class UIHelperEscapingTests(unittest.TestCase):
    def test_badge_escapes_html(self) -> None:
        html = badge('<img src=x onerror=alert(1)>', "real")
        self.assertNotIn("<img", html)
        self.assertIn("&lt;img src=x onerror=alert(1)&gt;", html)

    def test_kv_row_escapes_key_and_value(self) -> None:
        html = kv_row("<b>k</b>", '<script>alert("x")</script>')
        self.assertNotIn("<script>", html)
        self.assertNotIn("<b>k</b>", html)
        self.assertIn("&lt;script&gt;", html)

    def test_card_escapes_plain_arguments(self) -> None:
        html = card(title="<i>t</i>", subtitle="<u>s</u>", body="<script>x</script>")
        self.assertNotIn("<i>t</i>", html)
        self.assertNotIn("<u>s</u>", html)
        self.assertNotIn("<script>", html)


class AuthGateTests(AppTestBase):
    def test_auth_gate_blocks_then_unlocks_with_correct_password(self) -> None:
        with mock.patch.dict(os.environ, {"APP_PASSWORD": "test-pass-123"}, clear=False):
            at = AppTest.from_file(str(APP_FILE), default_timeout=120)
            at.run()
            self.assertFalse(at.exception)
            text = _text(at)
            self.assertIn("Sign in", text)
            self.assertIn("This deployment is password-protected", text)
            self.assertNotIn("No password is set", text)
            # Nothing from the app shell is rendered before authentication.
            self.assertEqual(len(at.metric), 0)
            self.assertNotIn('<div class="dd-brand">', _html_text(at))
            self.assertNotIn("System status and recent detection activity", _text(at))

            # Wrong password stays locked.
            at.text_input[0].input("wrong-password")
            at.button[0].click().run()
            self.assertFalse(at.exception)
            self.assertIn("Incorrect password.", [e.value for e in at.error])
            self.assertFalse(at.session_state.get("_authenticated", False))
            self.assertNotIn('<div class="dd-brand">', _html_text(at))

            # Correct password unlocks the app.
            at.text_input[0].input("test-pass-123")
            at.button[0].click().run()
            self.assertFalse(at.exception)
            self.assertTrue(at.session_state.get("_authenticated"))
            html = _html_text(at)
            self.assertIn('<div class="dd-brand">', html)
            self.assertIn("Dashboard", _text(at))
            self.assertIn("System status and recent detection activity", _text(at))

    def test_login_rate_limit_blocks_bruteforce(self) -> None:
        with mock.patch.dict(os.environ, {"APP_PASSWORD": "test-pass-123"}, clear=False):
            at = AppTest.from_file(str(APP_FILE), default_timeout=120)
            at.run()
            for i in range(5):
                at.text_input[0].input(f"wrong-{i}")
                at.button[0].click().run()
                self.assertFalse(at.exception)
                self.assertIn("Incorrect password.", [e.value for e in at.error])
            # 6th attempt is blocked by the limiter, even with the correct password.
            at.text_input[0].input("test-pass-123")
            at.button[0].click().run()
            self.assertFalse(at.exception)
            errors = [e.value for e in at.error]
            self.assertTrue(any("Too many login attempts" in e for e in errors), errors)
            self.assertFalse(at.session_state.get("_authenticated", False))


class AppShellTests(AppTestBase):
    def test_full_app_default_page_status_and_no_path_leaks(self) -> None:
        _seed_records()
        at = AppTest.from_file(str(APP_FILE), default_timeout=180)
        at.run()
        self.assertFalse(at.exception)
        text = _text(at)
        html = _html_text(at)
        self.assertIn("Dashboard", html)
        self.assertIn("System status and recent detection activity", html)
        self.assertIn("DB: Ready", html)
        self.assertIn("Gemini: Unavailable", html)
        weights_ready = WEIGHTS_PATH.is_file() and WEIGHTS_PATH.stat().st_size > 0
        if weights_ready:
            self.assertIn("Model: Ready", html)
        else:
            self.assertIn("Model: Unavailable", html)
        self.assertIn("Recent Analyses", text)
        _assert_no_host_paths(self, text)

    def test_error_state_sanitizes_paths(self) -> None:
        def _show(msg: str) -> None:
            from frontend.components.ui import error_state

            error_state("Boom", msg)

        at = AppTest.from_function(
            _show, args=(f"failed at {PROJECT_ROOT}/secret/file.pth and {Path.home()}/x",), default_timeout=60
        )
        at.run()
        self.assertFalse(at.exception)
        err = at.error[0].value
        self.assertNotIn(str(PROJECT_ROOT), err)
        self.assertNotIn(str(Path.home()), err)
        self.assertIn("Boom", err)
        self.assertIn("secret/file.pth", err.replace("\\", "/"))


class PageRenderTests(AppTestBase):
    def _assert_page_clean(self, module: str, state: dict | None = None) -> AppTest:
        at = AppTest.from_function(_run_page, kwargs={"module_name": module}, default_timeout=180)
        for key, value in (state or {}).items():
            at.session_state[key] = value
        at.run()
        self.assertFalse(at.exception, f"{module} raised: {[e.message for e in at.exception]}")
        _assert_no_host_paths(self, _text(at))
        return at

    def test_all_pages_render_with_seeded_records(self) -> None:
        real_id, fake_id, unavail_id = _seed_records()
        real_rec = get_detection(real_id)
        fake_rec = get_detection(fake_id)

        at = self._assert_page_clean("frontend.pages.overview")
        self.assertIn("Recent Analyses", _text(at))

        at = self._assert_page_clean("frontend.pages.image_detection", {"last_result": real_rec})
        self.assertIn("Classifier Result", _text(at))
        self.assertIn("Primary face cropped", _text(at))

        at = self._assert_page_clean("frontend.pages.video_detection", {"last_result": fake_rec})
        self.assertIn("Aggregated Video Result", _text(at))
        self.assertIn("Fake frame ratio", _text(at))

        for rec_id, expected in ((real_id, "Real"), (fake_id, "Fake"), (unavail_id, "Unavailable")):
            with self.subTest(record=expected):
                at = self._assert_page_clean("frontend.pages.detection_results", {"selected_result_id": rec_id})
                self.assertIn("Classification Result", _text(at))
                # The XSS filename is escaped in the HTML-bearing kv_block widget.
                if rec_id == real_id:
                    self.assertIn("&lt;img src=x onerror=alert(1)&gt;", _text(at))
                self.assertNotIn("<img src=x onerror=alert(1)>", _html_text(at))

        at = self._assert_page_clean("frontend.pages.analysis_history")
        history_text = _text(at)
        self.assertIn("record(s) found", history_text)
        self.assertIn("onerror=alert(1)", history_text)
        # History renders through Streamlit markdown (HTML escaped), never through an HTML component.
        self.assertNotIn("onerror=alert(1)", _html_text(at))

        at = self._assert_page_clean("frontend.pages.analytics")
        self.assertIn("Analytics", _text(at))
        self.assertNotIn("No data to analyze yet", _text(at))

        at = self._assert_page_clean("frontend.pages.ai_assistant")
        self.assertIn("Gemini Status", _text(at))

        at = self._assert_page_clean("frontend.pages.model_information")
        mi_text = _text(at)
        self.assertIn("EfficientNet-B0", mi_text)
        if WEIGHTS_PATH.is_file():
            self.assertIn("Available", mi_text)
            self.assertNotIn("Weights unverified", mi_text)
        if METRICS_PATH.is_file():
            metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
            self.assertIn("Evaluation Metrics", mi_text)
            self.assertIn(str(metrics["accuracy"]), mi_text)
            self.assertIn("Deepfake", mi_text)  # dataset metadata rendered
            self.assertIn(metrics["dataset"]["name"], mi_text)
            self.assertNotIn("Dataset details are Unavailable", mi_text)

        at = self._assert_page_clean("frontend.pages.reports")
        self.assertIn("Generate Report", _text(at))

        at = self._assert_page_clean("frontend.pages.settings")
        settings_text = _text(at)
        self.assertIn("models/best_model.pth", settings_text)
        self.assertIn("data/detections.db", settings_text)
        self.assertIn("data/reports", settings_text)
        self.assertIn("Local-only (no APP_PASSWORD set)", settings_text)

        at = self._assert_page_clean("frontend.pages.about")
        self.assertIn("About This Project", _text(at))

    def test_analytics_and_model_info_show_real_metrics_when_present(self) -> None:
        if not METRICS_PATH.is_file():
            self.skipTest("models/metrics.json not generated yet")
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        self.assertGreater(metrics["n_samples"], 0)
        at = self._assert_page_clean("frontend.pages.analytics")
        text = _text(at)
        expected = f"{metrics['accuracy'] * 100:.2f}%" if metrics["accuracy"] <= 1 else f"{metrics['accuracy']:.4f}"
        self.assertIn(expected, text)
        self.assertIn("metrics.json", text)
        self.assertNotIn("No evaluation metrics file found", text)

    def test_reports_preview_flow(self) -> None:
        real_id, _, _ = _seed_records()
        # Generate a report from the Detection results page.
        at = self._assert_page_clean("frontend.pages.detection_results", {"selected_result_id": real_id})
        gen = [b for b in at.button if b.label == "Generate PDF Report"]
        self.assertTrue(gen)
        gen[0].click().run()
        self.assertFalse(at.exception)
        self.assertTrue(any("Report generated" in e.value for e in at.success))
        self.assertGreaterEqual(len(at.get("download_button")), 1)

        # Reports page lists the file and supports preview.
        at = self._assert_page_clean("frontend.pages.reports")
        previews = [b for b in at.button if b.label == "Preview"]
        self.assertTrue(previews, "expected a Preview button for the generated report")
        previews[0].click().run()
        self.assertFalse(at.exception)
        self.assertIn("Report Preview", _text(at))

    def test_analysis_history_delete_requires_confirmation(self) -> None:
        real_id, _, _ = _seed_records()
        at = self._assert_page_clean("frontend.pages.analysis_history")
        del_buttons = [b for b in at.button if getattr(b, "key", None) == f"del_{real_id}"]
        self.assertTrue(del_buttons)
        del_buttons[0].click().run()
        self.assertFalse(at.exception)
        confirm = [b for b in at.button if getattr(b, "key", None) == f"history_delete_{real_id}_yes"]
        self.assertTrue(confirm)
        self.assertIsNotNone(get_detection(real_id))  # not deleted before confirmation
        confirm[0].click().run()
        self.assertFalse(at.exception)
        self.assertIsNone(get_detection(real_id))
        self.assertEqual(get_stats()["total"], 2)

    def test_settings_clear_all_requires_confirmation(self) -> None:
        real_id, _, _ = _seed_records()
        at = self._assert_page_clean("frontend.pages.detection_results", {"selected_result_id": real_id})
        [b for b in at.button if b.label == "Generate PDF Report"][0].click().run()
        self.assertFalse(at.exception)

        at = self._assert_page_clean("frontend.pages.settings")
        clear_btn = [b for b in at.button if b.label == "Clear all history"]
        self.assertTrue(clear_btn)
        clear_btn[0].click().run()
        self.assertFalse(at.exception)
        self.assertEqual(get_stats()["total"], 3)  # still intact before confirmation
        confirm = [b for b in at.button if b.label == "Delete all records and reports"]
        self.assertTrue(confirm)
        confirm[0].click().run()
        self.assertFalse(at.exception)
        self.assertEqual(get_stats()["total"], 0)
        reports_dir = PROJECT_ROOT / "data" / "reports"
        self.assertEqual(list(reports_dir.glob("*.pdf")) if reports_dir.is_dir() else [], [])


if __name__ == "__main__":
    unittest.main()
