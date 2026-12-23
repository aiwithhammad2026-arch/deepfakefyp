"""Gemini service tests (mocked SDK; no network calls, no real API key)."""

from __future__ import annotations

import os
import unittest
from unittest import mock

from backend import gemini_service
from backend.security import GEMINI_LIMITER

FAKE_KEY = "AIza-this-is-a-fake-test-key-1234567890"


class FakeGeminiError(Exception):
    def __init__(self, message: str = "", code: int | None = None, status: str | None = None):
        super().__init__(message)
        self.message = message
        self.code = code
        self.status = status


class GeminiErrorMapperTests(unittest.TestCase):
    def test_invalid_key(self) -> None:
        msg = gemini_service._friendly_gemini_error(
            FakeGeminiError("API key not valid. Please pass a valid API key.", code=400, status="INVALID_ARGUMENT")
        )
        self.assertIn("invalid", msg.lower())
        self.assertNotIn("AIza", msg)

    def test_invalid_key_403_and_unauthenticated(self) -> None:
        self.assertIn("invalid", gemini_service._friendly_gemini_error(FakeGeminiError("nope", code=403)))
        self.assertIn("invalid", gemini_service._friendly_gemini_error(FakeGeminiError("x", status="UNAUTHENTICATED")))

    def test_rate_limit(self) -> None:
        msg = gemini_service._friendly_gemini_error(FakeGeminiError("quota exceeded", code=429))
        self.assertIn("rate limit", msg.lower())
        msg2 = gemini_service._friendly_gemini_error(FakeGeminiError("Too Many Requests"))
        self.assertIn("rate limit", msg2.lower())

    def test_model_not_found(self) -> None:
        msg = gemini_service._friendly_gemini_error(FakeGeminiError("models/xyz is not found", code=404))
        self.assertIn("model", msg.lower())
        self.assertIn("not found", msg.lower())

    def test_network(self) -> None:
        self.assertIn("Network", gemini_service._friendly_gemini_error(ConnectionError("x")))
        self.assertIn("Network", gemini_service._friendly_gemini_error(TimeoutError("x")))
        self.assertIn("Network", gemini_service._friendly_gemini_error(FakeGeminiError("DNS name or service not known")))

    def test_server_errors(self) -> None:
        self.assertIn("temporarily unavailable", gemini_service._friendly_gemini_error(FakeGeminiError("x", code=503)))
        self.assertIn("temporarily unavailable", gemini_service._friendly_gemini_error(FakeGeminiError("x", status="DEADLINE_EXCEEDED")))

    def test_bad_request_and_unknown(self) -> None:
        self.assertIn("rejected the request", gemini_service._friendly_gemini_error(FakeGeminiError("bad", code=400)))
        generic = gemini_service._friendly_gemini_error(FakeGeminiError("we generate moderate text"))
        self.assertEqual(generic, "Gemini request failed (FakeGeminiError). Please try again.")

    def test_error_never_contains_secret(self) -> None:
        msg = gemini_service._friendly_gemini_error(FakeGeminiError(f"bad key {FAKE_KEY}", code=400))
        self.assertNotIn(FAKE_KEY, msg)


class GeminiServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        GEMINI_LIMITER.reset()

    def tearDown(self) -> None:
        GEMINI_LIMITER.reset()

    def test_generate_explanation_not_configured(self) -> None:
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False):
            resp = gemini_service.generate_explanation({"label": "Real"})
        self.assertFalse(resp["ok"])
        self.assertIn("not configured", resp["error"])

    def test_generate_explanation_success(self) -> None:
        client = mock.MagicMock()
        client.models.generate_content.return_value = mock.Mock(text="  Plain explanation.  ")
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": FAKE_KEY, "GEMINI_MODEL": "gemini-test-model"}, clear=False), mock.patch(
            "google.genai.Client", return_value=client
        ) as client_cls:
            resp = gemini_service.generate_explanation(
                {
                    "label": "Fake",
                    "confidence": 88.5,
                    "media_type": "image",
                    "filename": "photo.jpg",
                    "message": "Face detected.",
                }
            )
        self.assertTrue(resp["ok"])
        self.assertEqual(resp["text"], "Plain explanation.")
        self.assertIsNone(resp["error"])
        client_cls.assert_called_once_with(api_key=FAKE_KEY)
        kwargs = client.models.generate_content.call_args.kwargs
        self.assertEqual(kwargs["model"], "gemini-test-model")
        self.assertIn("Classifier label: Fake", kwargs["contents"])
        self.assertIn("88.5%", kwargs["contents"])
        self.assertIn("photo.jpg", kwargs["contents"])
        # Classifier label is input context; the prompt forbids overriding it.
        self.assertIn("MUST NOT decide or override", kwargs["contents"])

    def test_generate_explanation_empty_and_error(self) -> None:
        client = mock.MagicMock()
        client.models.generate_content.return_value = mock.Mock(text="   ")
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": FAKE_KEY}, clear=False), mock.patch(
            "google.genai.Client", return_value=client
        ):
            resp = gemini_service.generate_explanation({"label": "Real"})
        self.assertFalse(resp["ok"])
        self.assertIn("empty response", resp["error"])

        client.models.generate_content.side_effect = FakeGeminiError(f"invalid key {FAKE_KEY}", code=400, status="INVALID_ARGUMENT")
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": FAKE_KEY}, clear=False), mock.patch(
            "google.genai.Client", return_value=client
        ), self.assertLogs("backend.gemini_service", level="WARNING") as logs:
            resp = gemini_service.generate_explanation({"label": "Real"})
        self.assertFalse(resp["ok"])
        self.assertIn("invalid", resp["error"].lower())
        self.assertNotIn(FAKE_KEY, resp["error"])
        self.assertTrue(any("FakeGeminiError" in line for line in logs.output))
        self.assertFalse(any(FAKE_KEY in line for line in logs.output))

    def test_generate_explanation_rate_limited(self) -> None:
        client = mock.MagicMock()
        client.models.generate_content.return_value = mock.Mock(text="ok")
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": FAKE_KEY}, clear=False), mock.patch(
            "google.genai.Client", return_value=client
        ):
            for _ in range(10):
                self.assertTrue(gemini_service.generate_explanation({"label": "Real"})["ok"])
            blocked = gemini_service.generate_explanation({"label": "Real"})
        self.assertFalse(blocked["ok"])
        self.assertIn("rate limit", blocked["error"].lower())
        self.assertEqual(client.models.generate_content.call_count, 10)

    def test_chat_rejects_empty_or_malformed_messages(self) -> None:
        client = mock.MagicMock()
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": FAKE_KEY}, clear=False), mock.patch(
            "google.genai.Client", return_value=client
        ):
            for bad in ([], [{"role": "user", "content": "   "}], [{"role": "user"}], ["not-a-dict"], None):
                resp = gemini_service.chat_about_result(bad)  # type: ignore[arg-type]
                self.assertFalse(resp["ok"])
                self.assertIn("enter a message", resp["error"].lower())
        client.chats.create.assert_not_called()

    def test_chat_not_configured_and_rate_limited(self) -> None:
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False):
            resp = gemini_service.chat_about_result([{"role": "user", "content": "Hi"}])
        self.assertFalse(resp["ok"])
        self.assertIn("not configured", resp["error"])

        client = mock.MagicMock()
        chat = mock.MagicMock()
        chat.send_message.return_value = mock.Mock(text="ok")
        client.chats.create.return_value = chat
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": FAKE_KEY}, clear=False), mock.patch(
            "google.genai.Client", return_value=client
        ):
            for _ in range(10):
                self.assertTrue(gemini_service.chat_about_result([{"role": "user", "content": "Hi"}])["ok"])
            blocked = gemini_service.chat_about_result([{"role": "user", "content": "Hi"}])
        self.assertFalse(blocked["ok"])
        self.assertIn("rate limit", blocked["error"].lower())
        self.assertEqual(chat.send_message.call_count, 10)

    def test_chat_success_and_context_grounding(self) -> None:
        client = mock.MagicMock()
        chat = mock.MagicMock()
        chat.send_message.return_value = mock.Mock(text="  Answer here.  ")
        client.chats.create.return_value = chat
        messages = [
            {"role": "user", "content": "Earlier question"},
            {"role": "assistant", "content": "Earlier answer"},
            {"role": "user", "content": "  What does this mean?  "},
        ]
        context = {"label": "Fake", "confidence": 91.0, "media_type": "video", "filename": "clip.mp4", "message": "note"}
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": FAKE_KEY, "GEMINI_MODEL": "gemini-test-model"}, clear=False), mock.patch(
            "google.genai.Client", return_value=client
        ):
            resp = gemini_service.chat_about_result(messages, context=context)
        self.assertTrue(resp["ok"])
        self.assertEqual(resp["text"], "Answer here.")
        create_kwargs = client.chats.create.call_args.kwargs
        self.assertEqual(create_kwargs["model"], "gemini-test-model")
        system_instruction = create_kwargs["config"].system_instruction
        self.assertIn("MUST NOT decide", system_instruction)
        self.assertIn("label=Fake", system_instruction)
        self.assertIn("clip.mp4", system_instruction)
        self.assertEqual(len(create_kwargs["history"]), 2)
        chat.send_message.assert_called_once_with("What does this mean?")

    def test_chat_maps_errors_without_leaking(self) -> None:
        client = mock.MagicMock()
        client.chats.create.side_effect = FakeGeminiError(f"quota for {FAKE_KEY}", code=429)
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": FAKE_KEY}, clear=False), mock.patch(
            "google.genai.Client", return_value=client
        ), self.assertLogs("backend.gemini_service", level="WARNING") as logs:
            resp = gemini_service.chat_about_result([{"role": "user", "content": "Hi"}])
        self.assertFalse(resp["ok"])
        self.assertIn("rate limit", resp["error"].lower())
        self.assertNotIn(FAKE_KEY, resp["error"])
        self.assertFalse(any(FAKE_KEY in line for line in logs.output))


if __name__ == "__main__":
    unittest.main()
