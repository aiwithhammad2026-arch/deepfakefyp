"""Detector/model tests: honest Unavailable states, safe checkpoint loading, real predictions.

Real-weight tests require models/best_model.pth (produced by training/train.py) and skip otherwise.
Sample images in tests/fixtures come from the dataset's held-out test split.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import struct
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest import mock

import numpy as np

from backend import detector
from backend.config import PROJECT_ROOT
from backend.security import RateLimiter

FIXTURES = Path(__file__).parent / "fixtures"
REAL_IMAGES = sorted((FIXTURES / "real").glob("*.jpg"))
FAKE_IMAGES = sorted((FIXTURES / "fake").glob("*.jpg"))
WEIGHTS = PROJECT_ROOT / "models" / "best_model.pth"
HAS_WEIGHTS = WEIGHTS.is_file() and WEIGHTS.stat().st_size > 0


def _png_header_only(width: int, height: int) -> bytes:
    """Smallest PNG header describing huge dimensions (no pixel data)."""
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    sig = b"\x89PNG\r\n\x1a\n"
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return sig + chunk(b"IHDR", ihdr) + chunk(b"IEND", b"")


class _Exploit:
    """Pickle payload that would run os.system if loaded unsafely."""

    def __init__(self, marker: str):
        self.marker = marker

    def __reduce__(self):
        return (os.system, (f'echo pwned > "{self.marker}"',))


class ModelStatusAndLoadingTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_missing_weights_is_unavailable_and_hides_host_path(self) -> None:
        missing = self.tmp / "nested_secret_dir" / "missing.pth"
        with mock.patch.dict(os.environ, {"MODEL_PATH": str(missing)}):
            status = detector.get_model_status()
            self.assertFalse(status["available"])
            self.assertFalse(status["weights_present"])
            self.assertTrue(status["torch_available"])
            self.assertNotIn(str(self.tmp), status["message"])
            self.assertNotIn("nested_secret_dir", status["message"])
            self.assertIn("missing.pth", status["message"])
            self.assertNotIn(":", status["path"])

            model, msg = detector.load_model()
            self.assertIsNone(model)
            self.assertNotIn(str(self.tmp), msg)

            pred = detector.predict_image(REAL_IMAGES[0].read_bytes(), filename=REAL_IMAGES[0].name)
            self.assertEqual(pred.label, "Unavailable")
            self.assertIsNone(pred.confidence)
            self.assertIsNone(pred.score_fake)
            self.assertEqual(pred.model_name, "EfficientNetB0")
            self.assertIn("not found", pred.message)
            self.assertNotIn(str(self.tmp), pred.message)
            self.assertEqual(pred.meta["filename"], REAL_IMAGES[0].name)

    def test_zero_byte_weights_is_unavailable(self) -> None:
        empty = self.tmp / "empty.pth"
        empty.write_bytes(b"")
        with mock.patch.dict(os.environ, {"MODEL_PATH": str(empty)}):
            status = detector.get_model_status()
            self.assertFalse(status["available"])
            self.assertFalse(status["weights_present"])
            self.assertTrue(status["weights_empty"])
            self.assertIn("empty (0 bytes)", status["message"])
            model, msg = detector.load_model()
            self.assertIsNone(model)
            self.assertIn("empty (0 bytes)", msg)

    def test_invalid_checkpoint_formats_are_rejected(self) -> None:
        import torch

        cases = {
            "not_a_dict.pth": [1, 2, 3],
            "no_state.pth": {"epoch": 1},
            "bad_state_type.pth": {"model_state": [1, 2]},
            "bad_arch.pth": {"model_state": {}, "arch": "resnet50"},
            "bad_size.pth": {"model_state": {}, "arch": "efficientnet_b0", "image_size": 512},
        }
        expected = {
            "not_a_dict.pth": "Invalid checkpoint format",
            "no_state.pth": "Invalid checkpoint format",
            "bad_state_type.pth": "Invalid checkpoint format",
            "bad_arch.pth": "Unsupported model architecture",
            "bad_size.pth": "Unsupported input size",
        }
        for name, payload in cases.items():
            path = self.tmp / name
            torch.save(payload, path)
            with mock.patch.dict(os.environ, {"MODEL_PATH": str(path)}), self.subTest(name=name):
                model, msg = detector.load_model()
                self.assertIsNone(model)
                self.assertIn(expected[name], msg)
                self.assertNotIn(str(self.tmp), msg)

    def test_unpickling_is_never_executed(self) -> None:
        import torch

        marker = self.tmp / "pwned.txt"
        malicious = self.tmp / "malicious.pth"
        torch.save({"model_state": {"x": _Exploit(str(marker))}, "arch": "efficientnet_b0"}, malicious)
        with mock.patch.dict(os.environ, {"MODEL_PATH": str(malicious)}):
            model, msg = detector.load_model()
        self.assertIsNone(model)
        self.assertIn("Failed to load model weights safely", msg)
        self.assertFalse(marker.exists(), "weights_only=False would have executed the payload")
        self.assertNotIn(str(self.tmp), msg)

    def test_checksum_manifest_is_enforced(self) -> None:
        if not HAS_WEIGHTS:
            self.skipTest("models/best_model.pth not trained yet")
        copy = self.tmp / "model_copy.pth"
        shutil.copyfile(WEIGHTS, copy)
        manifest = self.tmp / "model_copy.pth.sha256"
        manifest.write_text("0" * 64 + "  model_copy.pth\n", encoding="utf-8")
        with mock.patch.dict(os.environ, {"MODEL_PATH": str(copy)}):
            model, msg = detector.load_model()
            self.assertIsNone(model)
            self.assertIn("checksum mismatch", msg)
            self.assertNotIn(str(self.tmp), msg)

            digest = hashlib.sha256(copy.read_bytes()).hexdigest()
            manifest.write_text(f"{digest}  model_copy.pth\n", encoding="utf-8")
            model, msg = detector.load_model()
            self.assertIsNotNone(model, msg)
            self.assertIn("Model loaded", msg)

    def test_optional_manifest_parser(self) -> None:
        weights = self.tmp / "w.pth"
        weights.write_bytes(b"x")
        self.assertIsNone(detector._expected_weights_sha256(weights))
        manifest = self.tmp / "w.pth.sha256"
        manifest.write_text("A" * 64 + "  w.pth", encoding="utf-8")
        self.assertEqual(detector._expected_weights_sha256(weights), "a" * 64)
        manifest.write_text("not-a-hash", encoding="utf-8")
        self.assertIsNone(detector._expected_weights_sha256(weights))
        manifest.write_text("", encoding="utf-8")
        self.assertIsNone(detector._expected_weights_sha256(weights))

    def test_filename_only(self) -> None:
        self.assertEqual(detector._filename_only(r"C:\Users\x\Pictures\me.jpg"), "me.jpg")
        self.assertEqual(detector._filename_only("/home/x/me.jpg"), "me.jpg")
        self.assertEqual(detector._filename_only("me.jpg"), "me.jpg")
        self.assertEqual(detector._filename_only(""), "unknown")


class ImageInputValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._env = mock.patch.dict(os.environ, {"MODEL_PATH": str(Path(self._tmp.name) / "missing.pth")})
        self._env.start()
        self._limiter = mock.patch.object(detector, "ANALYSIS_LIMITER", RateLimiter(1000, 60.0))
        self._limiter.start()

    def tearDown(self) -> None:
        self._limiter.stop()
        self._env.stop()
        self._tmp.cleanup()

    def _assert_unavailable(self, data: bytes, name: str, contains: str) -> None:
        pred = detector.predict_image(data, filename=name)
        self.assertEqual(pred.label, "Unavailable")
        self.assertIsNone(pred.confidence)
        self.assertIsNone(pred.score_fake)
        self.assertIn(contains, pred.message)
        self.assertEqual(pred.meta["filename"], name)

    def test_empty_bytes(self) -> None:
        self._assert_unavailable(b"", "empty.jpg", "empty (0 bytes)")

    def test_too_large(self) -> None:
        from backend.config import MAX_IMAGE_MB

        self._assert_unavailable(b"\x00" * (MAX_IMAGE_MB * 1024 * 1024 + 1), "big.jpg", "too large")

    def test_corrupt_bytes(self) -> None:
        self._assert_unavailable(b"this is definitely not an image", "bad.jpg", "Corrupted or unreadable")
        truncated = REAL_IMAGES[0].read_bytes()[:300]
        pred = detector.predict_image(truncated, filename="trunc.jpg")
        self.assertEqual(pred.label, "Unavailable")
        self.assertIsNone(pred.score_fake)

    def test_huge_dimensions_rejected_before_decode(self) -> None:
        pred = detector.predict_image(_png_header_only(6000, 6000), filename="huge.png")
        self.assertEqual(pred.label, "Unavailable")
        self.assertIn("resolution is too large", pred.message)

    def test_decompression_bomb_guard(self) -> None:
        pred = detector.predict_image(_png_header_only(20000, 20000), filename="bomb.png")
        self.assertEqual(pred.label, "Unavailable")
        self.assertTrue("decompression bomb" in pred.message.lower() or "resolution is too large" in pred.message)

    def test_preprocess_fallback_metadata_without_weights(self) -> None:
        img = detector._decode_bgr(REAL_IMAGES[0].read_bytes())
        self.assertIsNone(img[1])
        tensor, meta, err = detector._preprocess_bgr(img[0])
        self.assertIsNone(err)
        self.assertEqual(tensor.shape, (3, 224, 224))
        self.assertEqual(tensor.dtype, np.float32)
        self.assertIn("face_detected", meta)
        self.assertIn("fallback_used", meta)
        self.assertEqual(meta["input_size"], 224)
        self.assertEqual(meta["normalization"], "imagenet")


class FaceDetectorTests(unittest.TestCase):
    def test_blank_image_has_no_face(self) -> None:
        from backend.face import detect_primary_face, get_face_detector_status

        self.assertTrue(get_face_detector_status()["available"])
        blank = np.full((240, 320, 3), 200, dtype=np.uint8)
        crop, box, err = detect_primary_face(blank)
        self.assertIsNone(crop)
        self.assertIsNone(box)
        self.assertIsNone(err)

    def test_real_face_is_detected(self) -> None:
        import cv2

        from backend.face import detect_primary_face

        detected = 0
        for path in REAL_IMAGES:
            img = cv2.imread(str(path))
            crop, box, err = detect_primary_face(img)
            self.assertIsNone(err)
            if crop is not None and box is not None:
                detected += 1
                self.assertEqual(crop.ndim, 3)
                self.assertLessEqual(box["x"] + box["w"], img.shape[1] + int(box["w"] * 0.25))
        self.assertGreaterEqual(detected, 1, "Haar cascade should detect at least one frontal face in FFHQ fixtures")


@unittest.skipUnless(HAS_WEIGHTS, "models/best_model.pth not trained yet")
class RealModelPredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._env = mock.patch.dict(os.environ, {"MODEL_PATH": str(WEIGHTS)})
        cls._env.start()
        cls._limiter = mock.patch.object(detector, "ANALYSIS_LIMITER", RateLimiter(1000, 60.0))
        cls._limiter.start()
        cls.model, cls.msg = detector.load_model()

    @classmethod
    def tearDownClass(cls) -> None:
        cls._limiter.stop()
        cls._env.stop()

    def test_status_and_cache(self) -> None:
        status = detector.get_model_status()
        self.assertTrue(status["available"], status["message"])
        self.assertTrue(status["weights_present"])
        self.assertFalse(status["weights_empty"])
        self.assertEqual(status["path"], "models/best_model.pth")
        self.assertNotIn(":", status["path"])
        self.assertIn("models/best_model.pth", status["message"])
        self.assertIsNotNone(self.model)
        cached, msg = detector.load_model()
        self.assertIs(cached, self.model)
        self.assertEqual(msg, "Model loaded (cached).")

    def _check_prediction(self, pred: detector.PredictionResult, *, image: bool = True) -> None:
        self.assertIn(pred.label, ("Real", "Fake"), pred.message)
        self.assertIsNotNone(pred.confidence)
        self.assertIsNotNone(pred.score_fake)
        assert pred.confidence is not None and pred.score_fake is not None
        self.assertGreaterEqual(pred.score_fake, 0.0)
        self.assertLessEqual(pred.score_fake, 1.0)
        self.assertGreaterEqual(pred.confidence, 50.0)
        self.assertLessEqual(pred.confidence, 100.0)
        if pred.label == "Fake":
            self.assertGreaterEqual(pred.score_fake, 0.5)
            self.assertAlmostEqual(pred.confidence, pred.score_fake * 100.0, places=2)
        else:
            self.assertLess(pred.score_fake, 0.5)
            self.assertAlmostEqual(pred.confidence, (1.0 - pred.score_fake) * 100.0, places=2)
        self.assertEqual(pred.meta["threshold"], 0.5)
        if image:
            self.assertEqual(pred.meta["input_size"], 224)
            self.assertIn("face_detected", pred.meta)
            self.assertIn("fallback_used", pred.meta)
        else:
            # Aggregated video results carry per-frame metadata instead of single-image fields.
            self.assertIn("frames_analyzed", pred.meta)
            self.assertIn("frame_scores", pred.meta)
            self.assertIn("fallback_used", pred.meta)

    def test_predict_image_on_fixtures(self) -> None:
        results = {"real": [], "fake": []}
        for kind, paths in (("real", REAL_IMAGES), ("fake", FAKE_IMAGES)):
            for path in paths:
                pred = detector.predict_image(path.read_bytes(), filename=str(path))
                self._check_prediction(pred)
                self.assertEqual(pred.meta["filename"], path.name)
                self.assertEqual(pred.model_name, "EfficientNetB0")
                results[kind].append(pred)
        correct = sum(p.label == "Real" for p in results["real"]) + sum(p.label == "Fake" for p in results["fake"])
        self.assertGreaterEqual(correct, 4, f"Model should beat chance on held-out fixtures ({correct}/8 correct)")

    def test_predict_synthetic_face_free_image_uses_fallback(self) -> None:
        import cv2

        rng = np.random.default_rng(0)
        synthetic = rng.integers(0, 255, size=(256, 256, 3), dtype=np.uint8)
        ok, enc = cv2.imencode(".jpg", synthetic)
        pred = detector.predict_image(enc.tobytes(), filename="noise.jpg")
        self._check_prediction(pred)
        self.assertFalse(pred.meta["face_detected"])
        self.assertTrue(pred.meta["fallback_used"])
        self.assertEqual(pred.meta["fallback_reason"], "no_face")

    def test_predict_video_frames_aggregation(self) -> None:
        import cv2

        frames = [cv2.imread(str(p)) for p in (REAL_IMAGES[0], FAKE_IMAGES[0], REAL_IMAGES[1])]
        pred = detector.predict_video_frames(frames, filename=r"C:\Users\x\clip.mp4")
        self._check_prediction(pred, image=False)
        self.assertEqual(pred.meta["filename"], "clip.mp4")
        self.assertEqual(pred.meta["frames_received"], 3)
        self.assertEqual(pred.meta["frames_analyzed"], 3)
        scores = pred.meta["frame_scores"]
        self.assertEqual(len(scores), 3)
        self.assertAlmostEqual(pred.score_fake, float(np.mean(scores)), places=5)
        self.assertEqual(pred.meta["fake_frame_count"], sum(s >= 0.5 for s in scores))
        self.assertIn("Aggregated across 3 sampled frames", pred.message)
        self.assertEqual(pred.meta["threshold"], 0.5)

    def test_predict_video_frames_accepts_encoded_bytes_and_skips_bad(self) -> None:
        payload = [REAL_IMAGES[0].read_bytes(), b"not-an-image", FAKE_IMAGES[1].read_bytes()]
        pred = detector.predict_video_frames(payload, filename="mix.avi")
        self._check_prediction(pred, image=False)
        self.assertEqual(pred.meta["frames_analyzed"], 2)
        self.assertEqual(pred.meta["frames_received"], 3)

        too_few = detector.predict_video_frames([REAL_IMAGES[0].read_bytes(), b"bad"], filename="few.avi")
        self.assertEqual(too_few.label, "Unavailable")
        self.assertIn("Only 1 valid frame(s)", too_few.message)
        self.assertIn("at least 2 frames are required", too_few.message)
        self.assertIsNone(too_few.score_fake)

    def test_predict_video_requires_two_frames(self) -> None:
        for frames in ([], None, [np.zeros((10, 10, 3), dtype=np.uint8)]):
            pred = detector.predict_video_frames(frames, filename="one.mp4")  # type: ignore[arg-type]
            self.assertEqual(pred.label, "Unavailable")
            self.assertIsNone(pred.confidence)
            self.assertIsNone(pred.score_fake)
            self.assertIn("at least 2", pred.message)

    def test_rate_limit_blocks_prediction(self) -> None:
        limiter = RateLimiter(1, 60.0)
        data = REAL_IMAGES[0].read_bytes()
        with mock.patch.object(detector, "ANALYSIS_LIMITER", limiter):
            first = detector.predict_image(data, filename="a.jpg")
            second = detector.predict_image(data, filename="a.jpg")
            video_second = detector.predict_video_frames([data, data], filename="v.mp4")
        self.assertIn(first.label, ("Real", "Fake"))
        self.assertEqual(second.label, "Unavailable")
        self.assertTrue(second.meta.get("rate_limited"))
        self.assertIn("Rate limit reached", second.message)
        self.assertEqual(video_second.label, "Unavailable")
        self.assertTrue(video_second.meta.get("rate_limited"))
        self.assertEqual(limiter.max_calls, 1)


if __name__ == "__main__":
    unittest.main()
