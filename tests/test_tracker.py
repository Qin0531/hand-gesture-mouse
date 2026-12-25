from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
import pytest

from gesture_mouse import tracker
from gesture_mouse.gesture import HandObservation, extract_features
from gesture_mouse.tracker import HandTracker, ModelError, ensure_model

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "hand_landmarker.task"
SAMPLE = Path(__file__).resolve().parent / "assets" / "woman_hands.jpg"


def test_missing_model_download_failure_is_actionable(tmp_path, monkeypatch):
    def offline(url, destination):
        raise OSError("network unavailable")

    monkeypatch.setattr(tracker, "_download_file", offline)
    with pytest.raises(ModelError, match="无法获取手部模型") as error:
        ensure_model(tmp_path / "missing.task")
    assert "网络" in str(error.value)
    assert "hand_landmarker.task" in str(error.value)


def test_incomplete_existing_model_is_rejected(tmp_path):
    bad = tmp_path / "hand_landmarker.task"
    bad.write_bytes(b"not a model")

    with pytest.raises(ModelError, match="模型文件不完整"):
        ensure_model(bad)


def test_existing_complete_model_is_returned():
    assert ensure_model(MODEL) == MODEL
    assert MODEL.stat().st_size > 1_000_000


def _new_tracker():
    return HandTracker(MODEL)


@pytest.mark.skipif(not MODEL.exists(), reason="hand model not downloaded")
def test_blank_frame_produces_no_hand_and_close_is_idempotent():
    hand_tracker = _new_tracker()
    try:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        assert hand_tracker.detect(frame, 0) == []
        assert hand_tracker.detect(frame, 33) == []
    finally:
        hand_tracker.close()
        hand_tracker.close()


@pytest.mark.skipif(not MODEL.exists(), reason="hand model not downloaded")
def test_real_hand_photo_produces_21_landmarks_and_features():
    frame = cv2.imread(str(SAMPLE))
    assert frame is not None
    hand_tracker = _new_tracker()
    try:
        observations = hand_tracker.detect(frame, 0)
    finally:
        hand_tracker.close()

    assert len(observations) == 1
    observation = observations[0]
    assert isinstance(observation, HandObservation)
    assert len(observation.normalized) == 21
    assert len(observation.world) == 21
    assert all(len(point) == 3 for point in observation.normalized)
    assert all(np.isfinite(point).all() for point in observation.normalized)
    features = extract_features(observation)
    assert 0.0 <= features.palm[0] <= 1.0
    assert 0.0 <= features.palm[1] <= 1.0
    assert features.pinch_ratio > 0
    assert features.pinch_ratio_2d is not None and features.pinch_ratio_2d > 0.40
    assert len(features.fingers) == 5


@pytest.mark.skipif(not MODEL.exists(), reason="hand model not downloaded")
def test_invalid_frame_and_closed_tracker_are_rejected():
    hand_tracker = _new_tracker()
    with pytest.raises(ValueError, match="BGR"):
        hand_tracker.detect(np.zeros((10, 10), dtype=np.uint8), 0)
    hand_tracker.close()
    with pytest.raises(RuntimeError, match="已关闭"):
        hand_tracker.detect(np.zeros((480, 640, 3), dtype=np.uint8), 0)


@pytest.mark.skipif(not MODEL.exists(), reason="hand model not downloaded")
def test_close_and_teardown_complete_promptly_in_subprocess():
    code = (
        "import gc, time, numpy as np\n"
        "from gesture_mouse.tracker import HandTracker\n"
        f"tracker = HandTracker(r'{MODEL}')\n"
        "tracker.detect(np.zeros((480, 640, 3), dtype=np.uint8), 0)\n"
        "start = time.perf_counter()\n"
        "tracker.close()\n"
        "print('CLOSE_SECONDS', round(time.perf_counter() - start, 3), flush=True)\n"
        "del tracker\n"
        "gc.collect()\n"
        "print('TRACKER_DONE', flush=True)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stderr[-1000:]
    assert "TRACKER_DONE" in result.stdout
    close_line = next(line for line in result.stdout.splitlines() if line.startswith("CLOSE_SECONDS"))
    assert float(close_line.split()[1]) < 1.0


@pytest.mark.skipif(not MODEL.exists(), reason="hand model not downloaded")
def test_tracker_uses_lenient_confidence_for_fast_motion_stability(monkeypatch):
    from mediapipe.tasks.python import vision

    captured = {}
    real_options = vision.HandLandmarkerOptions

    def capture_options(**kwargs):
        captured.update(kwargs)
        return real_options(**kwargs)

    monkeypatch.setattr(vision, "HandLandmarkerOptions", capture_options)
    hand_tracker = HandTracker(MODEL)
    try:
        assert captured["min_hand_detection_confidence"] == 0.5
        assert captured["min_hand_presence_confidence"] == 0.5
        assert captured["min_tracking_confidence"] == 0.5
    finally:
        hand_tracker.close()
