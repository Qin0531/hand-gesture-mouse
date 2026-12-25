import numpy as np
import pytest

from gesture_mouse.config import Settings
from gesture_mouse.gesture import HandFeatures, HandObservation
from gesture_mouse.overlay import render_preview


def _observation():
    points = tuple((0.3 + (i % 5) * 0.07, 0.3 + (i // 5) * 0.06, 0.0) for i in range(21))
    return HandObservation(normalized=points, world=points)


def _features():
    return HandFeatures(
        palm=(0.44, 0.42),
        pinch_ratio=0.2,
        fingers=(False, True, True, True, False),
    )


def test_preview_returns_new_image_and_never_mutates_camera_frame():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    out = render_preview(frame, None, None, "no_hand", Settings())

    assert out.shape == frame.shape
    assert out.dtype == np.uint8
    assert out is not frame
    assert np.any(out != frame)
    assert not np.any(frame)


@pytest.mark.parametrize(
    "status", ["move", "pinch", "drag", "drag_paused", "paused", "hold", "waiting", "no_hand"]
)
def test_preview_supports_every_gesture_status(status):
    frame = np.full((480, 640, 3), 40, dtype=np.uint8)

    out = render_preview(
        frame,
        _observation(),
        _features(),
        status,
        Settings(),
        cursor_position=(123, 456),
        fps=24.5,
    )

    assert out.shape == frame.shape
    assert out.dtype == np.uint8
    assert np.any(out != frame)


def test_landmarks_can_be_disabled_but_hand_overlay_still_accepts_missing_features():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    disabled = Settings(show_landmarks=False)

    out_disabled = render_preview(frame, _observation(), _features(), "move", disabled)
    out_missing = render_preview(frame, _observation(), None, "move", Settings())

    assert out_disabled.shape == frame.shape
    assert out_missing.shape == frame.shape
    assert np.any(out_disabled != frame)
    assert np.any(out_missing != frame)
