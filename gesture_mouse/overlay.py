from __future__ import annotations

import cv2
import numpy as np

from .config import Settings
from .gesture import HandFeatures, HandObservation

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)

_STATUS_STYLES = {
    "move": ("MOVE", "Palm moves the cursor", (115, 235, 135)),
    "pinch": ("PINCH", "Release = click, hold = drag", (70, 190, 255)),
    "drag": ("DRAGGING", "Move palm; release to drop", (70, 85, 255)),
    "drag_paused": ("HAND LOST", "Show hand again or auto-release", (0, 190, 255)),
    "paused": ("PAUSED", "Lower or fold fingers to resume", (0, 210, 255)),
    "hold": ("HOLD OPEN PALM", "Five fingers open = pause", (0, 210, 255)),
    "waiting": ("GET READY", "Separate thumb and index finger", (255, 200, 90)),
    "no_hand": ("NO HAND", "Show one hand to the camera", (185, 190, 200)),
}


def _panel(image: np.ndarray, x1: int, y1: int, x2: int, y2: int, alpha: float) -> None:
    height, width = image.shape[:2]
    x1, x2 = max(0, x1), min(width, x2)
    y1, y2 = max(0, y1), min(height, y2)
    if x1 >= x2 or y1 >= y2:
        return
    region = image[y1:y2, x1:x2]
    dark = np.full_like(region, (22, 26, 34))
    image[y1:y2, x1:x2] = cv2.addWeighted(region, 1.0 - alpha, dark, alpha, 0)


def render_preview(
    frame_bgr: np.ndarray,
    observation: HandObservation | None,
    features: HandFeatures | None,
    status: str,
    settings: Settings,
    cursor_position: tuple[int, int] | None = None,
    fps: float | None = None,
) -> np.ndarray:
    canvas = frame_bgr.copy()
    height, width = canvas.shape[:2]
    title, subtitle, accent = _STATUS_STYLES.get(status, ("GESTURE", status, (220, 225, 235)))

    _panel(canvas, 0, 0, width, 76, 0.72)
    _panel(canvas, 0, height - 44, width, height, 0.72)
    cv2.rectangle(canvas, (0, 0), (6, 75), accent, -1)
    cv2.putText(canvas, title, (20, 35), cv2.FONT_HERSHEY_DUPLEX, 0.78, accent, 2, cv2.LINE_AA)
    cv2.putText(canvas, subtitle, (20, 61), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (235, 239, 244), 1, cv2.LINE_AA)

    if fps is not None:
        fps_text = f"{fps:4.1f} FPS"
        (text_width, _), _ = cv2.getTextSize(fps_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.putText(
            canvas, fps_text, (width - text_width - 16, 28),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (205, 212, 222), 1, cv2.LINE_AA,
        )
    if cursor_position is not None:
        cursor_text = f"cursor {cursor_position[0]}, {cursor_position[1]}"
        (text_width, _), _ = cv2.getTextSize(cursor_text, cv2.FONT_HERSHEY_SIMPLEX, 0.43, 1)
        cv2.putText(
            canvas, cursor_text, (width - text_width - 16, 55),
            cv2.FONT_HERSHEY_SIMPLEX, 0.43, (205, 212, 222), 1, cv2.LINE_AA,
        )

    if observation is not None and settings.show_landmarks:
        points = [
            (int(round(point[0] * width)), int(round(point[1] * height)))
            for point in observation.normalized
        ]
        bone_color = (110, 185, 160) if status in {"move", "pinch", "waiting"} else (70, 200, 235)
        for start, end in HAND_CONNECTIONS:
            cv2.line(canvas, points[start], points[end], bone_color, 2, cv2.LINE_AA)
        for index, point in enumerate(points):
            tip = index in {4, 8}
            cv2.circle(canvas, point, 5 if tip else 3, accent if tip else (235, 242, 247), -1, cv2.LINE_AA)
        if features is not None:
            center = (
                int(round(features.palm[0] * width)),
                int(round(features.palm[1] * height)),
            )
            cv2.circle(canvas, center, 11, (245, 250, 255), 2, cv2.LINE_AA)
            cv2.circle(canvas, center, 3, accent, -1, cv2.LINE_AA)
            if features.pinch_ratio <= settings.pinch_on:
                pinch_color = (70, 75, 255)
            elif features.pinch_ratio < settings.pinch_off:
                pinch_color = (0, 190, 255)
            else:
                pinch_color = (235, 240, 245)
            cv2.line(canvas, points[4], points[8], pinch_color, 2, cv2.LINE_AA)

    legend = "Pinch: click  |  Hold pinch: drag  |  Open palm: pause  |  q / Esc: quit"
    cv2.putText(
        canvas, legend, (16, height - 16), cv2.FONT_HERSHEY_SIMPLEX,
        0.46, (235, 239, 245), 1, cv2.LINE_AA,
    )
    return canvas
