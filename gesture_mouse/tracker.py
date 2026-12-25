from __future__ import annotations

import shutil
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from .gesture import HandObservation

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
MODEL_FILENAME = "hand_landmarker.task"
_MODEL_MIN_BYTES = 7_000_000
# MediaPipe 0.10.35 and 1.5.0 block ~42 s in MpHandLandmarkerClose on Windows.
# Keep closed native objects alive so Python's finalizer cannot block shutdown;
# the OS reclaims the native graph/handles when this short-lived process exits.
_DEFERRED_RELEASE: list[object] = []


class ModelError(RuntimeError):
    """Raised when the hand landmarker model cannot be obtained or loaded."""


def _download_file(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "gesture-mouse/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response, partial.open("wb") as output:
            shutil.copyfileobj(response, output, length=128 * 1024)
        if partial.stat().st_size < _MODEL_MIN_BYTES:
            raise OSError("下载的模型文件不完整")
        partial.replace(destination)
    except Exception:
        partial.unlink(missing_ok=True)
        raise


def ensure_model(model_path: Path | str) -> Path:
    path = Path(model_path)
    if path.exists():
        if path.stat().st_size < _MODEL_MIN_BYTES:
            raise ModelError(
                f"模型文件不完整（{path.stat().st_size} 字节）: {path}。"
                "请删除该文件后重试，应用会自动重新下载。"
            )
        return path
    try:
        _download_file(MODEL_URL, path)
    except Exception as exc:
        raise ModelError(
            f"无法获取手部模型：{exc}。请检查网络后重试，"
            f"或手动下载 {MODEL_URL} 保存为 {path}。"
        ) from exc
    if not path.exists() or path.stat().st_size < _MODEL_MIN_BYTES:
        raise ModelError(f"下载的模型文件不完整: {path}。请检查网络后重试。")
    return path


class HandTracker:
    """Single-hand, CPU, video-mode wrapper around MediaPipe HandLandmarker."""

    def __init__(self, model_path: Path | str) -> None:
        path = ensure_model(model_path)
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions, vision
        except ImportError as exc:
            raise ModelError("缺少 MediaPipe，请先运行 setup.bat 安装依赖。") from exc
        self._mp = mp
        self._closed = False
        self._last_timestamp = -1
        self._rgb_buffer: np.ndarray | None = None
        try:
            options = vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(path)),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=1,
                min_hand_detection_confidence=0.5,
                min_hand_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self._landmarker = vision.HandLandmarker.create_from_options(options)
        except Exception as exc:
            raise ModelError(f"无法加载手部模型 {path}：{exc}。请删除模型文件后重试下载。") from exc

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> list[HandObservation]:
        if self._closed:
            raise RuntimeError("手部跟踪器已关闭")
        if (
            frame_bgr is None
            or not isinstance(frame_bgr, np.ndarray)
            or frame_bgr.ndim != 3
            or frame_bgr.shape[2] != 3
            or frame_bgr.dtype != np.uint8
        ):
            raise ValueError("输入必须是 H×W×3 的 uint8 BGR 图像")
        if self._rgb_buffer is None or self._rgb_buffer.shape != frame_bgr.shape:
            self._rgb_buffer = np.empty(frame_bgr.shape, dtype=np.uint8)
        rgb = self._rgb_buffer
        cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB, dst=rgb)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        timestamp = max(0, int(timestamp_ms))
        if timestamp <= self._last_timestamp:
            timestamp = self._last_timestamp + 1
        self._last_timestamp = timestamp
        result = self._landmarker.detect_for_video(image, timestamp)
        observations: list[HandObservation] = []
        for normalized, world in zip(result.hand_landmarks, result.hand_world_landmarks):
            if len(normalized) != 21 or len(world) != 21:
                continue
            observations.append(
                HandObservation(
                    normalized=tuple(
                        (float(p.x or 0.0), float(p.y or 0.0), float(p.z or 0.0))
                        for p in normalized
                    ),
                    world=tuple(
                        (float(p.x or 0.0), float(p.y or 0.0), float(p.z or 0.0))
                        for p in world
                    ),
                    aspect=float(frame_bgr.shape[1]) / float(frame_bgr.shape[0]),
                )
            )
        return observations

    def close(self) -> None:
        if not self._closed:
            _DEFERRED_RELEASE.append(self._landmarker)
            self._landmarker = None
            self._closed = True
