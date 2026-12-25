from __future__ import annotations

import argparse
import ctypes
import dataclasses
import os
import sys
import time
from pathlib import Path
from typing import Sequence

_IMPORT_ERROR: ImportError | None = None
try:
    import cv2

    from gesture_mouse.config import ConfigError, Settings, load_settings
    from gesture_mouse.filters import OneEuroFilter
    from gesture_mouse.gesture import GestureEngine, extract_features
    from gesture_mouse.overlay import render_preview
    from gesture_mouse.pointer import RelativePointer
    from gesture_mouse.tracker import HandTracker, ModelError
    from gesture_mouse.winmouse import WinMouse, enable_dpi_awareness
except ImportError as exc:
    _IMPORT_ERROR = exc
    cv2 = None

ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "config.json"
DEFAULT_MODEL = ROOT / "models" / "hand_landmarker.task"
WINDOW_NAME = "MediaPipe Gesture Mouse"
_VK_ESCAPE = 0x1B


class CameraError(RuntimeError):
    pass


def list_cameras(max_index: int = 5) -> list[int]:
    found: list[int] = []
    for index in range(max_index):
        for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):
            try:
                capture = cv2.VideoCapture(index, backend)
            except Exception:
                continue
            try:
                if capture.isOpened():
                    found.append(index)
                    break
            finally:
                capture.release()
    return found


def _configure_capture(capture, width: int, height: int, fps: int, fourcc: str) -> None:
    if fourcc != "AUTO":
        capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    capture.set(cv2.CAP_PROP_FPS, fps)
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)


def limit_frame_width(frame_bgr, target_width: int):
    width = frame_bgr.shape[1]
    if width <= target_width:
        return frame_bgr
    height = frame_bgr.shape[0]
    target_height = max(1, int(round(height * target_width / width)))
    return cv2.resize(frame_bgr, (int(target_width), target_height), interpolation=cv2.INTER_AREA)


def open_camera(
    index: int,
    width: int,
    height: int,
    fps: int = 60,
    fourcc: str = "MJPG",
) -> cv2.VideoCapture:
    fourcc_attempts = ["AUTO"] if fourcc == "AUTO" else [fourcc, "AUTO"]
    for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):
        for code in fourcc_attempts:
            capture = None
            try:
                capture = cv2.VideoCapture(index, backend)
                if not capture.isOpened():
                    capture.release()
                    capture = None
                    continue
                _configure_capture(capture, width, height, fps, code)
                for _ in range(12):
                    ok, frame = capture.read()
                    if ok and frame is not None:
                        return capture
                    time.sleep(0.02)
            except Exception:
                pass
            if capture is not None:
                capture.release()
    raise CameraError(
        f"无法打开摄像头 {index}。请确认摄像头已连接、未被其他应用占用，"
        "并检查相机隐私权限：在 Windows 设置 > 隐私和安全性 > 相机 中允许桌面应用访问；"
        "也可以运行 app.py --list-cameras 查看可用索引。"
    )


def run(settings: Settings, model_path: Path, duration: float = 0.0) -> None:
    enable_dpi_awareness()
    mouse: WinMouse | None = None
    tracker: HandTracker | None = None
    capture: cv2.VideoCapture | None = None
    preview_open = False
    try:
        mouse = WinMouse()
        screen_width, screen_height = mouse.size()
        pointer = RelativePointer(
            screen_width,
            screen_height,
            settings.sensitivity,
            start=mouse.position(),
        )
        engine = GestureEngine(settings)
        smoother_x = OneEuroFilter(settings.min_cutoff, settings.beta, settings.d_cutoff)
        smoother_y = OneEuroFilter(settings.min_cutoff, settings.beta, settings.d_cutoff)
        tracker = HandTracker(model_path)
        print("正在打开摄像头...", flush=True)
        capture = open_camera(
            settings.camera_index,
            settings.camera_width,
            settings.camera_height,
            settings.camera_fps,
            settings.camera_fourcc,
        )

        if settings.preview:
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            preview_open = True

        print("MediaPipe 手势鼠标已启动。")
        try:
            actual_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            actual_fps = float(capture.get(cv2.CAP_PROP_FPS))
            print(
                f"摄像头模式: {actual_width}×{actual_height} @ {actual_fps:.0f} fps"
                f"（请求 {settings.camera_width}×{settings.camera_height} @ {settings.camera_fps} fps, "
                f"{settings.camera_fourcc}）"
            )
        except Exception:
            pass
        print("短捏拇指食指 = 单击；捏住约 0.25 秒后移动 = 拖动，松开 = 放下；张开五指 = 暂停。")
        print("移动时让拇指和食指分开，其余手指自然放松、稍微弯曲（不要把五指全部伸直）。")
        if settings.preview:
            print("预览出现后，请先切换到要操作的应用，再移动手掌。")
        user32 = ctypes.windll.user32 if os.name == "nt" else None
        if user32 is not None:
            user32.GetAsyncKeyState(_VK_ESCAPE)
        poll_key = getattr(cv2, "pollKey", None)

        started = time.monotonic()
        last_frame_time = started
        fps = 0.0
        preview_sized = False
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                raise CameraError("读取摄像头画面失败。请检查摄像头是否被其他程序占用，然后重新启动。")
            frame = limit_frame_width(frame, settings.camera_width)
            if settings.mirror:
                frame = cv2.flip(frame, 1)
            now = time.monotonic()
            elapsed = now - started
            observations = tracker.detect(frame, int(elapsed * 1000))
            observation = observations[0] if observations else None
            features = extract_features(observation) if observation is not None else None
            output = engine.update(features, now)

            if output.button_down:
                mouse.button_down()
            if output.cursor is not None:
                if not pointer.has_anchor:
                    pointer.sync(mouse.position())
                smooth_x = smoother_x.filter(output.cursor[0], now)
                smooth_y = smoother_y.filter(output.cursor[1], now)
                target = pointer.apply((smooth_x, smooth_y))
                if target is not None:
                    mouse.move_to(*target)
            else:
                pointer.reset_anchor()
                smoother_x.reset()
                smoother_y.reset()
            if output.button_up:
                mouse.button_up()

            if settings.preview:
                if not preview_sized:
                    cv2.resizeWindow(WINDOW_NAME, frame.shape[1], frame.shape[0])
                    preview_sized = True
                delta = now - last_frame_time
                last_frame_time = now
                if delta > 0:
                    current_fps = 1.0 / delta
                    fps = current_fps if fps == 0.0 else fps * 0.9 + current_fps * 0.1
                preview = render_preview(
                    frame,
                    observation,
                    features,
                    output.status,
                    settings,
                    cursor_position=pointer.position,
                    fps=fps,
                )
                cv2.imshow(WINDOW_NAME, preview)
                key = (poll_key() if poll_key is not None else cv2.waitKey(1)) & 0xFF
                if key in (27, ord("q")):
                    break
                try:
                    if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except cv2.error:
                    break
            if user32 is not None and (user32.GetAsyncKeyState(_VK_ESCAPE) & 0x8001):
                break
            if duration > 0 and elapsed >= duration:
                break
    finally:
        mouse_release_error: OSError | None = None
        try:
            if mouse is not None:
                try:
                    mouse.release()
                except OSError as exc:
                    mouse_release_error = exc
        finally:
            if tracker is not None:
                tracker.close()
            if capture is not None:
                capture.release()
            if preview_open:
                try:
                    cv2.destroyAllWindows()
                except cv2.error:
                    pass
        if mouse_release_error is not None:
            raise OSError(
                f"退出时释放左键失败，请用真实鼠标单击一次确认左键已松开：{mouse_release_error}"
            ) from mouse_release_error


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MediaPipe 摄像头手势鼠标")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="配置文件路径")
    parser.add_argument("--camera", type=int, default=None, help="覆盖摄像头索引")
    parser.add_argument("--no-preview", action="store_true", help="不显示预览窗口")
    parser.add_argument("--no-landmarks", action="store_true", help="预览中不画手部骨架")
    parser.add_argument("--duration", type=float, default=0.0, help="运行指定秒数后自动退出（0 为不限制）")
    parser.add_argument("--list-cameras", action="store_true", help="列出可打开的摄像头索引")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="手部模型路径")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if _IMPORT_ERROR is not None:
        name = getattr(_IMPORT_ERROR, "name", None)
        detail = f"{name}: {_IMPORT_ERROR}" if name else str(_IMPORT_ERROR)
        print(
            f"启动失败: 缺少依赖或依赖无法加载（{detail}）。"
            "请先双击 setup.bat 安装或修复环境后重试。",
            file=sys.stderr,
        )
        return 1
    if args.list_cameras:
        cameras = list_cameras()
        if cameras:
            print("可用摄像头索引: " + ", ".join(str(index) for index in cameras))
            return 0
        print("未发现可用摄像头。请检查连接、占用和 Windows 相机隐私权限。", file=sys.stderr)
        return 1

    try:
        settings = load_settings(args.config)
        overrides: dict[str, object] = {}
        if args.camera is not None:
            overrides["camera_index"] = args.camera
        if args.no_preview:
            overrides["preview"] = False
        if args.no_landmarks:
            overrides["show_landmarks"] = False
        if overrides:
            settings = dataclasses.replace(settings, **overrides)
    except ConfigError as exc:
        print(f"配置错误: {exc}", file=sys.stderr)
        return 2
    if args.duration < 0:
        print("配置错误: --duration 不能为负数", file=sys.stderr)
        return 2

    try:
        run(settings, args.model, args.duration)
    except KeyboardInterrupt:
        print("已停止。")
        return 0
    except (ModelError, CameraError) as exc:
        print(f"启动失败: {exc}", file=sys.stderr)
        return 1
    except (OSError, RuntimeError, cv2.error) as exc:
        print(f"运行失败: {exc}。请重新启动；如果问题持续，请运行 setup.bat 检查环境。", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
