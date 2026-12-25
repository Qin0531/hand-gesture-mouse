import json
import sys

import numpy as np
import pytest

import app as app_module
from gesture_mouse.config import Settings
from gesture_mouse.gesture import HandFeatures
from gesture_mouse.tracker import ModelError


def test_config_error_is_reported_before_touching_camera(tmp_path, capsys, monkeypatch):
    bad = tmp_path / "config.json"
    bad.write_text(json.dumps({"sensitivity": 0}), encoding="utf-8")

    def should_not_run(*args, **kwargs):
        raise AssertionError("run() must not be called with an invalid config")

    monkeypatch.setattr(app_module, "run", should_not_run)
    code = app_module.main(["--config", str(bad), "--no-preview"])

    assert code == 2
    err = capsys.readouterr().err
    assert "配置错误" in err
    assert "sensitivity" in err


def test_list_cameras_prints_detected_indices(monkeypatch, capsys):
    monkeypatch.setattr(app_module, "list_cameras", lambda: [0, 2])

    code = app_module.main(["--list-cameras"])

    assert code == 0
    out = capsys.readouterr().out
    assert "0" in out and "2" in out


def test_list_cameras_with_no_devices_returns_nonzero(monkeypatch, capsys):
    monkeypatch.setattr(app_module, "list_cameras", lambda: [])

    code = app_module.main(["--list-cameras"])

    assert code == 1
    assert "未发现可用摄像头" in capsys.readouterr().err


@pytest.mark.parametrize("no_preview", [False, True])
def test_cli_overrides_are_applied_before_run(tmp_path, monkeypatch, no_preview):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"preview": True}), encoding="utf-8")
    captured = {}

    def fake_run(settings, model_path, duration):
        captured.update(settings=settings, model_path=model_path, duration=duration)

    monkeypatch.setattr(app_module, "run", fake_run)
    argv = ["--config", str(config), "--camera", "2", "--duration", "1.5"]
    if no_preview:
        argv.append("--no-preview")
    code = app_module.main(argv)

    assert code == 0
    assert captured["settings"].camera_index == 2
    assert captured["settings"].preview is (not no_preview)
    assert captured["duration"] == 1.5


def test_runtime_model_error_is_reported_in_chinese(monkeypatch, tmp_path, capsys):
    config = tmp_path / "config.json"
    config.write_text("{}", encoding="utf-8")

    def fail(*args, **kwargs):
        raise ModelError("缺少 MediaPipe，请先运行 setup.bat 安装依赖。")

    monkeypatch.setattr(app_module, "run", fail)
    code = app_module.main(["--config", str(config), "--no-preview"])

    assert code == 1
    err = capsys.readouterr().err
    assert "启动失败" in err
    assert "MediaPipe" in err


def test_missing_dependency_is_reported_with_actionable_chinese_message(monkeypatch, capsys):
    monkeypatch.setattr(app_module, "_IMPORT_ERROR", ImportError("No module named 'cv2'"))

    code = app_module.main(["--list-cameras"])

    assert code == 1
    err = capsys.readouterr().err
    assert "缺少依赖" in err
    assert "setup.bat" in err


def test_runtime_exception_is_reported_without_traceback(monkeypatch, tmp_path, capsys):
    config = tmp_path / "config.json"
    config.write_text("{}", encoding="utf-8")

    def fail(*args, **kwargs):
        raise RuntimeError("预览窗口异常")

    monkeypatch.setattr(app_module, "run", fail)

    code = app_module.main(["--config", str(config), "--no-preview"])

    assert code == 1
    err = capsys.readouterr().err
    assert "运行失败" in err
    assert "预览窗口异常" in err


def test_negative_duration_is_rejected(monkeypatch, tmp_path, capsys):
    config = tmp_path / "config.json"
    config.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(app_module, "run", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not run")))

    code = app_module.main(["--config", str(config), "--duration", "-1"])

    assert code == 2
    assert "--duration" in capsys.readouterr().err


def test_open_camera_reports_actionable_error_when_all_backends_fail(monkeypatch):
    class FakeCapture:
        def isOpened(self):
            return False

        def release(self):
            pass

    monkeypatch.setattr(app_module.cv2, "VideoCapture", lambda *a, **k: FakeCapture())
    with pytest.raises(app_module.CameraError, match="无法打开摄像头 0") as error:
        app_module.open_camera(0, 640, 480)
    assert "相机隐私权限" in str(error.value)


def test_open_camera_returns_capture_after_first_frame(monkeypatch):
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    created = []
    released = []

    class FakeCapture:
        def __init__(self):
            self.reads = 0
            created.append(self)

        def isOpened(self):
            return True

        def set(self, prop, value):
            return True

        def read(self):
            self.reads += 1
            return (True, frame)

        def release(self):
            released.append(self)

    monkeypatch.setattr(app_module.cv2, "VideoCapture", lambda *a, **k: FakeCapture())
    capture = app_module.open_camera(0, 640, 480)

    assert created and capture is created[0]
    assert capture.reads >= 1
    assert not released


def test_open_camera_requests_60fps_mjpg_and_single_frame_buffer(monkeypatch):
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    created = []

    class FakeCapture:
        def __init__(self):
            self.props = []
            self.reads = 0
            created.append(self)

        def isOpened(self):
            return True

        def set(self, prop, value):
            self.props.append((prop, value))
            return True

        def read(self):
            self.reads += 1
            return (True, frame)

        def release(self):
            pass

    monkeypatch.setattr(app_module.cv2, "VideoCapture", lambda *a, **k: FakeCapture())
    capture = app_module.open_camera(0, 640, 480, fps=60, fourcc="MJPG")

    props = dict(capture.props)
    assert created and capture is created[0]
    assert props[app_module.cv2.CAP_PROP_FOURCC] == app_module.cv2.VideoWriter_fourcc(*"MJPG")
    assert props[app_module.cv2.CAP_PROP_FRAME_WIDTH] == 640
    assert props[app_module.cv2.CAP_PROP_FRAME_HEIGHT] == 480
    assert props[app_module.cv2.CAP_PROP_FPS] == 60
    assert props[app_module.cv2.CAP_PROP_BUFFERSIZE] == 1
    assert len(created) == 1
    assert sum(1 for prop, _ in capture.props if prop == app_module.cv2.CAP_PROP_FRAME_WIDTH) == 1


def test_limit_frame_width_downscales_wide_capture_but_not_standard():
    wide = np.zeros((720, 1280, 3), dtype=np.uint8)
    standard = np.zeros((480, 640, 3), dtype=np.uint8)

    resized = app_module.limit_frame_width(wide, 640)

    assert resized.shape == (360, 640, 3)
    assert app_module.limit_frame_width(standard, 640) is standard


def test_run_loop_moves_clicks_and_cleans_up_on_read_failure(monkeypatch):
    import types

    events = []

    class FakeMouse:
        def size(self):
            return (1000, 500)

        def position(self):
            return (100, 100)

        def move_to(self, x, y):
            events.append(("move", round(x), round(y)))

        def button_down(self):
            events.append(("down",))

        def button_up(self):
            events.append(("up",))

        def release(self):
            events.append(("release",))

    frames_read = 0

    class FakeCapture:
        def read(self):
            nonlocal frames_read
            if frames_read >= 6:
                return False, None
            frames_read += 1
            return True, np.zeros((480, 640, 3), dtype=np.uint8)

        def release(self):
            events.append(("camera_release",))

    def hand(palm, pinch, all_extended=False):
        fingers = (True, True, True, True, True) if all_extended else (False, True, True, True, True)
        return HandFeatures(palm=palm, pinch_ratio=pinch, fingers=fingers)

    features_sequence = iter(
        [
            hand((0.5, 0.5), 0.8),
            hand((0.6, 0.5), 0.8),
            hand((0.6, 0.5), 0.2),
            hand((0.6, 0.5), 0.2),
            hand((0.6, 0.5), 0.8),
            hand((0.6, 0.5), 0.8),
        ]
    )

    class FakeTracker:
        def __init__(self, model_path):
            pass

        def detect(self, frame, timestamp_ms):
            return [next(features_sequence)]

        def close(self):
            events.append(("tracker_close",))

    clock = [0.0]

    def fake_monotonic():
        value = clock[0]
        clock[0] += 0.1
        return value

    monkeypatch.setattr(app_module, "enable_dpi_awareness", lambda: None)
    monkeypatch.setattr(app_module, "WinMouse", FakeMouse)
    monkeypatch.setattr(app_module, "HandTracker", FakeTracker)
    monkeypatch.setattr(app_module, "open_camera", lambda *args: FakeCapture())
    monkeypatch.setattr(app_module, "extract_features", lambda feature: feature)
    monkeypatch.setattr(app_module, "time", types.SimpleNamespace(monotonic=fake_monotonic))

    with pytest.raises(app_module.CameraError, match="读取摄像头画面失败"):
        app_module.run(Settings(preview=False, sensitivity=1.0), app_module.DEFAULT_MODEL)

    moves = [event for event in events if event[0] == "move"]
    assert any(x > 100 for _, x, _ in moves)
    assert ("down",) in events
    assert ("up",) in events
    assert events.index(("down",)) < events.index(("up",))
    assert events[-3:] == [("release",), ("tracker_close",), ("camera_release",)]


def test_run_loop_drag_holds_button_moves_then_releases(monkeypatch):
    import types

    events = []

    class FakeMouse:
        def size(self):
            return (1000, 500)

        def position(self):
            return (100, 100)

        def move_to(self, x, y):
            events.append(("move", round(x), round(y)))

        def button_down(self):
            events.append(("down",))

        def button_up(self):
            events.append(("up",))

        def release(self):
            events.append(("release",))

    frames_read = 0

    class FakeCapture:
        def read(self):
            nonlocal frames_read
            if frames_read >= 11:
                return False, None
            frames_read += 1
            return True, np.zeros((480, 640, 3), dtype=np.uint8)

        def release(self):
            events.append(("camera_release",))

    def hand(palm, pinch):
        return HandFeatures(
            palm=palm,
            pinch_ratio=pinch,
            fingers=(False, True, True, True, True),
        )

    features_sequence = iter(
        [
            hand((0.5, 0.5), 0.8),
            hand((0.2, 0.5), 0.2),
            hand((0.2, 0.5), 0.2),
            hand((0.2, 0.5), 0.2),
            hand((0.2, 0.5), 0.2),
            hand((0.6, 0.5), 0.2),
            hand((0.8, 0.5), 0.2),
            hand((0.8, 0.5), 0.6),
            hand((0.8, 0.5), 0.6),
            hand((0.8, 0.5), 0.6),
            hand((0.8, 0.5), 0.6),
        ]
    )

    class FakeTracker:
        def __init__(self, model_path):
            pass

        def detect(self, frame, timestamp_ms):
            return [next(features_sequence)]

        def close(self):
            events.append(("tracker_close",))

    clock = [0.0]

    def fake_monotonic():
        value = clock[0]
        clock[0] += 0.1
        return value

    monkeypatch.setattr(app_module, "enable_dpi_awareness", lambda: None)
    monkeypatch.setattr(app_module, "WinMouse", FakeMouse)
    monkeypatch.setattr(app_module, "HandTracker", FakeTracker)
    monkeypatch.setattr(app_module, "open_camera", lambda *args: FakeCapture())
    monkeypatch.setattr(app_module, "extract_features", lambda feature: feature)
    monkeypatch.setattr(app_module, "time", types.SimpleNamespace(monotonic=fake_monotonic))

    with pytest.raises(app_module.CameraError, match="读取摄像头画面失败"):
        app_module.run(Settings(preview=False, sensitivity=1.0), app_module.DEFAULT_MODEL)

    down_index = events.index(("down",))
    up_index = events.index(("up",))
    move_indices = [index for index, event in enumerate(events) if event[0] == "move"]
    assert events.count(("down",)) == 1
    assert events.count(("up",)) == 1
    assert any(down_index < index < up_index for index in move_indices)
    assert events[-3:] == [("release",), ("tracker_close",), ("camera_release",)]


def test_run_cleanup_closes_devices_then_reports_mouse_release_failure(monkeypatch):
    import types

    events = []

    class FakeMouse:
        def size(self):
            return (1000, 500)

        def position(self):
            return (100, 100)

        def release(self):
            events.append("mouse_release_attempt")
            raise OSError("left-up failed")

    frames_read = 0

    class FakeCapture:
        def read(self):
            nonlocal frames_read
            if frames_read >= 1:
                return False, None
            frames_read += 1
            return True, np.zeros((480, 640, 3), dtype=np.uint8)

        def release(self):
            events.append("camera_release")

    class FakeTracker:
        def __init__(self, model_path):
            pass

        def detect(self, frame, timestamp_ms):
            return [HandFeatures(palm=(0.5, 0.5), pinch_ratio=0.8, fingers=(False, True, True, True, True))]

        def close(self):
            events.append("tracker_close")

    clock = [0.0]

    def fake_monotonic():
        value = clock[0]
        clock[0] += 0.1
        return value

    monkeypatch.setattr(app_module, "enable_dpi_awareness", lambda: None)
    monkeypatch.setattr(app_module, "WinMouse", FakeMouse)
    monkeypatch.setattr(app_module, "HandTracker", FakeTracker)
    monkeypatch.setattr(app_module, "open_camera", lambda *args: FakeCapture())
    monkeypatch.setattr(app_module, "extract_features", lambda feature: feature)
    monkeypatch.setattr(app_module, "time", types.SimpleNamespace(monotonic=fake_monotonic))

    with pytest.raises(OSError, match="left-up failed"):
        app_module.run(Settings(preview=False), app_module.DEFAULT_MODEL)

    assert events == ["mouse_release_attempt", "tracker_close", "camera_release"]
