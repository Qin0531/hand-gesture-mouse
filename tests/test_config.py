import json

import pytest

from gesture_mouse.config import ConfigError, Settings, load_settings


def test_defaults_match_approved_mapping():
    settings = Settings()

    assert settings.camera_index == 0
    assert settings.camera_width == 640
    assert settings.camera_height == 480
    assert settings.camera_fps == 60
    assert settings.camera_fourcc == "MJPG"
    assert settings.mirror is True
    assert settings.preview is True
    assert settings.sensitivity == 1.8
    assert settings.min_cutoff == 1.2
    assert settings.beta == 0.02
    assert settings.d_cutoff == 1.0
    assert settings.pinch_on == 0.32
    assert settings.pinch_off == 0.50
    assert settings.pinch_2d_on == 0.32
    assert settings.pinch_2d_off == 0.34
    assert settings.pinch_2d_release_delta == 0.08
    assert settings.pinch_2d_release_window == 0.35
    assert settings.pinch_hold == 0.06
    assert settings.pinch_release == 0.10
    assert settings.pinch_release_confirm == 0.08
    assert settings.fast_motion_speed == 0.35
    assert settings.pinch_release_confirm_moving == 0.22
    assert settings.drag_hold == 0.25
    assert settings.drag_lost_grace == 0.30
    assert settings.pause_hold == 0.30
    assert settings.pause_release == 0.15


def test_load_settings_overrides_only_selected_fields(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps({"sensitivity": 2.5, "mirror": False, "camera_index": 2}),
        encoding="utf-8",
    )

    settings = load_settings(path)

    assert settings.sensitivity == 2.5
    assert settings.mirror is False
    assert settings.camera_index == 2
    assert settings.pinch_on == 0.32
    assert settings.camera_width == 640


def test_load_settings_accepts_camera_fps_and_fourcc(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"camera_fps": 30, "camera_fourcc": "YUY2"}), encoding="utf-8")

    settings = load_settings(path)

    assert settings.camera_fps == 30
    assert settings.camera_fourcc == "YUY2"


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"unknown_option": 1}, "未知配置项"),
        ({"pinch_on": 0.6, "pinch_off": 0.5}, "pinch_on 必须小于 pinch_off"),
        ({"pinch_2d_on": 0.5, "pinch_2d_off": 0.4}, "pinch_2d_on 必须小于 pinch_2d_off"),
        ({"pinch_2d_release_delta": 0}, "pinch_2d_release_delta 必须大于 0"),
        ({"pinch_2d_release_window": 0}, "pinch_2d_release_window 必须大于 0"),
        ({"sensitivity": 0}, "sensitivity 必须大于 0"),
        ({"camera_index": -1}, "camera_index 不能为负数"),
        ({"camera_width": 10}, "camera_width 必须在 160 到 3840 之间"),
        ({"camera_fps": 0}, "camera_fps 必须在 15 到 240 之间"),
        ({"camera_fps": 59.5}, "camera_fps 必须是整数"),
        ({"camera_fourcc": 1}, "camera_fourcc 必须是字符串"),
        ({"camera_fourcc": "BAD"}, "camera_fourcc 必须是 4 位字母数字代码或 AUTO"),
        ({"mirror": 1}, "mirror 必须是布尔值"),
        ({"min_cutoff": True}, "min_cutoff 必须是数字"),
        ({"pinch_hold": -0.1}, "pinch_hold 不能为负数"),
        ({"pinch_release_confirm": -0.01}, "pinch_release_confirm 不能为负数"),
        ({"fast_motion_speed": 0}, "fast_motion_speed 必须大于 0"),
        ({"pinch_release_confirm_moving": 0.05}, "pinch_release_confirm_moving 必须不小于 pinch_release_confirm"),
        ({"drag_hold": 0.05}, "drag_hold 必须不小于 pinch_hold"),
        ({"drag_lost_grace": -0.1}, "drag_lost_grace 不能为负数"),
    ],
)
def test_invalid_settings_are_rejected_with_actionable_message(tmp_path, payload, message):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ConfigError, match=message):
        load_settings(path)


def test_invalid_json_and_missing_file_report_the_path(tmp_path):
    invalid = tmp_path / "broken.json"
    invalid.write_text("{not json", encoding="utf-8")
    with pytest.raises(ConfigError, match="JSON"):
        load_settings(invalid)

    missing = tmp_path / "missing.json"
    with pytest.raises(ConfigError, match="找不到配置文件"):
        load_settings(missing)


def test_non_object_json_is_rejected(tmp_path):
    path = tmp_path / "config.json"
    path.write_text("[1, 2, 3]", encoding="utf-8")

    with pytest.raises(ConfigError, match="顶层必须是对象"):
        load_settings(path)
