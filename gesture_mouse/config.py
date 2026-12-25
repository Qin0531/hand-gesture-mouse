from __future__ import annotations

import json
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any


class ConfigError(ValueError):
    """Raised when the user's configuration cannot be used."""


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate(settings: "Settings") -> None:
    rules = (
        ("camera_index", settings.camera_index >= 0, "camera_index 不能为负数"),
        (
            "camera_width",
            160 <= settings.camera_width <= 3840,
            "camera_width 必须在 160 到 3840 之间",
        ),
        (
            "camera_height",
            120 <= settings.camera_height <= 2160,
            "camera_height 必须在 120 到 2160 之间",
        ),
        (
            "camera_fps",
            15 <= settings.camera_fps <= 240,
            "camera_fps 必须在 15 到 240 之间",
        ),
        (
            "camera_fourcc",
            settings.camera_fourcc == "AUTO"
            or (
                len(settings.camera_fourcc) == 4
                and settings.camera_fourcc.isascii()
                and settings.camera_fourcc.isalnum()
            ),
            "camera_fourcc 必须是 4 位字母数字代码或 AUTO",
        ),
        ("sensitivity", settings.sensitivity > 0, "sensitivity 必须大于 0"),
        ("min_cutoff", settings.min_cutoff > 0, "min_cutoff 必须大于 0"),
        ("beta", settings.beta >= 0, "beta 不能为负数"),
        ("d_cutoff", settings.d_cutoff > 0, "d_cutoff 必须大于 0"),
        ("pinch_hold", settings.pinch_hold >= 0, "pinch_hold 不能为负数"),
        ("pinch_release", settings.pinch_release >= 0, "pinch_release 不能为负数"),
        (
            "pinch_release_confirm",
            settings.pinch_release_confirm >= 0,
            "pinch_release_confirm 不能为负数",
        ),
        ("fast_motion_speed", settings.fast_motion_speed > 0, "fast_motion_speed 必须大于 0"),
        (
            "pinch_release_confirm_moving",
            settings.pinch_release_confirm_moving >= settings.pinch_release_confirm,
            "pinch_release_confirm_moving 必须不小于 pinch_release_confirm",
        ),
        ("drag_lost_grace", settings.drag_lost_grace >= 0, "drag_lost_grace 不能为负数"),
        (
            "drag_hold",
            settings.drag_hold >= settings.pinch_hold,
            "drag_hold 必须不小于 pinch_hold",
        ),
        ("pause_hold", settings.pause_hold > 0, "pause_hold 必须大于 0"),
        ("pause_release", settings.pause_release >= 0, "pause_release 不能为负数"),
        ("pinch_on", settings.pinch_on > 0, "pinch_on 必须大于 0"),
        (
            "pinch_off",
            settings.pinch_on < settings.pinch_off,
            "pinch_on 必须小于 pinch_off",
        ),
        ("pinch_2d_on", settings.pinch_2d_on > 0, "pinch_2d_on 必须大于 0"),
        (
            "pinch_2d_off",
            settings.pinch_2d_on < settings.pinch_2d_off,
            "pinch_2d_on 必须小于 pinch_2d_off",
        ),
        (
            "pinch_2d_release_delta",
            settings.pinch_2d_release_delta > 0,
            "pinch_2d_release_delta 必须大于 0",
        ),
        (
            "pinch_2d_release_window",
            settings.pinch_2d_release_window > 0,
            "pinch_2d_release_window 必须大于 0",
        ),
    )
    for _name, valid, message in rules:
        if not valid:
            raise ConfigError(message)


def _validate_types(values: dict[str, Any]) -> None:
    expected_types = {
        field.name: (
            bool
            if field.name in {"mirror", "preview", "show_landmarks"}
            else int
            if field.name in {"camera_index", "camera_width", "camera_height", "camera_fps"}
            else str
            if field.name == "camera_fourcc"
            else float
        )
        for field in fields(Settings)
    }
    for name, value in values.items():
        expected = expected_types[name]
        if expected is bool:
            valid = isinstance(value, bool)
            description = "布尔值"
        elif expected is int:
            valid = isinstance(value, int) and not isinstance(value, bool)
            description = "整数"
        elif expected is str:
            valid = isinstance(value, str)
            description = "字符串"
        else:
            valid = _number(value)
            description = "数字"
        if not valid:
            raise ConfigError(f"{name} 必须是{description}")


@dataclass(frozen=True)
class Settings:
    camera_index: int = 0
    camera_width: int = 640
    camera_height: int = 480
    camera_fps: int = 60
    camera_fourcc: str = "MJPG"
    mirror: bool = True
    preview: bool = True
    show_landmarks: bool = True
    sensitivity: float = 1.8
    min_cutoff: float = 1.2
    beta: float = 0.02
    d_cutoff: float = 1.0
    pinch_on: float = 0.32
    pinch_off: float = 0.50
    pinch_2d_on: float = 0.32
    pinch_2d_off: float = 0.34
    pinch_2d_release_delta: float = 0.08
    pinch_2d_release_window: float = 0.35
    pinch_hold: float = 0.06
    pinch_release: float = 0.10
    pinch_release_confirm: float = 0.08
    fast_motion_speed: float = 0.35
    pinch_release_confirm_moving: float = 0.22
    drag_hold: float = 0.25
    drag_lost_grace: float = 0.30
    pause_hold: float = 0.30
    pause_release: float = 0.15

    def __post_init__(self) -> None:
        _validate_types({field.name: getattr(self, field.name) for field in fields(self)})
        _validate(self)


def load_settings(path: Path | str | None = None) -> Settings:
    if path is None:
        return Settings()
    config_path = Path(path)
    if not config_path.exists():
        raise ConfigError(f"找不到配置文件: {config_path}")
    try:
        payload = json.loads(config_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigError(f"配置文件不是有效的 JSON: {config_path} ({exc.msg})") from exc
    except OSError as exc:
        raise ConfigError(f"无法读取配置文件: {config_path} ({exc})") from exc
    if not isinstance(payload, dict):
        raise ConfigError("配置文件顶层必须是对象")
    allowed = {field.name for field in fields(Settings)}
    unknown = set(payload) - allowed
    if unknown:
        raise ConfigError(f"配置文件 {config_path}: 未知配置项: {', '.join(sorted(unknown))}")
    try:
        return Settings(**payload)
    except ConfigError as exc:
        raise ConfigError(f"配置文件 {config_path}: {exc}") from exc
