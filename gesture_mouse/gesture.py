from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Sequence

from .config import Settings

Point3 = tuple[float, float, float]
Point2 = tuple[float, float]
PALM_POINTS = (0, 5, 9, 13, 17)
FINGER_PIP = (2, 6, 10, 14, 18)
FINGER_TIP = (4, 8, 12, 16, 20)
_TIME_EPSILON = 1e-9


def _held_for(now: float, since: float, duration: float) -> bool:
    return now - since + _TIME_EPSILON >= duration


@dataclass(frozen=True)
class HandObservation:
    normalized: tuple[Point3, ...]
    world: tuple[Point3, ...]
    aspect: float = 4.0 / 3.0


@dataclass(frozen=True)
class HandFeatures:
    palm: Point2
    pinch_ratio: float
    fingers: tuple[bool, bool, bool, bool, bool]
    pinch_ratio_2d: float | None = None

    @property
    def all_extended(self) -> bool:
        return all(self.fingers)


@dataclass(frozen=True)
class GestureOutput:
    cursor: Point2 | None = None
    button_down: bool = False
    button_up: bool = False
    status: str = "no_hand"


def _distance(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))


def _pinch_entering(features: HandFeatures, settings: Settings) -> bool:
    if features.pinch_ratio_2d is not None:
        return features.pinch_ratio_2d <= settings.pinch_2d_on
    return features.pinch_ratio <= settings.pinch_on


def _pinch_open_enough(features: HandFeatures, settings: Settings) -> bool:
    if features.pinch_ratio_2d is not None:
        return features.pinch_ratio_2d >= settings.pinch_2d_off
    return features.pinch_ratio >= settings.pinch_off


def extract_features(observation: HandObservation) -> HandFeatures:
    normalized = observation.normalized
    world = observation.world
    if len(normalized) != 21 or len(world) != 21:
        raise ValueError("手部关键点必须包含 21 个 normalized 和 world 点")
    palm = (
        sum(normalized[i][0] for i in PALM_POINTS) / len(PALM_POINTS),
        sum(normalized[i][1] for i in PALM_POINTS) / len(PALM_POINTS),
    )
    palm_scale = max(_distance(world[0], world[9]), 1e-6)
    pinch_ratio = _distance(world[4], world[8]) / palm_scale
    if observation.aspect <= 0:
        raise ValueError("手部观测的 aspect 必须大于 0")
    aspect = float(observation.aspect)
    tip_dx = (normalized[4][0] - normalized[8][0]) * aspect
    tip_dy = normalized[4][1] - normalized[8][1]
    palm_dx = (normalized[0][0] - normalized[9][0]) * aspect
    palm_dy = normalized[0][1] - normalized[9][1]
    palm_scale_2d = max(math.hypot(palm_dx, palm_dy), 1e-6)
    pinch_ratio_2d = math.hypot(tip_dx, tip_dy) / palm_scale_2d
    wrist = world[0]
    extended: list[bool] = []
    for pip, tip in zip(FINGER_PIP, FINGER_TIP):
        if pip == 2:
            # Opposable thumb: when extended, its tip is farther from the pinky base.
            anchor = world[17]
            extended.append(_distance(world[tip], anchor) > 1.05 * _distance(world[pip], anchor))
        else:
            extended.append(_distance(world[tip], wrist) > 1.10 * _distance(world[pip], wrist))
    return HandFeatures(
        palm=palm,
        pinch_ratio=pinch_ratio,
        fingers=tuple(extended),
        pinch_ratio_2d=pinch_ratio_2d,
    )


class GestureEngine:
    """Pure, time-driven gesture state machine.

    Pinch states: wait_release -> idle -> pressing -> dragging -> await_open -> cooldown -> idle.
    No button is pressed while waiting to drag. A short pinch emits button_down and button_up
    together on release; holding through drag_hold presses the button and starts a drag.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._paused = False
        self._pinch_state = "wait_release"
        self._pinch_since = 0.0
        self._open_since: float | None = None
        self._off_since: float | None = None
        self._closed_since: float | None = None
        self._lost_since: float | None = None
        self._button_is_down = False
        self._pinch_history: deque[tuple[float, float]] = deque()
        self._leaving_since: float | None = None
        self._release_confirm_needed = 0.0
        self._last_palm: Point2 | None = None
        self._last_palm_time: float | None = None
        self._palm_speed = 0.0

    @property
    def paused(self) -> bool:
        return self._paused

    @property
    def button_is_down(self) -> bool:
        return self._button_is_down

    def _reset_after_loss(self) -> None:
        self._paused = False
        self._pinch_state = "wait_release"
        self._pinch_since = 0.0
        self._open_since = None
        self._off_since = None
        self._closed_since = None
        self._lost_since = None
        self._button_is_down = False
        self._pinch_history.clear()
        self._leaving_since = None
        self._release_confirm_needed = 0.0
        self._last_palm = None
        self._last_palm_time = None
        self._palm_speed = 0.0

    def _confirm_release(self, now: float, duration: float) -> bool:
        if self._leaving_since is None:
            self._leaving_since = now
            self._release_confirm_needed = duration
        elif duration > self._release_confirm_needed:
            self._release_confirm_needed = duration
        return _held_for(now, self._leaving_since, self._release_confirm_needed)

    def _clear_release_candidate(self) -> None:
        self._leaving_since = None
        self._release_confirm_needed = 0.0

    def update(self, features: HandFeatures | None, now: float) -> GestureOutput:
        settings = self.settings
        if (
            self._button_is_down
            and self._lost_since is not None
            and _held_for(now, self._lost_since, settings.drag_lost_grace)
        ):
            self._reset_after_loss()
            return GestureOutput(button_up=True, status="no_hand")
        if features is None:
            self._clear_release_candidate()
            self._last_palm = None
            self._last_palm_time = None
            self._palm_speed = 0.0
            if self._button_is_down:
                if self._lost_since is None:
                    self._lost_since = now
                if not _held_for(now, self._lost_since, settings.drag_lost_grace):
                    return GestureOutput(status="drag_paused")
                self._reset_after_loss()
                return GestureOutput(button_up=True, status="no_hand")
            if self._pinch_state == "pressing":
                # A brief tracker dropout while waiting to drag must not require
                # a full finger release before the next pinch can start.
                self._reset_after_loss()
                self._pinch_state = "idle"
                return GestureOutput(status="no_hand")
            self._reset_after_loss()
            return GestureOutput(status="no_hand")
        self._lost_since = None

        if self._paused:
            if features.all_extended:
                self._closed_since = None
                return GestureOutput(status="paused")
            if self._closed_since is None:
                self._closed_since = now
            if not _held_for(now, self._closed_since, settings.pause_release):
                return GestureOutput(status="paused")
            self._paused = False
            self._closed_since = None
            self._open_since = None
            self._pinch_state = "wait_release"
            self._pinch_since = 0.0
            self._off_since = None
            self._pinch_history.clear()
            self._clear_release_candidate()
            return GestureOutput(status="waiting")

        if self._last_palm is not None and self._last_palm_time is not None:
            dt = now - self._last_palm_time
            if 0 < dt <= 0.5:
                distance = math.hypot(
                    features.palm[0] - self._last_palm[0],
                    features.palm[1] - self._last_palm[1],
                )
                self._palm_speed = 0.5 * self._palm_speed + 0.5 * (distance / dt)
            else:
                self._palm_speed = 0.0
        else:
            self._palm_speed = 0.0
        self._last_palm = features.palm
        self._last_palm_time = now
        fast_motion = self._palm_speed > settings.fast_motion_speed
        release_confirm = (
            settings.pinch_release_confirm_moving
            if fast_motion
            else settings.pinch_release_confirm
        )

        entering = _pinch_entering(features, settings)
        open_enough = _pinch_open_enough(features, settings)
        state = self._pinch_state
        release_signal = False
        if state in {"pressing", "dragging"}:
            if features.pinch_ratio_2d is not None:
                ratio_2d = features.pinch_ratio_2d
                self._pinch_history.append((now, ratio_2d))
                cutoff = now - settings.pinch_2d_release_window
                while self._pinch_history and self._pinch_history[0][0] < cutoff:
                    self._pinch_history.popleft()
                if self._pinch_history:
                    recent_min = min(sample for _, sample in self._pinch_history)
                    release_signal = ratio_2d - recent_min >= settings.pinch_2d_release_delta
            else:
                release_signal = features.pinch_ratio >= settings.pinch_off
        pressed = False
        released = False
        if state == "wait_release":
            if open_enough:
                state = "idle"
        elif state == "idle":
            if entering:
                state = "pressing"
                self._pinch_since = now
                self._pinch_history.clear()
                if features.pinch_ratio_2d is not None:
                    self._pinch_history.append((now, features.pinch_ratio_2d))
                self._clear_release_candidate()
        elif state == "pressing":
            if release_signal:
                if not _held_for(now, self._pinch_since, settings.pinch_hold):
                    state = "idle"
                    self._clear_release_candidate()
                    self._pinch_history.clear()
                else:
                    if self._confirm_release(now, release_confirm):
                        pressed = True
                        released = True
                        state = "await_open"
                        self._clear_release_candidate()
                        self._pinch_history.clear()
            else:
                self._clear_release_candidate()
                if _held_for(now, self._pinch_since, settings.drag_hold):
                    state = "dragging"
                    self._button_is_down = True
                    pressed = True
        elif state == "dragging":
            if release_signal:
                if self._confirm_release(now, release_confirm):
                    self._button_is_down = False
                    released = True
                    state = "await_open"
                    self._clear_release_candidate()
                    self._pinch_history.clear()
            else:
                self._clear_release_candidate()
        elif state == "await_open":
            if open_enough:
                state = "cooldown"
                self._off_since = now
        elif state == "cooldown":
            if not open_enough:
                state = "await_open"
                self._off_since = None
            elif self._off_since is None:
                self._off_since = now
            elif _held_for(now, self._off_since, settings.pinch_release):
                state = "idle"
                self._off_since = None
        self._pinch_state = state

        if features.all_extended and state == "idle":
            if self._open_since is None:
                self._open_since = now
            if _held_for(now, self._open_since, settings.pause_hold):
                self._paused = True
                self._open_since = None
                self._closed_since = None
                self._pinch_state = "wait_release"
                self._off_since = None
                self._pinch_history.clear()
                self._clear_release_candidate()
                return GestureOutput(status="paused")
        else:
            self._open_since = None

        if released:
            return GestureOutput(button_down=pressed, button_up=True, status="pinch")
        if state == "dragging":
            return GestureOutput(cursor=features.palm, button_down=pressed, status="drag")
        if state in {"pressing", "cooldown", "await_open"}:
            return GestureOutput(status="pinch")
        if state == "wait_release" and entering:
            return GestureOutput(status="pinch")
        if features.all_extended and self._open_since is not None:
            return GestureOutput(status="hold")
        return GestureOutput(cursor=features.palm, status="move")
