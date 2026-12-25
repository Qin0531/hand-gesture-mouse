import math

import pytest

from gesture_mouse.config import Settings
from gesture_mouse.gesture import (
    GestureEngine,
    HandFeatures,
    HandObservation,
    extract_features,
)


def _hand_observation(pinched=False) -> HandObservation:
    """Synthetic 21-point hand: wrist up is negative Y, palm about 0.09 m."""
    world = [
        (0.0, 0.0, 0.0),  # 0 wrist
        (-0.02, -0.025, 0.0),
        (-0.04, -0.02, 0.0),
        (-0.06, -0.04, 0.0),
        (-0.11, -0.075, 0.0),  # 4 thumb tip
        (-0.03, -0.08, 0.0),  # 5 index MCP
        (-0.03, -0.115, 0.0),
        (-0.03, -0.14, 0.0),
        (-0.03, -0.165, 0.0),  # 8 index tip
        (0.0, -0.09, 0.0),  # 9 middle MCP
        (0.0, -0.125, 0.0),
        (0.0, -0.155, 0.0),
        (0.0, -0.185, 0.0),  # 12 middle tip
        (0.025, -0.085, 0.0),
        (0.025, -0.12, 0.0),
        (0.025, -0.147, 0.0),
        (0.025, -0.17, 0.0),  # 16 ring tip
        (0.05, -0.075, 0.0),
        (0.05, -0.105, 0.0),
        (0.05, -0.125, 0.0),
        (0.05, -0.145, 0.0),  # 20 pinky tip
    ]
    if pinched:
        world[4] = (-0.065, -0.102, 0.0)
        world[6] = (-0.034, -0.115, 0.0)
        world[7] = (-0.05, -0.12, 0.0)
        world[8] = (-0.061, -0.105, 0.0)
    normalized = tuple((0.5 + x * 2, 0.5 + y * 2, z * 2) for x, y, z in world)
    return HandObservation(normalized=normalized, world=tuple(world))


def _features(pinch=0.8, open_hand=False, palm=(0.5, 0.5), pinch_2d=None) -> HandFeatures:
    return HandFeatures(
        palm=palm,
        pinch_ratio=pinch,
        fingers=(True, True, True, True, True) if open_hand else (False, True, True, True, True),
        pinch_ratio_2d=pinch_2d,
    )


def test_extract_features_uses_palm_mcps_and_scale_invariant_pinch():
    features = extract_features(_hand_observation())

    assert features.palm == pytest.approx((0.518, 0.368), abs=1e-6)
    assert features.pinch_ratio == pytest.approx(math.hypot(0.08, 0.09) / 0.09, rel=1e-5)
    assert features.fingers == (True, True, True, True, True)
    assert features.all_extended is True

    scaled = _hand_observation()
    scaled = HandObservation(
        normalized=scaled.normalized,
        world=tuple(tuple(v * 3 for v in point) for point in scaled.world),
    )
    assert extract_features(scaled).pinch_ratio == pytest.approx(features.pinch_ratio, rel=1e-5)


def test_extract_features_detects_pinch_and_closed_palm():
    features = extract_features(_hand_observation(pinched=True))

    assert features.pinch_ratio < 0.15
    assert features.all_extended is False


def test_extract_features_reports_aspect_corrected_visual_pinch_ratio():
    open_features = extract_features(_hand_observation())
    pinched_features = extract_features(_hand_observation(pinched=True))

    assert open_features.pinch_ratio_2d == pytest.approx(
        math.hypot(0.16 * 4 / 3, 0.18) / 0.18, rel=1e-5
    )
    assert pinched_features.pinch_ratio_2d < 0.12


def test_visual_pinch_completes_click_on_release_without_holding_button():
    engine = GestureEngine(Settings())
    engine.update(_features(pinch=0.70, pinch_2d=0.70), 0.0)
    pressing = engine.update(_features(pinch=0.45, pinch_2d=0.20), 0.10)
    waiting = engine.update(_features(pinch=0.45, pinch_2d=0.20), 0.16)
    pending = engine.update(_features(pinch=0.70, pinch_2d=0.70), 0.20)
    clicked = engine.update(_features(pinch=0.70, pinch_2d=0.70), 0.28)

    assert pressing.status == "pinch" and pressing.button_down is False
    assert waiting.status == "pinch" and waiting.button_down is False and waiting.button_up is False
    assert waiting.cursor is None
    assert pending.status == "pinch" and pending.button_down is False and pending.button_up is False
    assert clicked.status == "pinch" and clicked.cursor is None
    assert clicked.button_down is True and clicked.button_up is True


def test_visual_release_ignores_stale_world_metric_and_uses_rise_from_min():
    engine = GestureEngine(Settings())
    engine.update(_features(pinch=0.80, pinch_2d=0.80), 0.0)
    engine.update(_features(pinch=0.90, pinch_2d=0.18), 0.10)
    holding = engine.update(_features(pinch=0.90, pinch_2d=0.18), 0.16)
    slightly_open = engine.update(_features(pinch=0.90, pinch_2d=0.25), 0.20)
    released = engine.update(_features(pinch=0.90, pinch_2d=0.27), 0.26)
    confirmed = engine.update(_features(pinch=0.90, pinch_2d=0.27), 0.34)

    assert holding.status == "pinch" and holding.button_down is False
    assert slightly_open.status == "pinch" and slightly_open.button_up is False
    assert released.status == "pinch" and released.cursor is None
    assert released.button_down is False and released.button_up is False
    assert confirmed.button_down is True and confirmed.button_up is True


def test_visual_release_rearms_after_short_open_hold_for_double_click():
    engine = GestureEngine(Settings())
    engine.update(_features(pinch=0.90, pinch_2d=0.80), 0.0)
    engine.update(_features(pinch=0.90, pinch_2d=0.20), 0.10)
    first_pending = engine.update(_features(pinch=0.90, pinch_2d=0.50), 0.20)
    first = engine.update(_features(pinch=0.90, pinch_2d=0.50), 0.28)
    cooling = engine.update(_features(pinch=0.90, pinch_2d=0.50), 0.34)
    still_cooling = engine.update(_features(pinch=0.90, pinch_2d=0.50), 0.40)
    rearmed = engine.update(_features(pinch=0.90, pinch_2d=0.50), 0.45)
    pressing = engine.update(_features(pinch=0.90, pinch_2d=0.20), 0.48)
    second_pending = engine.update(_features(pinch=0.90, pinch_2d=0.50), 0.56)
    second = engine.update(_features(pinch=0.90, pinch_2d=0.50), 0.64)

    assert first_pending.button_up is False
    assert first.button_down is True and first.button_up is True
    assert cooling.button_up is False and still_cooling.button_up is False
    assert rearmed.status == "move" and rearmed.button_up is False
    assert pressing.status == "pinch" and pressing.button_down is False
    assert second_pending.button_up is False
    assert second.button_down is True and second.button_up is True


def test_drag_releases_even_when_world_metric_stays_below_its_release_threshold():
    engine = GestureEngine(Settings())
    engine.update(_features(pinch=0.80, pinch_2d=0.80), 0.0)
    engine.update(_features(pinch=0.90, pinch_2d=0.20), 0.10)
    dragging = engine.update(_features(pinch=0.90, pinch_2d=0.20, palm=(0.6, 0.5)), 0.36)
    pending = engine.update(_features(pinch=0.45, pinch_2d=0.45, palm=(0.6, 0.5)), 0.40)
    released = engine.update(_features(pinch=0.45, pinch_2d=0.45, palm=(0.6, 0.5)), 0.48)

    assert dragging.status == "drag" and dragging.button_down is True
    assert pending.button_up is False and pending.status == "drag"
    assert released.button_up is True and released.status == "pinch"


def test_visual_metric_above_threshold_does_not_trigger_pinch():
    engine = GestureEngine(Settings())
    engine.update(_features(pinch=0.70, pinch_2d=0.70), 0.0)

    output = engine.update(_features(pinch=0.45, pinch_2d=0.34), 0.1)
    later = engine.update(_features(pinch=0.45, pinch_2d=0.34), 0.3)

    assert output.status == "move" and output.button_down is False and output.button_up is False
    assert later.status == "move" and later.button_down is False and later.button_up is False


def test_short_pinch_emits_one_down_up_click_and_freezes_pointer_until_release():
    engine = GestureEngine(Settings())

    waiting = engine.update(_features(pinch=0.8), 0.0)
    pressing = engine.update(_features(pinch=0.25), 0.1)
    holding = engine.update(_features(pinch=0.20), 0.16)
    still_holding = engine.update(_features(pinch=0.20), 0.30)
    pending = engine.update(_features(pinch=0.60), 0.32)
    clicked = engine.update(_features(pinch=0.60), 0.40)
    cooling = engine.update(_features(pinch=0.60), 0.46)
    still_cooling = engine.update(_features(pinch=0.60), 0.52)
    rearmed = engine.update(_features(pinch=0.60), 0.57)
    pressing_again = engine.update(_features(pinch=0.25), 0.60)
    second_pending = engine.update(_features(pinch=0.60), 0.68)
    second_click = engine.update(_features(pinch=0.60), 0.76)

    assert waiting.cursor == (0.5, 0.5)
    assert pressing.cursor is None and pressing.status == "pinch"
    assert pressing.button_down is False and pressing.button_up is False
    assert holding.button_down is False and still_holding.button_up is False
    assert holding.cursor is None and still_holding.cursor is None
    assert pending.button_down is False and pending.button_up is False
    assert clicked.button_down is True and clicked.button_up is True and clicked.cursor is None
    assert cooling.button_down is False and cooling.button_up is False and cooling.status == "pinch"
    assert still_cooling.button_up is False and still_cooling.button_down is False
    assert rearmed.status == "move" and rearmed.cursor == (0.5, 0.5)
    assert pressing_again.button_down is False
    assert second_pending.button_up is False
    assert second_click.button_down is True and second_click.button_up is True


def test_brief_pinch_before_hold_does_not_click():
    engine = GestureEngine(Settings())
    engine.update(_features(pinch=0.8), 0.0)
    engine.update(_features(pinch=0.25), 0.1)
    released = engine.update(_features(pinch=0.6), 0.12)
    again = engine.update(_features(pinch=0.25), 0.2)
    not_yet = engine.update(_features(pinch=0.25), 0.3)
    pending = engine.update(_features(pinch=0.6), 0.31)
    completed = engine.update(_features(pinch=0.6), 0.39)

    assert released.button_down is False and released.button_up is False
    assert again.button_down is False
    assert not_yet.button_down is False and not_yet.button_up is False
    assert pending.button_down is False and pending.button_up is False
    assert completed.button_down is True and completed.button_up is True


def test_hand_entering_frame_already_pinched_does_not_click_until_released():
    engine = GestureEngine(Settings())
    first = engine.update(_features(pinch=0.2), 0.0)
    second = engine.update(_features(pinch=0.2), 0.2)
    open_hand = engine.update(_features(pinch=0.7), 0.25)
    pressing = engine.update(_features(pinch=0.2), 0.34)
    before_hold = engine.update(_features(pinch=0.2), 0.39)
    pending = engine.update(_features(pinch=0.7), 0.41)
    completed = engine.update(_features(pinch=0.7), 0.49)

    assert first.button_down is False and second.button_down is False
    assert open_hand.status == "move"
    assert pressing.status == "pinch" and pressing.button_down is False
    assert before_hold.button_down is False and before_hold.button_up is False
    assert pending.button_down is False and pending.button_up is False
    assert completed.button_down is True and completed.button_up is True


def test_open_palm_must_be_held_then_pauses_and_release_needs_hold():
    engine = GestureEngine(Settings())
    engine.update(_features(pinch=0.8), 0.0)
    engine.update(_features(pinch=0.8), 0.1)
    first_open = engine.update(_features(pinch=1.2, open_hand=True), 0.2)
    still_open = engine.update(_features(pinch=1.2, open_hand=True), 0.49)
    paused = engine.update(_features(pinch=1.2, open_hand=True), 0.51)
    ignored = engine.update(_features(pinch=0.2), 0.60)
    resumed_wait = engine.update(_features(pinch=0.2), 0.67)
    resumed = engine.update(_features(pinch=0.2), 0.76)
    moved = engine.update(_features(pinch=0.6, palm=(0.4, 0.5)), 0.80)

    assert first_open.cursor is None and first_open.status == "hold"
    assert still_open.status == "hold" and still_open.button_down is False
    assert paused.status == "paused" and paused.cursor is None
    assert ignored.status == "paused" and ignored.cursor is None and ignored.button_down is False
    assert resumed_wait.status == "paused" and resumed_wait.cursor is None
    assert resumed.status == "waiting" and resumed.button_down is False and resumed.cursor is None
    assert moved.cursor == (0.4, 0.5) and moved.button_up is False


def test_brief_open_palm_flicker_never_pauses():
    engine = GestureEngine(Settings())
    engine.update(_features(pinch=0.8), 0.0)
    first = engine.update(_features(pinch=1.2, open_hand=True), 0.1)
    second = engine.update(_features(pinch=1.2, open_hand=True), 0.3)
    closed = engine.update(_features(pinch=0.8), 0.35)
    again = engine.update(_features(pinch=0.8), 0.36)

    assert first.status == "hold" and second.status == "hold"
    assert closed.status == "move" and closed.cursor == (0.5, 0.5)
    assert again.status == "move"


def test_fast_open_to_pinch_does_not_pause_or_drop_click():
    engine = GestureEngine(Settings())
    engine.update(_features(pinch=0.8), 0.0)
    open_pose = engine.update(_features(pinch=1.2, open_hand=True), 0.1)
    pinch = engine.update(_features(pinch=0.2), 0.14)
    released = engine.update(_features(pinch=0.7), 0.21)
    confirmed = engine.update(_features(pinch=0.7), 0.29)

    assert open_pose.status == "hold"
    assert pinch.status == "pinch" and pinch.button_down is False
    assert released.button_down is False and released.button_up is False
    assert confirmed.button_down is True and confirmed.button_up is True


def test_hand_lost_mid_pinch_restarts_fresh_without_buttons_while_held():
    engine = GestureEngine(Settings())
    engine.update(_features(pinch=0.8), 0.0)
    engine.update(_features(pinch=0.2), 0.1)
    lost = engine.update(None, 0.12)
    returned = engine.update(_features(pinch=0.2), 0.30)
    held = engine.update(_features(pinch=0.2), 0.50)
    opened = engine.update(_features(pinch=0.6), 0.55)
    confirmed = engine.update(_features(pinch=0.6), 0.63)

    assert lost.status == "no_hand" and lost.button_up is False and lost.cursor is None
    assert returned.button_down is False and returned.cursor is None
    assert held.button_down is False and held.cursor is None
    assert opened.button_down is False and opened.button_up is False
    assert confirmed.button_down is True and confirmed.button_up is True


def test_open_hand_with_thumb_not_extended_is_not_paused():
    engine = GestureEngine(Settings())
    engine.update(_features(pinch=0.8), 0.0)
    four = HandFeatures(palm=(0.5, 0.5), pinch_ratio=1.2, fingers=(False, True, True, True, True))
    assert engine.update(four, 0.1).status == "move"
    assert engine.update(four, 0.6).status == "move"


def test_long_pinch_starts_drag_with_button_down_only_then_moves_and_drops():
    engine = GestureEngine(Settings())
    engine.update(_features(pinch=0.8), 0.0)
    engine.update(_features(pinch=0.2), 0.1)
    holding = engine.update(_features(pinch=0.2, palm=(0.6, 0.5)), 0.3)
    still_holding = engine.update(_features(pinch=0.2, palm=(0.6, 0.5)), 0.34)
    dragging = engine.update(_features(pinch=0.2, palm=(0.6, 0.5)), 0.36)
    moved = engine.update(_features(pinch=0.2, palm=(0.65, 0.55)), 0.40)
    pending = engine.update(_features(pinch=0.6, palm=(0.7, 0.55)), 0.46)
    still_pending = engine.update(_features(pinch=0.6, palm=(0.7, 0.55)), 0.60)
    released = engine.update(_features(pinch=0.6, palm=(0.7, 0.55)), 0.69)
    after = engine.update(_features(pinch=0.6, palm=(0.7, 0.55)), 0.73)

    assert holding.status == "pinch" and holding.cursor is None
    assert holding.button_down is False and holding.button_up is False
    assert still_holding.status == "pinch" and still_holding.button_down is False
    assert dragging.status == "drag" and dragging.cursor == (0.6, 0.5)
    assert dragging.button_down is True and dragging.button_up is False
    assert moved.status == "drag" and moved.cursor == (0.65, 0.55)
    assert moved.button_down is False and moved.button_up is False
    assert pending.status == "drag" and pending.button_up is False
    assert still_pending.button_up is False and still_pending.status == "drag"
    assert released.button_up is True and released.cursor is None
    assert after.button_up is False and after.button_down is False


def test_drag_survives_brief_hand_loss_then_resumes_without_extra_down():
    engine = GestureEngine(Settings())
    engine.update(_features(pinch=0.8), 0.0)
    engine.update(_features(pinch=0.2), 0.1)
    start_drag = engine.update(_features(pinch=0.2), 0.36)
    lost = engine.update(None, 0.40)
    almost = engine.update(None, 0.50)
    back = engine.update(_features(pinch=0.2, palm=(0.7, 0.5)), 0.52)
    still_dragging = engine.update(_features(pinch=0.2, palm=(0.72, 0.5)), 0.56)
    pending = engine.update(_features(pinch=0.6, palm=(0.72, 0.5)), 0.60)
    dropped = engine.update(_features(pinch=0.6, palm=(0.72, 0.5)), 0.68)

    assert start_drag.status == "drag" and start_drag.button_down is True
    assert lost.status == "drag_paused" and lost.cursor is None and lost.button_up is False
    assert almost.status == "drag_paused" and almost.button_up is False
    assert back.status == "drag" and back.cursor == (0.7, 0.5)
    assert back.button_down is False and back.button_up is False
    assert still_dragging.status == "drag" and still_dragging.cursor == (0.72, 0.5)
    assert pending.status == "drag" and pending.button_up is False
    assert dropped.button_up is True and dropped.cursor is None


def test_drag_releases_button_when_hand_loss_exceeds_grace():
    engine = GestureEngine(Settings())
    engine.update(_features(pinch=0.8), 0.0)
    engine.update(_features(pinch=0.2), 0.1)
    engine.update(_features(pinch=0.2), 0.36)
    lost = engine.update(None, 0.40)
    almost = engine.update(None, 0.68)
    expired = engine.update(None, 0.72)
    again = engine.update(None, 0.78)
    returned = engine.update(_features(pinch=0.2), 0.90)
    opened = engine.update(_features(pinch=0.7), 0.95)
    pressing = engine.update(_features(pinch=0.2), 1.00)
    pending = engine.update(_features(pinch=0.7), 1.08)
    clicked = engine.update(_features(pinch=0.7), 1.16)

    assert lost.button_up is False and almost.button_up is False
    assert expired.button_up is True and expired.status == "no_hand"
    assert again.button_up is False
    assert returned.status == "pinch" and returned.button_down is False
    assert opened.status == "move"
    assert pressing.button_down is False
    assert pending.button_up is False
    assert clicked.button_down is True and clicked.button_up is True


def test_hand_loss_before_drag_threshold_never_presses_button():
    engine = GestureEngine(Settings())
    engine.update(_features(pinch=0.8), 0.0)
    engine.update(_features(pinch=0.2), 0.1)
    holding = engine.update(_features(pinch=0.2), 0.16)
    lost = engine.update(None, 0.20)
    almost = engine.update(None, 0.34)
    expired = engine.update(None, 0.36)
    returned = engine.update(_features(pinch=0.2), 0.40)

    assert holding.button_down is False and holding.cursor is None
    assert lost.button_up is False and almost.button_up is False and expired.button_up is False
    assert returned.button_down is False and returned.cursor is None


def test_hand_returning_on_first_frame_after_grace_still_releases_button():
    engine = GestureEngine(Settings())
    engine.update(_features(pinch=0.8), 0.0)
    engine.update(_features(pinch=0.2), 0.1)
    engine.update(_features(pinch=0.2), 0.36)
    lost = engine.update(None, 0.40)
    still_within_grace = engine.update(None, 0.68)
    returned = engine.update(_features(pinch=0.2, palm=(0.7, 0.5)), 0.72)
    next_frame = engine.update(_features(pinch=0.2, palm=(0.7, 0.5)), 0.78)

    assert lost.button_up is False and still_within_grace.button_up is False
    assert returned.button_up is True and returned.status == "no_hand" and returned.cursor is None
    assert engine.button_is_down is False
    assert next_frame.button_down is False and next_frame.button_up is False


def test_single_missing_frame_while_waiting_to_drag_does_not_require_full_release():
    engine = GestureEngine(Settings())
    engine.update(_features(pinch=0.8), 0.0)
    engine.update(_features(pinch=0.2), 0.10)
    engine.update(_features(pinch=0.2), 0.20)
    lost = engine.update(None, 0.24)
    back = engine.update(_features(pinch=0.2), 0.28)
    still_holding = engine.update(_features(pinch=0.2), 0.50)
    dragging = engine.update(_features(pinch=0.2, palm=(0.6, 0.5)), 0.54)
    released = engine.update(_features(pinch=0.6, palm=(0.6, 0.5)), 0.60)
    still_pending = engine.update(_features(pinch=0.6, palm=(0.6, 0.5)), 0.74)
    confirmed = engine.update(_features(pinch=0.6, palm=(0.6, 0.5)), 0.82)

    assert lost.status == "no_hand" and lost.button_down is False and lost.button_up is False
    assert back.status == "pinch" and back.button_down is False and back.cursor is None
    assert still_holding.status == "pinch" and still_holding.button_down is False
    assert dragging.status == "drag" and dragging.button_down is True
    assert dragging.cursor == (0.6, 0.5)
    assert released.button_up is False and released.status == "drag"
    assert still_pending.button_up is False
    assert confirmed.button_up is True


def test_brief_release_flicker_during_drag_keeps_button_down():
    engine = GestureEngine(Settings())
    engine.update(_features(pinch=0.8), 0.0)
    engine.update(_features(pinch=0.2), 0.1)
    dragging = engine.update(_features(pinch=0.2, palm=(0.6, 0.5)), 0.36)
    flick = engine.update(_features(pinch=0.6, palm=(0.62, 0.5)), 0.40)
    still_down_after_flick = engine.button_is_down
    regripped = engine.update(_features(pinch=0.2, palm=(0.62, 0.5)), 0.43)
    moved = engine.update(_features(pinch=0.2, palm=(0.66, 0.52)), 0.46)
    pending = engine.update(_features(pinch=0.6, palm=(0.66, 0.52)), 0.50)
    still_pending = engine.update(_features(pinch=0.6, palm=(0.66, 0.52)), 0.66)
    dropped = engine.update(_features(pinch=0.6, palm=(0.66, 0.52)), 0.72)

    assert dragging.button_down is True and dragging.status == "drag"
    assert flick.status == "drag" and flick.button_up is False
    assert still_down_after_flick is True
    assert regripped.status == "drag" and regripped.button_down is False
    assert regripped.cursor == (0.62, 0.5)
    assert moved.status == "drag" and moved.cursor == (0.66, 0.52)
    assert pending.button_up is False and pending.status == "drag"
    assert still_pending.button_up is False and still_pending.status == "drag"
    assert dropped.button_up is True and engine.button_is_down is False


def test_brief_open_flicker_before_short_click_does_not_fire_early():
    engine = GestureEngine(Settings())
    engine.update(_features(pinch=0.8), 0.0)
    engine.update(_features(pinch=0.2), 0.1)
    engine.update(_features(pinch=0.2), 0.2)
    flick = engine.update(_features(pinch=0.6), 0.24)
    regripped = engine.update(_features(pinch=0.2), 0.28)
    pending = engine.update(_features(pinch=0.6), 0.32)
    clicked = engine.update(_features(pinch=0.6), 0.40)

    assert flick.button_down is False and flick.button_up is False and flick.cursor is None
    assert regripped.button_down is False and regripped.button_up is False
    assert pending.button_down is False and pending.button_up is False
    assert clicked.button_down is True and clicked.button_up is True


def test_relative_release_pose_is_not_rearmed_as_a_new_drag_without_opening():
    engine = GestureEngine(Settings())
    engine.update(_features(pinch=0.9, pinch_2d=0.80), 0.0)
    engine.update(_features(pinch=0.9, pinch_2d=0.10), 0.10)
    engine.update(_features(pinch=0.9, pinch_2d=0.30), 0.20)
    clicked = engine.update(_features(pinch=0.9, pinch_2d=0.30), 0.28)
    engine.update(_features(pinch=0.9, pinch_2d=0.30), 0.34)
    held = engine.update(_features(pinch=0.9, pinch_2d=0.30), 0.45)
    still_held = engine.update(_features(pinch=0.9, pinch_2d=0.30), 0.80)
    opened = engine.update(_features(pinch=0.9, pinch_2d=0.40), 0.86)
    cooling = engine.update(_features(pinch=0.9, pinch_2d=0.40), 0.92)
    rearmed = engine.update(_features(pinch=0.9, pinch_2d=0.40), 0.98)
    fresh_pinch = engine.update(_features(pinch=0.9, pinch_2d=0.20), 1.02)
    fresh_drag = engine.update(_features(pinch=0.9, pinch_2d=0.20), 1.28)

    assert clicked.button_down is True and clicked.button_up is True
    assert held.status == "pinch" and held.cursor is None and held.button_down is False
    assert held.button_up is False
    assert still_held.status == "pinch" and still_held.button_down is False
    assert opened.status == "pinch" and opened.button_up is False
    assert cooling.button_up is False
    assert rearmed.status == "move" and rearmed.button_down is False and rearmed.button_up is False
    assert fresh_pinch.status == "pinch" and fresh_pinch.button_down is False
    assert fresh_drag.status == "drag" and fresh_drag.button_down is True


def test_relative_release_then_continued_opening_produces_only_one_click():
    engine = GestureEngine(Settings())
    engine.update(_features(pinch=0.9, pinch_2d=0.80), 0.0)
    engine.update(_features(pinch=0.9, pinch_2d=0.10), 0.10)
    engine.update(_features(pinch=0.9, pinch_2d=0.30), 0.20)
    first = engine.update(_features(pinch=0.9, pinch_2d=0.30), 0.28)
    engine.update(_features(pinch=0.9, pinch_2d=0.30), 0.34)
    engine.update(_features(pinch=0.9, pinch_2d=0.30), 0.40)
    engine.update(_features(pinch=0.9, pinch_2d=0.30), 0.45)
    while_opening_1 = engine.update(_features(pinch=0.9, pinch_2d=0.30), 0.48)
    while_opening_2 = engine.update(_features(pinch=0.9, pinch_2d=0.36), 0.52)
    fully_open = engine.update(_features(pinch=0.9, pinch_2d=0.40), 0.56)
    later = engine.update(_features(pinch=0.9, pinch_2d=0.45), 0.65)
    second_pinch = engine.update(_features(pinch=0.9, pinch_2d=0.20), 0.75)
    second_release = engine.update(_features(pinch=0.9, pinch_2d=0.40), 0.83)
    second_click = engine.update(_features(pinch=0.9, pinch_2d=0.40), 0.91)

    assert first.button_down is True and first.button_up is True
    assert while_opening_1.button_down is False and while_opening_1.button_up is False
    assert while_opening_2.button_down is False and while_opening_2.button_up is False
    assert fully_open.button_down is False and fully_open.button_up is False
    assert later.button_down is False and later.button_up is False
    assert second_pinch.status == "pinch" and second_pinch.button_down is False
    assert second_release.button_up is False
    assert second_click.button_down is True and second_click.button_up is True


def test_slow_ratio_drift_during_drag_does_not_release_button():
    engine = GestureEngine(Settings())
    engine.update(_features(pinch=0.9, pinch_2d=0.80), 0.0)
    engine.update(_features(pinch=0.9, pinch_2d=0.20), 0.10)
    dragging = engine.update(_features(pinch=0.9, pinch_2d=0.20, palm=(0.6, 0.5)), 0.36)

    drifting = []
    for step in range(1, 15):
        ratio = 0.20 + 0.02 * step
        drifting.append(engine.update(_features(pinch=0.9, pinch_2d=ratio, palm=(0.61, 0.5)), 0.36 + step * 0.30))

    assert dragging.button_down is True
    assert all(update.button_up is False for update in drifting)
    assert all(update.status == "drag" for update in drifting)
    assert engine.button_is_down is True

    opening = engine.update(_features(pinch=0.9, pinch_2d=0.62, palm=(0.61, 0.5)), 0.36 + 14 * 0.30 + 0.10)
    released = engine.update(_features(pinch=0.9, pinch_2d=0.62, palm=(0.61, 0.5)), 0.36 + 14 * 0.30 + 0.18)
    assert opening.button_up is False and opening.status == "drag"
    assert released.button_up is True and released.status == "pinch"


def test_fast_motion_visual_spike_does_not_drop_drag_before_moving_confirmation():
    engine = GestureEngine(Settings())
    engine.update(_features(pinch=0.9, pinch_2d=0.80, palm=(0.5, 0.5)), 0.0)
    engine.update(_features(pinch=0.9, pinch_2d=0.20, palm=(0.5, 0.5)), 0.10)
    for index in range(1, 6):
        t = 0.10 + index * 0.05
        update = engine.update(_features(pinch=0.9, pinch_2d=0.20, palm=(0.5 + index * 0.025, 0.5)), t)
    assert update.status == "drag" and update.button_down is True

    engine.update(_features(pinch=0.9, pinch_2d=0.50, palm=(0.65, 0.5)), 0.40)
    engine.update(_features(pinch=0.9, pinch_2d=0.50, palm=(0.675, 0.5)), 0.45)
    spike_10 = engine.update(_features(pinch=0.9, pinch_2d=0.50, palm=(0.70, 0.5)), 0.50)
    regripped = engine.update(_features(pinch=0.9, pinch_2d=0.20, palm=(0.70, 0.5)), 0.54)

    assert spike_10.status == "drag" and spike_10.button_up is False
    assert regripped.status == "drag" and regripped.button_up is False
    assert engine.button_is_down is True

    engine.update(_features(pinch=0.9, pinch_2d=0.20, palm=(0.70, 0.5)), 0.58)
    engine.update(_features(pinch=0.9, pinch_2d=0.20, palm=(0.70, 0.5)), 0.63)
    engine.update(_features(pinch=0.9, pinch_2d=0.55, palm=(0.70, 0.5)), 0.68)
    released = engine.update(_features(pinch=0.9, pinch_2d=0.55, palm=(0.70, 0.5)), 0.76)
    assert released.button_up is True


def test_real_release_during_fast_motion_waits_for_moving_confirmation():
    engine = GestureEngine(Settings())
    engine.update(_features(pinch=0.9, pinch_2d=0.80, palm=(0.5, 0.5)), 0.0)
    engine.update(_features(pinch=0.9, pinch_2d=0.20, palm=(0.5, 0.5)), 0.10)
    for index in range(1, 6):
        update = engine.update(
            _features(pinch=0.9, pinch_2d=0.20, palm=(0.5 + index * 0.025, 0.5)),
            0.10 + index * 0.05,
        )
    assert update.status == "drag" and update.button_down is True

    early = engine.update(_features(pinch=0.9, pinch_2d=0.55, palm=(0.65, 0.5)), 0.40)
    engine.update(_features(pinch=0.9, pinch_2d=0.55, palm=(0.675, 0.5)), 0.45)
    still_early = engine.update(_features(pinch=0.9, pinch_2d=0.55, palm=(0.70, 0.5)), 0.50)
    still_down_mid = engine.button_is_down
    engine.update(_features(pinch=0.9, pinch_2d=0.55, palm=(0.725, 0.5)), 0.55)
    engine.update(_features(pinch=0.9, pinch_2d=0.55, palm=(0.75, 0.5)), 0.60)
    confirmed = engine.update(_features(pinch=0.9, pinch_2d=0.55, palm=(0.775, 0.5)), 0.65)

    assert early.button_up is False and still_early.button_up is False
    assert still_early.status == "drag" and still_down_mid is True
    assert confirmed.button_up is True


def test_moving_release_confirmation_does_not_shorten_when_hand_stops():
    engine = GestureEngine(Settings())
    engine.update(_features(pinch=0.9, pinch_2d=0.80, palm=(0.5, 0.5)), 0.0)
    engine.update(_features(pinch=0.9, pinch_2d=0.20, palm=(0.5, 0.5)), 0.10)
    for index in range(1, 6):
        update = engine.update(
            _features(pinch=0.9, pinch_2d=0.20, palm=(0.5 + index * 0.025, 0.5)),
            0.10 + index * 0.05,
        )
    assert update.status == "drag" and update.button_down is True

    engine.update(_features(pinch=0.9, pinch_2d=0.55, palm=(0.65, 0.5)), 0.40)
    stopped = engine.update(_features(pinch=0.9, pinch_2d=0.55, palm=(0.65, 0.5)), 0.45)
    too_early = engine.update(_features(pinch=0.9, pinch_2d=0.55, palm=(0.65, 0.5)), 0.50)
    confirmed = engine.update(_features(pinch=0.9, pinch_2d=0.55, palm=(0.65, 0.5)), 0.62)

    assert stopped.button_up is False and too_early.button_up is False
    assert too_early.status == "drag"
    assert confirmed.button_up is True
