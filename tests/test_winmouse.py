import os

import pytest

from gesture_mouse.winmouse import (
    LEFT_DOWN,
    LEFT_UP,
    WinMouse,
    enable_dpi_awareness,
    to_absolute,
)


def test_absolute_coordinate_spans_zero_to_65535():
    assert to_absolute(0, 1600) == 0
    assert to_absolute(1599, 1600) == 65535
    assert to_absolute(799.5, 1600) == 32768
    assert to_absolute(0, 1) == 0


@pytest.mark.skipif(os.name != "nt", reason="Windows SendInput backend")
def test_backend_reports_positive_screen_and_valid_cursor_position():
    enable_dpi_awareness()
    enable_dpi_awareness()  # idempotent
    mouse = WinMouse()
    width, height = mouse.size()
    x, y = mouse.position()

    assert width > 1 and height > 1
    assert 0 <= x < width and 0 <= y < height


@pytest.mark.skipif(os.name != "nt", reason="Windows SendInput backend")
def test_click_always_releases_left_button_even_if_down_fails(monkeypatch):
    mouse = WinMouse()
    calls = []

    def fake_send(flags):
        calls.append(flags)
        if flags == LEFT_DOWN:
            raise OSError("injected failure")

    monkeypatch.setattr(mouse, "_send_flags", fake_send)
    with pytest.raises(OSError):
        mouse.click()
    assert calls == [LEFT_DOWN, LEFT_UP]


@pytest.mark.skipif(os.name != "nt", reason="Windows SendInput backend")
def test_normal_click_order_and_repeatable_release(monkeypatch):
    mouse = WinMouse()
    calls = []
    monkeypatch.setattr(mouse, "_send_flags", lambda flags: calls.append(flags))

    mouse.click()
    mouse.release()
    mouse.release()

    assert calls == [LEFT_DOWN, LEFT_UP, LEFT_UP, LEFT_UP]


@pytest.mark.skipif(os.name != "nt", reason="Windows SendInput backend")
def test_explicit_button_down_and_up_allow_a_held_drag(monkeypatch):
    mouse = WinMouse()
    calls = []
    monkeypatch.setattr(mouse, "_send_flags", lambda flags: calls.append(flags))

    mouse.button_down()
    mouse.button_up()

    assert calls == [LEFT_DOWN, LEFT_UP]


@pytest.mark.skipif(os.name != "nt", reason="Windows SendInput backend")
def test_release_reports_failure_instead_of_swallowing_it(monkeypatch):
    mouse = WinMouse()

    def fail_on_up(flags):
        if flags == LEFT_UP:
            raise OSError("left-up failed")

    monkeypatch.setattr(mouse, "_send_flags", fail_on_up)
    with pytest.raises(OSError, match="left-up failed"):
        mouse.release()
