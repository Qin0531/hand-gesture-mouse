import pytest

from gesture_mouse.pointer import RelativePointer


def test_first_target_only_sets_anchor():
    pointer = RelativePointer(1000, 500, sensitivity=2.0, start=(100, 100))

    assert pointer.apply((0.5, 0.5)) is None
    assert pointer.position == (100, 100)


def test_moves_in_screen_direction_with_sensitivity_and_rounding():
    pointer = RelativePointer(1000, 500, sensitivity=2.0, start=(100, 100))
    pointer.apply((0.5, 0.5))

    assert pointer.apply((0.6, 0.5)) == (300, 100)
    assert pointer.apply((0.6, 0.6)) == (300, 200)
    assert pointer.apply((0.55, 0.55)) == (200, 150)
    assert pointer.position == (200, 150)


def test_clamps_at_all_screen_edges_without_losing_position():
    pointer = RelativePointer(1000, 500, sensitivity=2.0, start=(500, 250))
    pointer.apply((0.5, 0.5))

    assert pointer.apply((0.8, 0.8)) == (999, 499)
    assert pointer.apply((0.7, 0.7)) == (799, 399)
    assert pointer.apply((0.0, 0.0)) == (0, 0)
    assert pointer.apply((0.05, 0.1)) == (100, 100)


def test_reset_or_loss_prevents_jump_and_reanchors():
    pointer = RelativePointer(1000, 500, sensitivity=1.0, start=(400, 200))
    pointer.apply((0.2, 0.2))
    pointer.apply((0.3, 0.2))
    pointer.reset_anchor()

    assert pointer.apply((0.9, 0.8)) is None
    assert pointer.position == (500, 200)
    assert pointer.apply((0.91, 0.8)) == (510, 200)
    assert pointer.apply(None) is None
    assert pointer.apply((0.1, 0.9)) is None
    assert pointer.position == (510, 200)


def test_subpixel_movement_returns_none_and_preserves_fractional_accumulation():
    pointer = RelativePointer(1000, 500, sensitivity=1.0, start=(100, 100))
    pointer.apply((0.5, 0.5))

    assert pointer.apply((0.5004, 0.5)) is None  # 0.4 px accumulates
    assert pointer.position == (100, 100)
    assert pointer.apply((0.5008, 0.5)) == (101, 100)


def test_invalid_geometry_and_sensitivity_are_rejected():
    with pytest.raises(ValueError):
        RelativePointer(1, 500, 1.0)
    with pytest.raises(ValueError):
        RelativePointer(1000, 0, 1.0)
    with pytest.raises(ValueError):
        RelativePointer(1000, 500, 0.0)


def test_sync_adopts_physical_mouse_movement_before_applying_next_delta():
    pointer = RelativePointer(1000, 500, sensitivity=1.0, start=(100, 100))
    assert pointer.has_anchor is False
    pointer.apply((0.5, 0.5))
    assert pointer.has_anchor is True

    pointer.sync((400, 200))

    assert pointer.position == (400, 200)
    assert pointer.apply((0.6, 0.5)) == (500, 200)
