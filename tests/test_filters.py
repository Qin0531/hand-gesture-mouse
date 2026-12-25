import pytest

from gesture_mouse.filters import OneEuroFilter


def test_first_sample_passes_through_unchanged():
    filt = OneEuroFilter(min_cutoff=1.0, beta=0.0, d_cutoff=1.0)

    assert filt.filter(0.25, 0.0) == 0.25


def test_constant_signal_stays_constant():
    filt = OneEuroFilter(min_cutoff=1.0, beta=0.02, d_cutoff=1.0)

    values = [filt.filter(0.3, t) for t in (0.0, 0.033, 0.066, 0.099, 0.132)]

    assert all(value == pytest.approx(0.3, abs=1e-12) for value in values)


def test_step_is_smoothed_then_converges():
    filt = OneEuroFilter(min_cutoff=1.0, beta=0.0, d_cutoff=1.0)
    filt.filter(0.0, 0.0)

    first = filt.filter(1.0, 0.1)
    later = first
    for frame in range(1, 60):
        later = filt.filter(1.0, 0.1 + frame / 30.0)

    assert first == pytest.approx(2 * 3.141592653589793 * 0.1 / (1 + 2 * 3.141592653589793 * 0.1))
    assert 0.0 < first < 1.0
    assert later == pytest.approx(1.0, abs=0.002)


def test_reset_makes_next_sample_the_new_baseline():
    filt = OneEuroFilter(min_cutoff=1.0, beta=0.0, d_cutoff=1.0)
    filt.filter(0.0, 0.0)
    filt.reset()

    assert filt.filter(0.8, 0.016) == 0.8


def test_invalid_parameters_are_rejected():
    with pytest.raises(ValueError):
        OneEuroFilter(min_cutoff=0)
    with pytest.raises(ValueError):
        OneEuroFilter(d_cutoff=0)
    with pytest.raises(ValueError):
        OneEuroFilter(beta=-1)
