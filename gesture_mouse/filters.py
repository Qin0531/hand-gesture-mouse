from __future__ import annotations

import math


class OneEuroFilter:
    """Low-jitter, low-latency 1D smoother (Casiez et al., 2012)."""

    def __init__(self, min_cutoff: float = 1.2, beta: float = 0.02, d_cutoff: float = 1.0) -> None:
        if min_cutoff <= 0:
            raise ValueError("min_cutoff 必须大于 0")
        if beta < 0:
            raise ValueError("beta 不能为负数")
        if d_cutoff <= 0:
            raise ValueError("d_cutoff 必须大于 0")
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.reset()

    def reset(self) -> None:
        self._x: float | None = None
        self._dx = 0.0
        self._last_time: float | None = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        return 1.0 / (1.0 + 1.0 / (2.0 * math.pi * cutoff * dt))

    def filter(self, value: float, timestamp: float) -> float:
        value = float(value)
        timestamp = float(timestamp)
        if self._x is None or self._last_time is None or timestamp < self._last_time:
            self._x = value
            self._dx = 0.0
            self._last_time = timestamp
            return value
        dt = max(timestamp - self._last_time, 1e-3)
        dx = (value - self._x) / dt
        self._dx = self._dx + self._alpha(self.d_cutoff, dt) * (dx - self._dx)
        cutoff = self.min_cutoff + self.beta * abs(self._dx)
        self._x = self._x + self._alpha(cutoff, dt) * (value - self._x)
        self._last_time = timestamp
        return self._x
