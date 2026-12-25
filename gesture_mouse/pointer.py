from __future__ import annotations

Point2 = tuple[float, float]


class RelativePointer:
    """Maps palm motion to cursor motion, with no jump on (re)acquisition."""

    def __init__(
        self,
        width: int,
        height: int,
        sensitivity: float = 1.8,
        start: tuple[int, int] = (0, 0),
    ) -> None:
        if width <= 1 or height <= 1:
            raise ValueError("屏幕尺寸必须大于 1×1")
        if sensitivity <= 0:
            raise ValueError("sensitivity 必须大于 0")
        self.width = int(width)
        self.height = int(height)
        self.sensitivity = float(sensitivity)
        self._x = min(max(float(start[0]), 0.0), float(self.width - 1))
        self._y = min(max(float(start[1]), 0.0), float(self.height - 1))
        self._anchor: Point2 | None = None

    @property
    def position(self) -> tuple[int, int]:
        return int(round(self._x)), int(round(self._y))

    @property
    def has_anchor(self) -> bool:
        return self._anchor is not None

    def reset_anchor(self) -> None:
        self._anchor = None

    def sync(self, position: tuple[int, int]) -> None:
        """Adopt a cursor position changed by the physical mouse."""
        self._x = min(max(float(position[0]), 0.0), float(self.width - 1))
        self._y = min(max(float(position[1]), 0.0), float(self.height - 1))

    def apply(self, normalized: Point2 | None) -> tuple[int, int] | None:
        if normalized is None:
            self._anchor = None
            return None
        nx, ny = float(normalized[0]), float(normalized[1])
        if self._anchor is None:
            self._anchor = (nx, ny)
            return None
        dx = (nx - self._anchor[0]) * self.width * self.sensitivity
        dy = (ny - self._anchor[1]) * self.height * self.sensitivity
        self._anchor = (nx, ny)
        previous = self.position
        self._x = min(max(self._x + dx, 0.0), float(self.width - 1))
        self._y = min(max(self._y + dy, 0.0), float(self.height - 1))
        current = self.position
        if current == previous:
            return None
        return current
