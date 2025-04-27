"""Универсальный функционал."""

from typing import Optional


def saturation(value: float, min_value: Optional[float] = None, max_value: Optional[float] = None) -> float:
    """Обрезать максимальное и минимальное значение числа.

    Args:
        value: исходное значение числа.
        max_value: максимальное значение числа.
        min_value: минимальное значение числа.
    """
    if min_value is not None:
        value = max(value, min_value)
    if max_value is not None:
        value = min(value, max_value)
    return value


class Backlash:
    """Модель люфта."""

    def __init__(self, deadzone: float) -> None:
        """Инициализировать модель люфта.

        Args:
            deadzone: размер мёртвой зоны.
        """
        self.deadzone = deadzone
        self.deadzone_up = self.deadzone / 2
        self.deadzone_down = -self.deadzone / 2
        self.backlash_position: float = 0
        self.input: float = 0
        self.output: float = 0

    def __call__(self, input_value: float) -> float:
        """Задать текущее положение.

        Args:
            input_value: входящее значение.
        """
        increase = input_value - self.input
        self.input = input_value
        self.backlash_position += increase
        if self.backlash_position > self.deadzone_up:
            self.output += self.backlash_position - self.deadzone_up
            self.backlash_position = self.deadzone_up
        elif self.backlash_position < self.deadzone_down:
            self.output += self.backlash_position - self.deadzone_down
            self.backlash_position = self.deadzone_down
        return self.output
