"""Моделирование уравнений."""

from typing import Sequence

import numpy as np


class Polinomial:
    """Модель полинома."""

    def __init__(self, constants: Sequence[float]) -> None:
        """Инициализировать модель полинома.

        Args:
            constants: константы полинома в порядке от 0-го порядка до n-го.
        """
        self.constants = constants
        self.order = len(self.constants)

    def __call__(self, value: float) -> float:
        """Получить значение уравнения для заданного входного значения.

        Args:
            value: значение, для которого необходимо найти значение полинома.
        """
        return sum([self.constants[i] * value**i for i in range(self.order)])

    @property
    def derivative(self) -> 'Polinomial':
        """Получить производнуб полинома.

        Returns:
            Полином, являющийся полиномом текущего полинома.
        """
        return Polinomial([i * self.constants[i] for i in range(1, len(self.constants))])

    @classmethod
    def from_points(
        cls,
        times: Sequence[float],
        is_derivative: Sequence[bool],
        values: Sequence[float],
    ) -> 'Polinomial':
        """Получить полином из условий координат и производных.

        Args:
            times: времена точек.
            is_derivative: является ли условие условием по производной.
            values: значения для составления.

        Returns:
            Созданный полином.
        """
        return cls(
            [
                coord
                for coord in (
                    np.linalg.inv(
                        np.array(
                            [
                                [
                                    (
                                        j * times[i] ** ((j - 1) if j - 1 >= 0 else 0)
                                        if is_derivative[i]
                                        else times[i] ** j
                                    )
                                    for j in range(len(times))
                                ]
                                for i in range(len(times))
                            ],
                        ),
                    )
                    @ np.array([values]).transpose()
                )[:, 0]
            ],
        )
