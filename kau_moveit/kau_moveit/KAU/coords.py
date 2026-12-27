"""Расчёт координат приводов."""

from collections.abc import Callable

from kau_moveit.pymath.exceptions import WrongArgumentValueError
from kau_moveit.pymath.math import Polinomial

from .config import Times


class Q:
    """Обработка координаты манипулятора."""

    initial_position: float
    aligned_position: float

    positioning: Polinomial
    alignment: Polinomial
    capturing: Polinomial

    def __init__(
        self,
        get_initial_position: Callable[[float], float],
        get_aligned_position: Callable[[float], float],
    ) -> None:
        """Инициализировать обработчик плечевой координаты манипулятора.

        Args:
            get_initial_position: функция для определения исходного положения манипулятора.
            get_aligned_position: функция для определения выровненного положения манипулятора.
        """
        self.get_initial_position = get_initial_position
        self.get_aligned_position = get_aligned_position
        self._stage_angle: float = 0
        self.refresh()

    def refresh(self) -> None:
        """Обновить значение параметров координат манипулятора."""
        self.initial_position = self.get_initial_position(self.stage_angle)
        self.aligned_position = self.get_aligned_position(self.stage_angle)

    @property
    def stage_angle(self) -> float:
        """Получить значение угла наклона плоскости вращения ступени.

        Returns:
            Значение угла наклона плоскости вращения в радианах.
        """
        return self._stage_angle

    @stage_angle.setter
    def stage_angle(self, value: float) -> None:
        """Задать значение угла наклона плоскости вращения ступени.

        Args:
            value: угол наклона плоскости вращения ступени.
        """
        self._stage_angle = value
        self.refresh()

    def __call__(self, t: float) -> float:
        """Вызвать расчёт для заданного времени.

        Args:
            t: заданное время.

        Returns:
            Значение для заданного времени.
        """
        if t < 0:
            raise WrongArgumentValueError('Время не может быть меньше 0')
        if t < Times.POSITIONING:
            return self.positioning(t)
        if t < Times.ALIGNMENT:
            return self.alignment(t)
        return self.capturing(t)


class QShoulder(Q):
    """Плечевая координата манипулятора."""

    def refresh(self) -> None:
        """Обновить значение параметров координат манипулятора."""
        super().refresh()
        self.positioning = Polinomial.from_points(
            times=[0, 0, Times.POSITIONING, Times.POSITIONING],
            is_derivative=[False, True, False, True],
            values=[0, 0, self.initial_position, 0],
        )
        self.alignment = Polinomial.from_points(
            times=[Times.POSITIONING, Times.POSITIONING, Times.ALIGNMENT],
            is_derivative=[False, True, False],
            values=[self.initial_position, 0, self.aligned_position],
        )
        self.capturing = Polinomial.from_points(
            times=[Times.ALIGNMENT, Times.ALIGNMENT, Times.CAPTURE],
            is_derivative=[False, True, False],
            values=[
                self.aligned_position,
                self.alignment.derivative(Times.ALIGNMENT),
                0,
            ],
        )


class QTranslational(Q):
    """Телескопическая координата привода."""

    def __init__(
        self,
        get_initial_position: Callable[[float], float],
        get_aligned_position: Callable[[float], float],
        final_position: float,
    ) -> None:
        """Инициализировать обработчик плечевой координаты манипулятора.

        Args:
            get_initial_position: функция для определения исходного положения манипулятора.
            get_aligned_position: функция для определения выровненного положения манипулятора.
        """
        self.final_position = final_position
        super().__init__(get_initial_position, get_aligned_position)

    def refresh(self) -> None:
        """Обновить значение параметров координат манипулятора."""
        super().refresh()
        self.positioning = Polinomial.from_points(
            times=[0, 0, Times.POSITIONING],
            is_derivative=[False, True, False],
            values=[0, 0, self.initial_position],
        )
        self.capturing = Polinomial.from_points(
            times=[Times.ALIGNMENT, Times.CAPTURE, Times.CAPTURE],
            is_derivative=[False, False, True],
            values=[self.aligned_position, self.final_position, 0],
        )
        self.alignment = Polinomial.from_points(
            times=[
                Times.POSITIONING,
                Times.POSITIONING,
                Times.ALIGNMENT,
                Times.ALIGNMENT,
            ],
            is_derivative=[False, True, False, True],
            values=[
                self.initial_position,
                self.positioning.derivative(Times.POSITIONING),
                self.aligned_position,
                self.capturing.derivative(Times.ALIGNMENT),
            ],
        )


class QWrist(Q):
    """Телескопическая координата привода."""

    def refresh(self) -> None:
        """Обновить значение параметров координат манипулятора."""
        super().refresh()
        self.positioning = Polinomial.from_points(
            times=[0, 0, Times.POSITIONING],
            is_derivative=[False, True, False],
            values=[0, 0, self.initial_position],
        )
        self.alignment = Polinomial.from_points(
            times=[
                Times.POSITIONING,
                Times.POSITIONING,
                Times.ALIGNMENT,
                Times.ALIGNMENT,
            ],
            is_derivative=[False, True, False, True],
            values=[self.initial_position, 0, self.aligned_position, 0],
        )
        self.capturing = Polinomial.from_points(
            times=[Times.ALIGNMENT, Times.ALIGNMENT, Times.CAPTURE],
            is_derivative=[False, True, False],
            values=[self.aligned_position, 0, 0],
        )
