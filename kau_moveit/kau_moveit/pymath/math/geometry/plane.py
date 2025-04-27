"""Обработка двумерных фигур."""

from abc import abstractmethod
from math import inf, sqrt
from typing import NamedTuple

from matplotlib import pyplot as plt

from ...exceptions import WrongArgumentValueError


class Point(NamedTuple):
    """Обработка точки на плоскости."""

    x: float
    y: float


class Line:
    """Прямая линия."""

    def __init__(self, k: float, b: float) -> None:
        """Инициализировать обработчик прямой линии."""
        self.k = k
        self.b = b

    @staticmethod
    def from_points(point1: Point, point2: Point) -> 'Line':
        """Получить класс прямой из двух точек.

        Args:
            point1: первая точка.
            point2: вторая точка.

        Returns:
            Обработчик прямой, проходящей, через заданные точки.
        """
        return Line(
            k=(point2.y - point1.y) / (point2.x - point1.x) if point2.x - point1.x != 0 else inf,
            b=(point2.y * point1.x - point1.y * point2.x) / (point1.x - point2.x),
        )

    def __mul__(self, other: 'Line') -> Point:
        """Найти точку пересечения линии с другой линией.

        Args:
            other: другая линия.

        Returns:
            Точка перемечения двух точек.
        """
        if self.k == other.k:
            raise WrongArgumentValueError('Параллеьные прямые не пересекаются')
        x = (other.b - self.b) / (self.k - other.k)
        return Point(x=x, y=self.k * x + self.b)


class Figure:
    """Базовая модель препятствия."""

    @abstractmethod
    def plot(self, axes: plt.Axes) -> None:
        """Вывести препятствие на график."""
        pass

    @abstractmethod
    def get_deep(self, x: float, y: float) -> float:  # type: ignore[empty-body]
        """Рассчитать глубину погружения в препятствие.

        Args:
            x: координата x точки.
            y: координата y точки.
        """
        pass


class Circle(Figure):
    """Моделирование круга."""

    def __init__(self, center: tuple[float, float], radius: float) -> None:
        """Инициализирвоать круг.

        Args:
            center: координаты центра круга.
            radius: размер круга.
        """
        self.x, self.y = center
        self.radius = radius

    def plot(self, axes: plt.Axes) -> None:
        """Вывести на график препятствие.

        Args:
            axes: оси, на которые необходимо вывести круг.
        """
        axes.add_patch(plt.Circle((self.x, self.y), self.radius))

    def get_deep(self, x: float, y: float) -> float:
        """Рассчитать глубину погружения в препятствие.

        Args:
            x: координата x точки.
            y: координата y точки.
        """
        deep = self.radius - sqrt((x - self.x) ** 2 + (y - self.y) ** 2)
        if deep > 0:
            return deep
        return 0


class Rectangle(Figure):
    """Модель прямоугольника."""

    def __init__(self, down_left_corner: tuple[float, float], width: float, height: float) -> None:
        """Инициализирвоать круг.

        Args:
            down_left_corner: левый нижний угол.
            width: ширина прямоугольника (по оси x).
            height: высота прямоугольника (по оси y).
        """
        self.x, self.y = down_left_corner
        self.width = width
        self.height = height

    def plot(self, axes: plt.Axes) -> None:
        """Вывести на график препятствие.

        Args:
            axes: оси, на которые необходимо вывести круг.
        """
        axes.add_patch(plt.Rectangle((self.x, self.y), self.width, self.height, color='red'))

    def get_deep(self, x: float, y: float) -> float:
        """Рассчитать глубину погружения в препятствие.

        Args:
            x: координата x точки.
            y: координата y точки.
        """
        if self.x < x < self.x + self.width and self.y < y < self.y + self.height:
            return min(
                [
                    value
                    for value in [x - self.x, y - self.y, (self.x + self.width) - x, (self.y + self.height) - y]
                    if value > 0
                ],
                default=0,
            )
        return 0
