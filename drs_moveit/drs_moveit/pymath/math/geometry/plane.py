"""Plane geometry."""

from abc import abstractmethod
from math import inf, sqrt
from typing import NamedTuple

from matplotlib import pyplot as plt

from ...exceptions import WrongArgumentValueError


class Point(NamedTuple):
    """Point in the plane."""

    x: float
    y: float


class Line:
    """Straight line."""

    def __init__(self, k: float, b: float) -> None:
        """Initialize a line."""
        self.k = k
        self.b = b

    @staticmethod
    def from_points(point1: Point, point2: Point) -> 'Line':
        """Construct a line from two points.

        Args:
            point1: first point.
            point2: second point.

        Returns:
            Line, passing, through the given points.
        """
        return Line(
            k=(point2.y - point1.y) / (point2.x - point1.x) if point2.x - point1.x != 0 else inf,
            b=(point2.y * point1.x - point1.y * point2.x) / (point1.x - point2.x),
        )

    def __mul__(self, other: 'Line') -> Point:
        """Find the intersection with another line.

        Args:
            other: other line.

        Returns:
            Intersection point.

        Raises:
            WrongArgumentValueError: Parallel lines do not intersect.
        """
        if self.k == other.k:
            raise WrongArgumentValueError('Parallel lines do not intersect')
        x = (other.b - self.b) / (self.k - other.k)
        return Point(x=x, y=self.k * x + self.b)


class Figure:
    """Base obstacle model."""

    @abstractmethod
    def plot(self, axes: plt.Axes) -> None:
        """Plot the obstacle."""
        raise NotImplementedError

    @abstractmethod
    def get_deep(self, x: float, y: float) -> float:
        """Calculate penetration depth into the obstacle.

        Args:
            x: coordinate x points.
            y: coordinate y points.
        """
        raise NotImplementedError


class Circle(Figure):
    """Circular obstacle."""

    def __init__(self, center: tuple[float, float], radius: float) -> None:
        """Initialize a circle.

        Args:
            center: circle center coordinates.
            radius: circle size.
        """
        self.x, self.y = center
        self.radius = radius

    def plot(self, axes: plt.Axes) -> None:
        """Plot the obstacle.

        Args:
            axes: axes, on which to plot the circle.
        """
        axes.add_patch(plt.Circle((self.x, self.y), self.radius))

    def get_deep(self, x: float, y: float) -> float:
        """Calculate penetration depth into the obstacle.

        Args:
            x: coordinate x points.
            y: coordinate y points.

        Returns:
            Penetration depth at the supplied point.
        """
        deep = self.radius - sqrt((x - self.x) ** 2 + (y - self.y) ** 2)
        if deep > 0:
            return deep
        return 0


class Rectangle(Figure):
    """Rectangle model."""

    def __init__(self, down_left_corner: tuple[float, float], width: float, height: float) -> None:
        """Initialize a rectangle.

        Args:
            down_left_corner: lower left corner.
            width: rectangle width (along axis x).
            height: rectangle height (along axis y).
        """
        self.x, self.y = down_left_corner
        self.width = width
        self.height = height

    def plot(self, axes: plt.Axes) -> None:
        """Plot the obstacle.

        Args:
            axes: axes, on which to plot the rectangle.
        """
        axes.add_patch(plt.Rectangle((self.x, self.y), self.width, self.height, color='red'))

    def get_deep(self, x: float, y: float) -> float:
        """Calculate penetration depth into the obstacle.

        Args:
            x: coordinate x points.
            y: coordinate y points.

        Returns:
            Penetration depth at the supplied point.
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
