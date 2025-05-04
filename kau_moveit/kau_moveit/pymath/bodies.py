"""Моделирование твёрдых тел."""

from copy import deepcopy
from dataclasses import dataclass, field
from functools import reduce
from math import cos, pi, sin
from operator import add
from typing import Any, Sequence, final
from warnings import warn

import numpy as np
from numpy.typing import NDArray
from typing_extensions import Self

from .config import SECTORS_AMOUNT
from .math import get_tensor
from .math.matrices import R
from .math.utils import ensure_zeros
from .urdf import Box, Collision
from .urdf import Cylinder as URDFCylinder
from .urdf import Geometry, Inertial
from .urdf import Link as URDFLink
from .urdf import Material, Origin
from .urdf import Sphere as URDFSphere
from .urdf import Visual


@dataclass
class Body:
    """Модель твёрдого тела."""

    visual: list[Visual] = field(default_factory=lambda: [])
    inertial: Inertial | None = None
    collision: list[Collision] = field(default_factory=lambda: [])

    def __post_init__(self) -> None:
        """Инициализировать обработчик тела."""
        self._update_inertia()

    @property
    def inertia_tensor(self) -> NDArray[np.float64]:
        """Получить тензор инерции без учёта ориентации.

        Returns:
            Тензор инерции для материальной точки без учёта ориентации.
        """
        if not self.inertial:
            return np.zeros((3, 3))
        return self.inertial.inertia

    @inertia_tensor.setter
    def inertia_tensor(self, value: NDArray[np.float64]) -> None:
        """Задать значение тензора инерции.

        Args:
            value: значение тензора инерции.
        """
        if self.inertial:
            self.inertial.inertia = value
        else:
            self.inertial = Inertial(inertia=value)

    @property
    def volume(self) -> float:
        """Получить объём тела.

        Returns:
            Численный объём тела.
        """
        warn('Получение объёма у абстрактного тела не реализовано', NotImplemented)
        return 0

    def _update_inertia(self) -> None:
        """Обновить данные об инерции."""
        pass

    @property
    def mass(self) -> float:
        """Масса тела.

        Returns:
            Численное значение массы тела.
        """
        if not self.inertial:
            return 0
        return self.inertial.mass

    @mass.setter
    def mass(self, value: float) -> None:
        """Задать значение массы тела.

        Args:
            value: численное значение массы тела.
        """
        if self.inertial:
            self.inertial.mass = value
        else:
            self.inertial = Inertial(mass=value)
        self._update_inertia()

    @property
    def density(self) -> float:
        """Получить плосность объекта.

        Returns:
            Отношение массы к объёму тела.
        """
        return self.mass / self.volume

    @classmethod
    def from_density(cls, density: float, *args: Any, **kwargs: Any) -> Self:
        """Получить из плотности.

        Args:
            density: плотность фигуры.

        Returns:
            Класс материальной точки с заданной плотностью.
        """
        body = cls(0, *args, **kwargs)  # type: ignore[arg-type]
        body.mass = density * body.volume
        return body

    @property
    def position(self) -> NDArray[np.float64]:
        """Положение центра масс тела."""
        if self.visual:
            if len(self.visual) == 1 and self.visual[0].origin:
                return np.array(
                    [[self.visual[0].origin.x, self.visual[0].origin.y, self.visual[0].origin.z]],
                ).transpose()
        return np.array([[0, 0, 0]]).transpose()

    @position.setter
    def position(self, value: NDArray[np.float64]) -> None:
        """Задать положение центра масс тела."""
        if value.shape == (3, 1):
            value = value[:, 0]
        if value.shape != (3,):
            raise Exception(f'Получено неверное значение: {value}, {value.shape}')
        if not self.visual:
            raise NotImplementedError('Визуальная составляющая не задана')
        if not len(self.visual) == 1:
            raise Exception('Не задана единственная визуальная составляющая, чтобы определить позицию')
        if self.visual[0].origin:
            self.visual[0].origin.x, self.visual[0].origin.y, self.visual[0].origin.z = value
        else:
            self.visual[0].origin = Origin(*value)
        if self.collision:
            if not len(self.collision) == 1:
                raise Exception('Не задана единственная коллизионная составляющая, чтобы определить позицию')
            self.collision[0].origin = self.visual[0].origin
        self._update_inertia()

    @property
    def urdf(self) -> URDFLink:
        """Получить представление тела в URDF."""
        return URDFLink(
            'body',
            visuals=self.visual if isinstance(self.visual, list) else [self.visual] if self.visual else [],
            inertial=self.inertial,
            collisions=(
                self.collision if isinstance(self.collision, list) else [self.collision] if self.collision else []
            ),
        )


@final
class Point(Body):
    """Материальная точка."""

    volume = 0
    RADIUS = 0.1

    def __init__(
        self,
        mass: float,
        origin: Origin | None = None,
        material: Material | None = None,
        add_collision: bool = True,
        name: str | None = None,
    ) -> None:
        """Инициализировать материальную точку."""
        geometry = Geometry(sphere=URDFSphere(radius=self.RADIUS))
        super().__init__(
            [Visual(name=f'{name}_visual' if name else None, geometry=geometry, material=material, origin=origin)],
            Inertial(mass=mass, inertia=np.zeros([3, 3]), origin=origin),
            (
                [Collision(name=f'{name}_collision' if name else None, geometry=geometry, origin=origin)]
                if add_collision
                else []
            ),
        )

    def _update_inertia(self) -> None:
        pass


@final
class Cylinder(Body):
    """Цилиндрическое тело."""

    def __init__(
        self,
        mass: float,
        length: float,
        radius: float,
        origin: Origin | None = None,
        material: Material | None = None,
        add_collision: bool = True,
        name: str | None = None,
    ) -> None:
        """Инициализировать класс твёрдого тела.

        Args:
            mass: масса твёрдого тела.
            length: длина цилиндра.
            radius: радиус цилиндра.
            main_axis: главная ось.
            collision: необходимо ли учитывать коллизии.
        """
        self.cylinder = URDFCylinder(radius=radius, length=length)
        self.geometry = Geometry(cylinder=self.cylinder)
        super().__init__(
            [Visual(name=f'{name}_visual' if name else None, geometry=self.geometry, material=material, origin=origin)],
            Inertial(mass=mass, inertia=np.zeros([3, 3]), origin=origin),
            (
                [Collision(name=f'{name}_collision' if name else None, geometry=self.geometry, origin=origin)]
                if add_collision
                else []
            ),
        )

    def _update_inertia(self) -> None:
        """Обновить данные об инерции."""
        if not self.inertial:
            return
        Jx = self.mass * (self.cylinder.radius**2 / 4 + self.cylinder.length**2 / 12)
        Jz = self.mass * self.cylinder.radius**2 / 4
        x, y, z, roll, pitch, yaw = (
            (*self.visual[0].origin,) if self.visual and self.visual[0].origin else (0, 0, 0, 0, 0, 0)
        )
        rotation_matrix = R.rotz(yaw) @ R.roty(pitch) @ R.rotx(roll)
        inertias = (
            ensure_zeros(rotation_matrix @ np.diag((Jx, Jx, Jz)) @ rotation_matrix.transpose())
            + get_tensor(np.array([[x, y, z]]).transpose()) * self.mass
        )
        self.inertial.inertia = inertias

    @property
    def length(self) -> float:
        """Длина цилиндра.

        Returns:
            Длина цилиндра из геометрии.
        """
        return self.cylinder.length

    @length.setter
    def length(self, value: float) -> None:
        """Задать длину цилиндра."""
        self.cylinder.length = value
        self.geometry.cylinder = self.cylinder
        if self.visual:
            self.visual[0].geometry = self.geometry
        if self.collision:
            self.collision[0].geometry = self.geometry
        self._update_inertia()

    @property
    def radius(self) -> float:
        """Длина цилиндра.

        Returns:
            Длина цилиндра из геометрии.
        """
        return self.cylinder.length

    @radius.setter
    def radius(self, value: float) -> None:
        """Задать длину цилиндра."""
        self.cylinder.radius = value
        self.geometry.cylinder = self.cylinder
        if self.visual:
            self.visual[0].geometry = self.geometry
        if self.collision:
            self.collision[0].geometry = self.geometry
        self._update_inertia()

    @property
    def volume(self) -> float:
        """Получить объём тела.

        Returns:
            Численный объём тела.
        """
        return self.length * self.radius**2 * pi


@final
class HollowCylinder(Body):
    """Модель полого цилиндра."""

    def __init__(
        self,
        mass: float,
        length: float,
        outer_radius: float,
        inner_radius: float,
        origin: Origin | None = None,
        material: Material | None = None,
        add_collision: bool = True,
        name: str | None = None,
    ) -> None:
        """Инициализировать класс твёрдого тела.

        Args:
            mass: масса твёрдого тела.
            length: длина цилиндра.
            outer_radius: радиус внешней поверхности цилиндра.
            inner_radius: радиус внутренней поверхности цилиндра.
            collision: необходимо ли учитывать коллизии.
        """
        self.cylinder = URDFCylinder(radius=outer_radius, length=length)
        self.geometry = Geometry(cylinder=self.cylinder)
        self._inner_radius = inner_radius
        self.add_collision = add_collision
        self.name = name
        super().__init__(
            [Visual(name=f'{name}_visual' if name else None, geometry=self.geometry, material=material, origin=origin)],
            Inertial(mass=mass, inertia=np.zeros([3, 3]), origin=origin),
            [],
        )
        self.set_collision()

    def set_collision(self) -> None:
        """Задать коллизионную составляющую."""
        if self.add_collision:
            sector = 2 * pi / SECTORS_AMOUNT
            sector_width = 2 * self.cylinder.radius * sin(sector / 2)
            middle_radius = (self.cylinder.radius + self.inner_radius) / 2
            self.collision = [
                Collision(
                    name=f'{self.name}_collision{i}' if self.name else None,
                    geometry=Geometry(
                        box=Box(
                            length=sector_width,  # ось x
                            width=self.cylinder.length,  # ось y
                            height=self.cylinder.radius - self.inner_radius,  # ось z
                        ),
                    ),
                    origin=(self.visual[0].origin if self.visual[0].origin else Origin())
                    + Origin(x=middle_radius * cos(sector * i), y=middle_radius * sin(sector * i), yaw=sector * i),
                )
                for i in range(SECTORS_AMOUNT)
            ]

    def _update_inertia(self) -> None:
        """Обновить данные об инерции."""
        if not self.inertial:
            return
        Jx = self.mass * ((self.cylinder.radius**2 + self._inner_radius**2) / 4 + self.cylinder.length**2 / 12)
        Jz = self.mass * (self.cylinder.radius**2 + self._inner_radius**2) / 4
        x, y, z, roll, pitch, yaw = (
            (*self.visual[0].origin,) if self.visual and self.visual[0].origin else (0, 0, 0, 0, 0, 0)
        )
        rotation_matrix = R.rotz(yaw) @ R.roty(pitch) @ R.rotx(roll)
        inertia = (
            ensure_zeros(rotation_matrix @ np.diag((Jx, Jx, Jz)) @ rotation_matrix.transpose())
            + get_tensor(np.array([[x, y, z]]).transpose()) * self.mass
        )
        self.inertial.inertia = inertia

    @property
    def length(self) -> float:
        """Длина цилиндра.

        Returns:
            Длина цилиндра из геометрии.
        """
        return self.cylinder.length

    @length.setter
    def length(self, value: float) -> None:
        """Задать длину цилиндра."""
        self.cylinder.length = value
        self.geometry.cylinder = self.cylinder
        if self.collision:
            self.collision[0].geometry = self.geometry
        if self.visual:
            self.visual[0].geometry = self.geometry
        self.set_collision()
        self._update_inertia()

    @property
    def outer_radius(self) -> float:
        """Длина цилиндра.

        Returns:
            Длина цилиндра из геометрии.
        """
        return self.cylinder.radius

    @outer_radius.setter
    def outer_radius(self, value: float) -> None:
        """Задать длину цилиндра."""
        self.cylinder.radius = value
        self.geometry.cylinder = self.cylinder
        if self.collision:
            self.collision[0].geometry = self.geometry
        if self.visual:
            self.visual[0].geometry = self.geometry
        self.set_collision()
        self._update_inertia()

    @property
    def inner_radius(self) -> float:
        """Внутренний радиус."""
        return self._inner_radius

    @inner_radius.setter
    def inner_radius(self, value: float) -> None:
        """Задать значение для радиуса."""
        self._inner_radius = value
        self.set_collision()
        self._update_inertia()

    @property
    def volume(self) -> float:
        """Получить объём тела.

        Returns:
            Численный объём тела.
        """
        return self.length * (self.outer_radius**2 - self.inner_radius**2) * pi


@dataclass
class ComplexBody:
    """Составное тело."""

    name: str
    bodies: Sequence[Body]

    def __post_init__(self) -> None:
        """Инициализировать составное тело."""
        if self.bodies:
            self.inertial: Inertial | None = Inertial(mass=self.mass, inertia=self.inertia_tensor)
        else:
            self.inertial = None
        self.visual: list[Visual] = []
        self.collision: list[Collision] = []
        for body in self.bodies:
            if body.collision:
                self.collision.extend(body.collision)
            if body.visual:
                self.visual.extend(body.visual)

    @property
    def mass(self) -> float:
        """Получить значение массы составного тела."""
        return sum([body.inertial.mass for body in self.bodies if body.inertial])

    @property
    def radius(self) -> NDArray[np.float64]:
        """Радиус центра масс тела."""
        return (
            (reduce(add, [body.position * body.mass for body in self.bodies]) / self.mass)
            if self.mass
            else np.zeros((3, 1))
        )

    @property
    def inertia_tensor(self) -> NDArray[np.float64]:
        """Тензор инерции."""
        return reduce(
            add,
            [
                body.inertia_tensor + (-get_tensor(body.position) + get_tensor(self.radius)) * body.mass
                for body in self.bodies
            ],
            np.zeros((3, 3)),
        )

    @property
    def urdf(self) -> URDFLink:
        """Получить представление тела в URDF."""
        return URDFLink(self.name, visuals=self.visual, inertial=self.inertial, collisions=self.collision)

    def __mul__(self, other: float) -> Self:
        """Умножить тело на число (изменить массу)."""
        item = deepcopy(self)
        for body in item.bodies:
            body.mass *= other
        return item

    def __add__(self, other: 'ComplexBody') -> Self:
        """Сложить составное тело с другим."""
        item = deepcopy(self)
        item.bodies = [*self.bodies, *other.bodies]
        return item
