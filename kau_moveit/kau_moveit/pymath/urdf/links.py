"""Звено в URDF."""

from dataclasses import dataclass, field
from typing import final
from xml.etree.ElementTree import Element

import numpy as np
from numpy.typing import NDArray

from .basic import Origin, URDFBasic
from .geometry import Geometry
from .materials import Material


@final
@dataclass
class Visual(URDFBasic):
    """Визуальное отображение элемента в URDF."""

    geometry: Geometry
    material: Material | None
    name: str | None = None
    origin: Origin | None = None

    TAG = 'visual'

    def _get_urdf_params(self, short: bool = False) -> dict[str, str]:
        """Параматры для urdf."""
        return {'name': self.name} if self.name else {}

    def _get_urdf_children(self, short: bool = False) -> list[Element]:
        """Получить список дочерних элементов."""
        return [
            self.geometry.to_urdf(),
            *([item.to_urdf(short) for item, short in ((self.material, True), (self.origin, False)) if item]),
        ]


@final
@dataclass
class Inertial(URDFBasic):
    """Инерционные данные тела."""

    mass: float = 0.001
    inertia: NDArray[np.float64] = field(default_factory=lambda: np.diag((0.001, 0.001, 0.001)))
    origin: Origin | None = None

    TAG = 'inertial'

    def _get_urdf_children(self, short: bool = False) -> list[Element]:
        return [
            Element('mass', value=f'{self.mass:.5g}'),
            Element(
                'inertia',
                ixx=f'{self.inertia[0, 0]:.5g}',
                ixy=f'{self.inertia[0, 1]:.5g}',
                ixz=f'{self.inertia[0, 2]:.5g}',
                iyy=f'{self.inertia[1, 1]:.5g}',
                iyz=f'{self.inertia[1, 2]:.5g}',
                izz=f'{self.inertia[2, 2]:.5g}',
            ),
            *([item.to_urdf() for item in (self.origin,) if item]),
        ]


@final
@dataclass
class Collision(URDFBasic):
    """Обработка столкновений элемента."""

    geometry: Geometry
    name: str | None = None
    origin: Origin | None = None

    TAG = 'collision'

    def _get_urdf_children(self, short: bool = False) -> list[Element]:
        """Дочерние элементы."""
        return [self.geometry.to_urdf(), *([item.to_urdf() for item in (self.origin,) if item])]

    def _get_urdf_params(self, short: bool = False) -> dict[str, str]:
        """Параметры тега."""
        return {'name': self.name} if self.name else {}


@final
@dataclass
class Link(URDFBasic):
    """Представление звена в URDF."""

    name: str
    inertial: Inertial | None = None
    visuals: list[Visual] = field(default_factory=list)
    collisions: list[Collision] = field(default_factory=list)
    is_abstract: bool = False

    TAG = 'link'

    def _get_urdf_params(self, short: bool = False) -> dict[str, str]:
        """Параметры для urdf."""
        return {'name': self.name}

    def _get_urdf_children(self, short: bool = False) -> list[Element]:
        """Дочерние элементы URDF."""
        return [
            element.to_urdf()
            for element in [
                *([] if self.is_abstract else [self.inertial if self.inertial else Inertial()]),
                *self.visuals,
                *self.collisions,
            ]
        ]
