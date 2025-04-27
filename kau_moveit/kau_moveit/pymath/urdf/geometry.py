"""Геометрия в URDF."""

from dataclasses import dataclass
from typing import final
from xml.etree.ElementTree import Element

from .basic import URDFBasic


@final
@dataclass
class Mesh(URDFBasic):
    """Обработка mesh-файла."""

    filename: str
    scale: tuple[float, float, float]

    TAG = 'mesh'

    def _get_urdf_params(self, short: bool = False) -> dict[str, str]:
        """Получить параметры тега mesh."""
        return {'filename': self.filename, 'scale': ' '.join(f'{scale:.5g}' for scale in self.scale)}


@final
@dataclass
class Cylinder(URDFBasic):
    """Обработка цилиндра."""

    radius: float
    length: float

    TAG = 'cylinder'

    def _get_urdf_params(self, short: bool = False) -> dict[str, str]:
        """Тег в urdf для текущего объекта."""
        return {'radius': f'{self.radius:.5g}', 'length': f'{self.length:.5g}'}


@dataclass
class Box(URDFBasic):
    """Обработка кубического тела."""

    height: float
    length: float
    width: float

    TAG = 'box'

    def _get_urdf_params(self, short: bool = False) -> dict[str, str]:
        """Тег в urdf для текущего объекта."""
        return {'size': f'{self.height:.5g} {self.length:.5g} {self.width:.5g}'}


@final
@dataclass
class Sphere(URDFBasic):
    """Обработка сферического тела."""

    radius: float

    TAG = 'sphere'

    def _get_urdf_params(self, short: bool = False) -> dict[str, str]:
        """Тег в urdf для текущего объекта."""
        return {'radius': f'{self.radius:.5g}'}


@dataclass
class Geometry(URDFBasic):
    """Обработка геометрии."""

    cylinder: Cylinder | None = None
    box: Box | None = None
    sphere: Sphere | None = None
    mesh: Mesh | None = None

    TAG = 'geometry'

    def _get_urdf_children(self, short: bool = False) -> list[Element]:
        """Дочерние элементы."""
        elements: list[URDFBasic | None] = [self.cylinder, self.box, self.sphere, self.mesh]
        return [element.to_urdf() for element in elements if element]
