"""Геометрия в URDF."""

from dataclasses import dataclass
from typing import final
from xml.etree.ElementTree import Element

from typing_extensions import Unpack

from .basic import URDFBasic
from .types import UrdfTypesParams


@final
@dataclass
class Mesh(URDFBasic):
    """Обработка mesh-файла."""

    filename: str
    scale: tuple[float, float, float]

    TAG = 'mesh'

    def _get_urdf_params(self, **kwargs: Unpack[UrdfTypesParams]) -> dict[str, str]:
        """Получить параметры тега mesh."""
        if kwargs.get('sdf'):
            return {}
        return {'filename': self.filename, 'scale': ' '.join(f'{scale:.5g}' for scale in self.scale)}

    def _get_urdf_children(self, **kwargs: Unpack[UrdfTypesParams]) -> list[Element]:
        """Получить дочерние элементы в URDF."""
        if kwargs.get('sdf'):
            uri = Element('uri')
            uri.text = self.filename
            scale = Element('scale')
            scale.text = ' '.join(f'{scale:.5g}' for scale in self.scale)
            return [uri, scale]
        return super()._get_urdf_children(**kwargs)


@final
@dataclass
class Cylinder(URDFBasic):
    """Обработка цилиндра."""

    radius: float
    length: float

    TAG = 'cylinder'

    def _get_urdf_params(self, **kwargs: Unpack[UrdfTypesParams]) -> dict[str, str]:
        """Тег в urdf для текущего объекта."""
        if kwargs.get('sdf'):
            return {}
        return {'radius': f'{self.radius:.5g}', 'length': f'{self.length:.5g}'}

    def _get_urdf_children(self, **kwargs: Unpack[UrdfTypesParams]) -> list[Element]:
        """Получить дочерние элементы."""
        if kwargs.get('sdf'):
            length = Element('length')
            length.text = f'{self.length:.5g}'
            radius = Element('radius')
            radius.text = f'{self.radius:.5g}'
            return [length, radius]
        return super()._get_urdf_children(**kwargs)


@dataclass
class Box(URDFBasic):
    """Обработка кубического тела."""

    height: float
    length: float
    width: float

    TAG = 'box'

    def _get_urdf_params(self, **kwargs: Unpack[UrdfTypesParams]) -> dict[str, str]:
        """Тег в urdf для текущего объекта."""
        if kwargs.get('sdf'):
            return {}
        return {'size': f'{self.height:.5g} {self.length:.5g} {self.width:.5g}'}

    def _get_urdf_children(self, **kwargs: Unpack[UrdfTypesParams]) -> list[Element]:
        if kwargs.get('sdf'):
            size = Element('size')
            size.text = f'{self.height:.5g} {self.length:.5g} {self.width:.5g}'
            return [size]
        return super()._get_urdf_children(**kwargs)


@final
@dataclass
class Sphere(URDFBasic):
    """Обработка сферического тела."""

    radius: float

    TAG = 'sphere'

    def _get_urdf_params(self, **kwargs: Unpack[UrdfTypesParams]) -> dict[str, str]:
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

    def _get_urdf_children(self, **kwargs: Unpack[UrdfTypesParams]) -> list[Element]:
        """Дочерние элементы."""
        elements: list[URDFBasic | None] = [self.cylinder, self.box, self.sphere, self.mesh]
        return [element.to_urdf(**kwargs) for element in elements if element]
