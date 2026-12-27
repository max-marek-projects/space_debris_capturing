"""Материалы в URDF."""

from dataclasses import dataclass
from typing import Unpack, final
from xml.etree.ElementTree import Element

from .basic import URDFBasic
from .types import UrdfTypesParams


@final
@dataclass
class Material(URDFBasic):
    """Материал (цвет / текстура) в URDF-файле."""

    TAG = 'material'

    name: str
    color: tuple[float, float, float, float]

    def _get_urdf_params(self, **kwargs: Unpack[UrdfTypesParams]) -> dict[str, str]:
        """Параматры для urdf."""
        if kwargs.get('sdf'):
            return {}
        return {'name': self.name} if self.name else {}

    def _get_urdf_children(self, **kwargs: Unpack[UrdfTypesParams]) -> list[Element]:
        """Получить список дочерних элементов."""
        if kwargs.get('sdf'):
            ambient = Element('ambient')
            ambient.text = ' '.join(f'{number:.5g}' for number in self.color)
            diffuse = Element('diffuse')
            diffuse.text = ' '.join(f'{number:.5g}' for number in self.color)
            return [ambient, diffuse]
        if kwargs.get('short'):
            return []
        return [Element('color', rgba=' '.join(f'{number:.5g}' for number in self.color))]

    def __hash__(self) -> int:
        """Хэшировать значение материала."""
        return (self.name, self.color).__hash__()
