"""Материалы в URDF."""

from dataclasses import dataclass
from typing import final
from xml.etree.ElementTree import Element

from .basic import URDFBasic


@final
@dataclass
class Material(URDFBasic):
    """Материал (цвет / текстура) в URDF-файле."""

    TAG = 'material'

    name: str
    color: tuple[float, float, float, float]

    def _get_urdf_params(self, short: bool = False) -> dict[str, str]:
        """Параматры для urdf."""
        return {'name': self.name} if self.name else {}

    def _get_urdf_children(self, short: bool = False) -> list[Element]:
        """Получить список дочерних элементов."""
        if short:
            return []
        return [Element('color', rgba=' '.join(f'{number:.5g}' for number in self.color))]

    def __hash__(self) -> int:
        """Хэшировать значение материала."""
        return (self.name, self.color).__hash__()
