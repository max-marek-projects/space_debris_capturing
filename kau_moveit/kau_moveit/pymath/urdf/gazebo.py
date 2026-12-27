"""Обработка тега Gazebo в файлах URDF."""

from dataclasses import dataclass
from typing import Unpack, final
from xml.etree.ElementTree import Element

from .basic import URDFBasic
from .types import UrdfTypesParams


@final
@dataclass
class Plugin(URDFBasic):
    """Обработчик тега plugin в файлах URDF."""

    TAG = 'plugin'
    filename: str
    name: str
    values: list[tuple[str, str]]

    def _get_urdf_children(self, **kwargs: Unpack[UrdfTypesParams]) -> list[Element]:
        """Получить дочерние элементы для текущего планига."""
        children: list[Element] = []
        for name, text in self.values:
            child = Element(name)
            child.text = text
            children.append(child)
        return children

    def _get_urdf_params(self, **kwargs: Unpack[UrdfTypesParams]) -> dict[str, str]:
        """Получить параметры тега plugin в urdf."""
        return {'name': self.name, 'filename': self.filename}


@final
@dataclass
class Gazebo(URDFBasic):
    """Обработчик тега gazebo в файлах URDF."""

    TAG = 'gazebo'

    plugin: Plugin | list[Plugin]

    def _get_urdf_children(self, **kwargs: Unpack[UrdfTypesParams]) -> list[Element]:
        """Получить дочерние элементы для текущего тега Gazebo."""
        return (
            [self.plugin.to_urdf(**kwargs)]
            if isinstance(self.plugin, Plugin)
            else [plugin.to_urdf(**kwargs) for plugin in self.plugin]
        )
