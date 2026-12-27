"""Gazebo extensions for URDF."""

from dataclasses import dataclass
from typing import ClassVar, Unpack, final

from .basic import URDFBasic
from .elements import Element
from .types import UrdfTypesParams


@final
@dataclass
class Plugin(URDFBasic):
    """Gazebo plugin configuration."""

    TAG: ClassVar[str] = 'plugin'
    filename: str
    name: str
    values: list[tuple[str, str]]

    def _get_urdf_children(self, **kwargs: Unpack[UrdfTypesParams]) -> list[Element]:
        """Get child elements for this plugin.

        Returns:
            Child elements in serialization order.
        """
        children: list[Element] = []
        for name, text in self.values:
            child = Element(name)
            child.text = text
            children.append(child)
        return children

    def _get_urdf_params(self, **kwargs: Unpack[UrdfTypesParams]) -> dict[str, str]:
        """Get plugin attributes.

        Returns:
            XML attributes for this element.
        """
        return {'name': self.name, 'filename': self.filename}


@final
@dataclass
class Gazebo(URDFBasic):
    """Gazebo extension for URDF."""

    TAG: ClassVar[str] = 'gazebo'

    plugin: Plugin | list[Plugin]

    def _get_urdf_children(self, **kwargs: Unpack[UrdfTypesParams]) -> list[Element]:
        """Build Gazebo child elements.

        Returns:
            Child elements in serialization order.
        """
        return (
            [self.plugin.to_urdf(**kwargs)]
            if isinstance(self.plugin, Plugin)
            else [plugin.to_urdf(**kwargs) for plugin in self.plugin]
        )
