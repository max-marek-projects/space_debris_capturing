"""Materials in URDF."""

from dataclasses import dataclass
from typing import ClassVar, Unpack, final

from .basic import URDFBasic
from .elements import Element
from .types import UrdfTypesParams


@final
@dataclass
class Material(URDFBasic):
    """URDF material with a color or texture."""

    TAG: ClassVar[str] = 'material'

    name: str
    color: tuple[float, float, float, float]

    def _get_urdf_params(self, **kwargs: Unpack[UrdfTypesParams]) -> dict[str, str]:
        """Get URDF parameters.

        Returns:
            XML attributes for this element.
        """
        if kwargs.get('sdf'):
            return {}
        return {'name': self.name} if self.name else {}

    def _get_urdf_children(self, **kwargs: Unpack[UrdfTypesParams]) -> list[Element]:
        """Get the list of child elements.

        Returns:
            Child elements in serialization order.
        """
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
        """Hash the material.

        Returns:
            Hash of the material properties.
        """
        return (self.name, self.color).__hash__()
