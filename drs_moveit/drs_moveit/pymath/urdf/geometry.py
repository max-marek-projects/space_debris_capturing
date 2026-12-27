"""Geometry in URDF."""

from dataclasses import dataclass
from typing import ClassVar, Unpack, final

from .basic import URDFBasic
from .elements import Element
from .types import UrdfTypesParams


@final
@dataclass
class Mesh(URDFBasic):
    """Mesh geometry."""

    filename: str
    scale: tuple[float, float, float]

    TAG: ClassVar[str] = 'mesh'

    def _get_urdf_params(self, **kwargs: Unpack[UrdfTypesParams]) -> dict[str, str]:
        """Get mesh attributes.

        Returns:
            XML attributes for this element.
        """
        if kwargs.get('sdf'):
            return {}
        return {'filename': self.filename, 'scale': ' '.join(f'{scale:.5g}' for scale in self.scale)}

    def _get_urdf_children(self, **kwargs: Unpack[UrdfTypesParams]) -> list[Element]:
        """Get child elements in URDF.

        Returns:
            Child elements in serialization order.
        """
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
    """Cylinder model."""

    radius: float
    length: float

    TAG: ClassVar[str] = 'cylinder'

    def _get_urdf_params(self, **kwargs: Unpack[UrdfTypesParams]) -> dict[str, str]:
        """Get the URDF tag for this object.

        Returns:
            XML attributes for this element.
        """
        if kwargs.get('sdf'):
            return {}
        return {'radius': f'{self.radius:.5g}', 'length': f'{self.length:.5g}'}

    def _get_urdf_children(self, **kwargs: Unpack[UrdfTypesParams]) -> list[Element]:
        """Get child elements.

        Returns:
            Child elements in serialization order.
        """
        if kwargs.get('sdf'):
            length = Element('length')
            length.text = f'{self.length:.5g}'
            radius = Element('radius')
            radius.text = f'{self.radius:.5g}'
            return [length, radius]
        return super()._get_urdf_children(**kwargs)


@dataclass
class Box(URDFBasic):
    """Box geometry."""

    height: float
    length: float
    width: float

    TAG: ClassVar[str] = 'box'

    def _get_urdf_params(self, **kwargs: Unpack[UrdfTypesParams]) -> dict[str, str]:
        """Get the URDF tag for this object.

        Returns:
            XML attributes for this element.
        """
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
    """Sphere geometry."""

    radius: float

    TAG: ClassVar[str] = 'sphere'

    def _get_urdf_params(self, **kwargs: Unpack[UrdfTypesParams]) -> dict[str, str]:
        """Get the URDF tag for this object.

        Returns:
            XML attributes for this element.
        """
        return {'radius': f'{self.radius:.5g}'}


@dataclass
class Geometry(URDFBasic):
    """Geometry utilities."""

    cylinder: Cylinder | None = None
    box: Box | None = None
    sphere: Sphere | None = None
    mesh: Mesh | None = None

    TAG: ClassVar[str] = 'geometry'

    def _get_urdf_children(self, **kwargs: Unpack[UrdfTypesParams]) -> list[Element]:
        """Child elements.

        Returns:
            Child elements in serialization order.
        """
        elements: list[URDFBasic | None] = [self.cylinder, self.box, self.sphere, self.mesh]
        return [element.to_urdf(**kwargs) for element in elements if element]
