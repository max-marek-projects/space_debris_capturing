"""Link in URDF."""

from dataclasses import dataclass, field
from typing import ClassVar, Unpack, final

import numpy as np
from numpy.typing import NDArray

from .basic import Origin, URDFBasic
from .elements import Element
from .geometry import Geometry
from .materials import Material
from .types import UrdfTypesParams


@final
@dataclass
class Visual(URDFBasic):
    """Visual geometry in URDF."""

    geometry: Geometry
    material: Material | None
    name: str | None = None
    origin: Origin | None = None

    TAG: ClassVar[str] = 'visual'

    def _get_urdf_params(self, **kwargs: Unpack[UrdfTypesParams]) -> dict[str, str]:
        """Get URDF parameters.

        Returns:
            XML attributes for this element.
        """
        return {'name': self.name} if self.name else {}

    def _get_urdf_children(self, **kwargs: Unpack[UrdfTypesParams]) -> list[Element]:
        """Get the list of child elements.

        Returns:
            Child elements in serialization order.
        """
        children: list[Element] = [self.geometry.to_urdf(**kwargs)]
        for item, short in ((self.material, True), (self.origin, False)):
            if item:
                kwargs['short'] = short
                children.append(item.to_urdf(**kwargs))
        return children


@final
@dataclass
class Inertial(URDFBasic):
    """Body inertia data."""

    mass: float = 0.001
    inertia: NDArray[np.float64] = field(default_factory=lambda: np.diag((0.001, 0.001, 0.001)))
    origin: Origin | None = None

    TAG: ClassVar[str] = 'inertial'

    def _get_urdf_children(self, **kwargs: Unpack[UrdfTypesParams]) -> list[Element]:
        if kwargs.get('sdf'):
            mass = Element('mass')
            mass.text = f'{self.mass:.5g}'
            inertia = Element('inertia')
            for name, indices in [
                ('ixx', [0, 0]),
                ('ixy', [0, 1]),
                ('ixz', [0, 2]),
                ('iyy', [1, 1]),
                ('iyz', [1, 2]),
                ('izz', [2, 2]),
            ]:
                element = Element(name)
                element.text = f'{self.inertia[*indices]:.5g}'
                inertia.append(element)
            return [mass, inertia]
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
            *([item.to_urdf(**kwargs) for item in (self.origin,) if item]),
        ]


@final
@dataclass
class Collision(URDFBasic):
    """Collision geometry."""

    geometry: Geometry
    name: str | None = None
    origin: Origin | None = None

    TAG: ClassVar[str] = 'collision'

    def _get_urdf_children(self, **kwargs: Unpack[UrdfTypesParams]) -> list[Element]:
        """Child elements.

        Returns:
            Child elements in serialization order.
        """
        return [self.geometry.to_urdf(**kwargs), *([item.to_urdf(**kwargs) for item in (self.origin,) if item])]

    def _get_urdf_params(self, **kwargs: Unpack[UrdfTypesParams]) -> dict[str, str]:
        """Tag parameters.

        Returns:
            XML attributes for this element.
        """
        return {'name': self.name} if self.name else {}


@final
@dataclass
class Link(URDFBasic):
    """Link representation in URDF."""

    name: str
    inertial: Inertial | None = None
    visuals: list[Visual] = field(default_factory=list)
    collisions: list[Collision] = field(default_factory=list)
    is_abstract: bool = False

    TAG: ClassVar[str] = 'link'

    def _get_urdf_params(self, **kwargs: Unpack[UrdfTypesParams]) -> dict[str, str]:
        """Get URDF parameters.

        Returns:
            XML attributes for this element.
        """
        return {'name': self.name}

    def _get_urdf_children(self, **kwargs: Unpack[UrdfTypesParams]) -> list[Element]:
        """Build child elements for the joint.

        Returns:
            Child elements in serialization order.
        """
        return [
            element.to_urdf(**kwargs)
            for element in [
                *([] if self.is_abstract else [self.inertial if self.inertial else Inertial()]),
                *self.visuals,
                *self.collisions,
            ]
        ]
