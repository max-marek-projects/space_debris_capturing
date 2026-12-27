"""Base URDF functionality."""

from abc import ABC
from collections.abc import Iterator
from dataclasses import dataclass
from typing import ClassVar, Self, Unpack, final

import numpy as np
from numpy.typing import NDArray

from drs_moveit.pymath.math.matrices import R, T

from .elements import Element, ElementTree, indent
from .types import UrdfTypesParams


class URDFBasic(ABC):
    """Base URDF functionality."""

    TAG: ClassVar[str]

    def _get_tag_name(self, **kwargs: Unpack[UrdfTypesParams]) -> str:
        """Select a tag name based on output settings.

        Returns:
            XML tag for the requested format.
        """
        return self.TAG

    def get_tree(self, **kwargs: Unpack[UrdfTypesParams]) -> ElementTree:
        """Build the element tree for URDF.

        Returns:
            Formatted XML document.
        """
        tree = ElementTree(element=self.to_urdf(**kwargs))
        indent(tree)
        return tree

    def to_urdf(self, **kwargs: Unpack[UrdfTypesParams]) -> Element:
        """Get the URDF element representation.

        Returns:
            Generated robot description element.
        """
        element = Element(self._get_tag_name(**kwargs), self._get_urdf_params(**kwargs))
        text = self._get_urdf_text(**kwargs)
        if text is not None:
            element.text = text
        element.extend(self._get_urdf_children(**kwargs))
        return element

    def _get_urdf_params(self, **kwargs: Unpack[UrdfTypesParams]) -> dict[str, str]:
        """Get URDF attributes.

        Returns:
            XML attributes for this element.
        """
        return {}

    def _get_urdf_children(self, **kwargs: Unpack[UrdfTypesParams]) -> list[Element]:
        """Get child elements.

        Returns:
            Child elements in serialization order.
        """
        return []

    def _get_urdf_text(self, **kwargs: Unpack[UrdfTypesParams]) -> str | None:
        """Get the element text.

        Returns:
            Text content, if present.
        """
        return None


@dataclass
class PositionBasic(URDFBasic):
    """Base pose class."""

    x: float = 0
    y: float = 0
    z: float = 0
    roll: float = 0
    pitch: float = 0
    yaw: float = 0

    @property
    def transformation_matrix(self) -> NDArray[np.float64]:
        """Homogeneous transformation."""
        return T.transl(self.x, self.y, self.z) @ T.trotx(self.roll) @ T.troty(self.pitch) @ T.trotz(self.yaw)

    @classmethod
    def from_transformation_matrix(cls, matrix: NDArray[np.float64]) -> Self:
        """Construct from a homogeneous transformation.

        Returns:
            Pose extracted from the transformation matrix.
        """
        return cls(matrix[0, 3], matrix[1, 3], matrix[2, 3], *R.to_rpy(matrix[:3, :3]))

    def __add__(self, other: Self) -> Self:
        """Add another pose.

        Returns:
            Sum of the operands.
        """
        return self.__class__.from_transformation_matrix(self.transformation_matrix @ other.transformation_matrix)


@final
class Origin(PositionBasic):
    """Element pose."""

    TAG: ClassVar[str] = 'origin'

    def _get_tag_name(self, **kwargs: Unpack[UrdfTypesParams]) -> str:
        """Get the tag name.

        Returns:
            XML tag for the requested format.
        """
        if kwargs.get('sdf'):
            return 'pose'
        return super()._get_tag_name(**kwargs)

    def _get_urdf_params(self, **kwargs: Unpack[UrdfTypesParams]) -> dict[str, str]:
        """Get tag parameters.

        Returns:
            XML attributes for this element.
        """
        if kwargs.get('sdf'):
            return {}
        return {
            'xyz': f'{self.x:.5g} {self.y:.5g} {self.z:.5g}',
            'rpy': f'{self.roll:.5g} {self.pitch:.5g} {self.yaw:.5g}',
        }

    def _get_urdf_text(self, **kwargs: Unpack[UrdfTypesParams]) -> str | None:
        """Get the tag text.

        Returns:
            Text content, if present.
        """
        if kwargs.get('sdf'):
            return f'{self.x:.5g} {self.y:.5g} {self.z:.5g} {self.roll:.5g} {self.pitch:.5g} {self.yaw:.5g}'
        return super()._get_urdf_text(**kwargs)

    def __iter__(self) -> Iterator:
        """Iterate over pose parameters."""
        yield from [self.x, self.y, self.z, self.roll, self.pitch, self.yaw]
