"""Manipulator link models."""

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from ...bodies import Body, ComplexBody
from ...math.matrices import R
from ...urdf import Link as URDFLink
from ...urdf import Origin

if TYPE_CHECKING:
    from numpy.typing import NDArray


class Link(ComplexBody):
    """Manipulator link."""

    def __init__(
        self,
        name: str,
        lengths: tuple[float, float, float] = (0, 0, 0),
        angles: tuple[float, float, float] = (0, 0, 0),
        bodies: Sequence[Body] | None = None,
        is_abstract: bool = False,
    ) -> None:
        """Initialize a link.

        Args:
            lengths: link dimensions.
            name: link name.
            bodies: all bodies, making up the link.
            angles: rotation angles to the next coordinate frame.
            is_abstract: whether the link is abstract.
        """
        self.lengths: NDArray[np.float64] = np.array([lengths]).transpose()
        if bodies is None:
            bodies = []
        self.length = np.linalg.norm(self.lengths)
        self.angles = angles
        roll, pitch, yaw = R.to_rpy(R.rotx(angles[0]) @ R.roty(angles[1]) @ R.rotz(angles[2]))
        self.origin = Origin(*lengths, roll, pitch, yaw)
        self.is_abstract = is_abstract
        super().__init__(name, bodies)

    @property
    def urdf(self) -> URDFLink:
        """URDF link representation."""
        return URDFLink(
            name=self.name,
            inertial=self.inertial if self.bodies else None,
            collisions=[collision for body in self.bodies if body.collision for collision in body.collision],
            visuals=[visual for body in self.bodies if body.visual for visual in body.visual],
            is_abstract=self.is_abstract,
        )
