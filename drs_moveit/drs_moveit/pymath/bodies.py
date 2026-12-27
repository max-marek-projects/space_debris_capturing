"""Rigid body modeling."""

from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from functools import reduce
from math import cos, pi, sin
from operator import add
from typing import Concatenate, Self, final
from warnings import warn

import numpy as np
from numpy.typing import NDArray

from .config import SECTORS_AMOUNT
from .math import get_tensor
from .math.matrices import R
from .math.utils import ensure_zeros
from .urdf import Box, Collision, Geometry, Inertial, Material, Origin, Visual
from .urdf import Cylinder as URDFCylinder
from .urdf import Link as URDFLink
from .urdf import Sphere as URDFSphere


@dataclass
class Body:
    """Rigid body model."""

    visual: list[Visual] = field(default_factory=lambda: [])
    inertial: Inertial | None = None
    collision: list[Collision] = field(default_factory=lambda: [])

    @classmethod
    def from_density[B: Body, **P](
        cls: Callable[Concatenate[float, P], B], density: float, *args: P.args, **kwargs: P.kwargs
    ) -> B:
        """Construct a body whose first constructor argument is mass.

        Args:
            density: Material density in kilograms per cubic meter.
            *args: Positional geometry parameters.
            **kwargs: Named constructor parameters.

        Returns:
            Body with mass computed from its volume and density.
        """
        body = cls(0, *args, **kwargs)
        body.mass = density * body.volume
        return body

    def __post_init__(self) -> None:
        """Initialize the body."""
        self._update_inertia()

    @property
    def inertia_tensor(self) -> NDArray[np.float64]:
        """Inertia tensor before rotation.

        Returns:
            Unrotated point mass inertia tensor.
        """
        if not self.inertial:
            return np.zeros((3, 3))
        return self.inertial.inertia

    @inertia_tensor.setter
    def inertia_tensor(self, value: NDArray[np.float64]) -> None:
        """Set the inertia tensor.

        Args:
            value: inertia tensor.
        """
        if self.inertial:
            self.inertial.inertia = value
        else:
            self.inertial = Inertial(inertia=value)

    @property
    def volume(self) -> float:
        """Body volume.

        Returns:
            Body volume.
        """
        warn('Volume is undefined for an abstract body', RuntimeWarning, stacklevel=2)
        return 0

    def _update_inertia(self) -> None:
        """Update the inertia properties."""
        pass

    @property
    def mass(self) -> float:
        """Body mass.

        Returns:
            Mass of the body.
        """
        if not self.inertial:
            return 0
        return self.inertial.mass

    @mass.setter
    def mass(self, value: float) -> None:
        """Set the body mass.

        Args:
            value: mass of the body.
        """
        if self.inertial:
            self.inertial.mass = value
        else:
            self.inertial = Inertial(mass=value)
        self._update_inertia()

    @property
    def density(self) -> float:
        """Body density.

        Returns:
            Ratio of mass to volume.
        """
        return self.mass / self.volume

    @property
    def position(self) -> NDArray[np.float64]:
        """Position of the center of mass."""
        if self.visual and len(self.visual) == 1 and self.visual[0].origin:
            return np.array(
                [[self.visual[0].origin.x, self.visual[0].origin.y, self.visual[0].origin.z]],
            ).transpose()
        return np.array([[0, 0, 0]]).transpose()

    @position.setter
    def position(self, value: NDArray[np.float64]) -> None:
        """Set the position of the center of mass.

        Raises:
            ValueError: The supplied geometry or dimensions are invalid.
        """
        if value.shape == (3, 1):
            value = value[:, 0]
        if value.shape != (3,):
            raise ValueError(f'Invalid value: {value}, {value.shape}')
        if not self.visual:
            raise NotImplementedError('No visual geometry specified')
        if not len(self.visual) == 1:
            raise ValueError('Exactly one visual geometry is required, to determine position')
        if self.visual[0].origin:
            self.visual[0].origin.x, self.visual[0].origin.y, self.visual[0].origin.z = value
        else:
            self.visual[0].origin = Origin(*value)
        if self.collision:
            if not len(self.collision) == 1:
                raise ValueError('Exactly one collision geometry is required, to determine position')
            self.collision[0].origin = self.visual[0].origin
        self._update_inertia()

    @property
    def urdf(self) -> URDFLink:
        """Represent the body in URDF."""
        return URDFLink(
            'body',
            visuals=self.visual if isinstance(self.visual, list) else [self.visual] if self.visual else [],
            inertial=self.inertial,
            collisions=(
                self.collision if isinstance(self.collision, list) else [self.collision] if self.collision else []
            ),
        )


@final
class Point(Body):
    """Point mass."""

    volume = 0
    RADIUS = 0.1

    def __init__(
        self,
        mass: float,
        origin: Origin | None = None,
        material: Material | None = None,
        add_collision: bool = True,
        name: str | None = None,
    ) -> None:
        """Initialize a point mass."""
        geometry = Geometry(sphere=URDFSphere(radius=self.RADIUS))
        super().__init__(
            [Visual(name=f'{name}_visual' if name else None, geometry=geometry, material=material, origin=origin)],
            Inertial(mass=mass, inertia=np.zeros([3, 3]), origin=origin),
            (
                [Collision(name=f'{name}_collision' if name else None, geometry=geometry, origin=origin)]
                if add_collision
                else []
            ),
        )

    def _update_inertia(self) -> None:
        pass


@final
class Cylinder(Body):
    """Cylindrical body."""

    def __init__(
        self,
        mass: float,
        length: float,
        radius: float,
        origin: Origin | None = None,
        material: Material | None = None,
        add_collision: bool = True,
        name: str | None = None,
    ) -> None:
        """Initialize the rigid body.

        Args:
            add_collision: whether to include collision geometry.
            material: material assigned to the component.
            name: component name.
            origin: pose relative to the parent frame.
            mass: body mass.
            length: cylinder length.
            radius: cylinder radius.
        """
        self.cylinder = URDFCylinder(radius=radius, length=length)
        self.geometry = Geometry(cylinder=self.cylinder)
        super().__init__(
            [Visual(name=f'{name}_visual' if name else None, geometry=self.geometry, material=material, origin=origin)],
            Inertial(mass=mass, inertia=np.zeros([3, 3]), origin=origin),
            (
                [Collision(name=f'{name}_collision' if name else None, geometry=self.geometry, origin=origin)]
                if add_collision
                else []
            ),
        )

    def _update_inertia(self) -> None:
        """Update the inertia properties."""
        if not self.inertial:
            return
        jx = self.mass * (self.cylinder.radius**2 / 4 + self.cylinder.length**2 / 12)
        jz = self.mass * self.cylinder.radius**2 / 4
        x, y, z, roll, pitch, yaw = (
            (*self.visual[0].origin,) if self.visual and self.visual[0].origin else (0, 0, 0, 0, 0, 0)
        )
        rotation_matrix = R.rotz(yaw) @ R.roty(pitch) @ R.rotx(roll)
        inertias = (
            ensure_zeros(rotation_matrix @ np.diag((jx, jx, jz)) @ rotation_matrix.transpose())
            + get_tensor(np.array([[x, y, z]]).transpose()) * self.mass
        )
        self.inertial.inertia = inertias

    @property
    def length(self) -> float:
        """Cylinder length.

        Returns:
            Cylinder length from geometry.
        """
        return self.cylinder.length

    @length.setter
    def length(self, value: float) -> None:
        """Set the cylinder length."""
        self.cylinder.length = value
        self.geometry.cylinder = self.cylinder
        if self.visual:
            self.visual[0].geometry = self.geometry
        if self.collision:
            self.collision[0].geometry = self.geometry
        self._update_inertia()

    @property
    def radius(self) -> float:
        """Cylinder radius.

        Returns:
            Cylinder radius from geometry.
        """
        return self.cylinder.radius

    @radius.setter
    def radius(self, value: float) -> None:
        """Set the cylinder radius."""
        self.cylinder.radius = value
        self.geometry.cylinder = self.cylinder
        if self.visual:
            self.visual[0].geometry = self.geometry
        if self.collision:
            self.collision[0].geometry = self.geometry
        self._update_inertia()

    @property
    def volume(self) -> float:
        """Body volume.

        Returns:
            Body volume.
        """
        return self.length * self.radius**2 * pi


@final
class HollowCylinder(Body):
    """Hollow cylinder model."""

    def __init__(
        self,
        mass: float,
        length: float,
        outer_radius: float,
        inner_radius: float,
        origin: Origin | None = None,
        material: Material | None = None,
        add_collision: bool = True,
        name: str | None = None,
    ) -> None:
        """Initialize the rigid body.

        Args:
            add_collision: whether to include collision geometry.
            material: material assigned to the component.
            name: component name.
            origin: pose relative to the parent frame.
            mass: body mass.
            length: cylinder length.
            outer_radius: outer cylinder radius.
            inner_radius: inner cylinder radius.
        """
        self.cylinder = URDFCylinder(radius=outer_radius, length=length)
        self.geometry = Geometry(cylinder=self.cylinder)
        self._inner_radius = inner_radius
        self.add_collision = add_collision
        self.name = name
        super().__init__(
            [Visual(name=f'{name}_visual' if name else None, geometry=self.geometry, material=material, origin=origin)],
            Inertial(mass=mass, inertia=np.zeros([3, 3]), origin=origin),
            [],
        )
        self.set_collision()

    def set_collision(self) -> None:
        """Set the collision geometry."""
        if self.add_collision:
            sector = 2 * pi / SECTORS_AMOUNT
            sector_width = 2 * self.cylinder.radius * sin(sector / 2)
            middle_radius = (self.cylinder.radius + self.inner_radius) / 2
            self.collision = [
                Collision(
                    name=f'{self.name}_collision{i}' if self.name else None,
                    geometry=Geometry(
                        box=Box(
                            length=sector_width,  # axis x
                            width=self.cylinder.length,  # axis y
                            height=self.cylinder.radius - self.inner_radius,  # axis z
                        ),
                    ),
                    origin=(self.visual[0].origin if self.visual[0].origin else Origin())
                    + Origin(x=middle_radius * cos(sector * i), y=middle_radius * sin(sector * i), yaw=sector * i),
                )
                for i in range(SECTORS_AMOUNT)
            ]

    def _update_inertia(self) -> None:
        """Update the inertia properties."""
        if not self.inertial:
            return
        jx = self.mass * ((self.cylinder.radius**2 + self._inner_radius**2) / 4 + self.cylinder.length**2 / 12)
        jz = self.mass * (self.cylinder.radius**2 + self._inner_radius**2) / 4
        x, y, z, roll, pitch, yaw = (
            (*self.visual[0].origin,) if self.visual and self.visual[0].origin else (0, 0, 0, 0, 0, 0)
        )
        rotation_matrix = R.rotz(yaw) @ R.roty(pitch) @ R.rotx(roll)
        inertia = (
            ensure_zeros(rotation_matrix @ np.diag((jx, jx, jz)) @ rotation_matrix.transpose())
            + get_tensor(np.array([[x, y, z]]).transpose()) * self.mass
        )
        self.inertial.inertia = inertia

    @property
    def length(self) -> float:
        """Cylinder length.

        Returns:
            Cylinder length from geometry.
        """
        return self.cylinder.length

    @length.setter
    def length(self, value: float) -> None:
        """Set the cylinder length."""
        self.cylinder.length = value
        self.geometry.cylinder = self.cylinder
        if self.collision:
            self.collision[0].geometry = self.geometry
        if self.visual:
            self.visual[0].geometry = self.geometry
        self.set_collision()
        self._update_inertia()

    @property
    def outer_radius(self) -> float:
        """Cylinder length.

        Returns:
            Cylinder length from geometry.
        """
        return self.cylinder.radius

    @outer_radius.setter
    def outer_radius(self, value: float) -> None:
        """Set the cylinder length."""
        self.cylinder.radius = value
        self.geometry.cylinder = self.cylinder
        if self.collision:
            self.collision[0].geometry = self.geometry
        if self.visual:
            self.visual[0].geometry = self.geometry
        self.set_collision()
        self._update_inertia()

    @property
    def inner_radius(self) -> float:
        """Inner radius."""
        return self._inner_radius

    @inner_radius.setter
    def inner_radius(self, value: float) -> None:
        """Set the radius."""
        self._inner_radius = value
        self.set_collision()
        self._update_inertia()

    @property
    def volume(self) -> float:
        """Body volume.

        Returns:
            Body volume.
        """
        return self.length * (self.outer_radius**2 - self.inner_radius**2) * pi


@dataclass
class ComplexBody:
    """Composite body."""

    name: str
    bodies: Sequence[Body]

    def __post_init__(self) -> None:
        """Initialize a composite body."""
        if self.bodies:
            self.inertial: Inertial | None = Inertial(mass=self.mass, inertia=self.inertia_tensor)
        else:
            self.inertial = None
        self.visual: list[Visual] = []
        self.collision: list[Collision] = []
        for body in self.bodies:
            if body.collision:
                self.collision.extend(body.collision)
            if body.visual:
                self.visual.extend(body.visual)

    @property
    def mass(self) -> float:
        """Composite body mass."""
        return sum([body.inertial.mass for body in self.bodies if body.inertial])

    @property
    def radius(self) -> NDArray[np.float64]:
        """Center of mass radius."""
        return (
            (reduce(add, [body.position * body.mass for body in self.bodies]) / self.mass)
            if self.mass
            else np.zeros((3, 1))
        )

    @property
    def inertia_tensor(self) -> NDArray[np.float64]:
        """Inertia tensor."""
        return reduce(
            add,
            [
                body.inertia_tensor + (-get_tensor(body.position) + get_tensor(self.radius)) * body.mass
                for body in self.bodies
            ],
            np.zeros((3, 3)),
        )

    @property
    def urdf(self) -> URDFLink:
        """Represent the body in URDF."""
        return URDFLink(self.name, visuals=self.visual, inertial=self.inertial, collisions=self.collision)

    def __mul__(self, other: float) -> Self:
        """Multiply the body by a scalar (scale its mass).

        Returns:
            Product of the two operands.
        """
        item = deepcopy(self)
        for body in item.bodies:
            body.mass *= other
        return item

    def __add__(self, other: 'ComplexBody') -> Self:
        """Combine two composite bodies.

        Returns:
            Sum of the operands.
        """
        item = deepcopy(self)
        item.bodies = [*self.bodies, *other.bodies]
        return item
