"""Modeling axles (shafts) of the gearbox."""

from math import ceil, cos, isclose, pi, sin
from typing import TYPE_CHECKING

from matplotlib import pyplot as plt
from matplotlib.patches import Polygon

from ...exceptions import WrongArgumentValueError
from ...materials import Material
from ...materials.steels import Steel45
from .bearings import Bearing
from .exceptions import GearboxCalculationFailedError
from .parts import Part

if TYPE_CHECKING:
    from .gears import Gear


class Shaft(Part):
    """Axle (shaft) of the gearbox."""

    def __init__(
        self,
        length: float,
        material: type[Material] = Steel45,
        diameter: float | None = None,
        max_torque: float = 0,
        max_speed: float = 0,
        max_linear_speed: float = 0,
        outer_rings_rotating: bool = False,
        supports: tuple[bool, bool] | None = None,
    ) -> None:
        """Initialize the axle (shaft) of the gearbox."""
        self.length = length
        self.gears_connections: list[GearShaftConnection] = []
        self.material = material
        self._diameter = diameter
        if not supports:
            supports = (True, True)
        self.supports = supports
        super().__init__(max_speed=max_speed, max_torque=max_torque, max_linear_speed=max_linear_speed)
        self.outer_rings_rotating = outer_rings_rotating

    @property
    def diameter(self) -> float:
        """Shaft diameter.

        Raises:
            WrongArgumentValueError: Diameter is undefined.
        """
        if not self._diameter:
            raise WrongArgumentValueError('Diameter is undefined')
        return self._diameter

    @diameter.setter
    def diameter(self, value: float) -> None:
        """Set the diameter."""
        self._diameter = value

    @property
    def mass(self) -> float:
        """Calculate axle inertia."""
        return sum([gear_shaft.gear.mass for gear_shaft in self.gears_connections]) + (
            (pi * self.length * self.material.DENSITY / 1000 * self.diameter**2 * 10 ** (-6) / 4)
            if self.diameter
            else 0
        )

    @property
    def inertia(self) -> float:
        """Calculate axle inertia."""
        return sum([gear_shaft.gear.inertia for gear_shaft in self.gears_connections]) + (
            (pi * self.length * self.material.DENSITY / 1000 * self.diameter**4 * 10 ** (-12) / 32)
            if self.diameter
            else 0
        )

    @property
    def reduced_inertia(self) -> float:
        """Calculate reflected inertia."""
        shafts: list[tuple[Shaft, float]] = [(self, 1.0)]
        processed_shafts = []
        reduced_inertia = 0.0
        while shafts:
            shaft, current_ratio = shafts.pop()
            processed_shafts.append(shaft)
            new_shafts = [
                (contact.parts[1].shaft_connection.shaft, contact.speeds_ratio)
                for gear_shaft in shaft.gears_connections
                for contact in gear_shaft.gear.contacts
                if contact.parts[1].shaft_connection
            ]
            for part_connection in self.parts_connections:
                if isinstance(part_connection.parts[1], Shaft):
                    new_shafts.append((part_connection.parts[1], part_connection.speeds_ratio))
            for new_shaft, ratio in new_shafts:
                if new_shaft not in processed_shafts and new_shaft not in shafts:
                    shafts.append((new_shaft, current_ratio * ratio))
            reduced_inertia += (
                shaft.inertia / current_ratio**2 + (shaft.max_linear_speed / shaft.max_speed) ** 2 * shaft.mass
            )
        return reduced_inertia

    def plot(self) -> None:
        """Plot the axle."""
        fig = plt.figure()
        ax = fig.add_subplot()
        ax.plot([0, self.length], [0, 0], '--', color='black', linewidth=1)
        max_gear_diameter = 0.0
        for gear_connection in self.gears_connections:
            gear_connection.gear.plot(ax=ax, zero_position=(gear_connection.position, 0))
            if gear_connection.gear.diameter > max_gear_diameter:
                max_gear_diameter = gear_connection.gear.diameter
        x_level = -max_gear_diameter / 2 - 15
        y_level = x_level - 15
        ax.plot(
            [0, 0],
            [0, y_level],
            '--',
            color='black',
            linewidth=1,
        )
        ax.text(-5, x_level, r'${M_x}^{+}_{-}$')
        ax.plot(
            [self.length, self.length],
            [0, y_level],
            '--',
            color='black',
            linewidth=1,
        )
        ax.text(-5, y_level, r'${M_y}^{+}_{-}$')
        ax.plot([0, self.length], [x_level, x_level], '--', color='black', linewidth=1)
        ax.plot([0, self.length], [y_level, y_level], '--', color='black', linewidth=1)
        for gear_connection in self.gears_connections:
            ax.plot(
                [gear_connection.position, gear_connection.position],
                [0, y_level],
                '--',
                color='black',
                linewidth=1,
            )
        x_forces, y_forces, z_forces, x_bending_torques, y_bending_torques = self.forces_and_torques
        max_x_force = abs(max(x_forces, key=lambda data: abs(data[1]))[1])
        for position, x_force in x_forces:
            if x_force:
                ax.arrow(
                    position,
                    x_level,
                    0,
                    (5 / max_x_force * x_force) if max_x_force else 0,
                    head_length=1,
                    head_width=1,
                )
                ax.text(
                    position + 1,
                    x_level + ((5 / max_x_force * x_force) if max_x_force else 0) * (-1 if x_level > 0 else 1),
                    f'{x_force:0.2f} N',
                    fontsize=7,
                )
        max_y_force = abs(max(y_forces, key=lambda data: abs(data[1]))[1])
        for position, y_force in y_forces:
            if y_force:
                ax.arrow(
                    position,
                    y_level,
                    0,
                    (5 / max_y_force * y_force) if max_y_force else 0,
                    head_length=1,
                    head_width=1,
                )
                ax.text(
                    position + 1,
                    y_level + ((5 / max_y_force * y_force) if max_y_force else 0) * (-1 if y_level > 0 else 1),
                    f'{y_force:0.2f} N',
                    fontsize=7,
                )
        max_force = max(max([force for _, force in z_forces]), max_x_force, max_y_force)
        counter = 0
        for position, z_force in z_forces:
            if z_force:
                for level in (x_level, y_level):
                    ax.arrow(
                        position,
                        level,
                        (5 / max_force * z_force) if max_force else 0,
                        0,
                        head_length=1,
                        head_width=1,
                    )
                    ax.text(
                        position,
                        level + (1 if counter % 2 == 0 else -3),
                        f'{z_force:0.2f} N',
                        fontsize=7,
                    )
                counter += 1
        max_x_bending_torque = abs(max(x_bending_torques, key=lambda data: abs(data[1]))[1])
        ax.add_patch(
            Polygon(
                [
                    (0, x_level),
                    *[
                        (
                            position,
                            x_level + ((x_bending_torque / max_x_bending_torque * 5) if max_x_bending_torque else 0),
                        )
                        for position, x_bending_torque in x_bending_torques
                    ],
                    (self.length, x_level),
                ],
                alpha=1,
                fill=False,
                hatch='||',
            ),
        )
        max_y_bending_torque = abs(max(y_bending_torques, key=lambda data: abs(data[1]))[1])
        ax.add_patch(
            Polygon(
                [
                    (0, y_level),
                    *[
                        (
                            position,
                            y_level + ((y_bending_torque / max_y_bending_torque * 5) if max_y_bending_torque else 0),
                        )
                        for position, y_bending_torque in y_bending_torques
                    ],
                    (self.length, y_level),
                ],
                alpha=1,
                fill=False,
                hatch='||',
            ),
        )
        plt.show()

    def calculate_diameter(self) -> None:
        """Calculate the diameter."""
        self.diameter = ceil(max([self.diameter_from_torsional_stiffness, self.diameter_from_bending_stiffness]))

    @property
    def diameter_from_torsional_stiffness(self) -> float:
        """Diameter based on torsional stiffness."""
        return (self.rotational_torque * 1000 / (0.2 * 10 ** (-6) * self.material.TORSIONAL_STRENGTH)) ** (1 / 3)

    @property
    def rotational_torque(self) -> float:
        """Total torque."""
        return self.gears_connections[0].gear.max_torque

    @property
    def diameter_from_bending_stiffness(self) -> float:
        """Diameter based on torsional stiffness."""
        _, _, _, x_bending_torques, y_bending_torques = self.forces_and_torques
        max_bending_torque = 0
        for (_, x_bending_torque), (_, y_bending_torque) in zip(x_bending_torques, y_bending_torques, strict=False):
            bending_torque = (x_bending_torque**2 + y_bending_torque**2) ** (1 / 2)
            if bending_torque > max_bending_torque:
                max_bending_torque = bending_torque

        max_torque = (max_bending_torque**2 + 0.75 * self.rotational_torque**2) ** (1 / 2)

        return (max_torque * 1000 / (0.1 * 10 ** (-6) * self.material.TENSILE_STRENGTH)) ** (1 / 3)

    @property
    def forces_and_torques(
        self,
    ) -> tuple[
        list[tuple[float, float]],
        list[tuple[float, float]],
        list[tuple[float, float]],
        list[tuple[float, float]],
        list[tuple[float, float]],
    ]:
        """Calculate forces and moments at key points.

        Raises:
            GearboxCalculationFailedError: No supports specified.
        """
        x_forces: list[tuple[float, float]] = []
        y_forces: list[tuple[float, float]] = []
        z_forces: list[tuple[float, float]] = []
        for gear_connection in self.gears_connections:
            x_force = 0.0
            y_force = 0.0
            z_force = 0.0
            for gears_contacts in gear_connection.gear.contacts:
                radial_force = gears_contacts.radial_force
                tangential_force = (-1 if gears_contacts.free_rolling_on else 1) * gears_contacts.rotational_force
                axial_force = gears_contacts.axial_force
                x_force += radial_force * cos(gears_contacts.angle) - tangential_force * sin(gears_contacts.angle)
                y_force += radial_force * sin(gears_contacts.angle) + tangential_force * cos(gears_contacts.angle)
                z_force += axial_force
                if isclose(x_force, 0, abs_tol=1e-9):
                    x_force = 0
                if isclose(y_force, 0, abs_tol=1e-9):
                    y_force = 0
                if isclose(z_force, 0, abs_tol=1e-9):
                    z_force = 0
            x_forces.append((gear_connection.position, x_force))
            y_forces.append((gear_connection.position, y_force))
            z_forces.append((gear_connection.position, z_force))

        if not any(self.supports):
            raise GearboxCalculationFailedError('No supports specified')
        if not self.supports[0]:
            x_forces.insert(0, (0, 0))
            y_forces.insert(0, (0, 0))
            x_forces.append((self.length, -sum(force for _, force in x_forces)))
            y_forces.append((self.length, -sum(force for _, force in y_forces)))
            z_forces.insert(0, (0, 0))
            z_forces.append((self.length, -sum(force for _, force in z_forces)))
        elif not self.supports[1]:
            x_forces.insert(0, (0, -sum(force for _, force in x_forces)))
            y_forces.insert(0, (0, -sum(force for _, force in y_forces)))
            z_forces.insert(0, (0, -sum(force for _, force in z_forces)))
            x_forces.append((self.length, 0))
            y_forces.append((self.length, 0))
            z_forces.append((self.length, 0))
        else:
            z_force_sum = -sum(force for _, force in z_forces)
            x_force_end = (self.length, self.get_left_reaction(x_forces))
            y_force_end = (self.length, self.get_left_reaction(y_forces))
            x_force_start = (0, self.get_right_reaction(x_forces))
            y_force_start = (0, self.get_right_reaction(y_forces))
            x_forces.insert(0, x_force_start)
            y_forces.insert(0, y_force_start)
            z_forces.insert(0, (0, z_force_sum / 2))
            x_forces.append(x_force_end)
            y_forces.append(y_force_end)
            z_forces.append((self.length, z_force_sum / 2))

        x_bending_torques: list[tuple[float, float]] = []
        y_bending_torques: list[tuple[float, float]] = []
        for position, _ in x_forces:
            x_bending_torques.append(
                (
                    position,
                    sum(
                        (
                            data[1] * (position - data[0]) / 1000
                            for data in filter(lambda data: data[0] <= position, x_forces)
                        ),
                    ),
                ),
            )
            y_bending_torques.append(
                (
                    position,
                    sum(
                        (
                            data[1] * (position - data[0]) / 1000
                            for data in filter(lambda data: data[0] <= position, y_forces)
                        ),
                    ),
                ),
            )
        return x_forces, y_forces, z_forces, x_bending_torques, y_bending_torques

    def __or__(self, other: 'Gear') -> None:
        """Mount gears on shafts."""
        other.__or__(self)

    def get_left_reaction(self, forces: list[tuple[float, float]]) -> float:
        """Get the left support load.

        Returns:
            Reaction at the left support.
        """
        return -sum([position * force for position, force in forces]) / self.length

    def get_right_reaction(self, forces: list[tuple[float, float]]) -> float:
        """Get the right support load.

        Returns:
            Reaction at the right support.
        """
        return -sum([(self.length - position) * force for position, force in forces]) / self.length

    @property
    def bearings(self) -> tuple[Bearing | None, Bearing | None]:
        """Select bearings.

        Raises:
            GearboxCalculationFailedError: Calculate the shaft diameter first.
        """
        bearings: list[Bearing | None] = [None, None]
        x_forces, y_forces, z_forces, _, _ = self.forces_and_torques
        if not self.diameter:
            raise GearboxCalculationFailedError('Calculate the shaft diameter first')
        if self.supports[0]:
            radial_force = (x_forces[0][1] ** 2 + y_forces[0][1] ** 2) ** (1 / 2)
            axial_force = z_forces[0][1]
            bearings[0] = Bearing.from_force(
                radial_force=radial_force,
                axial_force=axial_force,
                outer_ring=self.outer_rings_rotating,
                rpm=self.rpm,
                max_diameter=self.diameter,
            )
        if self.supports[1]:
            radial_force = (x_forces[-1][1] ** 2 + y_forces[-1][1] ** 2) ** (1 / 2)
            axial_force = z_forces[-1][1]
            bearings[-1] = Bearing.from_force(
                radial_force=radial_force,
                axial_force=axial_force,
                outer_ring=self.outer_rings_rotating,
                rpm=self.rpm,
                max_diameter=self.diameter,
            )
        return bearings[0], bearings[-1]

    @property
    def efficiency(self) -> float:
        """Shaft efficiency."""
        bearings = self.bearings
        if self.max_torque:
            return (
                self.max_torque - sum([bearing.friction_torque for bearing in bearings if bearing])
            ) / self.max_torque
        friction_force = (
            sum([bearing.friction_torque for bearing in bearings if bearing])
            * max([gear_connection.gear.diameter for gear_connection in self.gears_connections])
            / 1000
        )
        x_forces, y_forces, z_forces, _, _ = self.forces_and_torques
        max_force = max(
            (x_force**2 + y_force**2 + z_force**2) * (1 / 2)
            for (_, x_force), (_, y_force), (_, z_force) in zip(x_forces, y_forces, z_forces, strict=False)
        )
        return (max_force - friction_force) / max_force


class GearShaftConnection:
    """Gear and axle connection (shaft)."""

    def __init__(
        self,
        gear: 'Gear',
        shaft: 'Shaft',
        diameter: float = 0,
        width: float = 0,
        position: float = 0,
        left: bool = True,
    ) -> None:
        """Initialize the axle (shaft) and gear connection."""
        self.gear = gear
        self.shaft = shaft
        self.diameter = diameter
        self.width = width
        self.position = position
        self.left = left


class Carrier(Shaft):
    """Annular carrier model."""

    def __init__(
        self,
        length: float,
        material: type[Material] = Steel45,
        diameter: float | None = None,
        max_torque: float = 0,
        max_speed: float = 0,
        max_linear_speed: float = 0,
    ) -> None:
        """Initialize the gear carrier model."""
        super().__init__(length, material, diameter, max_torque, max_speed, max_linear_speed)
