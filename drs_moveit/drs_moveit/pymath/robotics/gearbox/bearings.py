"""Bearing simulation."""

from ...utils import LoggerHandler
from .exceptions import GearboxCalculationFailedError


class Bearing(LoggerHandler):
    """Bearing model."""

    class Constants:
        """Constants used by the model."""

        DURABILITY = 5000
        FRICTION_RADIAL = 0.02
        FRICTION_AXIAL = 0.04
        STIFFNESS = 1.3
        TIME = 1.1

    def __init__(
        self,
        name: str,
        inner_diameter: float,
        outer_diameter: float,
        radial_force: float = 0,
        axial_force: float = 0,
        outer_ring: bool = False,
    ) -> None:
        """Initialize the bearing model."""
        self.name = name
        self.inner_diameter = inner_diameter
        self.outer_diameter = outer_diameter
        self.radial_force = radial_force
        self.axial_force = axial_force
        self.outer_ring = outer_ring

    @classmethod
    def from_force(
        cls,
        max_diameter: float,
        radial_force: float = 0,
        axial_force: float = 0,
        rpm: float = 0,
        outer_ring: bool = False,
        bearings_file: str = './data/bearings.csv',
    ) -> 'Bearing':
        """Select a bearing based on load.

        Returns:
            Component sized for the specified force.

        Raises:
            GearboxCalculationFailedError: Extend the bearing table.
        """
        from pandas import read_csv

        bearings = read_csv(bearings_file)
        equivalent_load = (1.2 if outer_ring else 1) * cls.Constants.STIFFNESS * cls.Constants.TIME * radial_force
        desired_load_capacity = 0.01 * equivalent_load * (60 * abs(rpm) * cls.Constants.DURABILITY) ** (1 / 3)
        bearings = bearings[
            ((bearings['outside diameter'] + bearings['diameter']) / 2 >= max_diameter)
            & (bearings['diameter'] < max_diameter)
            & (bearings['load capacity'] >= desired_load_capacity)
        ]
        if bearings.empty:
            raise GearboxCalculationFailedError('Extend the bearing table')
        min_diameter_bearings = bearings[bearings['diameter'] == bearings['diameter'].min()]
        suitable_bearing = min_diameter_bearings[
            min_diameter_bearings['load capacity'] == min_diameter_bearings['load capacity'].min()
        ].iloc[0]
        return Bearing(
            name=suitable_bearing['name'],
            inner_diameter=suitable_bearing['diameter'],
            outer_diameter=suitable_bearing['outside diameter'],
            radial_force=radial_force,
            axial_force=axial_force,
            outer_ring=outer_ring,
        )

    @property
    def ball_center_diameter(self) -> float:
        """Ball pitch diameter."""
        return (self.outer_diameter + self.inner_diameter) / 2

    @property
    def ball_diameter(self) -> float:
        """Ball diameter."""
        return (self.outer_diameter - self.inner_diameter) / 3

    @property
    def friction_torque(self) -> float:
        """Friction torque."""
        return (
            0.04 * self.ball_center_diameter
            + (
                1.25 * self.Constants.FRICTION_RADIAL * abs(self.radial_force)
                + 1.5 * self.Constants.FRICTION_AXIAL * abs(self.axial_force)
            )
            * self.ball_center_diameter
            / self.ball_diameter
        ) / 1000

    def __repr__(self) -> str:
        """Format the bearing for console output.

        Returns:
            Human-readable component description.
        """
        return f'Bearing {self.name}: {self.inner_diameter}-{self.outer_diameter}'
