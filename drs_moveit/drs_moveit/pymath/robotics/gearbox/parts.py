"""Gearbox component models."""

from ...config import RADPS_IN_RPM
from ...utils import LoggerHandler
from .contacts import PartsContact


class Part(LoggerHandler):
    """Gearbox components."""

    def __init__(
        self,
        max_torque: float = 0,
        max_speed: float = 0,
        max_linear_speed: float = 0,
    ) -> None:
        """Initialize a gear."""
        self.max_torque = max_torque
        self.max_speed = max_speed
        self.max_linear_speed = max_linear_speed
        self.parts_connections: list[PartsContact] = []

    @property
    def rpm(self) -> float:
        """Rotational speed in revolutions per minute.

        Returns:
            Computed revolutions per minute.
        """
        return self.max_speed / RADPS_IN_RPM

    def __truediv__(self, other: 'Part') -> None:
        """Connect this part to another part."""
        self.parts_connections.append(PartsContact(self, other))
        other.parts_connections.append(PartsContact(other, self))
