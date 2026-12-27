"""Simple gear train simulation."""

from functools import cached_property
from math import cos, isclose, pi, sin, tan
from typing import TYPE_CHECKING, ClassVar, Self

from ...utils import LoggerHandler
from . import config as cfg
from .exceptions import GearboxCalculationFailedError

if TYPE_CHECKING:
    from .gears import Gear
    from .parts import Part


class PartsContact(LoggerHandler):
    """Connection between two gearbox components with a transmission ratio."""

    _instances: ClassVar[dict[tuple['Part', 'Part'], 'PartsContact']] = {}
    _initialized = False

    def __new__(cls, first_element: 'Part', second_part: 'Part') -> Self:
        """Create a connection."""
        parts = (first_element, second_part)
        instance = cls._instances.get(parts)
        if isinstance(instance, cls):
            return instance
        result = super().__new__(cls)
        cls._instances[parts] = result
        return result

    def __init__(self, first_element: 'Part', second_part: 'Part') -> None:
        """Initialize the connection between two parts."""
        self._initialized = False
        self.parts = (first_element, second_part)
        self._initialized = True

    @cached_property
    def reversed(self) -> Self:
        """Reverse contact pair."""
        return self.__class__(*self.parts[::-1])

    @property
    def speeds_ratio(self) -> float:
        """Speed ratio across the connection."""
        return self.parts[0].max_speed / self.parts[1].max_speed

    def __setattr__(self, name: str, value: object) -> None:
        """Set an attribute."""
        super().__setattr__(name, value)
        if (
            self._initialized
            and '_initialized' not in name
            and (not hasattr(self.reversed, name) or getattr(self.reversed, name) != value)
        ):
            self.reversed.__setattr__(name, value)


class GearsContact(PartsContact):
    """Simple gear train model."""

    parts: tuple['Gear', 'Gear']

    _init_names = ('parts', 'angle')

    class Constants:
        """Constants used for shaft calculations."""

        LOADS_DISTRIBUTION = 1.09
        FRICTION = 0.06
        OVERLAP = 1.2

    def __init__(
        self,
        first_gear: 'Gear',
        second_gear: 'Gear',
        angle: float = 0,
        free_rolling_on: bool = False,
    ) -> None:
        """Initialize the planetary gear arrangement A^b_{ha}.

        Args:
            angle: contact angle.
            first_gear: first gear in the mesh.
            free_rolling_on: gear allowed to rotate freely.
            second_gear: mating gear.

        Raises:
            GearboxCalculationFailedError: Incompatible gear types, modules or helix angles.
        """
        self._initialized = False
        super().__init__(first_gear, second_gear)
        self._initialized = False
        self.angle = angle
        self.free_rolling_on = free_rolling_on

        if self.parts[0].internal_teeth and self.parts[1].internal_teeth:
            raise GearboxCalculationFailedError(
                'Two internal gears cannot mesh.',
            )

        if self.parts[0].module:
            if (
                self.parts[0].module != self.parts[1].module
                and self.parts[0].module is not None
                and self.parts[1].module is not None
            ):
                raise GearboxCalculationFailedError('Gear modules differ.')
            if self.parts[0].teeth_angle != self.parts[1].teeth_angle:
                raise GearboxCalculationFailedError('Helix angles differ')
            self.__initialized = True
            return
        self._initialized = True

    @property
    def teeth_ratio(self) -> float:
        """Tooth count ratio."""
        return self.parts[1].teeth_amount / self.parts[0].teeth_amount

    def check_contact_strength(self) -> None:
        """Check the contact strength of the mesh.

        Raises:
            GearboxCalculationFailedError: The required contact strength exceeds the allowable limit.
        """
        sig = self.contact_loads
        if sig <= self.parts[0].allowable_contact_stress and sig <= self.parts[1].allowable_contact_stress:
            self.logger.info(
                f'Computed required contact strength {sig} is within the limit',
            )
        else:
            raise GearboxCalculationFailedError(
                f'Computed required contact strength {sig} exceeds the limit',
            )

    @property
    def ks(self) -> float:
        """Phase compensation factor for minimum error."""
        return next(filter(lambda key_value: self.teeth_ratio < key_value[0], cfg.Tables.KS.items()))[1]

    @property
    def k(self) -> float:
        """Phase compensation factor for maximum error."""
        return next(filter(lambda key_value: self.teeth_ratio < key_value[0], cfg.Tables.K.items()))[1]

    @property
    def jn_min(self) -> float:
        """Minimum guaranteed backlash."""
        distance = self.distance
        return next(
            filter(lambda key_value: distance < key_value[0], cfg.Tables.JN_MIN[self.parts[0].precision].items())
        )[1]

    @property
    def f_a(self) -> float:
        """Center distance tolerance."""
        distance = self.distance
        return next(filter(lambda key_value: distance < key_value[0], cfg.Tables.F_A[self.parts[0].precision].items()))[
            1
        ]

    @property
    def distance(self) -> float:
        """Calculate the gear center distance.

        Raises:
            GearboxCalculationFailedError: Gear modules are undefined.
        """
        if not self.parts[0].module or not self.parts[1].module:
            raise GearboxCalculationFailedError('Gear modules are undefined')
        if self.parts[0].internal_teeth:
            return (
                self.parts[0].module
                * (self.parts[0].teeth_amount - self.parts[1].teeth_amount)
                / (2 * cos(self.parts[0].teeth_angle))
            )
        if self.parts[1].internal_teeth:
            return (
                self.parts[0].module
                * (self.parts[1].teeth_amount - self.parts[0].teeth_amount)
                / (2 * cos(self.parts[0].teeth_angle))
            )
        return (
            self.parts[0].module
            * (self.parts[0].teeth_amount + self.parts[1].teeth_amount)
            / (2 * cos(self.parts[0].teeth_angle))
        )

    @property
    def contact_loads(self) -> float:
        """Compute contact stress between two gears.

        Returns:
            Loads in the gear mesh.

        Raises:
            GearboxCalculationFailedError: Gear modules are undefined.
        """
        if not self.parts[0].module or not self.parts[1].module:
            raise GearboxCalculationFailedError('Gear modules are undefined')
        eps_a = 1.88 - 3.2 * (
            (-1 if self.parts[0].internal_teeth else 1) / self.parts[0].teeth_amount
            + (-1 if self.parts[1].internal_teeth else 1) / self.parts[1].teeth_amount
        )
        teeth_coefficient = ((4 - eps_a) / 3) ** (1 / 2)
        internal_connection = any([self.parts[0].internal_teeth, self.parts[1].internal_teeth])
        ratio = (
            self.parts[1].teeth_amount / self.parts[0].teeth_amount
            if internal_connection and self.parts[1].teeth_amount > self.parts[0].teeth_amount
            else self.parts[0].teeth_amount / self.parts[1].teeth_amount
        )
        return (
            cfg.Coefficients.MATERIAL
            * cfg.Coefficients.SURFACE_SHAPE
            * teeth_coefficient
            * (
                (
                    2
                    * self.parts[0].max_torque
                    * 1000
                    * cfg.Coefficients.LOAD_DISTRIBUTION_LINE
                    * (
                        cfg.Coefficients.LOAD_DYNAMICS_INTERNAL
                        if internal_connection
                        else cfg.Coefficients.LOAD_DYNAMICS
                    )
                    * cfg.Coefficients.LOAD_DISTRIBUTION_TEETH
                    * cfg.Coefficients.SATELLITES
                    * (ratio + (-1 if internal_connection else 1))
                )
                / (
                    min(self.parts[0].width, self.parts[1].width)
                    * (
                        self.parts[0].diameter ** 2
                        if not internal_connection
                        else self.parts[0].diameter * self.parts[1].diameter
                    )
                    * ratio
                    * len(self.parts[0].contacts)
                )
            )
            ** (1 / 2)
        )

    @property
    def min_contact_module(self) -> float:
        """Minimum module for contact stress.

        Returns:
            Computed minimum allowable module.
        """
        return (
            cfg.Coefficients.SURFACE
            / self.parts[0].teeth_amount
            * (
                (
                    self.parts[0].teeth_amount
                    * self.parts[0].max_torque
                    * cfg.Coefficients.SATELLITES
                    * cfg.Coefficients.CONTACT_LINE
                    * (self.teeth_ratio + 1)
                )
                / (
                    len(self.parts[0].contacts)
                    * self.parts[0].relative_width
                    * self.teeth_ratio
                    * self.parts[0].allowable_contact_stress ** 2
                )
            )
            ** (1 / 3)
        )

    # Planetary gear transmission error

    def get_min_planetary_error(self, length: float) -> float:
        """Minimum planetary gear error.

        Returns:
            Min planetary error.
        """
        return (
            412.5
            * cfg.PrecisionCoefficients.kt(self.parts[0].precision)
            * self.ks
            / length
            * (self.parts[0].fi + cfg.PrecisionCoefficients.KC * self.parts[1].fi)
        )

    def get_max_planetary_error(self, length: float) -> float:
        """Maximum planetary gear error.

        Returns:
            Max planetary error.
        """
        return (
            412.5
            * self.k
            / length
            * (
                (self.parts[0].fi ** 2 + cfg.PrecisionCoefficients.E**2) ** (1 / 2)
                + (self.parts[1].fi ** 2 + cfg.PrecisionCoefficients.E**2) ** (1 / 2)
            )
        )

    def get_planetary_error_field_data(self, length: float) -> tuple[float, float]:
        """Get the transmission error spread.

        Returns:
            Planetary error field data.
        """
        min_planetary_error = self.get_min_planetary_error(length)
        max_planetary_error = self.get_max_planetary_error(length)
        return (min_planetary_error + max_planetary_error) / 2, max_planetary_error - min_planetary_error

    # Simple gear transmission error

    @property
    def min_planetary_error(self) -> float:
        """Minimum planetary gear error."""
        return cfg.PrecisionCoefficients.kt(self.parts[0].precision) * self.ks * (self.parts[0].fi + self.parts[1].fi)

    @property
    def max_planetary_error(self) -> float:
        """Maximum planetary gear error."""
        return self.k * (
            (self.parts[0].fi ** 2 + cfg.PrecisionCoefficients.E**2) ** (1 / 2)
            + (self.parts[1].fi ** 2 + cfg.PrecisionCoefficients.E**2) ** (1 / 2)
        )

    @property
    def error_field_data(self) -> tuple[float, float]:
        """Transmission error spread."""
        min_planetary_error = self.min_planetary_error
        max_planetary_error = self.max_planetary_error
        return (min_planetary_error + max_planetary_error) / 2, max_planetary_error - min_planetary_error

    @property
    def kinematic_error(self) -> float:
        """Transmission error."""
        eij, vij = self.error_field_data
        return eij + cfg.PrecisionCoefficients.t1 * vij

    # Planetary gear backlash

    def get_min_planetary_backlash(self, length: float) -> float:
        """Minimum planetary gear backlash.

        Returns:
            Min planetary backlash.
        """
        return (
            438.88 * self.jn_min / (length * cos(cfg.PrecisionCoefficients.alpha) * cos(cfg.PrecisionCoefficients.beta))
        )

    def get_max_planetary_backlash(self, length: float) -> float:
        """Maximum planetary gear backlash.

        Returns:
            Max planetary backlash.
        """
        return (
            438.88
            / length
            * (
                0.7 * (self.parts[0].e_hs + self.parts[1].e_hs)
                + (0.5 * (self.parts[0].t_h ** 2 + self.parts[1].t_h ** 2) + 2 * self.f_a) ** (1 / 2)
            )
        )

    def get_planetary_backlash_data(self, length: float) -> tuple[float, float]:
        """Get the backlash spread.

        Returns:
            Planetary backlash data.
        """
        min_planetary_backlash = self.get_min_planetary_backlash(length)
        max_planetary_backlash = self.get_max_planetary_backlash(length)
        return (min_planetary_backlash + max_planetary_backlash) / 2, max_planetary_backlash - min_planetary_backlash

    # Simple gear backlash

    @property
    def min_backlash(self) -> float:
        """Minimum simple gear backlash."""
        return self.jn_min / (cos(cfg.PrecisionCoefficients.alpha) * cos(cfg.PrecisionCoefficients.beta))

    @property
    def max_backlash(self) -> float:
        """Maximum simple gear backlash."""
        return 0.7 * (self.parts[0].e_hs + self.parts[1].e_hs) + (
            0.5 * (self.parts[0].t_h ** 2 + self.parts[1].t_h ** 2) + 2 * self.f_a
        ) ** (1 / 2)

    @property
    def backlash_data(self) -> tuple[float, float]:
        """Simple gear backlash spread."""
        min_backlash = self.min_backlash
        max_backlash = self.max_backlash
        return (min_backlash + max_backlash) / 2, max_backlash - min_backlash

    @property
    def backlash(self) -> float:
        """Backlash."""
        eij, vij = self.backlash_data
        return eij + cfg.PrecisionCoefficients.t2 * vij

    # Contact forces

    @property
    def radial_force(self) -> float:
        """Radial force."""
        gear = next(part for part in self.parts if not isclose(part.max_torque, 0))
        return 2 * gear.max_torque / (len(gear.contacts) * gear.diameter / 1000) * self.Constants.LOADS_DISTRIBUTION

    @property
    def rotational_force(self) -> float:
        """Tangential force."""
        return self.radial_force * tan(cfg.alpha) * cos(self.parts[0].teeth_angle)

    @property
    def axial_force(self) -> float:
        """Axial force."""
        return self.radial_force * tan(cfg.alpha) * sin(self.parts[0].teeth_angle)

    @property
    def load_coefficient(self) -> float:
        """Gear load factor."""
        return (self.radial_force + 2.92) / (self.radial_force + 0.174)

    @property
    def efficiency(self) -> float:
        """Mesh efficiency."""
        return (
            1
            - (
                pi
                * self.Constants.FRICTION
                * self.Constants.OVERLAP
                * self.load_coefficient
                * (
                    (-1 if self.parts[0].internal_teeth else 1) / self.parts[0].teeth_amount
                    + (-1 if self.parts[1].internal_teeth else 1) / self.parts[1].teeth_amount
                )
            )
            / 2
        )
