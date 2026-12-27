"""Gear calculations."""

from math import cos, inf

from matplotlib import pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.pyplot import Axes

from ...config import MIN_IN_HOUR
from ...exceptions import WrongArgumentValueError
from ...materials import Material
from . import config as cfg
from .contacts import GearsContact
from .exceptions import GearboxCalculationFailedError
from .parts import Part
from .shafts import GearShaftConnection, Shaft


class Gear(Part):
    """Gear model."""

    module: float | None = None

    def __init__(
        self,
        material: type[Material],
        teeth_amount: int = 0,
        max_torque: float = 0,
        max_speed: float = 0,
        max_linear_speed: float = 0,
        relative_width: float = 10,
        internal_teeth: bool = False,
        precision: int = 8,
        teeth_angle: float = 0,
    ) -> None:
        """Initialize a gear.

        Args:
            material: material assigned to the component.
            max_linear_speed: maximum tangential speed.
            max_speed: maximum rotational speed.
            max_torque: maximum torque.
            precision: precision of the result.
            relative_width: face width relative to the module.
            teeth_angle: helix angle.
            teeth_amount: gear tooth count.
            internal_teeth: internal teeth.
        """
        super().__init__(max_torque, max_speed, max_linear_speed)
        self.teeth_amount = teeth_amount
        self.material = material
        self.relative_width = relative_width
        self.internal_teeth = internal_teeth
        self.precision = precision
        self.contacts: list[GearsContact] = []
        self._shaft_connection: GearShaftConnection | None = None
        self.teeth_angle = teeth_angle

    @property
    def shaft_connection(self) -> 'GearShaftConnection':
        """Shaft connection.

        Raises:
            WrongArgumentValueError: Missing shaft connection.
        """
        if not self._shaft_connection:
            raise WrongArgumentValueError('Missing shaft connection')
        return self._shaft_connection

    @shaft_connection.setter
    def shaft_connection(self, value: 'GearShaftConnection') -> None:
        """Set the shaft connection."""
        self._shaft_connection = value

    @property
    def teeth_coefficient(self) -> float:
        """Tooth form factor.

        Returns:
            Factor for the specified tooth profile.
        """
        return cfg.TEETH_COEFFICIENT(self.teeth_amount)

    # Stress calculations

    @property
    def equivalent_load_cycles_amount(self) -> float:
        """Equivalent stress cycles.

        Returns:
            Stress cycle count based on rotational speed.
        """
        return abs(self.rpm * cfg.ENGINE_DURABILITY * MIN_IN_HOUR * len(self.contacts))

    # bending stress

    @property
    def bending_durability_coefficient(self) -> float:
        """Bending life factor.

        Returns:
            Life factor for the equivalent number of cycles
            of alternating stress, otherwise infinity.
        """
        n_fe = self.equivalent_load_cycles_amount
        if n_fe == 0:
            return inf
        return max(1, (cfg.BENDING_LOAD_CHANGE_CYCLES_AMOUNT / n_fe) ** (1 / 6))

    @property
    def allowable_bending_stress(self) -> float:
        """Allowable bending stress.

        Returns:
            Allowable bending stress for the equivalent stress cycle.
        """
        return 1.8 * self.material.HARDNESS_HB * self.bending_durability_coefficient / cfg.Coefficients.BENDING_SAFETY

    @property
    def min_bending_module(self) -> float:
        """Minimum module for bending stress.

        Returns:
            Computed minimum allowable module.
        """
        return (
            (2 * abs(self.max_torque) * 1000 * cfg.Coefficients.LOAD_DISTRIBUTION_LINE * self.teeth_coefficient)
            / (self.teeth_amount * self.relative_width * self.allowable_bending_stress)
        ) ** (1 / 3)

    # contact

    @property
    def contact_durability_coefficient(self) -> float:
        """Contact life factor.

        Returns:
            Life factor for the equivalent number of cycles
            of alternating stress, otherwise infinity.
        """
        n_fe = self.equivalent_load_cycles_amount
        if n_fe == 0:
            return inf
        return max(1, (cfg.CONTACT_LOAD_CHANGE_CYCLES_AMOUNT(self.material.HARDNESS_HB) / n_fe) ** (1 / 6))

    @property
    def allowable_contact_stress(self) -> float:
        """Allowable contact stress.

        Returns:
            Allowable contact stress for the equivalent stress cycle.
        """
        return 2.6 * self.material.HARDNESS_HB * self.contact_durability_coefficient / cfg.Coefficients.CONTACT_SAFETY

    # Select gear parameters

    def select_module(self, only_bending: bool = False) -> float:
        """Select a gear module.

        Args:
            only_bending: use only the bending stiffness criterion.

        Returns:
            Gear module, based on bending and contact strength.

        Raises:
            GearboxCalculationFailedError: No suitable gear module found.
        """
        min_module_value = (
            self.min_bending_module
            if only_bending
            else max(self.min_bending_module, max([contact.min_contact_module for contact in self.contacts]))
        )
        for module in cfg.MODULES:
            if module > min_module_value:
                self.module = module
                return module
        raise GearboxCalculationFailedError('No suitable gear module found')

    # Geometric parameters

    @property
    def diameter(self) -> float:
        """Gear pitch diameter.

        Raises:
            GearboxCalculationFailedError: Compute the module first.
        """
        if not self.module:
            raise GearboxCalculationFailedError('Compute the module first')
        return self.module * self.teeth_amount / cos(self.teeth_angle)

    @property
    def vertices_diameter(self) -> float:
        """Gear tip diameter.

        Returns:
            Module times the tooth count, increased by 2.

        Raises:
            GearboxCalculationFailedError: Missing tooth count or module.
        """
        if not self.teeth_amount:
            raise GearboxCalculationFailedError('Set the tooth count first')
        if not self.module:
            raise GearboxCalculationFailedError('Compute the module first')
        return self.diameter + ((-1.6) if self.internal_teeth else 2) * self.module

    @property
    def hollows_diameter(self) -> float:
        """Gear root diameter.

        Returns:
            Module times tooth count adjusted for radial clearance.

        Raises:
            GearboxCalculationFailedError: Compute the module first.
        """
        if not self.module:
            raise GearboxCalculationFailedError('Compute the module first')
        return self.diameter + ((2 if self.internal_teeth else -2) * (1 + self.radial_clearance)) * self.module

    @property
    def width(self) -> float:
        """Gear face width.

        Returns:
            Gear module times relative width.

        Raises:
            GearboxCalculationFailedError: Compute the module first.
        """
        if not self.module:
            raise GearboxCalculationFailedError('Compute the module first')
        return self.module * self.relative_width

    @property
    def radial_clearance(self) -> float:
        """Radial clearance.

        Returns:
            Radial clearance for the given module.

        Raises:
            GearboxCalculationFailedError: Compute the module first.
        """
        if not self.module:
            raise GearboxCalculationFailedError('Compute the module first')
        if self.module <= 0.5:
            return 0.5
        if self.module <= 1:
            return 0.35
        return 0.25

    # Accuracy parameters

    @property
    def fp(self) -> float:
        """Cumulative pitch error tolerance."""
        return next(filter(lambda key_value: self.diameter < key_value[0], cfg.Tables.FP[self.precision].items()))[1]

    @property
    def ff(self) -> float:
        """Cumulative profile error tolerance.

        Raises:
            GearboxCalculationFailedError: The gear geometry or shaft configuration is infeasible.
        """
        if not self.module:
            raise GearboxCalculationFailedError('Compute the module first')
        if self.module < 0.1:
            raise GearboxCalculationFailedError(f'Gear module too small: {self.module}')

        def get_suitable_ff(key_value: tuple[float, int | dict[int, int | None] | None]) -> bool:
            if not self.module:
                raise GearboxCalculationFailedError('Compute the module first')
            return self.module < key_value[0]

        module_data: float | dict[int, int | None] | None = next(
            filter(get_suitable_ff, cfg.Tables.FF[self.precision].items())
        )[1]
        if not module_data:
            raise GearboxCalculationFailedError(
                f'Could not determine coefficient ff for gear with module {self.module}',
            )
        if isinstance(module_data, (float, int)):
            return module_data
        diameter_data = next(filter(lambda key_value: self.diameter < key_value[0], module_data.items()))[1]
        if not diameter_data:
            raise GearboxCalculationFailedError(
                f'Could not determine coefficient ff for gear with diameter {self.diameter}',
            )
        return diameter_data

    @property
    def fi(self) -> float:
        """Cumulative gear error tolerance."""
        return self.fp + self.ff

    @property
    def e_hs(self) -> float:
        """Minimum basic rack displacement."""
        diameter = self.diameter
        return next(filter(lambda key_value: diameter < key_value[0], cfg.Tables.E_HS[self.precision].items()))[1]

    @property
    def t_h(self) -> float:
        """Basic rack displacement tolerance.

        Raises:
            GearboxCalculationFailedError: The gear geometry or shaft configuration is infeasible.
        """
        if not self.module:
            raise GearboxCalculationFailedError('Compute the module first')

        def get_suitable_fr(key_value: tuple[float, dict[float, float | None] | None]) -> bool:
            if not self.module:
                raise GearboxCalculationFailedError('Compute the module first')
            return self.module < key_value[0]

        module_data: dict[float, float | None] | None = next(
            filter(
                get_suitable_fr,
                cfg.Tables.F_R[self.precision].items(),
            )
        )[1]
        if not module_data:
            raise GearboxCalculationFailedError(
                f'Could not determine coefficient ff for gear with module {self.module}',
            )
        diameter_data = next(filter(lambda key_value: self.diameter < key_value[0], module_data.items()))[1]
        if not diameter_data:
            raise GearboxCalculationFailedError(
                f'Could not determine coefficient ff for gear with diameter {self.diameter}',
            )
        return diameter_data

    # Gear construction methods

    def from_diameter(self, diameter: float) -> None:
        """Create a gear with the given diameter."""
        max_teeth_amount = (
            ((diameter * cos(self.teeth_angle)) ** 3 * self.relative_width * self.allowable_bending_stress)
            / (2 * self.max_torque * 1000 * cfg.Coefficients.LOAD_DISTRIBUTION_LINE * cfg.TEETH_COEFFICIENT(60))
        ) ** (1 / 2)
        self.teeth_amount = list(
            filter(lambda teeth_amount: teeth_amount < max_teeth_amount, cfg.GEARS_TEATH_AMOUNTS_FULL),
        )[-1]

    # inertia

    @property
    def inertia(self) -> float:
        """Calculate gear inertia.

        Raises:
            GearboxCalculationFailedError: Compute the module first.
        """
        if not self.module:
            raise GearboxCalculationFailedError('Compute the module first')
        return (
            self.relative_width
            * self.material.DENSITY
            / 1000
            * self.teeth_amount**4
            * self.module**5
            * 10 ** (-13)
            / cos(self.teeth_angle) ** 4
        )

    @property
    def mass(self) -> float:
        """Calculate gear mass.

        Raises:
            GearboxCalculationFailedError: Compute the module first.
        """
        if not self.module:
            raise GearboxCalculationFailedError('Compute the module first')
        return (
            0.7854
            * self.relative_width
            * self.material.DENSITY
            / 1000
            * self.teeth_amount**2
            * self.module**3
            * 10 ** (-6)
        ) / cos(self.teeth_angle) ** 2

    # Gear interaction calculations

    def __truediv__(self, other: Part) -> None:
        """Mesh gears in the gearbox.

        Raises:
            GearboxCalculationFailedError: Two internal gears cannot mesh.
        """
        if not isinstance(other, Gear):
            super().__truediv__(other)
            return
        if self.internal_teeth and other.internal_teeth:
            raise GearboxCalculationFailedError('Two internal gears cannot mesh.')
        forward = GearsContact(self, other)
        reversed = GearsContact(other, self)
        if other not in [contact.parts[1] for contact in self.contacts]:
            self.contacts.append(forward)
        if self not in [contact.parts[1] for contact in other.contacts]:
            other.contacts.append(reversed)

    def __or__(self, other: 'Shaft') -> None:
        """Mount gears on shafts.

        Raises:
            GearboxCalculationFailedError: The gear geometry or shaft configuration is infeasible.
        """
        if not isinstance(other, Shaft):
            raise GearboxCalculationFailedError('A gear can only be mounted on a shaft')
        if self.internal_teeth:
            raise GearboxCalculationFailedError('An internal gear cannot be mounted on a shaft.')
        self.shaft_connection = GearShaftConnection(self, other)
        other.gears_connections.append(self.shaft_connection)

    # Other operations

    def __repr__(self) -> str:
        """Format the gear.

        Returns:
            Gear description including tooth count and material.
        """
        return f'Gear, tooth count: {self.teeth_amount}, material: {self.material.NAME}'

    def plot(self, ax: Axes | None = None, plot: bool = False, zero_position: tuple[float, float] = (0, 0)) -> None:
        """Plot the gear."""
        if not ax:
            fig = plt.figure()
            ax = fig.add_subplot()
        width = self.width
        vertices_diameter = self.vertices_diameter
        diameter = self.diameter
        hollows_diameter = self.hollows_diameter
        edges = width / 2 + 1.5
        x, y = zero_position
        upper_fill = [
            (width / 2, 0),
            (width / 2, hollows_diameter / 2),
            (-width / 2, hollows_diameter / 2),
            *(
                [(-width / 2, 0.0)]
                if self.shaft_connection is None
                else [
                    (-width / 2, self.shaft_connection.diameter / 2),
                    (-width / 2 - self.shaft_connection.width, self.shaft_connection.diameter / 2),
                    (-width / 2 - self.shaft_connection.width, 0.0),
                ]
            ),
        ]
        upper_teeth = [
            (width / 2, hollows_diameter / 2),
            (-width / 2, hollows_diameter / 2),
            (-width / 2, vertices_diameter / 2),
            (width / 2, vertices_diameter / 2),
        ]
        if self.shaft_connection is not None:
            shaft_diameter = (
                self.shaft_connection.shaft.diameter if self.shaft_connection.shaft.diameter is not None else 0
            )
            hole = [
                (-width / 2 - self.shaft_connection.width, shaft_diameter / 2),
                (-width / 2 - self.shaft_connection.width, -shaft_diameter / 2),
                (width / 2, -shaft_diameter / 2),
                (width / 2, shaft_diameter / 2),
            ]
            ax_line: tuple[list[float], list[float]] = (
                [-width / 2 - 1.5 - self.shaft_connection.width, width / 2 + 1.5],
                [0, 0],
            )
            if not self.shaft_connection.left:
                upper_fill = [(-items[0], items[1]) for items in upper_fill]
                hole = [(-items[0], items[1]) for items in hole]
                ax_line = (
                    [-width / 2 - 1.5, width / 2 + 1.5 + self.shaft_connection.width],
                    [0, 0],
                )
        else:
            hole = [(-width / 2, 0), (-width / 2, 0), (width / 2, 0), (width / 2, 0)]
            ax_line = ([-width / 2 - 1.5, width / 2 + 1.5], [0, 0])
        ax_line = ([x + value for value in ax_line[0]], [y + value for value in ax_line[1]])
        bottom_fill = [(items[0], -items[1]) for items in upper_fill]
        bottom_teeth = [(items[0], -items[1]) for items in upper_teeth]
        ax.add_patch(Polygon([(data[0] + x, data[1] + y) for data in upper_teeth], alpha=1, fill=False))
        ax.add_patch(Polygon([(data[0] + x, data[1] + y) for data in bottom_teeth], alpha=1, fill=False))
        ax.add_patch(
            Polygon([(data[0] + x, data[1] + y) for data in upper_fill], alpha=1, fill=False, hatch='\\\\'),
        )
        ax.add_patch(
            Polygon([(data[0] + x, data[1] + y) for data in bottom_fill], alpha=1, fill=False, hatch='\\\\'),
        )
        ax.plot([x + -edges, x + edges], [y + diameter / 2, y + diameter / 2], '-.', color='orange', linewidth=1)
        ax.plot([x + -edges, x + edges], [y + -diameter / 2, y + -diameter / 2], '-.', color='orange', linewidth=1)
        ax.plot(*ax_line, '-.', color='orange', linewidth=1)
        ax.set_ylim(-vertices_diameter, vertices_diameter)
        plt.axis('equal')
        if plot:
            plt.show()

    def add_shaft(
        self,
        length: float,
        diameter: float = 0,
        connection_diameter: float = 0,
        width: float = 0,
        position: float = 0,
        left: bool = False,
        supports: tuple[bool, bool] = (True, True),
    ) -> None:
        """Add a shaft to the gear."""
        shaft = Shaft(
            length=length,
            diameter=diameter,
            max_torque=self.max_torque,
            max_speed=self.max_speed,
            max_linear_speed=self.max_linear_speed,
            supports=supports,
        )
        self.shaft_connection = GearShaftConnection(
            self,
            shaft,
            diameter=connection_diameter,
            width=width,
            position=position,
            left=left,
        )
        shaft.gears_connections.append(self.shaft_connection)
