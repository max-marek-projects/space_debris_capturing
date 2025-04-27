"""Расчёт тормозов."""

from math import ceil, pi
from typing import Type

from ...materials import Material
from ...materials.steels import Steel60C2
from ...utils import LoggerHandler
from .exceptions import GearboxCalculationFailedError
from .gears import Gear


class Spring(LoggerHandler):
    """Пружина."""

    class Constants:
        """Используемые константы."""

        SAFETY = 1.25
        MAX_FORCE_CHANGE = 0.86
        DIAMETER_RATIO = 7

    def __init__(
        self,
        diameter: float,
        width: float,
        original_gap: float,
        additional_gap: float,
        material: Type[Material] = Steel60C2,
        adjustments_amount: int = 0,
    ) -> None:
        """Инициализировать модель пружины."""
        self.diameter = diameter
        self.material = material
        self.outer_diameter = self.diameter * self.Constants.DIAMETER_RATIO
        self.turns_amount = ceil(
            80000
            * self.diameter
            / (pi * self.outer_diameter**2 * self.material.TORSIONAL_STRENGTH / 10**6)
            * (
                ((width - original_gap - additional_gap) / (adjustments_amount + 1) / 1000)
                / (1 - self.Constants.MAX_FORCE_CHANGE)
                + additional_gap / 1000
            ),
        )
        self.max_deformation = (
            pi * self.outer_diameter**2 * self.turns_amount * self.material.TORSIONAL_STRENGTH / 10**6
        ) / (80000 * self.shape_coefficient() * self.diameter)
        self.min_length = (self.turns_amount + 1) * self.diameter
        self.winding_step = (self.min_length + 1.25 * self.max_deformation - self.diameter) / self.turns_amount
        self.free_length = self.winding_step * self.turns_amount + self.diameter
        self.calculated_length = self.free_length - self.max_deformation

    @classmethod
    def from_force(
        cls,
        force: float,
        width: float,
        original_gap: float,
        additional_gap: float,
        material: Type[Material] = Steel60C2,
        adjustments_amount: int = 0,
    ) -> 'Spring':
        """Получить параметры пружины по силе."""
        calculated_force = force * (
            1
            + (1 - cls.Constants.MAX_FORCE_CHANGE)
            * additional_gap
            / ((width - original_gap - additional_gap) / (adjustments_amount + 1))
        )
        diameter = (
            ceil(
                (
                    (cls.shape_coefficient() * cls.Constants.DIAMETER_RATIO * calculated_force)
                    / material.TORSIONAL_STRENGTH
                )
                ** (1 / 2)
                * 1000,
            )
            / 1000
        )
        spring = Spring(diameter, width, original_gap, additional_gap, material, adjustments_amount)
        return spring

    @classmethod
    def shape_coefficient(cls) -> float:
        """Коэффициент формы."""
        return (4 * cls.Constants.DIAMETER_RATIO + 2) / (4 * cls.Constants.DIAMETER_RATIO - 3)

    def __repr__(self) -> str:
        """Получить представление."""
        return (
            f'Пружина с диаметром {self.diameter:0.5f} м, количеством витков {self.turns_amount:0.5f}, '
            f'внешним диаметром {self.outer_diameter:0.5f} м, длиной {self.free_length:0.5f} м'
        )


class ElectromagneticBreak:
    """Электромагнитный дисковый тормоз."""

    class Constants:
        """Используемые константы."""

        TORQUE_SAFETY = 1.65
        GRADS = 10
        MIN_RADIUS_RATIO = 0.5
        FRICTION_COEFFICIENT = 0.44
        MAX_PRESSURE = 0.6 * 10**6
        SPRING_SAFETY = 1.25
        SPRING_MAX_FORCE_CHANGE = 0.86
        SPRING_DIAMETER_RATIO = 5

    def __init__(
        self,
        gear: Gear,
        springs_amount: int = 6,
        width: float = 7,
        original_gap: float = 1,
        additional_gap: float = 1,
        adjustments_amount: int = 0,
    ) -> None:
        """Инициализировать модель электромагнитного дискового тормоза."""
        if not gear.shaft_connection:
            raise GearboxCalculationFailedError('Не задан вал, для которого необходимо определить момент инерции')
        self.max_torque = (
            self.Constants.TORQUE_SAFETY
            * pi
            * gear.shaft_connection.shaft.reduced_inertia
            * gear.rpm**2
            / (10 * self.Constants.GRADS)
        )
        max_radius = gear.hollows_diameter / 1000 * 0.95
        self.middle_radius = 0.7 * max_radius
        self.friction_surface = self.max_torque / (
            self.Constants.FRICTION_COEFFICIENT * self.Constants.MAX_PRESSURE * 2 * self.middle_radius
        )
        self.min_radius = (self.middle_radius**2 - self.friction_surface / (2 * pi)) ** (1 / 2)
        self.max_radius = (self.middle_radius**2 + self.friction_surface / (2 * pi)) ** (1 / 2)
        self.springs_force = self.Constants.SPRING_SAFETY * self.Constants.MAX_PRESSURE * self.friction_surface
        self.spring_working_force = self.springs_force / springs_amount
        self.spring = Spring.from_force(
            self.spring_working_force,
            width,
            original_gap,
            additional_gap,
            adjustments_amount=adjustments_amount,
        )
