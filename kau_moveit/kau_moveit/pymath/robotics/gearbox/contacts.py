"""Моделирование простой передачи."""

from functools import cached_property
from math import cos, isclose, pi, sin, tan
from typing import TYPE_CHECKING, Any

from ...utils import LoggerHandler
from . import config as cfg
from .exceptions import GearboxCalculationFailedError

if TYPE_CHECKING:
    from .gears import Gear
    from .parts import Part


class PartsContact(LoggerHandler):
    """Модель для соединения передаточным отношением двух элементов редуктора."""

    _instances: dict[tuple['Part', 'Part'], 'PartsContact'] = {}
    _initialized = False

    def __new__(cls, first_element: 'Part', second_part: 'Part') -> 'PartsContact':
        """Создание нового объекта класса соединения."""
        parts = (first_element, second_part)
        if not cls._instances.get(parts):
            cls._instances[parts] = super().__new__(cls)
        return cls._instances[parts]

    def __init__(self, first_element: 'Part', second_part: 'Part') -> None:
        """Инициализировать модель соединения двух элементов."""
        self._initialized = False
        self.parts = (first_element, second_part)
        self._initialized = True

    @cached_property
    def reversed(self) -> 'PartsContact':
        """Получить обратную пару контакта."""
        return self.__class__(*self.parts[::-1])

    @property
    def speeds_ratio(self) -> float:
        """Передаточное отношение соединения по скоростям."""
        return self.parts[0].max_speed / self.parts[1].max_speed

    def __setattr__(self, name: str, value: Any) -> None:
        """Задать значение атрибута."""
        super().__setattr__(name, value)
        if self._initialized and '_initialized' not in name:
            if not hasattr(self.reversed, name) or getattr(self.reversed, name) != value:
                self.reversed.__setattr__(name, value)


class GearsContact(PartsContact):
    """Модель простой передачи."""

    parts: tuple['Gear', 'Gear']

    reversed: 'GearsContact'
    _init_names = ['parts', 'angle']

    class Constants:
        """Константы, используемые при расчёте валов."""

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
        """Инициализировать обработчик планератной схемы A^b_{ha}.

        Args:
            i_desired: желаемое передаточное число.
            min_teeth_amount: минимальное допустимое число зубьев колёс.
        """
        self._initialized = False
        super().__init__(first_gear, second_gear)
        self._initialized = False
        self.angle = angle
        self.free_rolling_on = free_rolling_on

        if self.parts[0].internal_teeth and self.parts[1].internal_teeth:
            raise GearboxCalculationFailedError(
                'Нельзя соединить два колеса с внутренним зацеплением.',
            )

        if self.parts[0].module:
            if (
                self.parts[0].module != self.parts[1].module
                and self.parts[0].module is not None
                and self.parts[1].module is not None
            ):
                raise GearboxCalculationFailedError('Модули не совпадают.')
            if self.parts[0].teeth_angle != self.parts[1].teeth_angle:
                raise GearboxCalculationFailedError('Углы наклона зубьев не совпадают')
            self.__initialized = True
            return
        self._initialized = True

    @property
    def teeth_ratio(self) -> float:
        """Передаточное отношение соединения по зубьям."""
        return self.parts[1].teeth_amount / self.parts[0].teeth_amount

    def check_contact_strength(self) -> None:
        """Проверить зацепление на контактную прочность."""
        sig = self.contact_loads
        if sig <= self.parts[0].allowable_contact_stress and sig <= self.parts[1].allowable_contact_stress:
            self.logger.info(
                f'Рассчитанное значение требуемой контактной прочности {sig} не превышает допустимых',
            )
        else:
            raise GearboxCalculationFailedError(
                f'Рассчитанное значение требуемой контактной прочности {sig} превышает допустимые',
            )

    @property
    def Ks(self) -> float:
        """Получить коэффициент фазовой компенсации минимальной погрешности."""
        return list(filter(lambda key_value: self.teeth_ratio < key_value[0], cfg.Tables.KS.items()))[0][1]

    @property
    def K(self) -> float:
        """Получить коэффициент фазовой компенсации максимальной погрешности."""
        return list(filter(lambda key_value: self.teeth_ratio < key_value[0], cfg.Tables.K.items()))[0][1]

    @property
    def jn_min(self) -> float:
        """Получить минимальное значение гарантированного бокового зазора."""
        distance = self.distance
        return list(
            filter(lambda key_value: distance < key_value[0], cfg.Tables.JN_MIN[self.parts[0].precision].items()),
        )[0][1]

    @property
    def f_a(self) -> float:
        """Допуск на отношение межосевого расстояния."""
        distance = self.distance
        return list(
            filter(lambda key_value: distance < key_value[0], cfg.Tables.F_A[self.parts[0].precision].items()),
        )[0][1]

    @property
    def distance(self) -> float:
        """Рассчитать межосевое расстояние между колёсами."""
        if not self.parts[0].module or not self.parts[1].module:
            raise GearboxCalculationFailedError('Модули колёс не заданы')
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
        """Получить контактное напряжение между двумя колёсами.

        Args:
            other: другое зубчатое колесо, для соединения с которым рассчитываются контактные нагрузки.

        Returns:
            Контактные нагрузки в зацеплении между колёсами.
        """
        if not self.parts[0].module or not self.parts[1].module:
            raise GearboxCalculationFailedError('Модули колёс не заданы')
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
        """Минимальный допустимый модуль по условию контактных напряжений.

        Returns:
            Рассчитанное значение минимального допустимого модуля.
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

    # расчёт кинематической погрешности планетарной передачи

    def get_min_planetary_error(self, length: float) -> float:
        """Минимальная погрешность планетарного зацепления."""
        return (
            412.5
            * cfg.PrecisionCoefficients.Kt(self.parts[0].precision)
            * self.Ks
            / length
            * (self.parts[0].Fi + cfg.PrecisionCoefficients.KC * self.parts[1].Fi)
        )

    def get_max_planetary_error(self, length: float) -> float:
        """Максимальная погрешность планетарного зацепления."""
        return (
            412.5
            * self.K
            / length
            * (
                (self.parts[0].Fi ** 2 + cfg.PrecisionCoefficients.E**2) ** (1 / 2)
                + (self.parts[1].Fi ** 2 + cfg.PrecisionCoefficients.E**2) ** (1 / 2)
            )
        )

    def get_planetary_error_field_data(self, length: float) -> tuple[float, float]:
        """Получить данные о поле рассеяния кинематической погрешности."""
        min_planetary_error = self.get_min_planetary_error(length)
        max_planetary_error = self.get_max_planetary_error(length)
        return (min_planetary_error + max_planetary_error) / 2, max_planetary_error - min_planetary_error

    # расчёт кинематической погрешности обычного зацепления

    @property
    def min_planetary_error(self) -> float:
        """Минимальная погрешность планетарного зацепления."""
        return cfg.PrecisionCoefficients.Kt(self.parts[0].precision) * self.Ks * (self.parts[0].Fi + self.parts[1].Fi)

    @property
    def max_planetary_error(self) -> float:
        """Максимальная погрешность планетарного зацепления."""
        return self.K * (
            (self.parts[0].Fi ** 2 + cfg.PrecisionCoefficients.E**2) ** (1 / 2)
            + (self.parts[1].Fi ** 2 + cfg.PrecisionCoefficients.E**2) ** (1 / 2)
        )

    @property
    def error_field_data(self) -> tuple[float, float]:
        """Получить данные о поле рассеяния кинематической погрешности."""
        min_planetary_error = self.min_planetary_error
        max_planetary_error = self.max_planetary_error
        return (min_planetary_error + max_planetary_error) / 2, max_planetary_error - min_planetary_error

    @property
    def kinematic_error(self) -> float:
        """Кинематическая погрешность."""
        Eij, Vij = self.error_field_data
        return Eij + cfg.PrecisionCoefficients.t1 * Vij

    # расчёт люфта планетарной передачи

    def get_min_planetary_backlash(self, length: float) -> float:
        """Минимальный люфт планетарного зацепления."""
        return (
            438.88 * self.jn_min / (length * cos(cfg.PrecisionCoefficients.alpha) * cos(cfg.PrecisionCoefficients.beta))
        )

    def get_max_planetary_backlash(self, length: float) -> float:
        """Максимальный люфт планетарного зацепления."""
        return (
            438.88
            / length
            * (
                0.7 * (self.parts[0].E_HS + self.parts[1].E_HS)
                + (0.5 * (self.parts[0].T_H ** 2 + self.parts[1].T_H ** 2) + 2 * self.f_a) ** (1 / 2)
            )
        )

    def get_planetary_backlash_data(self, length: float) -> tuple[float, float]:
        """Получить данные о поле рассеяния люфта."""
        min_planetary_backlash = self.get_min_planetary_backlash(length)
        max_planetary_backlash = self.get_max_planetary_backlash(length)
        return (min_planetary_backlash + max_planetary_backlash) / 2, max_planetary_backlash - min_planetary_backlash

    # расчёт люфта обычного зацепения

    @property
    def min_backlash(self) -> float:
        """Минимальный люфт обычного зацепления."""
        return self.jn_min / (cos(cfg.PrecisionCoefficients.alpha) * cos(cfg.PrecisionCoefficients.beta))

    @property
    def max_backlash(self) -> float:
        """Максимальный люфт обычного зацепления."""
        return 0.7 * (self.parts[0].E_HS + self.parts[1].E_HS) + (
            0.5 * (self.parts[0].T_H ** 2 + self.parts[1].T_H ** 2) + 2 * self.f_a
        ) ** (1 / 2)

    @property
    def backlash_data(self) -> tuple[float, float]:
        """Получить данные о поле рассеяния люфта обычного зацепления."""
        min_backlash = self.min_backlash
        max_backlash = self.max_backlash
        return (min_backlash + max_backlash) / 2, max_backlash - min_backlash

    @property
    def backlash(self) -> float:
        """Люфт."""
        Eij, Vij = self.backlash_data
        return Eij + cfg.PrecisionCoefficients.t2 * Vij

    # силы в контакте

    @property
    def radial_force(self) -> float:
        """Получить радиальную силу."""
        gear = [part for part in self.parts if not isclose(part.max_torque, 0)][0]
        return 2 * gear.max_torque / (len(gear.contacts) * gear.diameter / 1000) * self.Constants.LOADS_DISTRIBUTION

    @property
    def rotational_force(self) -> float:
        """Получить вращательную силу."""
        return self.radial_force * tan(cfg.alpha) * cos(self.parts[0].teeth_angle)

    @property
    def axial_force(self) -> float:
        """Получить осевую силу."""
        return self.radial_force * tan(cfg.alpha) * sin(self.parts[0].teeth_angle)

    @property
    def load_coefficient(self) -> float:
        """Коэффициент нагрузки зубчатой передачи."""
        return (self.radial_force + 2.92) / (self.radial_force + 0.174)

    @property
    def efficiency(self) -> float:
        """Получить КПД зацепления."""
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
