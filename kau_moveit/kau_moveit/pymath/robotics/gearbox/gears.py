"""Обработка зубчатого колеса."""

from math import cos, inf
from typing import Optional, Type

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
    """Модель зубчатого колеса."""

    module: Optional[float] = None

    def __init__(
        self,
        material: Type[Material],
        teeth_amount: int = 0,
        max_torque: float = 0,
        max_speed: float = 0,
        max_linear_speed: float = 0,
        relative_width: float = 10,
        internal_teeth: bool = False,
        precision: int = 8,
        teeth_angle: float = 0,
    ) -> None:
        """Инициализировать обработчик зубчатого колеса.

        Args:
            teeth_amount: количество зубьев зубчатого колеса.
            contact_points: количество точек контакта.
            local_ratio: локльное передаточное отношение до соседнего колеса.
            internal_teeth: внутренние зубья.
        """
        super().__init__(max_torque, max_speed, max_linear_speed)
        self.teeth_amount = teeth_amount
        self.material = material
        self.relative_width = relative_width
        self.internal_teeth = internal_teeth
        self.precision = precision
        self.contacts: list['GearsContact'] = []
        self._shaft_connection: Optional['GearShaftConnection'] = None
        self.teeth_angle = teeth_angle

    @property
    def shaft_connection(self) -> 'GearShaftConnection':
        """Получить обработчик соединения вала с колесом."""
        if not self._shaft_connection:
            raise WrongArgumentValueError('Не задано соединение вала с колесом')
        return self._shaft_connection

    @shaft_connection.setter
    def shaft_connection(self, value: 'GearShaftConnection') -> None:
        """Задать значение соединению вала и колеса."""
        self._shaft_connection = value

    @property
    def teeth_coefficient(self) -> float:
        """Коэффициент формы зуба.

        Returns:
            Коэффициент в зависимости от заданной формы зуба.
        """
        return cfg.TEETH_COEFFICIENT(self.teeth_amount)

    # Расчёты напряжений

    @property
    def equivalent_load_cycles_amount(self) -> float:
        """Эквивалентное число циклов перемены напряжений.

        Returns:
            Рассчитанное число циклов перемены напряжений в зависимости от скорости вращения.
        """
        return abs(self.rpm * cfg.ENGINE_DURABILITY * MIN_IN_HOUR * len(self.contacts))

    # изгибное напряжение

    @property
    def bending_durability_coefficient(self) -> float:
        """Изгибный коэффициент долговечности.

        Returns:
            Рассчитанный коэффициент долговечности при наличии эквивалентного числа циклов
            перемены напряжений, иначе - бесконечность.
        """
        N_FE = self.equivalent_load_cycles_amount
        if N_FE == 0:
            return inf
        return max(1, (cfg.BENDING_LOAD_CHANGE_CYCLES_AMOUNT / N_FE) ** (1 / 6))

    @property
    def allowable_bending_stress(self) -> float:
        """Допустимое напряжение изгиба.

        Returns:
            Допустимое напряжение изгиба в зависимости от эквивалентного цикла перемены напряжений.
        """
        return 1.8 * self.material.HARDNESS_HB * self.bending_durability_coefficient / cfg.Coefficients.BENDING_SAFETY

    @property
    def min_bending_module(self) -> float:
        """Минимальный допустимый модуль по условию изгибных напряжений.

        Returns:
            Рассчитанное значение минимального допустимого модуля.
        """
        return (
            (2 * abs(self.max_torque) * 1000 * cfg.Coefficients.LOAD_DISTRIBUTION_LINE * self.teeth_coefficient)
            / (self.teeth_amount * self.relative_width * self.allowable_bending_stress)
        ) ** (1 / 3)

    # контактное

    @property
    def contact_durability_coefficient(self) -> float:
        """Контактный коэффициент долговечности.

        Returns:
            Рассчитанный коэффициент долговечности при наличии эквивалентного числа циклов
            перемены напряжений, иначе - бесконечность.
        """
        N_FE = self.equivalent_load_cycles_amount
        if N_FE == 0:
            return inf
        return max(1, (cfg.CONTACT_LOAD_CHANGE_CYCLES_AMOUNT(self.material.HARDNESS_HB) / N_FE) ** (1 / 6))

    @property
    def allowable_contact_stress(self) -> float:
        """Допустимое контактное напряжение.

        Returns:
            Допустимое контактное напряжение в зависимости от эквивалентного цикла перемены напряжений.
        """
        return 2.6 * self.material.HARDNESS_HB * self.contact_durability_coefficient / cfg.Coefficients.CONTACT_SAFETY

    # выбрать показатели колеса

    def select_module(self, only_bending: bool = False) -> float:
        """Выбрать модуль колеса.

        Args:
            only_bending: использовать только критерий изгибной жёсткости.

        Returns:
            Модуль колеса, рассчитанный на основании изгибкой и контактной прочности.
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
        raise GearboxCalculationFailedError('Не удалось подобрать модуль')

    # геометрические параметры

    @property
    def diameter(self) -> float:
        """Получить диаметр зубчатого колеса."""
        if not self.module:
            raise GearboxCalculationFailedError('Модуль не был предварительно рассчитан')
        return self.module * self.teeth_amount / cos(self.teeth_angle)

    @property
    def vertices_diameter(self) -> float:
        """Получить диаметр вершин зубчатого колеса.

        Returns:
            Произведение модуля на число зубьев, увеличенное на 2.
        """
        if not self.teeth_amount:
            raise GearboxCalculationFailedError('Число зубьев не было пердварительно задано')
        if not self.module:
            raise GearboxCalculationFailedError('Модуль не был предварительно рассчитан')
        return self.diameter + ((-1.6) if self.internal_teeth else 2) * self.module

    @property
    def hollows_diameter(self) -> float:
        """Получить диаметр впадин зубчатого колеса.

        Returns:
            Произведение модуля на число зубьев с учётом радиального зазора.
        """
        if not self.module:
            raise GearboxCalculationFailedError('Модуль не был предварительно рассчитан')
        return self.diameter + ((2 if self.internal_teeth else -2) * (1 + self.radial_clearance)) * self.module

    @property
    def width(self) -> float:
        """Получить ширину зубчатого колеса.

        Returns:
            Произведение модуля зубчатого колеса на относительную ширину.
        """
        if not self.module:
            raise GearboxCalculationFailedError('Модуль не был предварительно рассчитан')
        return self.module * self.relative_width

    @property
    def radial_clearance(self) -> float:
        """Получить радиальный зазор.

        Returns:
            Радиальный зазор в зависимости от величины модуля.
        """
        if not self.module:
            raise GearboxCalculationFailedError('Модуль не был предварительно рассчитан')
        if self.module <= 0.5:
            return 0.5
        if self.module <= 1:
            return 0.35
        return 0.25

    # параметры точности

    @property
    def Fp(self) -> float:
        """Получить допуск на накопленную погрешность шага."""
        return list(filter(lambda key_value: self.diameter < key_value[0], cfg.Tables.FP[self.precision].items()))[0][1]

    @property
    def ff(self) -> float:
        """Получить допуск на накопленную погрешность профиля."""
        if not self.module:
            raise GearboxCalculationFailedError('Модуль не был предварительно рассчитан')
        if self.module < 0.1:
            raise GearboxCalculationFailedError(f'Слишком маленький модуль: {self.module}')

        def get_suitable_FF(key_value: tuple[float, int | dict[int, int | None] | None]) -> bool:
            if not self.module:
                raise GearboxCalculationFailedError('Модуль не был предварительно рассчитан')
            return self.module < key_value[0]

        module_data: float | None | dict[int, int | None] = list(
            filter(get_suitable_FF, cfg.Tables.FF[self.precision].items()),
        )[0][1]
        if not module_data:
            raise GearboxCalculationFailedError(
                f'Не удалось получить коэффициент ff для зубчатого колеса с модулем {self.module}',
            )
        if isinstance(module_data, (float, int)):
            return module_data
        diameter_data = list(filter(lambda key_value: self.diameter < key_value[0], module_data.items()))[0][1]
        if not diameter_data:
            raise GearboxCalculationFailedError(
                f'Не удалось получить коэффициент ff для зубчатого колеса с диаметром {self.diameter}',
            )
        return diameter_data

    @property
    def Fi(self) -> float:
        """Получить допуск на накопленную погрешность колеса."""
        return self.Fp + self.ff

    @property
    def E_HS(self) -> float:
        """Получить наименьшее смещение исходного контура."""
        diameter = self.diameter
        return list(
            filter(lambda key_value: diameter < key_value[0], cfg.Tables.E_HS[self.precision].items()),
        )[
            0
        ][1]

    @property
    def T_H(self) -> float:
        """Получить допуск на смещение исходного контура."""
        if not self.module:
            raise GearboxCalculationFailedError('Модуль не был предварительно рассчитан')

        def get_suitable_FR(key_value: tuple[float, dict[float, float | None] | None]) -> bool:
            if not self.module:
                raise GearboxCalculationFailedError('Модуль не был предварительно рассчитан')
            return self.module < key_value[0]

        module_data: dict[float, float | None] | None = list(
            filter(
                get_suitable_FR,
                cfg.Tables.F_R[self.precision].items(),
            ),
        )[0][1]
        if not module_data:
            raise GearboxCalculationFailedError(
                f'Не удалось получить коэффициент ff для зубчатого колеса с модулем {self.module}',
            )
        diameter_data = list(filter(lambda key_value: self.diameter < key_value[0], module_data.items()))[0][1]
        if not diameter_data:
            raise GearboxCalculationFailedError(
                f'Не удалось получить коэффициент ff для зубчатого колеса с диаметром {self.diameter}',
            )
        return diameter_data

    # способы получения зубчатого колеса

    def from_diameter(self, diameter: float) -> None:
        """Получить зубчатое колесо с заданным диаметром."""
        max_teeth_amount = (
            ((diameter * cos(self.teeth_angle)) ** 3 * self.relative_width * self.allowable_bending_stress)
            / (2 * self.max_torque * 1000 * cfg.Coefficients.LOAD_DISTRIBUTION_LINE * cfg.TEETH_COEFFICIENT(60))
        ) ** (1 / 2)
        self.teeth_amount = list(
            filter(lambda teeth_amount: teeth_amount < max_teeth_amount, cfg.GEARS_TEATH_AMOUNTS_FULL),
        )[-1]

    # инерции

    @property
    def inertia(self) -> float:
        """Расчитать инерцию колеса."""
        if not self.module:
            raise GearboxCalculationFailedError('Модуль не был предварительно рассчитан')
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
        """Расчитать массу колеса."""
        if not self.module:
            raise GearboxCalculationFailedError('Модуль не был предварительно рассчитан')
        return (
            0.7854
            * self.relative_width
            * self.material.DENSITY
            / 1000
            * self.teeth_amount**2
            * self.module**3
            * 10 ** (-6)
        ) / cos(self.teeth_angle) ** 2

    # умно пристроенные расчёты между колёсами

    def __truediv__(self, other: Part) -> None:
        """Соединить колёса в редукторе."""
        if not isinstance(other, Gear):
            super().__truediv__(other)
            return
        if self.internal_teeth and other.internal_teeth:
            raise GearboxCalculationFailedError('Нельзя соединить два колеса с внутренним зацеплением.')
        forward = GearsContact(self, other)
        reversed = GearsContact(other, self)
        if other not in [contact.parts[1] for contact in self.contacts]:
            self.contacts.append(forward)
        if self not in [contact.parts[1] for contact in other.contacts]:
            other.contacts.append(reversed)

    def __or__(self, other: 'Shaft') -> None:
        """Соединить колёса с осями."""
        if not isinstance(other, Shaft):
            raise GearboxCalculationFailedError('Можно поместить зубчатое колесо можно только на вал')
        if self.internal_teeth:
            raise GearboxCalculationFailedError('Нельзя поместить на вал зубчатое колесо с внутренним зацеплением.')
        self.shaft_connection = GearShaftConnection(self, other)
        other.gears_connections.append(self.shaft_connection)

    # прочее

    def __repr__(self) -> str:
        """Получить строковое представление зубчатого колеса.

        Returns:
            Описание зубчатого колеса с количеством зубьев а названием материала.
        """
        return f'Зубчатое колесо, количество зубьев: {self.teeth_amount}, материал: {self.material.NAME}'

    def plot(self, ax: Optional[Axes] = None, plot: bool = False, zero_position: tuple[float, float] = (0, 0)) -> None:
        """Вывести изображение зубчатого колеса."""
        if not ax:
            fig = plt.figure()
            ax = fig.add_subplot()
        width = self.width
        vertices_diameter = self.vertices_diameter
        diameter = self.diameter
        hollows_diameter = self.hollows_diameter
        EDGES = width / 2 + 1.5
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
                upper_fill = list(map(lambda items: (-items[0], items[1]), upper_fill))
                hole = list(map(lambda items: (-items[0], items[1]), hole))
                ax_line = (
                    [-width / 2 - 1.5, width / 2 + 1.5 + self.shaft_connection.width],
                    [0, 0],
                )
        else:
            hole = [(-width / 2, 0), (-width / 2, 0), (width / 2, 0), (width / 2, 0)]
            ax_line = ([-width / 2 - 1.5, width / 2 + 1.5], [0, 0])
        ax_line = (list(map(lambda value: x + value, ax_line[0])), list(map(lambda value: y + value, ax_line[1])))
        bottom_fill = list(map(lambda items: (items[0], -items[1]), upper_fill))
        bottom_teeth = list(map(lambda items: (items[0], -items[1]), upper_teeth))
        ax.add_patch(Polygon(list(map(lambda data: (data[0] + x, data[1] + y), upper_teeth)), alpha=1, fill=False))
        ax.add_patch(Polygon(list(map(lambda data: (data[0] + x, data[1] + y), bottom_teeth)), alpha=1, fill=False))
        ax.add_patch(
            Polygon(list(map(lambda data: (data[0] + x, data[1] + y), upper_fill)), alpha=1, fill=False, hatch='\\\\'),
        )
        ax.add_patch(
            Polygon(list(map(lambda data: (data[0] + x, data[1] + y), bottom_fill)), alpha=1, fill=False, hatch='\\\\'),
        )
        ax.plot([x + -EDGES, x + EDGES], [y + diameter / 2, y + diameter / 2], '-.', color='orange', linewidth=1)
        ax.plot([x + -EDGES, x + EDGES], [y + -diameter / 2, y + -diameter / 2], '-.', color='orange', linewidth=1)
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
        """Добавить вал к зубчатому колесу."""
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
