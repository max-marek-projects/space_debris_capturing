"""Моделирование редуктора."""

from collections.abc import Sequence
from math import pi

from ...materials.steels import Steel40X
from ...math import Backlash, Integrator
from ...utils import ResponseModel
from .breaks import ElectromagneticBreak
from .exceptions import GearboxCalculationFailedError
from .gears import Gear
from .planetary import Planetary
from .shafts import Shaft


class GearBox(ResponseModel):
    """Модель редуктора."""

    def __init__(
        self,
        i: float,
        J: float,
        KPD: float,
        backlash: float | None = None,
        shafts: list[Shaft] | None = None,
    ) -> None:
        """Инициализировать модель редуктора.

        Args:
            i: передаточное число.
            J: момент инерции.
            KPD: КПД.
            backlash: люфт.
        """
        super().__init__()
        self.i = i
        self.J = J
        self.KPD = KPD
        self.integrators = Integrator() ** 2
        self.backlash = Backlash(backlash) if backlash else None
        if shafts is None:
            shafts = []
        self.shafts = shafts

    def __call__(self, input_value: Sequence[float] | float) -> tuple[float, float]:
        """Задать текущее ускорение редуктора.

        Args:
            acceleration: ускорение вала двигателя.

        Returns:
            Кортеж из положения внешнего вала редуктора, приведённого момента.
        """
        if isinstance(input_value, (int, float)):
            raise Exception(
                'Неверно задано входное значение. Должна быть последовательность из 2-х элементов: '
                'Ускорения и момента инерции',
            )
        acceleration, J_load = input_value
        output_acceleration = acceleration / self.i
        output_position = self.integrators(output_acceleration)
        if self.backlash:
            output_position = self.backlash(output_position)
        drive_moment = acceleration * self.J + (output_acceleration * J_load) / (self.KPD * self.i)
        return output_position, drive_moment

    def reset(self) -> None:
        """Обнулить показатели редуктора."""
        self.integrators.reset()

    def calculate_gears(self, i: float, max_load: float, max_speed: float, plot: bool = True) -> None:
        """Рассчитать зубчатые колёса редуктора.

        Args:
            i: желаемое передаточное отношение.
            max_load: максимальная нагрузка на редуктор
            max_speed: максимальная скорость выхода редуктора.
            plot: вывести изображения колёс и осей.
        """
        cable_reel_radius = 0.02
        rot_lin_ratio = 1 / cable_reel_radius
        max_torque = max_load * cable_reel_radius
        planetary = Planetary.Abha(
            i_desired=rot_lin_ratio / i,
            max_torque=max_torque,
            max_speed=max_speed / cable_reel_radius,
            inverse=True,
            precision=6,
        )
        if plot:
            planetary.Gears.g[0].shaft_connection.shaft.plot()
        outputs_amount = 3
        central_gear = Gear(
            material=Steel40X,
            max_torque=max_torque,
            max_speed=planetary.Gears.a.max_speed,
            teeth_angle=pi / 4,
        )
        output_gears = [
            Gear(
                material=Steel40X,
                relative_width=8,
                max_torque=max_torque / outputs_amount,
                max_speed=planetary.Gears.a.max_speed,
                teeth_angle=pi / 4,
            )
            for _ in range(outputs_amount)
        ]

        for output_gear in output_gears:
            central_gear / output_gear

        for i, contact in enumerate(central_gear.contacts):
            contact.angle = i * 2 * pi / outputs_amount

        central_gear.from_diameter(60)
        central_gear.select_module(only_bending=True)
        if not planetary.Gears.a.shaft_connection:
            raise GearboxCalculationFailedError('Не задан вал для солнечного колеса')
        central_gear | planetary.Gears.a.shaft_connection.shaft
        if not central_gear.shaft_connection:
            raise GearboxCalculationFailedError('Не задан вал для центрального колеса')
        central_gear.shaft_connection.width = central_gear.width
        central_gear.shaft_connection.shaft.length = (
            2
            + planetary.Gears.a.width
            + planetary.Gears.a.shaft_connection.width
            + 5
            + central_gear.vertices_diameter / 2
            + central_gear.width / 2
            + 2
        )
        central_gear.shaft_connection.position = (
            2
            + planetary.Gears.a.width
            + planetary.Gears.a.shaft_connection.width
            + 5
            + central_gear.vertices_diameter / 2
        )
        central_gear.shaft_connection.shaft.calculate_diameter()
        central_gear.shaft_connection.diameter = central_gear.shaft_connection.shaft.diameter + 10
        for output_gear in output_gears:
            output_gear.teeth_amount = central_gear.teeth_amount
            output_gear.module = central_gear.module
            output_gear.add_shaft(100, position=50, width=output_gear.width)
            if not output_gear.shaft_connection:
                raise GearboxCalculationFailedError('Не задан вал для выходного колеса')
            output_gear.shaft_connection.shaft.calculate_diameter()
            output_gear.shaft_connection.diameter = output_gear.shaft_connection.shaft.diameter + 6

        if plot:
            central_gear.shaft_connection.shaft.plot()
        self.logger.info(
            'Для центрального вала выбраны следующие подшипники: '
            + ', '.join([str(bearing) for bearing in central_gear.shaft_connection.shaft.bearings]),
        )
        planetary.Gears.g[0].shaft_connection.shaft.diameter = 7
        self.logger.info(
            'Для вала сателлитов выбраны следующие подшипники: '
            + ', '.join([str(bearing) for bearing in planetary.Gears.g[0].shaft_connection.shaft.bearings]),
        )
        if plot:
            output_gears[0].shaft_connection.shaft.plot()
        self.logger.info(
            'Для выходного вала выбраны следующие подшипники: '
            + ', '.join([str(bearing) for bearing in output_gears[0].shaft_connection.shaft.bearings]),
        )

        gears_efficiency = (
            planetary.Gears.a.contacts[0].efficiency ** planetary.satellites_amount
            * planetary.Gears.b.contacts[0].efficiency ** planetary.satellites_amount
            * central_gear.contacts[0].efficiency ** len(central_gear.contacts)
        )
        self.logger.info(
            'КПД зацеплений: '
            f'{planetary.Gears.a.contacts[0].efficiency}^{planetary.satellites_amount} * '
            f'{planetary.Gears.b.contacts[0].efficiency}^{planetary.satellites_amount} * '
            f'{central_gear.contacts[0].efficiency}^{len(central_gear.contacts)} = {gears_efficiency}',
        )
        bearings_efficiency = (
            planetary.Gears.a.shaft_connection.shaft.efficiency
            * planetary.Gears.g[0].shaft_connection.shaft.efficiency ** planetary.satellites_amount
            * output_gears[0].shaft_connection.shaft.efficiency ** len(central_gear.contacts)
        )
        self.logger.info(
            'КПД опор: '
            f'{planetary.Gears.a.shaft_connection.shaft.efficiency} * '
            f'{planetary.Gears.g[0].shaft_connection.shaft.efficiency}^{planetary.satellites_amount} * '
            f'{output_gears[0].shaft_connection.shaft.efficiency}^{len(central_gear.contacts)} = {bearings_efficiency}',
        )
        self.logger.info(f'Общий КПД {bearings_efficiency * gears_efficiency}')

        if not central_gear.shaft_connection:
            raise GearboxCalculationFailedError('Не задан вал для центрального винтового колеса')
        self.logger.info(
            f'Приведённый момент инерции к винтовому колесу: {central_gear.shaft_connection.shaft.reduced_inertia}',
        )
        self.logger.info(
            f'Приведённый момент инерции к валу двигателя: {planetary.Gears.h.reduced_inertia}',
        )

        electromagnetic_break = ElectromagneticBreak(central_gear, springs_amount=1, width=5)
        self.logger.info(f'Рассчитанный электромагнитный тормоз: {electromagnetic_break}')
        if plot:
            planetary.Gears.a.plot(plot=True)
            planetary.Gears.g[0].plot(plot=True)
        sum_kinematic_error = (
            (planetary.kinematic_error + central_gear.contacts[0].kinematic_error)
            / 60
            / 60
            / 180
            * pi
            * cable_reel_radius
            * 1000
        )
        sum_backlash = (
            (planetary.backlash + central_gear.contacts[0].backlash) / 60 / 60 / 180 * pi * cable_reel_radius * 1000
        )
        self.logger.info(f'Итоговая кинематическая погрешность равна {sum_kinematic_error} мм')
        self.logger.info(f'Итоговый люфт {sum_backlash} мм')

    def __repr__(self) -> str:
        """Строковое представление редуктора.

        Returns:
            Строку с кратким описанием редуктора.
        """
        return f'Редуктор с п/о {self.i}, КПД {self.KPD}'
