"""Моделирование планетарных передач."""

from math import asin, floor, pi
from typing import Type

from ...materials import Material
from ...materials.steels import Steel30XH2MFA, Steel40X
from ...utils import LoggerHandler
from . import config as cfg
from .exceptions import GearboxCalculationFailedError
from .gears import Gear
from .shafts import Carrier, Shaft


class Planetary:
    """Моделирование различных планетарных передач."""

    class Abha(LoggerHandler):
        """Моделирование планетарной передачи по схеме A^b_{ha}."""

        class Gears:
            """Колёса, используемые в схеме."""

            a: Gear
            b: Gear
            g: list[Gear]
            h: Shaft

        def __init__(
            self,
            i_desired: float,
            max_torque: float,
            max_speed: float,
            min_teeth_amount: int = 17,
            sun_material: Type[Material] = Steel30XH2MFA,
            epycicle_material: Type[Material] = Steel40X,
            precision: int = 8,
            inverse: bool = False,
        ) -> None:
            """Инициализировать обработчик планератной схемы A^b_{ha}.

            Args:
                i_desired: желаемое передаточное число.
                min_teeth_amount: минимальное допустимое число зубьев колёс.
            """
            self.inverse = inverse
            self.precision = precision
            super().__init__()
            i, (za, zb, zg), self.satellites_amount = self.calculate_teeth(i_desired, min_teeth_amount)
            self.ratio = (1 / i) if self.inverse else i
            self.logger.info(
                f'Получено передаточное отношение: {self.ratio:0.5f}, '
                f'числа зубьев: za={za}, zb={zb}, zg={zg}, '
                f'количество сателлитов: {self.satellites_amount}',
            )
            # задать числа зубьев
            self.Gears.a = Gear(
                teeth_amount=za,
                material=sun_material,
                precision=self.precision,
            )
            self.Gears.b = Gear(
                teeth_amount=zb,
                material=epycicle_material,
                internal_teeth=True,
                precision=self.precision,
            )
            self.Gears.g = [
                Gear(teeth_amount=zg, material=sun_material, precision=self.precision)
                for _ in range(self.satellites_amount)
            ]
            self.Gears.h = Carrier(length=7)

            self.p = zb / za
            if self.inverse:
                self.Gears.a.max_torque = max_torque
                self.Gears.h.max_torque = -self.Gears.a.max_torque * (1 + self.p)
            else:
                self.Gears.h.max_torque = max_torque
                self.Gears.a.max_torque = -self.Gears.h.max_torque / (1 + self.p)
            self.Gears.b.max_torque = -self.Gears.h.max_torque * self.p / (1 + self.p)

            self.logger.info(
                f'Получены моменты на колёсах: M_a={self.Gears.a.max_torque:0.5f} Нм, '
                f'M_b={self.Gears.b.max_torque:0.5f} Нм, M_g={self.Gears.g[0].max_torque:0.5f} Нм, '
                f'M_h={self.Gears.h.max_torque:0.5f} Нм',
            )

            self.Gears.a.max_speed = max_speed
            self.Gears.h.max_speed = 1 / (1 + self.p) * self.Gears.a.max_speed
            for satellite in self.Gears.g:
                satellite.max_speed = 2 * self.p / (1 - self.p) * self.Gears.h.max_speed
            self.logger.info(
                f'Получены скорости колёс: '
                f'w_a={self.Gears.a.max_speed:0.5f} рад/с ({self.Gears.a.rpm:0.5f} об/мин), '
                f'w_b={self.Gears.b.max_speed:0.5f} рад/с ({self.Gears.b.rpm:0.5f} об/мин), '
                f'w_g(h)={self.Gears.g[0].max_speed:0.5f} рад/с ({self.Gears.g[0].rpm:0.5f} об/мин), '
                f'w_h={self.Gears.h.max_speed:0.5f} рад/с ({self.Gears.h.rpm:0.5f} об/мин)',
            )

            for satellite in self.Gears.g:
                self.Gears.a / satellite
                self.Gears.b / satellite

            for i, (a_contact, b_contact) in enumerate(zip(self.Gears.a.contacts, self.Gears.b.contacts)):
                a_contact.angle = i * 2 * pi / self.satellites_amount
                b_contact.angle = pi - a_contact.angle
                b_contact.free_rolling_on = True

            self.Gears.a.select_module()
            self.Gears.a.add_shaft(
                length=20,
                connection_diameter=floor(self.Gears.a.hollows_diameter - 4),
                position=2 + self.Gears.a.width / 2,
                width=self.Gears.a.width,
                left=False,
            )
            if not self.Gears.a.shaft_connection:
                raise GearboxCalculationFailedError('Не задан вал для колеса')
            self.Gears.a.shaft_connection.shaft.calculate_diameter()
            self.Gears.b.module = self.Gears.a.module
            for satellite in self.Gears.g:
                satellite.module = self.Gears.a.module
                satellite.max_linear_speed = (
                    satellite.max_speed * self.Gears.a.contacts[0].distance / 1000 * (1 - self.p) / (1 + self.p)
                )
                satellite.add_shaft(
                    2 + (self.Gears.a.width - satellite.width) / 2 + satellite.width * 2,
                    connection_diameter=floor(satellite.hollows_diameter - 4),
                    position=2 + satellite.width / 2,
                    width=satellite.width,
                    left=False,
                    supports=(True, False),
                )
                if not satellite.shaft_connection:
                    raise GearboxCalculationFailedError('Не задан вал для колеса')
                satellite.shaft_connection.shaft.calculate_diameter()

            self.Gears.h.diameter = self.Gears.a.contacts[0].distance * 1.2 * 2
            self.Gears.h / self.Gears.a.shaft_connection.shaft

            sig_a = self.Gears.a.contacts[0].contact_loads
            if sig_a <= self.Gears.a.allowable_contact_stress and sig_a <= self.Gears.g[0].allowable_contact_stress:
                self.logger.info(
                    f'Рассчитанное значение требуемой контактной прочности {sig_a} не превышает допустимых',
                )
            else:
                raise GearboxCalculationFailedError(
                    f'Рассчитанное значение требуемой контактной прочности {sig_a} превышает допустимые',
                )

            sig_b = self.Gears.b.contacts[0].contact_loads
            self.logger.info(f'Рассчитанное значение требуемой контактной прочности {sig_b}')
            HB_b = sig_b * cfg.Coefficients.CONTACT_SAFETY / 2.6
            if HB_b <= self.Gears.g[0].material.HARDNESS_HB and HB_b <= self.Gears.b.material.HARDNESS_HB:
                self.logger.info(f'Рассчитанное значение требуемой прочности {HB_b} не превышает допустимых')
            else:
                raise GearboxCalculationFailedError(
                    f'Рассчитанное значение требуемой прочности {HB_b} превышает допустимые',
                )

        @staticmethod
        def calculate_teeth(i_desired: float, min_teeth_amount: int = 17) -> tuple[float, list[int], int]:
            """Рассчитать кинематику заданной схемы.

            Args:
                i_desired: желаемое передаточное отношение.
                scheme: заданная схема редуктора.
                min_teath_amount: минимальное количество зубов зубчатого колеса.
            """
            i_real = None
            za_real = None
            zb_real = None
            zg_real = None
            satellites_amount_real = None
            for za in cfg.GEARS_TEATH_AMOUNTS_FULL:
                if za < min_teeth_amount:
                    continue
                for zb in cfg.GEARS_TEATH_AMOUNTS_FULL:
                    if zb < min_teeth_amount:
                        continue
                    if zb <= za:
                        continue
                    for zg in cfg.GEARS_TEATH_AMOUNTS_FULL:
                        if zg < min_teeth_amount:
                            continue
                        i_current = 1 + zb / za
                        if (
                            abs(i_current - i_desired) / i_desired < 0.02
                            and i_current > i_desired
                            and za + 2 * zg == zb
                            and (
                                not za_real
                                or not zb_real
                                or not zg_real
                                or not satellites_amount_real
                                or sorted([za, zb, zg], reverse=True)
                                <= sorted([za_real, zb_real, zg_real], reverse=True)
                            )
                        ):
                            satellites_amount = floor(pi / asin((zg + 2) / (za + zg)))
                            if (zb - za) % satellites_amount == 0:
                                za_real = za
                                zb_real = zb
                                zg_real = zg
                                i_real = i_current
                                satellites_amount_real = satellites_amount

            if not i_real or not za_real or not zb_real or not zg_real or not satellites_amount_real:
                raise GearboxCalculationFailedError(
                    'Заданы неверные данные редуктора. Не удаётся подобрать числа зубьев',
                )
            return i_real, [za_real, zb_real, zg_real], satellites_amount_real

        @property
        def kinematic_error(self) -> float:
            """Получить кинематическую погрещность."""
            length = self.Gears.a.diameter + self.Gears.b.diameter
            Eij_ag, Vij_ag = self.Gears.a.contacts[0].get_planetary_error_field_data(length)
            Eij_gb, Vij_gb = self.Gears.b.contacts[0].get_planetary_error_field_data(length)

            return cfg.PrecisionCoefficients.Kh * (
                Eij_ag + Eij_gb + cfg.PrecisionCoefficients.t1 * (Vij_ag**2 + Vij_gb**2) ** (1 / 2)
            )

        @property
        def backlash(self) -> float:
            """Получить люфт."""
            length = self.Gears.a.diameter + self.Gears.b.diameter
            Eij_ag, Vij_ag = self.Gears.a.contacts[0].get_planetary_backlash_data(length)
            Eij_gb, Vij_gb = self.Gears.a.contacts[1].get_planetary_backlash_data(length)

            return cfg.PrecisionCoefficients.Kh * (
                Eij_ag + Eij_gb + cfg.PrecisionCoefficients.t2 * (Vij_ag**2 + Vij_gb**2) ** (1 / 2)
            )
