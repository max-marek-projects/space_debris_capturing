"""Planetary gear models."""

from math import asin, floor, pi

from ...materials import Material
from ...materials.steels import Steel30KhN2MFA, Steel40Kh
from ...utils import LoggerHandler
from . import config as cfg
from .exceptions import GearboxCalculationFailedError
from .gears import Gear
from .shafts import Carrier, Shaft


class Planetary:
    """Planetary gear arrangements."""

    class Abha(LoggerHandler):
        """Model a planetary gear train of type A^b_{ha}."""

        class Gears:
            """Gears, used in this arrangement."""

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
            sun_material: type[Material] = Steel30KhN2MFA,
            epycicle_material: type[Material] = Steel40Kh,
            precision: int = 8,
            inverse: bool = False,
        ) -> None:
            """Initialize the planetary gear arrangement A^b_{ha}.

            Args:
                epycicle_material: ring gear material.
                inverse: whether to invert the transmission.
                max_speed: maximum rotational speed.
                max_torque: maximum torque.
                precision: precision of the result.
                sun_material: sun gear material.
                i_desired: target gear ratio.
                min_teeth_amount: minimum permitted tooth count.

            Raises:
                GearboxCalculationFailedError: A shaft is missing or a gear fails the strength check.
            """
            self.inverse = inverse
            self.precision = precision
            super().__init__()
            i, (za, zb, zg), self.satellites_amount = self.calculate_teeth(i_desired, min_teeth_amount)
            self.ratio = (1 / i) if self.inverse else i
            self.logger.info(
                f'Computed gear ratio: {self.ratio:0.5f}, '
                f'tooth counts: za={za}, zb={zb}, zg={zg}, '
                f'number of planets: {self.satellites_amount}',
            )
            # set tooth counts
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
                f'Computed gear torques: M_a={self.Gears.a.max_torque:0.5f} N m, '
                f'M_b={self.Gears.b.max_torque:0.5f} N m, M_g={self.Gears.g[0].max_torque:0.5f} N m, '
                f'M_h={self.Gears.h.max_torque:0.5f} N m',
            )

            self.Gears.a.max_speed = max_speed
            self.Gears.h.max_speed = 1 / (1 + self.p) * self.Gears.a.max_speed
            for satellite in self.Gears.g:
                satellite.max_speed = 2 * self.p / (1 - self.p) * self.Gears.h.max_speed
            self.logger.info(
                f'Computed gear speeds: '
                f'w_a={self.Gears.a.max_speed:0.5f} rad/s ({self.Gears.a.rpm:0.5f} rev/min), '
                f'w_b={self.Gears.b.max_speed:0.5f} rad/s ({self.Gears.b.rpm:0.5f} rev/min), '
                f'w_g(h)={self.Gears.g[0].max_speed:0.5f} rad/s ({self.Gears.g[0].rpm:0.5f} rev/min), '
                f'w_h={self.Gears.h.max_speed:0.5f} rad/s ({self.Gears.h.rpm:0.5f} rev/min)',
            )

            for satellite in self.Gears.g:
                self.Gears.a / satellite
                self.Gears.b / satellite

            for i, (a_contact, b_contact) in enumerate(zip(self.Gears.a.contacts, self.Gears.b.contacts, strict=False)):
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
                raise GearboxCalculationFailedError('Missing shaft for gear')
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
                    raise GearboxCalculationFailedError('Missing shaft for gear')
                satellite.shaft_connection.shaft.calculate_diameter()

            self.Gears.h.diameter = self.Gears.a.contacts[0].distance * 1.2 * 2
            self.Gears.h / self.Gears.a.shaft_connection.shaft

            sig_a = self.Gears.a.contacts[0].contact_loads
            if sig_a <= self.Gears.a.allowable_contact_stress and sig_a <= self.Gears.g[0].allowable_contact_stress:
                self.logger.info(
                    f'Computed required contact strength {sig_a} is within the limit',
                )
            else:
                raise GearboxCalculationFailedError(
                    f'Computed required contact strength {sig_a} exceeds the limit',
                )

            sig_b = self.Gears.b.contacts[0].contact_loads
            self.logger.info(f'Computed required contact strength {sig_b}')
            hb_b = sig_b * cfg.Coefficients.CONTACT_SAFETY / 2.6
            if hb_b <= self.Gears.g[0].material.HARDNESS_HB and hb_b <= self.Gears.b.material.HARDNESS_HB:
                self.logger.info(f'Required strength {hb_b} is within the limit')
            else:
                raise GearboxCalculationFailedError(
                    f'Required strength {hb_b} exceeds the limit',
                )

        @staticmethod
        def calculate_teeth(i_desired: float, min_teeth_amount: int = 17) -> tuple[float, list[int], int]:
            """Calculate the kinematics of this arrangement.

            Args:
                min_teeth_amount: minimum tooth count.
                i_desired: desired gear ratio.

            Returns:
                Gear ratio, tooth counts and number of planets.

            Raises:
                GearboxCalculationFailedError: Invalid gearbox data. No feasible tooth counts.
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
                    'Invalid gearbox data. No feasible tooth counts',
                )
            return i_real, [za_real, zb_real, zg_real], satellites_amount_real

        @property
        def kinematic_error(self) -> float:
            """Transmission error."""
            length = self.Gears.a.diameter + self.Gears.b.diameter
            eij_ag, vij_ag = self.Gears.a.contacts[0].get_planetary_error_field_data(length)
            eij_gb, vij_gb = self.Gears.b.contacts[0].get_planetary_error_field_data(length)

            return cfg.PrecisionCoefficients.Kh * (
                eij_ag + eij_gb + cfg.PrecisionCoefficients.t1 * (vij_ag**2 + vij_gb**2) ** (1 / 2)
            )

        @property
        def backlash(self) -> float:
            """Backlash."""
            length = self.Gears.a.diameter + self.Gears.b.diameter
            eij_ag, vij_ag = self.Gears.a.contacts[0].get_planetary_backlash_data(length)
            eij_gb, vij_gb = self.Gears.a.contacts[1].get_planetary_backlash_data(length)

            return cfg.PrecisionCoefficients.Kh * (
                eij_ag + eij_gb + cfg.PrecisionCoefficients.t2 * (vij_ag**2 + vij_gb**2) ** (1 / 2)
            )
