"""Обработка сталей."""

from .basic import Material


class Steel(Material):
    """Обработчик стали."""

    DENSITY = 7820


class Steel40X(Steel):
    """Обработчик стали 40Х."""

    NAME = 'Сталь 40Х'

    TENSILE_STRENGTH = 1150 * 10**6
    HARDNESS_HB = 326


class Steel30XH2MFA(Steel):
    """Обработчик стали 30ХН2МФА."""

    NAME = 'Сталь 30ХН2МФА'

    TENSILE_STRENGTH = 1180 * 10**6
    HARDNESS_HB = 950


class Steel45(Steel):
    """Обработчик для стали 45."""

    NAME = 'Сталь 45'

    TENSILE_STRENGTH = 300 * 10**6
    TORSIONAL_STRENGTH = TENSILE_STRENGTH * 0.58


class Steel60C2(Steel):
    """Обработчик для стали 60C2."""

    NAME = 'Сталь 60C2'

    TORSIONAL_STRENGTH = 590 * 10**6
