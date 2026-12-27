"""Steel grades."""

from .basic import Material


class Steel(Material):
    """Steel grade."""

    DENSITY = 7820


class Steel40Kh(Steel):
    """Steel grade 40Kh."""

    NAME = 'Steel 40Kh'

    TENSILE_STRENGTH = 1150 * 10**6
    HARDNESS_HB = 326


class Steel30KhN2MFA(Steel):
    """Steel grade 30KhN2MFA."""

    NAME = 'Steel 30KhN2MFA'

    TENSILE_STRENGTH = 1180 * 10**6
    HARDNESS_HB = 950


class Steel45(Steel):
    """Steel grade 45."""

    NAME = 'Steel 45'

    TENSILE_STRENGTH = 300 * 10**6
    TORSIONAL_STRENGTH = TENSILE_STRENGTH * 0.58


class Steel60S2(Steel):
    """Steel grade 60S2."""

    NAME = 'Steel 60S2'

    TORSIONAL_STRENGTH = 590 * 10**6
