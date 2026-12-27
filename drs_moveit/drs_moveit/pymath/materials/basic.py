"""Base material model."""


class Material:
    """Materials."""

    NAME: str  # material name

    DENSITY: float  # density (kg / m^3)
    TENSILE_STRENGTH: float  # ultimate strength (Pa)
    TORSIONAL_STRENGTH: float  # ultimate torsional strength (Pa)
    HARDNESS_HB: float  # hardness (HB)
