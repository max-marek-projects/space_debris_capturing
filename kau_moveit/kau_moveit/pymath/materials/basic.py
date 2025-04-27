"""Базовый обработчик материалов."""


class Material:
    """Материалы."""

    NAME: str  # название материала

    DENSITY: float  # плотность (кг / м^3)
    TENSILE_STRENGTH: float  # предел прочности (Па)
    TORSIONAL_STRENGTH: float  # предел прочности на кручение (Па)
    HARDNESS_HB: float  # твёрдость (HB)
