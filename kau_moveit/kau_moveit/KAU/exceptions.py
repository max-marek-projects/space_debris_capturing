"""Ошибки для обработки КАУ манипулятора."""


class RequiredActionNotPerformedError(Exception):
    """Не выполнено сначала необходимое действие."""

    pass


class CoordinateOutOfBoardersError(Exception):
    """Координата за пределами допустимых значений."""

    pass
