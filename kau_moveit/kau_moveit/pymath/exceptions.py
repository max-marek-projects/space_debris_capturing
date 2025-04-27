"""Исключения при работе проекта."""


class WrongArgumentValueError(Exception):
    """Неверное значение аргумента функции."""

    pass


class AlgorythmFailerError(Exception):
    """Алгоритм не удался."""

    pass


class MutuallyExclusiveArgumentsError(Exception):
    """Получены взаимоисключающие аргументы."""

    pass
