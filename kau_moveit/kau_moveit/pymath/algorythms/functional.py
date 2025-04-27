"""Функционал, используемый в алгоритмах."""

from abc import abstractmethod
from typing import Generic, TypeVar

FunctionalInput = TypeVar('FunctionalInput')


class Functional(Generic[FunctionalInput]):
    """Функционал для работы алгоритма."""

    def __init__(self) -> None:
        """Инициализировать функционал для работы алгоритма."""
        self.refresh()

    @abstractmethod
    def __call__(self, input: FunctionalInput) -> float:
        """Получить значение функционала для заданного входа.

        Args:
            Числовое значение, соответствующее заданным координатам приводов.
        """
        pass

    def refresh(self) -> None:
        """Обновить долго пересчитываемые значения."""
        pass
