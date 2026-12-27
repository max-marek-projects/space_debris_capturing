"""Objective functions, used by the algorithms."""

from abc import abstractmethod
from typing import TypeVar

FunctionalInput = TypeVar('FunctionalInput')


class Functional[FunctionalInput]:
    """Algorithm objective function."""

    def __init__(self) -> None:
        """Initialize the objective function."""
        self.refresh()

    @abstractmethod
    def __call__(self, input: FunctionalInput) -> float:
        """Evaluate the objective function for the given input.

        Args:
            input: candidate coordinates.
            Numerical value, for the specified joint coordinates.
        """
        pass

    def refresh(self) -> None:
        """Refresh expensive calculations."""
        pass
