"""Equation models."""

from collections.abc import Sequence

import numpy as np


class Polynomial:
    """Polynomial model."""

    def __init__(self, constants: Sequence[float]) -> None:
        """Initialize a polynomial.

        Args:
            constants: polynomial coefficients in ascending order of degree.
        """
        self.constants = constants
        self.order = len(self.constants)

    def __call__(self, value: float) -> float:
        """Evaluate the polynomial for a given input.

        Args:
            value: value, at which to evaluate the polynomial.

        Returns:
            Polynomial value at the input.
        """
        return sum([self.constants[i] * value**i for i in range(self.order)])

    @property
    def derivative(self) -> 'Polynomial':
        """Differentiate the polynomial.

        Returns:
            Polynomial, representing the derivative.
        """
        return Polynomial([i * self.constants[i] for i in range(1, len(self.constants))])

    @classmethod
    def from_points(
        cls,
        times: Sequence[float],
        is_derivative: Sequence[bool],
        values: Sequence[float],
    ) -> 'Polynomial':
        """Construct a polynomial from position and derivative constraints.

        Args:
            times: sample times.
            is_derivative: whether the constraint specifies a derivative.
            values: constraint values.

        Returns:
            Resulting polynomial.
        """
        return cls(
            list(
                (
                    np.linalg.inv(
                        np.array(
                            [
                                [
                                    (
                                        j * times[i] ** ((j - 1) if j - 1 >= 0 else 0)
                                        if is_derivative[i]
                                        else times[i] ** j
                                    )
                                    for j in range(len(times))
                                ]
                                for i in range(len(times))
                            ],
                        ),
                    )
                    @ np.array([values]).transpose()
                )[:, 0]
            ),
        )
