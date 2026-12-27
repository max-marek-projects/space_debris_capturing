"""Gradient descent."""

import sys
from itertools import zip_longest

from ..math.discontinuities import saturation
from ..utils import LoggerHandler
from .functional import Functional


class GradientDescent(LoggerHandler):
    """Gradient descent optimizer."""

    PRECISION = 5
    length: int

    def __init__(
        self,
        func: Functional[list[float]],
        bounds: list[tuple[float | None, float | None]],
    ) -> None:
        """Initialize the optimizer.

        Args:
            bounds: allowed bounds.
            func: objective function.
        """
        super().__init__()
        self.func = func
        self.bounds = bounds

    def partial_derivative(
        self,
        arg_number: int,
        step: float,
        q: list[float],
    ) -> float:
        """Compute the partial derivative for a given argument.

        Args:
            arg_number: argument index.
            step: step.
            q: current point.

        Returns:
            Finite difference estimate of the partial derivative.
        """
        q_new = q.copy()
        q_new[arg_number] += step
        return (self.func(q_new) - self.current_func) / step

    def get_gradient(self, q: list[float], step: float) -> list[float]:
        """Compute the gradient at the given point and step size.

        Args:
            q: coordinates of the point.
            step: step size.

        Returns:
            Partial derivatives in coordinate order.
        """
        return [self.partial_derivative(arg_number, step, q) for arg_number in range(self.length)]

    def start(self, step: float, q_init: list[float]) -> list[float]:
        """Run gradient descent.

        Args:
            step: initial step size.
            q_init: starting point.

        Returns:
            Best coordinates found by the optimizer.
        """
        self.length = len(q_init)
        old_func_value = sys.float_info.max
        self.logger.info('Starting gradient descent')
        q = q_init.copy()
        self.func.refresh()
        self.current_func = self.func(q)
        gradient = self.get_gradient(q, step)
        self.logger.info(f'Current value: {self.current_func}')
        steps_amount = 0
        try:
            while abs(old_func_value - self.current_func) > step:
                steps_amount += 1
                old_func_value = self.current_func
                q = [
                    saturation(qi - gradi * step, bounds[0], bounds[1]) if bounds else qi - gradi * step
                    for qi, gradi, bounds in zip_longest(q, gradient, self.bounds)
                ]
                self.func.refresh()
                self.current_func = self.func(q)
                gradient = self.get_gradient(q, step)
                self.logger.info(f'Current value: {self.current_func}')
                if self.current_func < old_func_value:
                    step *= 1.1
                else:
                    step /= 10
        except KeyboardInterrupt:
            pass
        self.logger.info(f'Step count: {steps_amount}')
        self.logger.info(f'Current value: {self.current_func}')
        self.logger.info(
            'Result: \n' + ', '.join([f'{coord: 0.{self.PRECISION}f}' for coord in q]),
        )
        return q
