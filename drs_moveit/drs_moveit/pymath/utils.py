"""Shared model utilities."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from functools import wraps
from math import ceil
from time import time
from typing import ParamSpec, TypeVar

import numpy as np
from matplotlib import pyplot as plt
from numpy.typing import NDArray

from . import config


class LoggerHandler:
    """Base class with logging."""

    def __init__(self) -> None:
        """Initialize logging."""
        from .logging.logger import logger

        self.logger = logger


class ResponseModel(LoggerHandler, ABC):
    """Model supporting step inputs."""

    output: list[float]
    input: list[float]

    def __init__(self) -> None:
        """Initialize a step response model."""
        super().__init__()
        self.dt = config.STEP

    @abstractmethod
    def reset(self) -> None:
        """Reset the state."""
        pass

    def step(
        self,
        max_time: float = 10,
        final_value: float = 1,
        value_name: str = 'x(t)',
        title: str = '1(t)',
        plot: bool = False,
        ax: plt.Axes | None = None,
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        float | None,
    ]:
        """Apply a step input to the transfer function.

        Args:
            max_time: simulation time limit.
            title: plot title.
            value_name: output axis label.
            final_value: final step amplitude.
            plot: whether to plot the results.
            ax: axes for plotting.

        Returns:
            Sample times, output values and settling time.
        """
        self.reset()
        times = np.linspace(0, max_time, ceil(max_time / self.dt))
        output = np.array([self(final_value) for _ in times])
        output_indices = ~np.isnan(output)
        try:
            settling_time_index = list(
                filter(
                    lambda index: (
                        (output[index - 1] / final_value - 1.05 > 0 and output[index + 1] / final_value - 1.05 < 0)
                        or (output[index - 1] / final_value - 0.95 < 0 and output[index + 1] / final_value - 0.95 > 0)
                    ),
                    output_indices[:-1],
                ),
            )[-1]
            settling_time = times[settling_time_index]
        except IndexError:
            settling_time = None
        max_value_index = max(range(len(output)), key=output.__getitem__)
        max_value_time = times[max_value_index]
        max_value = output[max_value_index]
        self.logger.info(f'Settling time: {settling_time}')
        if plot or ax:
            if ax is None:
                fig = plt.figure()
                ax = fig.add_subplot()
            if settling_time:
                ax.plot(
                    [settling_time, settling_time],
                    [0, output[settling_time_index]],
                    'o--',
                )
                ax.annotate(
                    f'{settling_time:0.4f}',
                    (settling_time, output[settling_time_index]),
                    xytext=(20, -20),
                    textcoords='offset points',
                    arrowprops={'arrowstyle': '->'},
                )
            ax.plot(
                [max_value_time, max_value_time],
                [0, max_value],
                'o--',
            )
            ax.annotate(
                f'{max_value:0.4f}',
                (max_value_time, max_value),
                xytext=(20, -20),
                textcoords='offset points',
                arrowprops={'arrowstyle': '->'},
            )
            ax.plot(
                times[output_indices],
                output[output_indices],
                label=self.__repr__(),
            )
            ax.plot(
                times[output_indices],
                [1.05 * final_value] * len(times[output_indices]),
                '--',
                label='+5%',
            )
            ax.plot(
                times[output_indices],
                [0.95 * final_value] * len(times[output_indices]),
                '--',
                label='-5%',
            )
            ax.set_xlabel('t, s')
            ax.set_ylabel(f'{value_name}')
            ax.grid(True)
            ax.set_title(title)
            ax.legend()
            if plot:
                plt.show()
        self.reset()
        return np.array(times, dtype=np.float64), np.array(output, dtype=np.float64), settling_time

    def custom_signal(
        self,
        data: Callable[[float], float],
        max_time: float = 10,
        value_name: str = 'x(t)',
        title: str = 'System response',
        bounds: dict[str, float] | None = None,
        plot: bool = False,
        ax: plt.Axes | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Apply a step input to the transfer function.

        Args:
            bounds: allowed bounds.
            data: input signal as a function of time.
            max_time: simulation time limit.
            title: plot title.
            value_name: output axis label.
            plot: whether to plot the results.
            ax: axes for plotting.

        Returns:
            Sample times and output values.
        """
        self.reset()
        times = np.linspace(0, max_time, ceil(max_time / self.dt))
        output = np.array([self(data(current_time)) for current_time in times])
        output_indices = ~np.isnan(output)
        if plot or ax:
            if not ax:
                fig = plt.figure()
                ax = fig.add_subplot()
            ax.plot(
                times[output_indices],
                output[output_indices],
                label=self.__repr__(),
            )
            if bounds:
                for label, bound in bounds.items():
                    ax.plot(
                        times[output_indices],
                        [bound] * len(times[output_indices]),
                        '--',
                        label=label,
                    )
            ax.set_xlabel('t, c')
            ax.set_ylabel(f'{value_name}')
            ax.grid(True)
            ax.set_title(title)
            ax.legend()
            if plot:
                plt.show()
        self.reset()
        return np.array(times, dtype=np.float64), np.array(output, dtype=np.float64)

    @abstractmethod
    def __call__(self, input_value: Sequence[float] | float) -> float | tuple[float, ...]:
        """Evaluate the model for the given input.

        Returns:
            Model output.
        """
        pass


ParamVar = ParamSpec('ParamVar')
ReturnVar = TypeVar('ReturnVar')


def timing[**ParamVar, ReturnVar](func: Callable[ParamVar, ReturnVar]) -> Callable[ParamVar, ReturnVar]:
    """Execution time decorator.

    Args:
        func: function to time.

    Returns:
        Wrapper that records elapsed time.
    """

    @wraps(func)
    def wrapper(*args: ParamVar.args, **kw: ParamVar.kwargs) -> ReturnVar:
        from .logging.logger import logger

        ts = time()
        result = func(*args, **kw)
        te = time()
        logger.info(f'Function {wrapper.__qualname__} took {te - ts:4f} seconds')
        return result

    return wrapper
