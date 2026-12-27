"""Универсальный функционал для моделей."""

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
    """Обработчик класса с логированием."""

    def __init__(self) -> None:
        """Инициализировать обработчик класса с логированием."""
        from .logging.logger import logger

        self.logger = logger


class ResponseModel(LoggerHandler, ABC):
    """Класс модели, на которую можно подать ступенчатое входящее воздействие."""

    output: list[float]
    input: list[float]

    def __init__(self) -> None:
        """Инициализировать обработчик модели со ступенчатым воздействием."""
        super().__init__()
        self.dt = config.STEP

    @abstractmethod
    def reset(self) -> None:
        """Обнулить показатели."""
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
        """Отправить на передаточную функцию ступенчатое воздействие.

        Args:
            final_value: конечное значение ступенчатого воздействия.
            time: время моделирования.
            plot: необходимо вывести графики.
            ax: оси, на которых необходимо разместить график.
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
        self.logger.info(f'Время переходного процесса: {settling_time}')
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
            ax.set_xlabel('t, с')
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
        title: str = 'Реакция системы на воздействие',
        boarders: dict[str, float] | None = None,
        plot: bool = False,
        ax: plt.Axes | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Отправить на передаточную функцию ступенчатое воздействие.

        Args:
            final_value: конечное значение ступенчатого воздействия.
            time: время моделирования.
            plot: необходимо вывести графики.
            ax: оси, на которых необходимо разместить график.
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
            if boarders:
                for label, boarder in boarders.items():
                    ax.plot(
                        times[output_indices],
                        [boarder] * len(times[output_indices]),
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
        """Вызвать модель с заданными входными данными.

        Returns:
            Определённое значение в зависимости от модели.
        """
        pass


ParamVar = ParamSpec('ParamVar')
ReturnVar = TypeVar('ReturnVar')


def timing[**ParamVar, ReturnVar](func: Callable[ParamVar, ReturnVar]) -> Callable[ParamVar, ReturnVar]:
    """Декоратор для измерения скорости работы.

    Args:
        func: замеряемая функция.

    Returns:
        Обработчик, замеряющий скорость работы функции.
    """

    @wraps(func)
    def wrapper(*args: ParamVar.args, **kw: ParamVar.kwargs) -> ReturnVar:
        from .logging.logger import logger

        ts = time()
        result = func(*args, **kw)
        te = time()
        logger.info(f'Функция {func.__qualname__} заняла {te - ts:4f} секунд')
        return result

    return wrapper
