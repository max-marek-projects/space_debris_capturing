"""Градиентный спуск."""

import sys
from itertools import zip_longest
from typing import Optional

from ..math.discontinuities import saturation
from ..utils import LoggerHandler
from .functional import Functional


class GradientDescent(LoggerHandler):
    """Обработчик градиентного спуска."""

    PRECISION = 5
    length: int

    def __init__(
        self,
        func: Functional[list[float]],
        boarders: list[tuple[Optional[float], Optional[float]]],
    ) -> None:
        """Иниаицлизировать обработчик градиентного спуска.

        Args:
            func: обрабатываемая функция.
            crosses_amount: количество скрещиваний за одну итерацию.
            precision: количество цифр после запятой.
        """
        super().__init__()
        self.func = func
        self.boarders = boarders

    def partial_derivative(
        self,
        arg_number: int,
        step: float,
        q: list[float],
    ) -> float:
        """Частная производная функции по заданному аргументу.

        Args:
            arg_number: номер аргумента.
            step: шаг.
            q: текущая точка.
        """
        q_new = q.copy()
        q_new[arg_number] += step
        return (self.func(q_new) - self.current_func) / step

    def get_gradient(self, q: list[float], step: float) -> list[float]:
        """Получить градиент в заданной точке с заданным шагом.

        Args:
            q: координаты заданной точки.
            step: заданный шаг.
        """
        return [self.partial_derivative(arg_number, step, q) for arg_number in range(self.length)]

    def start(self, step: float, q_init: list[float]) -> list[float]:
        """Начать расчёт градиента.

        Args:
            min_step: минимальный размера.
            q_init: начальная точка алгоритма.
        """
        self.length = len(q_init)
        old_func_value = sys.float_info.max
        self.logger.info('Начал генерацию градиентного спуска')
        q = q_init.copy()
        self.func.refresh()
        self.current_func = self.func(q)
        gradient = self.get_gradient(q, step)
        self.logger.info(f'Текущее значение: {self.current_func}')
        steps_amount = 0
        try:
            while abs(old_func_value - self.current_func) > step:
                steps_amount += 1
                old_func_value = self.current_func
                q = [
                    saturation(qi - gradi * step, boarders[0], boarders[1]) if boarders else qi - gradi * step
                    for qi, gradi, boarders in zip_longest(q, gradient, self.boarders)
                ]
                self.func.refresh()
                self.current_func = self.func(q)
                gradient = self.get_gradient(q, step)
                self.logger.info(f'Текущее значение: {self.current_func}')
                if self.current_func < old_func_value:
                    step *= 1.1
                else:
                    step /= 10
        except KeyboardInterrupt:
            pass
        self.logger.info(f'Количество шагов: {steps_amount}')
        self.logger.info(f'Текущее значение: {self.current_func}')
        self.logger.info(
            'Найденное значение: \n' + ', '.join([f'{coord: 0.{self.PRECISION}f}' for coord in q]),
        )
        return q
