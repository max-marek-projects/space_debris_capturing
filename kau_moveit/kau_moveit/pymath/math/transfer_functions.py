"""Моделирование математики работы системы."""

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import reduce
from itertools import zip_longest
from math import isclose, log10
from operator import add, mul
from typing import Any, Literal, NamedTuple, Union

import matplotlib.pyplot as plt
import matplotlib.ticker as plticker
import numpy as np
from matplotlib.pyplot import Axes
from numpy.typing import NDArray
from scipy import signal  # type: ignore[import-untyped]
from sympy import Poly, fraction, pretty, roots, simplify, symbols  # type: ignore[import-untyped]
from sympy.core import Add  # type: ignore[import-untyped]

from ..exceptions import AlgorythmFailerError, WrongArgumentValueError
from ..utils import ResponseModel
from .fundamentals import PascalTriangle

S, z = symbols('S, z')


DB_PER_DECADE = 20
DECADE = 10
ADDITIONAL_DECADES_ON_THE_EDGES = 1


class TFRoot(NamedTuple):
    """Корент передаточной функции."""

    value: float
    is_zero: bool = False


class TransferFunction(ResponseModel):
    """Передаточная функция."""

    input_values: list[float]
    output_values: list[float]

    # защищённые переменные
    _d_num: list[float]
    _d_den: list[float]
    _K_d: float
    _zeros: list[float]
    _poles: list[float]
    _roots: list[TFRoot]

    def __init__(
        self,
        K: float = 1,
        numenator: list[float] | None = None,
        denominator: list[float] | None = None,
        min_output: float | None = None,
        max_output: float | None = None,
    ) -> None:
        """Инициализировать передаточную функцию.

        Args:
            K: коэффициент усиления.
            numenator: коэффициенты числителя.
            denominator: коэффициенты знаменателя.
            raw: передаточная функция черновая (не используется в расчётах).
        """
        if denominator is None:
            denominator = [1]
        if numenator is None:
            numenator = [1]
        super().__init__()
        # упрощение передаточной функции
        raw_n, raw_d = fraction(
            simplify(
                K
                * (
                    reduce(
                        add,
                        [numenator[i] * S**i for i in range(len(numenator))],
                    )
                    / reduce(
                        add,
                        [denominator[i] * S**i for i in range(len(denominator))],
                    )
                ),
            ),
        )
        simple_num = [float(number) for number in Poly(raw_n, S).all_coeffs()[::-1]]
        simple_den = [float(number) for number in Poly(raw_d, S).all_coeffs()[::-1]]
        # сохранение передаточной функции
        K_n = next(a for a in simple_num if not isclose(a, 0.0))
        self._numenator = [a / K_n for a in simple_num]
        K_d = next(b for b in simple_den if not isclose(b, 0.0))
        self._denominator = [b / K_d for b in simple_den]
        self._K = K_n / K_d
        self.reset()
        self._update()
        self.min_output = min_output
        self.max_output = max_output
        self.logger.debug(f'Инициализирована передаточная функция:\n{self.__repr__()}')

    @property
    def K(self) -> float:
        """Получить коэффициент усиления передаточной функции."""
        return self._K

    @K.setter
    def K(self, value: float) -> None:
        """Задать коэффициент усиления передаточной функции."""
        self._K = value
        self._update()

    @property
    def numenator(self) -> list[float]:
        """Получить числитель передаточной функции."""
        return self._numenator

    @numenator.setter
    def numenator(self, value: list[float]) -> None:
        """Задать чиститель передаточной функции."""
        self._numenator = value
        self._update()

    @property
    def denominator(self) -> list[float]:
        """Получить числитель передаточной функции."""
        return self._denominator

    @denominator.setter
    def denominator(self, value: list[float]) -> None:
        """Задать чиститель передаточной функции."""
        self._denominator = value
        self._update()

    @property
    def d_den(self) -> list[float]:
        """Знаменатель дискретной передаточной функции."""
        return self._d_den

    @property
    def d_num(self) -> list[float]:
        """Числитель дискретной передаточной функции."""
        return self._d_num

    @property
    def K_d(self) -> float:
        """Коэффициент усиления дискретной передаточной функции."""
        return self._K_d

    def _update_discrete_data(self) -> None:
        """Обновить данные о дискретизации."""
        # проверка правильности передаточной функции
        if len(self._numenator) > len(self._denominator):
            raise WrongArgumentValueError('Размерность числителя не может быть больше размерности знаменателя')
        max_num = len(self._numenator)
        koefs = PascalTriangle.get(max_num)
        d_num = [
            reduce(
                add,
                [
                    koefs[j][i] * self._K * self._numenator[j] * (1 if (i + j) % 2 == 0 else -1) / (self.dt**j)
                    for j in range(max_num)
                ],
            )
            for i in range(max_num)
        ]
        K_d_n = next(a for a in d_num if a != 0)
        self._d_num = [a / K_d_n for a in d_num]
        max_den = len(self._denominator)
        koefs = PascalTriangle.get(max_den)
        d_den = [
            reduce(
                add,
                [
                    koefs[j][i] * self._denominator[j] * (1 if (i + j) % 2 == 0 else -1) / (self.dt**j)
                    for j in range(max_den)
                ],
            )
            for i in range(max_den)
        ]
        K_d_d = next(b for b in d_den if b != 0)
        self._d_den = [b / K_d_d for b in d_den]
        self._K_d = K_d_n / K_d_d

    @property
    def discrete_data(self) -> tuple[float, list[float], list[float]]:
        """Получить дискретное представление передаточной функции.

        Returns:
            Кортеж из коэффициента усиления, коэффициентов числителя и коэффициентов знаменателя.
        """
        return self._K_d, self._d_num, self._d_den

    def __call__(self, input_value: Sequence[float] | float) -> float:
        """Получить значение передаточной функции с шагом.

        Args:
            input: входящее значение.
        """
        K_d, d_num, d_den = self.discrete_data
        self.input_values.append(input_value if isinstance(input_value, (int, float)) else input_value[0])
        self.input_values.pop(0)
        self.output_values.pop(0)
        output = (
            reduce(
                add,
                [d_num[i] * self.input_values[i] for i in range(len(d_num))],
            )
            * K_d
            - reduce(
                add,
                [d_den[i] * self.output_values[i] for i in range(len(d_den) - 1)],
                0,
            )
        ) / d_den[-1]
        if self.max_output is not None and output > self.max_output:
            output = self.max_output
        if self.min_output is not None and output < self.min_output:
            output = self.min_output
        self.output_values.append(output)
        return output

    @property
    def discr(self) -> str:
        """Получить строковое представление функции в дискретном виде.

        Returns:
            Строку с передаточной функцией всей системы в дискретном виде.
        """
        return pretty(
            self._K_d
            * (
                reduce(add, [self._d_num[i] * z**i for i in range(len(self._d_num))])
                / reduce(add, [self._d_den[i] * z**i for i in range(len(self._d_den))])
            ),
        )

    def __mul__(self, other: Any) -> 'TransferFunction':
        """Умножить передаточную функцию.

        Args:
            other: объект, на который происходит умножение.
        """
        if isinstance(other, (float, int)):
            self.logger.debug('Передаточная функция умножается на число')
            return TransferFunction(self._K * other, self._numenator, self._denominator)
        elif isinstance(other, TransferFunction):
            self.logger.debug('Передаточная функция умножается на передаточную функцию')
            numenator: list[float] = [None] * (  # type: ignore[list-item]
                len(self._numenator) + len(other._numenator) - 1
            )
            for i in range(len(self._numenator)):
                for j in range(len(other._numenator)):
                    if numenator[i + j] is None:
                        numenator[i + j] = self._numenator[i] * other._numenator[j]
                    else:
                        numenator[i + j] += self._numenator[i] * other._numenator[j]
            if any(a is None for a in numenator):
                raise AlgorythmFailerError(
                    'Не удалось умножить передаточные функции (коэффициент числителя пустует)',
                )
            denominator: list[float] = [None] * (  # type: ignore[list-item]
                len(self._denominator) + len(other._denominator) - 1
            )
            for i in range(len(self._denominator)):
                for j in range(len(other._denominator)):
                    if denominator[i + j] is None:
                        denominator[i + j] = self._denominator[i] * other._denominator[j]
                    else:
                        denominator[i + j] += self._denominator[i] * other._denominator[j]
            if any(b is None for b in denominator):
                raise AlgorythmFailerError('Не удалось умножить передаточные функции (коэффициент знаменателя пустует)')
            return TransferFunction(self._K * other._K, numenator, denominator)
        raise WrongArgumentValueError('Передаточную функцию можно умножить только на передаточную функцию или число')

    def __truediv__(self, other: Any) -> 'TransferFunction':
        """Поделить передаточную функцию.

        Args:
            other: объект, на который происходит деление.
        """
        if isinstance(other, (float, int)):
            self.logger.debug('Передаточная функция делится на число')
            return TransferFunction(self._K / other, self._numenator, self._denominator)
        elif isinstance(other, TransferFunction):
            self.logger.debug('Передаточная функция делится на передаточную функцию')
            return self * other**-1
        raise WrongArgumentValueError('Передаточную функцию можно умножить только на передаточную функцию или число')

    def __add__(self, other: Any) -> 'TransferFunction':
        """Прибавить число к передаточной функции."""
        if isinstance(other, (float, int)):
            return TransferFunction(
                numenator=[
                    (self._K * num if num else 0) + (other * den if den else 0)
                    for num, den in zip_longest(self._numenator, self._denominator)
                ],
                denominator=self._denominator,
            )
        raise WrongArgumentValueError('К передаточной функции можно прибавить только число')

    def __pow__(self, other: Any) -> 'TransferFunction':
        """Возвести передаточную функцию в степень.

        Args:
            other: степень, в которую возводится передаточная функция.

        Returns:
            Передаточную функцию, возведённую в заданную степень.
        """
        if isinstance(other, int):
            if other >= 0:
                return reduce(mul, [self] * other)
            return reduce(
                mul,
                [TransferFunction(K=1 / self._K, numenator=self._denominator, denominator=self._numenator)]
                * abs(other),
            )
        raise WrongArgumentValueError('Можно возвести только в целую степень')

    def _update_roots(self) -> None:
        """Обновить данные о корнях передаточной функции."""
        self._zeros = []
        for value, amount in roots(
            Poly(
                reduce(
                    add,
                    [self._numenator[i] * S**i for i in range(len(self._numenator))],
                ),
                S,
            ),
        ).items():
            self._zeros.extend([-complex(value).real if isinstance(value, Add) else -value] * amount)
        self._poles = []
        for value, amount in roots(
            Poly(
                reduce(
                    add,
                    [self._denominator[i] * S**i for i in range(len(self._denominator))],
                ),
                S,
            ),
        ).items():
            self._poles.extend([-complex(value).real if isinstance(value, Add) else -value] * amount)
        self._roots = sorted(
            [
                *[TFRoot(root) for root in self.poles],
                *[TFRoot(root, is_zero=True) for root in self.zeros],
            ],
            key=lambda item: item.value.real if isinstance(item.value, complex) else item.value,
        )

    @property
    def zeros(self) -> list[float]:
        """Получить нули передаточной функции.

        Returns:
            Список значений нулей передаточной функции.
        """
        return self._zeros

    @property
    def poles(self) -> list[float]:
        """Получить полюса передаточной функции.

        Returns:
            Список значений полюсов передаточной функции.
        """
        return self._poles

    @property
    def roots(self) -> list[TFRoot]:
        """Получить корни передаточной функции.

        Returns:
            Список корней передаточной функции.
        """
        return self._roots

    def __repr__(self) -> str:
        """Получить строковое представление передаточной функции.

        Returns:
            Строку с передаточной функцией всей системы.
        """
        return pretty(
            self._K
            * (
                reduce(
                    add,
                    [self._numenator[i] * S**i for i in range(len(self._numenator))],
                )
                / reduce(
                    add,
                    [self._denominator[i] * S**i for i in range(len(self._denominator))],
                )
            ),
        )

    def reset(self) -> None:
        """Обнулить данные о текущем состоянии."""
        self.input_values = [0] * len(self._numenator)
        self.output_values = [0] * len(self._denominator)

    def get_bode_points(
        self,
        plot: bool = False,
        ax: Axes | None = None,
    ) -> tuple[list[int], list[float], list[float]]:
        """Получить координаты графика боде.

        Args:
            plot: вывести график.
            ax: использовать уже заданные оси.

        Returns:
            Начальный наклон графика, частоты и амплитуды.
        """
        zeros = self.zeros.copy()
        poles = self.poles.copy()
        initial_incline = len(
            [zeros.pop(i) for i in reversed(range(len(zeros))) if isclose(zeros[i], 0)],
        ) - len([poles.pop(i) for i in reversed(range(len(poles))) if isclose(poles[i], 0)])
        K_db = DB_PER_DECADE * log10(self._K)
        current_incline = initial_incline
        speeds: list[float] = [1]
        amplitudes: list[float] = [K_db]
        inclines: list[int] = [current_incline]
        for root in self.roots:
            if not isclose(root.value, 0):
                amplitudes.append(amplitudes[-1] + current_incline * log10(root.value / speeds[-1]) * DB_PER_DECADE)
                speeds.append(root.value)
                if root.is_zero:
                    current_incline += 1
                else:
                    current_incline -= 1
                inclines.append(current_incline)
        speeds.pop(0)
        amplitudes.pop(0)
        speeds.insert(0, speeds[0] / DECADE**ADDITIONAL_DECADES_ON_THE_EDGES)
        amplitudes.insert(0, amplitudes[0] - initial_incline * DB_PER_DECADE * ADDITIONAL_DECADES_ON_THE_EDGES)
        speeds.append(speeds[-1] * DECADE**ADDITIONAL_DECADES_ON_THE_EDGES)
        amplitudes.append(amplitudes[-1] + current_incline * DB_PER_DECADE * ADDITIONAL_DECADES_ON_THE_EDGES)
        if plot:
            if not ax:
                fig = plt.figure()
                ax = fig.add_subplot()
            ax.grid(True, which='major', linewidth=1)
            ax.set_xscale('log')
            ax.axhline(0, color='black')
            ax.axvline(1, color='black')
            ax.scatter([1], [K_db])
            ax.annotate(f'{K_db:0.2f}', (1, K_db), xytext=(0.5, K_db - 5))
            ax.set_xlabel(r'$\omega, с^{-1}$')
            ax.set_ylabel('Lm, дБ')
            ax.yaxis.set_major_locator(plticker.MultipleLocator(base=20))
            ax.xaxis.set_major_locator(plticker.LogLocator(base=10))
            ax.set_title('Логарифмическая амплитудно-частотная характеристика')
            ax.plot(speeds, amplitudes)
            for speed, amplitude in zip(speeds[1:-1], amplitudes[1:-1], strict=False):
                ax.plot([speed, speed], [0, amplitude], 'o--', linewidth=0.5)
                ax.annotate(f'{speed:0.2f}', (speed, 0), xytext=(speed, 5))
                ax.plot([1, speed], [amplitude, amplitude], 'o--', linewidth=0.5)
                ax.annotate(
                    f'{amplitude:0.2f}',
                    (1, amplitude),
                    xytext=(speed + 0.5, amplitude + 2),
                )
        return inclines, speeds, amplitudes

    def bode(self) -> None:
        """Вывести логарифмическую амплитудно-частотную."""
        w, mag, phase = signal.bode(
            signal.TransferFunction([self._K * num for num in self._numenator[::-1]], self._denominator[::-1]),
        )
        fig = plt.figure()
        try:
            mag_margin_index = list(
                filter(lambda index: phase[index - 1] >= -180 and phase[index + 1] < -180, range(1, len(phase) - 1)),
            )[-1]
        except IndexError:
            mag_margin_index = None
        try:
            phase_margin_index = list(filter(lambda index: mag[index - 1] > 0 and mag[index + 1] < 0, range(len(mag))))[
                -1
            ]
        except IndexError:
            phase_margin_index = None
        magnitude_ax = fig.add_subplot(2, 1, 1)
        magnitude_ax.grid(True, which='major')
        magnitude_ax.set_title('Логарифмическая амплитудно-частотная характеристика')
        magnitude_ax.semilogx(w, mag)
        magnitude_ax.yaxis.set_major_locator(plticker.MultipleLocator(base=20))
        magnitude_ax.xaxis.set_major_locator(plticker.LogLocator(base=10))
        if mag_margin_index:
            magnitude_ax.plot([w[mag_margin_index], w[mag_margin_index]], [0, mag[mag_margin_index]], 'o--')
            magnitude_ax.annotate(
                f'{mag[mag_margin_index]:0.2f}',
                (w[mag_margin_index], mag[mag_margin_index]),
                xytext=(w[mag_margin_index] + 0.5, mag[mag_margin_index] - 5),
            )
        magnitude_ax.set_ylabel('Lm, дБ')
        magnitude_ax.set_xlabel(r'$\omega, с^{-1}$')
        magnitude_ax.axhline(0, color='black')
        magnitude_ax.axvline(1, color='black')
        phase_ax = fig.add_subplot(2, 1, 2)
        phase_ax.grid(True, which='major')
        phase_ax.semilogx(w, phase)
        phase_ax.yaxis.set_major_locator(plticker.MultipleLocator(base=45))
        phase_ax.xaxis.set_major_locator(plticker.LogLocator(base=10))
        if phase_margin_index:
            phase_ax.plot([w[phase_margin_index], w[phase_margin_index]], [-180, phase[phase_margin_index]], 'o--')
            phase_ax.annotate(
                f'{phase[phase_margin_index]:0.2f}',
                (w[phase_margin_index], phase[phase_margin_index]),
                xytext=(w[phase_margin_index] + 0.5, phase[phase_margin_index] - 5),
            )
        phase_ax.axhline(0, color='black')
        phase_ax.axvline(1, color='black')
        phase_ax.set_xlabel(r'$\omega, с^{-1}$')
        phase_ax.set_ylabel(r'$\phi, град$')
        phase_ax.set_title('Фазо-частотная характеристика')
        plt.show()

    @property
    def hurwitz(self) -> np.ndarray[Any, np.dtype[np.floating[Any]]]:
        """Получить матрицу Гурвица передаточной функции.

        Returns:
            Матрица Гурвица, собранная из знаменателя текущей передаточной функции.
        """
        self._denominator
        hurwitz_matrix_length = len(self._denominator) - 1
        hurwitz_matrix = np.zeros([hurwitz_matrix_length, hurwitz_matrix_length])
        for i in range(hurwitz_matrix_length):
            for j in range(hurwitz_matrix_length):
                index = hurwitz_matrix_length - (2 * j + 1 - i)
                if 0 <= index < len(self._denominator):
                    hurwitz_matrix[i, j] = self._denominator[index]
        return hurwitz_matrix

    def apply_backlash(
        self,
        backlash_tf: Union['TransferFunction', float],
        sign: Literal[-1, 1] = -1,
    ) -> 'TransferFunction':
        """Применить обратную связь к заданной передаточной функции.

        Returns:
            Линейную передаточную функцию с единичной обратной связью.
        """
        return self / (self * backlash_tf * (-sign) + 1)

    def _update(self) -> None:
        """Обновить данные передаточной функции."""
        self._update_discrete_data()
        self._update_roots()


class Integrator(TransferFunction):
    """Модель интегратора."""

    def __init__(
        self,
        min_output: float | None = None,
        max_output: float | None = None,
    ) -> None:
        """Инициализировать модель интегратора."""
        super().__init__(1, [1], [0, 1], max_output=max_output, min_output=min_output)


@dataclass
class PID:
    """ПИД‑регулятор."""

    Kp: float
    Ki: float
    Kd: float
    value: float | NDArray[np.float64]
    time_source: Callable[[], float] = time.time

    def __post_init__(self) -> None:
        """Инициализировать ПИД-регулятор."""
        self.reset()

    def reset(self) -> None:
        """Сбросить внутреннее состояние регулятора."""
        self._integral = self._zero
        self._prev_measure = self._zero
        self._prev_time: float | None = None

    @property
    def _zero(self) -> NDArray[np.float64] | float:
        """Получить нулевое значение."""
        return np.zeros_like(self.value) if isinstance(self.value, np.ndarray) else 0.0

    def __call__(self, measurement: float | NDArray[np.float64]) -> float | NDArray[np.float64]:
        """Вычислить управляющее воздействие на основе текущего измерения.

        measurement — текущее значение контролируемой величины
        возвращает float — сигнал управления u(t)
        """
        now = self.time_source()
        dt = 0.0 if self._prev_time is None else now - self._prev_time

        # Интегральный вклад
        if dt > 0:
            self._integral += measurement * dt

        # Дифференциальный вклад
        derivative = (measurement - self._prev_measure) / dt if dt > 0 else self._zero

        # Сохранение для следующего шага
        self._prev_measure = measurement
        self._prev_time = now

        # Итоговый управляющий сигнал
        return self.Kp * measurement + self.Ki * self._integral + self.Kd * derivative
