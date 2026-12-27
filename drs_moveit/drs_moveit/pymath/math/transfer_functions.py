"""System dynamics."""

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import reduce
from itertools import zip_longest
from math import isclose, log10
from operator import add, mul
from typing import Literal, NamedTuple, Union

import matplotlib.pyplot as plt
import matplotlib.ticker as plticker
import numpy as np
from matplotlib.pyplot import Axes
from numpy.typing import NDArray
from scipy import signal
from sympy import Poly, fraction, pretty, roots, simplify, symbols
from sympy.core import Add

from ..exceptions import WrongArgumentValueError
from ..utils import ResponseModel
from .fundamentals import PascalTriangle

S, z = symbols('S, z')


DB_PER_DECADE = 20
DECADE = 10
ADDITIONAL_DECADES_ON_THE_EDGES = 1


class TFRoot(NamedTuple):
    """Transfer function root."""

    value: float
    is_zero: bool = False


class TransferFunction(ResponseModel):
    """Transfer function."""

    input_values: list[float]
    output_values: list[float]

    # protected attributes
    _d_num: list[float]
    _d_den: list[float]
    _K_d: float
    _zeros: list[float]
    _poles: list[float]
    _roots: list[TFRoot]

    def __init__(
        self,
        gain: float = 1,
        numerator: list[float] | None = None,
        denominator: list[float] | None = None,
        min_output: float | None = None,
        max_output: float | None = None,
    ) -> None:
        """Initialize a transfer function.

        Args:
            max_output: upper output limit.
            min_output: lower output limit.
            gain: gain.
            numerator: numerator coefficients.
            denominator: denominator coefficients.
        """
        if denominator is None:
            denominator = [1]
        if numerator is None:
            numerator = [1]
        super().__init__()
        # simplify the transfer function
        raw_n, raw_d = fraction(
            simplify(
                gain
                * (
                    reduce(
                        add,
                        [numerator[i] * S**i for i in range(len(numerator))],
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
        # save the transfer function
        k_n = next(a for a in simple_num if not isclose(a, 0.0))
        self._numerator = [a / k_n for a in simple_num]
        discrete_gain = next(b for b in simple_den if not isclose(b, 0.0))
        self._denominator = [b / discrete_gain for b in simple_den]
        self._K = k_n / discrete_gain
        self.reset()
        self._update()
        self.min_output = min_output
        self.max_output = max_output
        self.logger.debug(f'Initialized transfer function:\n{self.__repr__()}')

    @property
    def gain(self) -> float:
        """Transfer function gain."""
        return self._K

    @gain.setter
    def gain(self, value: float) -> None:
        """Set the transfer function gain."""
        self._K = value
        self._update()

    @property
    def numerator(self) -> list[float]:
        """Transfer function numerator."""
        return self._numerator

    @numerator.setter
    def numerator(self, value: list[float]) -> None:
        """Set the transfer function numerator."""
        self._numerator = value
        self._update()

    @property
    def denominator(self) -> list[float]:
        """Transfer function denominator."""
        return self._denominator

    @denominator.setter
    def denominator(self, value: list[float]) -> None:
        """Set the transfer function denominator."""
        self._denominator = value
        self._update()

    @property
    def d_den(self) -> list[float]:
        """Discrete transfer function denominator."""
        return self._d_den

    @property
    def d_num(self) -> list[float]:
        """Discrete transfer function numerator."""
        return self._d_num

    @property
    def discrete_gain(self) -> float:
        """Discrete transfer function gain."""
        return self._K_d

    def _update_discrete_data(self) -> None:
        """Update discretization parameters.

        Raises:
            WrongArgumentValueError: Numerator degree cannot exceed denominator degree.
        """
        # Validate the transfer function
        if len(self._numerator) > len(self._denominator):
            raise WrongArgumentValueError('Numerator degree cannot exceed denominator degree')
        max_num = len(self._numerator)
        coefficients = PascalTriangle.get(max_num)
        d_num = [
            reduce(
                add,
                [
                    coefficients[j][i] * self._K * self._numerator[j] * (1 if (i + j) % 2 == 0 else -1) / (self.dt**j)
                    for j in range(max_num)
                ],
            )
            for i in range(max_num)
        ]
        k_d_n = next(a for a in d_num if a != 0)
        self._d_num = [a / k_d_n for a in d_num]
        max_den = len(self._denominator)
        coefficients = PascalTriangle.get(max_den)
        d_den = [
            reduce(
                add,
                [
                    coefficients[j][i] * self._denominator[j] * (1 if (i + j) % 2 == 0 else -1) / (self.dt**j)
                    for j in range(max_den)
                ],
            )
            for i in range(max_den)
        ]
        k_d_d = next(b for b in d_den if b != 0)
        self._d_den = [b / k_d_d for b in d_den]
        self._K_d = k_d_n / k_d_d

    @property
    def discrete_data(self) -> tuple[float, list[float], list[float]]:
        """Discretize the transfer function.

        Returns:
            Tuple containing the gain, numerator coefficients and denominator coefficients.
        """
        return self._K_d, self._d_num, self._d_den

    def __call__(self, input_value: Sequence[float] | float) -> float:
        """Evaluate the transfer function with step.

        Args:
            input_value: input sample.

        Returns:
            Output sample for the current input.
        """
        discrete_gain, d_num, d_den = self.discrete_data
        self.input_values.append(input_value if isinstance(input_value, (int, float)) else input_value[0])
        self.input_values.pop(0)
        self.output_values.pop(0)
        output = (
            reduce(
                add,
                [d_num[i] * self.input_values[i] for i in range(len(d_num))],
            )
            * discrete_gain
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
        """Format the discrete transfer function.

        Returns:
            Discrete transfer function of the entire system as a string.
        """
        return pretty(
            self._K_d
            * (
                reduce(add, [self._d_num[i] * z**i for i in range(len(self._d_num))])
                / reduce(add, [self._d_den[i] * z**i for i in range(len(self._d_den))])
            ),
        )

    def __mul__(self, other: 'TransferFunction | float') -> 'TransferFunction':
        """Multiply the transfer function.

        Args:
            other: object used as the multiplier.

        Returns:
            Product of the two operands.

        Raises:
            WrongArgumentValueError: The supplied parameters violate the model constraints.
        """
        if isinstance(other, (float, int)):
            self.logger.debug('Multiplying the transfer function by a scalar')
            return TransferFunction(self._K * other, self._numerator, self._denominator)
        elif isinstance(other, TransferFunction):
            self.logger.debug('Multiplying two transfer functions')
            numerator = [float(value) for value in np.convolve(self._numerator, other._numerator)]
            denominator = [float(value) for value in np.convolve(self._denominator, other._denominator)]
            return TransferFunction(self._K * other._K, numerator, denominator)
        raise WrongArgumentValueError(
            'A transfer function can only be multiplied by another transfer function or a scalar'
        )

    def __truediv__(self, other: 'TransferFunction | float') -> 'TransferFunction':
        """Divide the transfer function.

        Args:
            other: object used as the divisor.

        Returns:
            Quotient of the transfer functions.

        Raises:
            WrongArgumentValueError: The supplied parameters violate the model constraints.
        """
        if isinstance(other, (float, int)):
            self.logger.debug('Dividing the transfer function by a scalar')
            return TransferFunction(self._K / other, self._numerator, self._denominator)
        elif isinstance(other, TransferFunction):
            self.logger.debug('Dividing two transfer functions')
            return self * other**-1
        raise WrongArgumentValueError(
            'A transfer function can only be divided by another transfer function or a scalar'
        )

    def __add__(self, other: float) -> 'TransferFunction':
        """Add a scalar to the transfer function.

        Returns:
            Sum of the operands.

        Raises:
            WrongArgumentValueError: Only a scalar can be added to a transfer function.
        """
        if isinstance(other, (float, int)):
            return TransferFunction(
                numerator=[
                    (self._K * num if num else 0) + (other * den if den else 0)
                    for num, den in zip_longest(self._numerator, self._denominator)
                ],
                denominator=self._denominator,
            )
        raise WrongArgumentValueError('Only a scalar can be added to a transfer function')

    def __pow__(self, other: int) -> 'TransferFunction':
        """Raise the transfer function to a power.

        Args:
            other: exponent, applied to the transfer function.

        Returns:
            Transfer function, raised to the given power.

        Raises:
            WrongArgumentValueError: Only integer exponents are supported.
        """
        if isinstance(other, int):
            if other >= 0:
                return reduce(mul, [self] * other)
            return reduce(
                mul,
                [TransferFunction(gain=1 / self._K, numerator=self._denominator, denominator=self._numerator)]
                * abs(other),
            )
        raise WrongArgumentValueError('Only integer exponents are supported')

    def _update_roots(self) -> None:
        """Update the transfer function roots."""
        self._zeros = []
        for value, amount in roots(
            Poly(
                reduce(
                    add,
                    [self._numerator[i] * S**i for i in range(len(self._numerator))],
                ),
                S,
            ),
        ).items():
            self._zeros.extend([-complex(value).real if isinstance(value, Add) else -float(value)] * amount)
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
            self._poles.extend([-complex(value).real if isinstance(value, Add) else -float(value)] * amount)
        self._roots = sorted(
            [
                *[TFRoot(root) for root in self.poles],
                *[TFRoot(root, is_zero=True) for root in self.zeros],
            ],
            key=lambda item: item.value.real if isinstance(item.value, complex) else item.value,
        )

    @property
    def zeros(self) -> list[float]:
        """Transfer function zeros.

        Returns:
            List of transfer function zeros.
        """
        return self._zeros

    @property
    def poles(self) -> list[float]:
        """Transfer function poles.

        Returns:
            List of transfer function poles.
        """
        return self._poles

    @property
    def roots(self) -> list[TFRoot]:
        """Transfer function roots.

        Returns:
            List of transfer function roots.
        """
        return self._roots

    def __repr__(self) -> str:
        """Format the transfer function.

        Returns:
            Transfer function of the entire system as a string.
        """
        return pretty(
            self._K
            * (
                reduce(
                    add,
                    [self._numerator[i] * S**i for i in range(len(self._numerator))],
                )
                / reduce(
                    add,
                    [self._denominator[i] * S**i for i in range(len(self._denominator))],
                )
            ),
        )

    def reset(self) -> None:
        """Reset the current state."""
        self.input_values = [0] * len(self._numerator)
        self.output_values = [0] * len(self._denominator)

    def get_bode_points(
        self,
        plot: bool = False,
        ax: Axes | None = None,
    ) -> tuple[list[int], list[float], list[float]]:
        """Compute Bode plot coordinates.

        Args:
            plot: show the plot.
            ax: use the supplied axes.

        Returns:
            Initial slope, frequencies and amplitudes.
        """
        zeros = self.zeros.copy()
        poles = self.poles.copy()
        initial_incline = len(
            [zeros.pop(i) for i in reversed(range(len(zeros))) if isclose(zeros[i], 0)],
        ) - len([poles.pop(i) for i in reversed(range(len(poles))) if isclose(poles[i], 0)])
        k_db = DB_PER_DECADE * log10(self._K)
        current_incline = initial_incline
        speeds: list[float] = [1]
        amplitudes: list[float] = [k_db]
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
            ax.scatter([1], [k_db])
            ax.annotate(f'{k_db:0.2f}', (1, k_db), xytext=(0.5, k_db - 5))
            ax.set_xlabel(r'$\omega, s^{-1}$')
            ax.set_ylabel('Lm, dB')
            ax.yaxis.set_major_locator(plticker.MultipleLocator(base=20))
            ax.xaxis.set_major_locator(plticker.LogLocator(base=10))
            ax.set_title('Bode magnitude plot')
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
        """Plot the Bode magnitude response."""
        w, mag, phase = signal.bode(
            (np.array([self._K * num for num in self._numerator[::-1]]), np.array(self._denominator[::-1])),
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
        magnitude_ax.set_title('Bode magnitude plot')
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
        magnitude_ax.set_ylabel('Lm, dB')
        magnitude_ax.set_xlabel(r'$\omega, s^{-1}$')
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
        phase_ax.set_xlabel(r'$\omega, s^{-1}$')
        phase_ax.set_ylabel(r'$\phi, deg$')
        phase_ax.set_title('Phase response')
        plt.show()

    @property
    def hurwitz(self) -> np.ndarray[tuple[int, ...], np.dtype[np.float64]]:
        """Compute the Hurwitz matrix of the transfer function.

        Returns:
            Hurwitz matrix, constructed from the transfer function denominator.
        """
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
        """Apply feedback to the transfer function.

        Returns:
            Linear transfer function with unity feedback.
        """
        return self / (self * backlash_tf * (-sign) + 1)

    def _update(self) -> None:
        """Update transfer function data."""
        self._update_discrete_data()
        self._update_roots()


class Integrator(TransferFunction):
    """Integrator model."""

    def __init__(
        self,
        min_output: float | None = None,
        max_output: float | None = None,
    ) -> None:
        """Initialize the integrator."""
        super().__init__(1, [1], [0, 1], max_output=max_output, min_output=min_output)


@dataclass
class PID:
    """PID-controller."""

    Kp: float
    Ki: float
    Kd: float
    value: float | NDArray[np.float64]
    time_source: Callable[[], float] = time.time

    def __post_init__(self) -> None:
        """Initialize the PID controller."""
        self.reset()

    def reset(self) -> None:
        """Reset the controller state."""
        self._integral = self._zero
        self._prev_measure = self._zero
        self._prev_time: float | None = None

    @property
    def _zero(self) -> NDArray[np.float64] | float:
        """Zero value."""
        return np.zeros_like(self.value) if isinstance(self.value, np.ndarray) else 0.0

    def __call__(self, measurement: float | NDArray[np.float64]) -> float | NDArray[np.float64]:
        """Compute the control signal from the current measurement.

        measurement — current measured value
        returns float — control signal u(t)

        Returns:
            Output sample for the current input.
        """
        now = self.time_source()
        dt = 0.0 if self._prev_time is None else now - self._prev_time

        # Integral term
        if dt > 0:
            self._integral += measurement * dt

        # Derivative term
        derivative = (measurement - self._prev_measure) / dt if dt > 0 else self._zero

        # Save for the next step
        self._prev_measure = measurement
        self._prev_time = now

        # Resulting control signal
        return self.Kp * measurement + self.Ki * self._integral + self.Kd * derivative
