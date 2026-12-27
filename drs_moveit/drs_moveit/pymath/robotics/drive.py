"""Drive simulation."""

import csv
import pathlib
from collections.abc import Callable, Iterable, Sequence
from functools import reduce
from math import log10, sin
from typing import TYPE_CHECKING, Literal, Optional

import numpy as np
from matplotlib import pyplot as plt

from ..algorithms import Functional, GradientDescent
from ..exceptions import WrongArgumentValueError
from ..math import Integrator, TransferFunction
from ..math.geometry.plane import Line, Point, Rectangle
from ..math.transfer_functions import DB_PER_DECADE
from ..urdf.joints import Joint
from ..utils import ResponseModel
from .exceptions import MotorNotFoundError
from .motor import KUBOMotor, Motor

if TYPE_CHECKING:
    from matplotlib.pyplot import Axes

    from .manipulator.links import Link


class Drive(ResponseModel):
    """Drive model."""

    _POSSIBLE_MEASURES = Literal['output', 'error', 'torque']
    _MEASURE: _POSSIBLE_MEASURES = 'output'
    LINEAR = False

    def __init__(
        self,
        name: str,
        type: Literal['fixed', 'prismatic', 'revolute', 'continuous', 'floating', 'planar'] = 'revolute',
        bounds: tuple[float, float] = (0, 0),
        parent: Optional['Link'] = None,
        child: Optional['Link'] = None,
        motor: Motor | None = None,
        serial: TransferFunction | None = None,
        parallel: TransferFunction | None = None,
        depends_on: tuple['Drive', float] | None = None,
    ) -> None:
        """Initialize the drive model.

        Args:
            bounds: allowed bounds.
            child: child link.
            depends_on: joint dependency and scaling factor.
            name: component name.
            parallel: parallel compensation.
            parent: parent link.
            serial: series compensation.
            type: joint type.
            motor: motor model.
        """
        super().__init__()
        self.name = name
        self.serial = serial or TransferFunction(1)
        self.parallel = parallel or TransferFunction(1)
        if motor:
            self.motor = motor
        else:
            self._motor: Motor | None = None
            self._motor_linear: TransferFunction | None = None
            self._linear: TransferFunction | None = None
        self.output: list[float] = [0]
        self.backlash_acceleration: float = 0
        self.position_integrator = Integrator()
        self.speed_integrator = Integrator()
        self.type = type
        self.bounds = bounds
        self.parent = parent
        self.child = child
        self.depends_on = depends_on

    @property
    def measure(self) -> _POSSIBLE_MEASURES:
        """Measured quantity."""
        return self._MEASURE

    @measure.setter
    def measure(self, value: _POSSIBLE_MEASURES) -> None:
        """Set the measured quantity."""
        self._MEASURE = value
        if value == 'torque':
            self.motor.measure = 'torque'
        else:
            self.motor.measure = 'acceleration'

    @property
    def is_rotational(self) -> bool:
        """Whether the motor is rotary."""
        return self.type == 'revolute'

    @property
    def urdf(self) -> Joint:
        """URDF representation of the motor.

        Raises:
            WrongArgumentValueError: Parent and child links are missing.
        """
        if not self.parent or not self.child:
            raise WrongArgumentValueError('Parent and child links are missing')
        if not self._motor:
            return Joint(
                self.name,
                parent=self.parent.name,
                child=self.child.name,
                bounds=self.bounds,
                type=self.type,
                origin=self.parent.origin,
                depends_on=(self.depends_on[0].urdf, self.depends_on[1]) if self.depends_on else None,
            )
        return Joint(
            self.name,
            parent=self.parent.name,
            child=self.child.name,
            bounds=self.bounds,
            max_speed=self.motor.w_a / self.motor.gearbox.i,
            max_load=self.motor.M_a * self.motor.gearbox.i,
            type=self.type,
            origin=self.parent.origin,
            depends_on=(self.depends_on[0].urdf, self.depends_on[1]) if self.depends_on else None,
        )

    @property
    def motor(self) -> 'Motor':
        """Motor of this drive.

        Raises:
            WrongArgumentValueError: No motor assigned.
        """
        if not self._motor:
            raise WrongArgumentValueError('No motor assigned')
        return self._motor

    @motor.setter
    def motor(self, value: Motor) -> None:
        self._motor = value
        self._motor_linear = value.linear_transfer_function
        self._linear = value.linear_transfer_function
        self._linear = self._linear.apply_backlash(self.parallel)
        if self.serial:
            self._linear *= self.serial
        self._linear *= Integrator() ** 2

    @property
    def motor_linear(self) -> TransferFunction:
        """Linear motor transfer function.

        Raises:
            WrongArgumentValueError: No motor assigned.
        """
        if not self._motor_linear:
            raise WrongArgumentValueError('No motor assigned')
        return self._motor_linear

    @property
    def linear(self) -> TransferFunction:
        """Linear drive transfer function.

        Raises:
            WrongArgumentValueError: No motor assigned.
        """
        if not self._linear:
            raise WrongArgumentValueError('No motor assigned')
        return self._linear

    def __call__(self, input_value: float | Sequence[float]) -> float:
        """Set the target drive position.

        Args:
            input_value: target drive position (or target drive position and acceleration).

        Returns:
            Final drive position

        Raises:
            ValueError: Invalid input for torque calculation.
        """
        if self._MEASURE == 'torque':
            if isinstance(input_value, (int, float)):
                raise ValueError('Invalid input for torque calculation')
            self.backlash_acceleration, backlash_speed, backlash_position = input_value[1:]
        else:
            backlash_position = self.output[0]
        q = input_value if isinstance(input_value, (int, float)) else input_value[0]
        q -= backlash_position
        error = q
        if self.serial:
            q = self.serial(q)
        if self.parallel:
            q -= self.parallel(self.backlash_acceleration)
        if self._MEASURE == 'torque':
            return self.motor([q, backlash_speed * self.motor._gearbox.i])
        self.backlash_acceleration = self.motor_linear(q) if self.LINEAR else self.motor(q)
        self.output = [self.position_integrator(self.speed_integrator(self.backlash_acceleration))]
        return self.output[0] if self._MEASURE == 'output' else error

    def reset(self) -> None:
        """Reset motor state."""
        self.output = [0]
        self.backlash_acceleration = 0
        if self.serial:
            self.serial.reset()
        if self.parallel:
            self.parallel.reset()
        self.speed_integrator.reset()
        self.position_integrator.reset()
        self.motor = self.motor
        self.motor.reset()

    def __repr__(self) -> str:
        """Format the drive.

        Returns:
            Description of the motor and gearbox.
        """
        repr = 'Drive'
        if self._motor:
            repr += f' with motor {self.motor.name} and gear ratio {self.motor.gearbox.i:0.2f}'
        return repr

    def select_motor_from_points(
        self,
        powers: Iterable[float],
        speeds: Sequence[float],
        accelerations: Sequence[float],
        loads: Sequence[float],
        l_sm: float = 1,
        l_mm: float = 2.8,
        min_power: float | None = None,
        min_ratio: float = 1.2,
    ) -> tuple[float, float]:
        """Select a motor for the required power range.

        Args:
            accelerations: acceleration samples.
            loads: load samples.
            min_power: minimum rated power.
            min_ratio: minimum gear ratio.
            speeds: speed samples.
            powers: power samples.
            l_sm: maximum motor speed factor.
            l_mm: maximum motor torque factor.

        Returns:
            Lower and upper gear ratio bounds for the selected motor.

        Raises:
            MotorNotFoundError: No motor matches the specified power samples.
        """
        from .logger import logger

        if min_power is None:
            samples = tuple(powers)
            peak_power = max(max(samples), -0.333 * min(samples))
            required_power = 0.641 * peak_power
        else:
            required_power = min_power
        logger.info(f'Required power {required_power} W')
        with pathlib.Path(KUBOMotor.FILEPATH).open('r') as file:
            data = csv.reader(file)
            next(data)
            for name, p_n, *other_items in data:
                if float(p_n) < required_power:
                    continue
                m_n, m_s, n_n, i_n, u_n, k_m, k_w, k_p, r_a, l_a, efficiency, inertia = map(float, other_items)
                motor = KUBOMotor(
                    name, float(p_n), m_n, m_s, n_n, i_n, u_n, k_m, k_w, k_p, r_a, l_a, efficiency, inertia, l_sm, l_mm
                )
                logger.info(f'Checking: {motor}')
                i1, i2 = motor.get_optimal_gear_ratio_bounds(
                    speeds,
                    accelerations,
                    loads,
                )
                logger.info(f'Found range from {i1} to {i2}')
                if (i1 == 0 and i2 != 0) or (i1 != 0 and i2 / i1 >= min_ratio):
                    self.motor = motor
                    return i1, i2
        raise MotorNotFoundError('No motor matches the specified power samples')

    def get_equivalent_sin(
        self,
        max_speed: float,
        max_acceleration: float,
    ) -> tuple[Callable[[float], float], float, float]:
        """Compute an equivalent sinusoid.

        Args:
            max_speed: maximum speed.
            max_acceleration: maximum acceleration.

        Returns:
            Function, mapping time to the equivalent sinusoid value.
        """
        amplitude = abs(max_speed) ** 2 / abs(max_acceleration)
        wr = abs(max_acceleration) / abs(max_speed)

        def equivalent_sin(current_time: float) -> float:
            """Equivalent sinusoid.

            Args:
                current_time: current time.

            Returns:
                Equivalent sinusoid value at the specified time.
            """
            return amplitude * sin(wr * current_time)

        return equivalent_sin, amplitude, wr

    def apply_parallel_correction(
        self,
        max_speed: float,
        max_acceleration: float,
        dynamic_error: float,
        middle_incline: int = -2,
        middle_height_db: float = 12,
        additional_db: float = 5,
        plot: bool = False,
    ) -> None:
        """Apply frequency-domain parallel compensation.

        Args:
            additional_db: extra gain margin in decibels.
            max_speed: maximum travel speed.
            max_acceleration: maximum travel acceleration.
            dynamic_error: dynamic drive error.
            middle_incline: mean slope of the desired segment.
            middle_height_db: midpoint height of the transition to -1 slope.
            plot: plot the results.

        Raises:
            WrongArgumentValueError: The supplied parameters violate the model constraints.
        """
        ax: Axes | None = None
        if plot:
            fig = plt.figure()
            ax = fig.add_subplot()

        _, amplitude, wr = self.get_equivalent_sin(max_speed, max_acceleration)

        original_tf = self.motor.linear_transfer_function * Integrator() ** 2
        self.logger.info(f'Original transfer function:\n{original_tf}')
        original_inclines, _original_speeds, _original_amplitudes = original_tf.get_bode_points(plot=plot, ax=ax)
        magnitude_db = 20 * log10(amplitude / dynamic_error) + additional_db
        k_desired_db = magnitude_db + log10(wr) * DB_PER_DECADE
        k_desired = 10 ** (k_desired_db / DB_PER_DECADE)
        raised_tf = TransferFunction(
            k_desired,
            original_tf.numerator,
            original_tf.denominator,
        )
        self.logger.info(f'Transfer function, adjusted for the accuracy requirements:\n{raised_tf}')
        _raised_inclines, raised_speeds, raised_amplitudes = raised_tf.get_bode_points(plot=plot, ax=ax)
        if ax:
            ax.plot([wr, wr], [0, magnitude_db], 'o--')
            ax.annotate(
                f'{magnitude_db:0.2f}',
                (wr, magnitude_db),
                xytext=(wr - 0.5, magnitude_db + 2),
            )
            ax.annotate(f'{wr:0.2f}', (wr, 0), xytext=(wr, 5))
        if middle_height_db < 10:
            raise WrongArgumentValueError(
                f'Potential instability. Log magnitude before -1 slope is only {middle_height_db} dB',
            )
        w_middle_before = 10 ** (log10(wr) + (middle_height_db - magnitude_db) / (DB_PER_DECADE * middle_incline))
        middle_asymptote = Line(-1 * DB_PER_DECADE, middle_height_db - (-1 * DB_PER_DECADE * log10(w_middle_before)))
        cross_point = None
        incline = None
        asymptote_number = None
        for i in range(1, len(raised_speeds)):
            current_asymptote = Line.from_points(
                Point(log10(raised_speeds[i - 1]), raised_amplitudes[i - 1]),
                Point(log10(raised_speeds[i]), raised_amplitudes[i]),
            )
            current_incline = original_inclines[i - 1]
            try:
                current_cross_point = current_asymptote * middle_asymptote
            except WrongArgumentValueError:
                continue
            if log10(raised_speeds[i]) > current_cross_point.x > log10(raised_speeds[i - 1]):
                cross_point = current_cross_point
                incline = current_incline
                asymptote_number = i
                break
        if cross_point is None or incline is None or asymptote_number is None:
            raise WrongArgumentValueError(
                'Could not match the desired and fixed high-frequency segments',
            )
        if cross_point.y > -10:
            self.logger.info(
                f'Potential instability. Log magnitude after -1 slope exceeds -10 dB ({cross_point.y} dB)',
            )
        new_incline = incline - (-1)
        _, desired_tf = reduce(
            lambda a, b: (b[0], a[1] * TransferFunction(denominator=[1, 1 / b[1]]) ** (a[0] - b[0])),
            zip(original_inclines[asymptote_number:], raised_speeds[asymptote_number:], strict=False),
            (
                incline,
                Integrator() ** -original_inclines[0]
                * TransferFunction(k_desired)
                * TransferFunction(
                    numerator=[1, 1 / w_middle_before],
                    denominator=[1, 1 / wr],
                )
                ** (original_inclines[0] - middle_incline)
                * TransferFunction(
                    denominator=[1, 1 / 10**cross_point.x],
                )
                ** -new_incline,
            ),
        )
        self.logger.info(f'Desired transfer function:\n{desired_tf}')
        _desired_inclines, _desired_speeds, _desired_amplitudes = desired_tf.get_bode_points(plot=plot, ax=ax)
        k_series = desired_tf.gain / original_tf.gain
        parallel_correction = (
            TransferFunction(
                gain=10 ** (-(magnitude_db - middle_incline * DB_PER_DECADE * log10(wr)) / (DB_PER_DECADE * k_series))
            )
            * TransferFunction(numerator=[0, 1]) ** (-middle_incline)
            * TransferFunction(
                denominator=[1, 1 / w_middle_before],
            )
            ** ((-1) - middle_incline)
        )
        self.logger.info(f'Parallel compensation:\n{parallel_correction}')
        _parallel_inclines, _parallel_speeds, _parallel_amplitudes = parallel_correction.get_bode_points(
            plot=plot, ax=ax
        )
        self.parallel = parallel_correction * Integrator() ** 2

        inner_contour = self.motor.linear_transfer_function * parallel_correction
        self.logger.info(f'Inner loop:\n{inner_contour}')
        hurwitz = inner_contour.hurwitz
        self.logger.info(f'Hurwitz matrix:\n{hurwitz}')
        for i in range(1, hurwitz.shape[0] + 1):
            minor = hurwitz[:i, :i]
            self.logger.info(f'Hurwitz matrix minor:\n{minor}')
            determinant = np.linalg.det(minor)
            self.logger.info(f'Determinant: {determinant:.2e}')
            if determinant < 0:
                raise WrongArgumentValueError('Inner loop is unstable')
        self.serial = TransferFunction(gain=k_series)
        self.reset()
        if plot:
            self.linear.bode()
            plt.show()

    def apply_serial_correction(
        self,
        tf_type: TransferFunction | None = None,
        custom_signal: Callable[[float], float] | None = None,
        overshoot: float = 0.05,
        undershoot: float = 0.05,
        rise_time: float = 1,
        max_time: float = 10,
        final_value: float = 1,
        plot: bool = False,
        skip_optimizing: bool = False,
    ) -> None:
        """Apply parametric series compensation.

        Args:
            custom_signal: optional reference signal.
            tf_type: transfer function type, in use.
            overshoot: fractional overshoot.
            undershoot: fractional undershoot relative to the final value.
            rise_time: time to enter the tolerance band.
            max_time: maximum simulation time.
            final_value: final value.
            plot: plot the results.
            skip_optimizing: skip optimization.
        """
        self._MEASURE = 'error' if custom_signal else 'output'
        self.reset()
        if not tf_type:
            tf_type = TransferFunction(self.serial.gain if self.serial else 1, [1, 1.01], [1, 1.02])

        self.serial = tf_type

        variables = [tf_type.gain, *tf_type.numerator[1:], *tf_type.denominator[1:]]
        variables_amount = len(variables)

        obstacles = (
            [
                Rectangle((rise_time, -final_value), max_time - rise_time, final_value * (2 - undershoot)),
                Rectangle((0, (1 + overshoot) * final_value), max_time, final_value * 5),
            ]
            if not custom_signal
            else [
                Rectangle((rise_time, -5), max_time - rise_time, 5 - undershoot),
                Rectangle((rise_time, overshoot), max_time - rise_time, 5 - overshoot),
            ]
        )

        ax = None
        self.reset()
        if plot:
            figure = plt.figure()
            ax = figure.add_subplot()
            ax.grid(True)
            if not custom_signal:
                self.step(ax=ax, max_time=max_time, final_value=final_value)
                ax.set_ylim(0, final_value * 2)
            else:
                self.custom_signal(custom_signal, max_time=max_time, ax=ax)
                ax.set_ylim(-1, 1)
            for obstacle in obstacles:
                obstacle.plot(axes=ax)
            ax.set_xlim(0, max_time)
            plt.pause(0.0001)

        class J(Functional[list[float]]):
            """Objective function for series compensation."""

            def __init__(self, drive: 'Drive') -> None:
                """Initialize the objective function.

                Args:
                    drive: motor model.
                """
                self.drive = drive

            def __call__(self, input: list[float]) -> float:
                """Evaluate the objective function at the given parameters.

                Args:
                    input: input variables, for evaluating the objective function.

                Returns:
                    Numerical value, corresponding to the supplied variables.

                Raises:
                    WrongArgumentValueError: Transfer function is undefined.
                """
                if not tf_type:
                    raise WrongArgumentValueError('Transfer function is undefined')
                self.drive.reset()
                k = input[0]
                num = [1, *input[1 : len(tf_type.numerator)]]
                den = [1, *input[len(tf_type.numerator) :]]
                current_tf = TransferFunction(k, num, den)
                self.drive.serial = current_tf
                if ax:
                    for line in ax.lines:
                        line.remove()
                    for text in ax.texts:
                        text.remove()
                if not custom_signal:
                    times, output, _settling_time = self.drive.step(ax=ax, max_time=max_time, final_value=final_value)
                else:
                    times, output = self.drive.custom_signal(custom_signal, ax=ax, max_time=max_time)
                plt.pause(0.0001)
                return sum(
                    [
                        sum(
                            [
                                obstacle.get_deep(float(current_time), float(current_output))
                                for current_time, current_output in zip(times, output, strict=False)
                            ],
                        )
                        for obstacle in obstacles
                    ],
                )

        if not skip_optimizing:
            result_coords = GradientDescent(
                J(self),
                bounds=[(0.001, None)] * variables_amount,
            ).start(1e-4, variables)

            tf_type.gain = result_coords[0]
            tf_type.numerator = [1, *result_coords[1 : len(tf_type.numerator)]]
            tf_type.denominator = [1, *result_coords[len(tf_type.numerator) :]]
            self.serial = tf_type
            self.logger.info(f'Series compensation:\n{tf_type}')

        self.reset()
        if plot:
            figure = plt.figure()
            ax = figure.add_subplot()
            if not custom_signal:
                self.step(ax=ax, max_time=max_time, final_value=final_value)
                ax.set_ylim(0, final_value * 2)
            else:
                self.custom_signal(custom_signal, max_time=max_time, ax=ax)
                ax.set_ylim(-1, 1)
            for obstacle in obstacles:
                obstacle.plot(axes=ax)
            ax.set_xlim(0, max_time)
            plt.show()
