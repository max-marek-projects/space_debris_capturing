"""Brushless DC motor simulation."""

import csv
import pathlib
from collections.abc import Iterable, Sequence
from math import inf, pi, sqrt
from typing import Literal

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.pyplot import Axes

from ..config import RADPS_IN_RPM
from ..math import Integrator, TransferFunction, saturation
from ..utils import ResponseModel
from .gearbox import GearBox


class Motor(ResponseModel):
    """Base motor model."""

    measure: Literal['torque', 'acceleration'] = 'acceleration'

    class Defaults:
        """Default values."""

        T_EM = 0.05  # electromechanical time constant
        EFFICIENCY = 0.8  # Gearbox efficiency

    def __init__(
        self,
        name: str,
        u_n: float,
        i_n: float,
        r_a: float,
        l_a: float,
        k_m: float,
        k_w: float,
        inertia: float,
        l_sm: float,
        l_mm: float,
    ) -> None:
        """Initialize a motor.

        Args:
            name: motor name.
            u_n: rated motor voltage, V.
            l_sm: maximum motor speed factor.
            r_a: motor winding resistance, ohm.
            l_a: motor inductance, H.
            k_m: motor torque constant, N m/A.
            k_w: motor speed constant, rad/s.
            i_n: rated motor current, A.
            l_mm: maximum rated current multiplier.
            inertia: rotor inertia, kg*m^2.
        """
        # Store known values
        super().__init__()
        self.name = name
        self.u_n = u_n
        self.U_max = l_sm * u_n
        self.U_min = -l_sm * u_n
        self.r_a = r_a
        self.l_a = l_a
        self.k_m = k_m
        self.k_w = k_w
        self.i_n = i_n
        self.I_max = l_mm * i_n
        self.I_min = -l_mm * i_n
        self.inertia = inertia

        # Compute remaining parameters
        self.m_n = i_n * k_m
        self.w_i = u_n / k_w
        self.w_n = self.w_i - self.i_n * self.r_a / self.k_w
        self.p_n = self.m_n * self.w_n
        self.efficiency = self.k_m / self.k_w
        self.m_s = u_n * k_m / r_a

        # Compute allowable values
        self.M_a = self.m_n * l_mm
        self.w_a = self.U_max / self.k_w + self.r_a * self.M_a / (self.k_w * self.k_w)

        # Initialize simulation variables
        self.LR_TransferFunction = TransferFunction(1, [1], [r_a, l_a])
        self.integrator = Integrator()
        self.output: list[float] = [0]
        self._gearbox = GearBox(i=1, inertia=0, efficiency=0.8, backlash=0)
        self.J_sum = inertia
        self._J_load: float = 0

        self.l_sm = l_sm
        self.l_mm = l_mm

        # Time constants
        self.T_em = self.inertia * self.r_a / (self.k_m * self.k_w)
        self.T_e = self.l_a / self.r_a

    def __call__(self, input_value: float | Sequence[float]) -> float:
        """Set the motor control voltage.

        Args:
            input_value: control voltage and speed feedback.

        Returns:
            Motor response to the supplied control signal.

        Raises:
            ValueError: Received a single value, but speed feedback is also required.
        """
        if self.measure == 'torque':
            if isinstance(input_value, (int, float)):
                raise ValueError('Received a single value, but speed feedback is also required')
            control_voltage, backlash_speed = input_value
        else:
            control_voltage = input_value if isinstance(input_value, (int, float)) else input_value[0]
            backlash_speed = self.integrator(self.output)
        i_theor = self.LR_TransferFunction(
            saturation(control_voltage, self.U_min, self.U_max) - self.k_w * backlash_speed,
        )
        control_torque = saturation(i_theor, self.I_min, self.I_max) * self.k_m
        if self.measure == 'torque':
            return control_torque * self._gearbox.i
        self.output = [control_torque / self.J_sum]
        return self.output[0] / self._gearbox.i

    def reset(self) -> None:
        """Reset the motor state."""
        self.LR_TransferFunction.reset()
        self.integrator.reset()
        self.output = [0]
        self.gearbox.integrators.reset()

    @property
    def gearbox(self) -> GearBox:
        """Gearbox.

        Returns:
            Current gearbox model GearBox.
        """
        return self._gearbox

    @gearbox.setter
    def gearbox(self, value: GearBox) -> None:
        """Set the gearbox.

        Args:
            value: object GearBox with the specified gearbox parameters.
        """
        self._gearbox = value
        self.J_sum = (
            self.inertia + self._gearbox.inertia + self._J_load / (self._gearbox.i**2 * self._gearbox.efficiency)
        )

    @property
    def load(self) -> float:
        """Load inertia.

        Returns:
            Current gearbox inertia.
        """
        return self._J_load

    @load.setter
    def load(self, value: float) -> None:
        """Set the load inertia.

        Args:
            value: load inertia.
        """
        self._J_load = value
        self.J_sum = (
            self.inertia + self.gearbox.inertia + self._J_load / (self._gearbox.i**2 * self._gearbox.efficiency)
        )

    def __repr__(self) -> str:
        """Format the motor parameters.

        Returns:
            Motor name and key parameters.
        """
        return f'Motor {self.name} at {self.p_n:,.2f} W, {self.m_n:,.2f} N m, {self.w_n:,.2f} rad/s'

    def get_max_values(self, load: float, acceleration: float, speed: float) -> tuple[float, float, float]:
        """Compute motor limits for the specified operating conditions.

        Args:
            load: drive load.
            acceleration: drive acceleration.
            speed: drive speed.

        Returns:
            Tuple containing maximum torque, maximum voltage
            and maximum speed.
        """
        max_torque = load / (self.gearbox.i * self.Defaults.EFFICIENCY) + self.inertia * self.gearbox.i * acceleration
        max_speed = speed * self.gearbox.i
        max_voltage = self.r_a / self.k_m * max_torque + self.k_w * max_speed
        return abs(max_torque), abs(max_voltage), abs(max_speed)

    def get_optimal_gear_ratios(
        self,
        i1: float,
        i2: float,
        torques: Iterable[float],
        accelerations: Iterable[float],
        speeds: Iterable[float],
        steps_amount: int = 100,
        plot: bool = False,
    ) -> dict[Literal['torque', 'voltage', 'speed'], float]:
        """Plot all joint profiles.

        Returns:
            Optimal gear ratios by operating constraint.
        """
        original_i = self.gearbox.i
        di = (i2 - i1) / steps_amount
        max_torques, max_voltages, max_speeds = [], [], []
        i = [i1 + di * step for step in range(steps_amount + 1)]
        for i_item in i:
            self.gearbox.i = i_item
            max_torque, max_voltage, max_speed = 0.0, 0.0, 0.0
            for torque, acceleration, speed in zip(torques, accelerations, speeds, strict=False):
                current_max_torque, current_max_voltage, current_max_speed = self.get_max_values(
                    torque,
                    acceleration,
                    speed,
                )
                if current_max_torque > max_torque:
                    max_torque = current_max_torque
                if current_max_voltage > max_voltage:
                    max_voltage = current_max_voltage
                if current_max_speed > max_speed:
                    max_speed = current_max_speed
            max_torques.append(max_torque)
            max_speeds.append(max_speed)
            max_voltages.append(max_voltage)
        self.gearbox.i = original_i
        if plot:
            fig, torque_ax = plt.subplots()
            fig.subplots_adjust(right=0.75)
            voltage_ax = torque_ax.twinx()
            speed_ax = torque_ax.twinx()

            torque_plot, *_ = torque_ax.plot(i, np.array(max_torques) / self.m_n, color='r', label='$M_{max}$, N m')
            torque_ax.axhline(y=self.l_mm, color='r', linestyle='--')
            torque_ax.set_ylabel('Allowable motor shaft torque $M_{max}$, N m')
            voltage_plot, *_ = voltage_ax.plot(i, np.array(max_voltages) / self.u_n, color='b', label='$U_{max}$, V')
            voltage_ax.axhline(y=self.l_sm, color='b', linestyle='--')
            voltage_ax.set_ylabel('Allowable supply voltage $U_{max}$, V')
            speed_plot, *_ = speed_ax.plot(
                i, np.array(max_speeds) / self.w_n, color='g', label=r'$\omega_{max}$, rad/s'
            )
            speed_ax.axhline(y=self.w_a / self.w_n, color='g', linestyle='--')
            speed_ax.set_ylabel(r'Allowable motor shaft speed $\omega_{max}$, rad/s')
            speed_ax.spines.right.set_position(('axes', 1.2))
            torque_ax.set_title('Drive operating limits')
            torque_ax.grid(True)

            torque_ax.legend(handles=[torque_plot, voltage_plot, speed_plot])
            plt.show()
        return {
            'torque': i[min(range(len(i)), key=max_torques.__getitem__)],
            'voltage': i[min(range(len(i)), key=max_voltages.__getitem__)],
            'speed': i[min(range(len(i)), key=max_speeds.__getitem__)],
        }

    def get_optimal_gear_ratio_bounds(
        self,
        speeds: Sequence[float],
        accelerations: Sequence[float],
        loads: Sequence[float],
    ) -> tuple[float, float]:
        """Optimize the gear ratio for a given criterion.

        Args:
            speeds: operating point speeds.
            accelerations: operating point accelerations.
            loads: motor loads at operating points.

        Returns:
            Lower and upper limits of the feasible gear ratio range.
        """
        try:
            from .logger import logger

            i1 = 0.0
            i2 = inf
            for speed, acceleration, load in zip(speeds, accelerations, loads, strict=False):
                # Compute torque limits at this point
                i1m_j, i2m_j = self.gear_ratio_torque_bounds(load, acceleration)
                if i1m_j > i1:
                    i1 = i1m_j
                    logger.debug(f'Updated min value: {i1:0.5f} (torque)')
                if i2m_j < i2:
                    i2 = i2m_j
                    logger.debug(f'Updated max value: {i2:0.5f} (torque)')
                # Compute supply voltage limits at this point
                i1u_j, i2u_j = self.gear_ratio_voltage_bounds(
                    speed + acceleration * self.Defaults.T_EM,
                    load,
                )
                if i1u_j > i1:
                    i1 = i1u_j
                    logger.debug(f'Updated min value: {i1:0.5f} (voltage)')
                if i2u_j < i2:
                    i2 = i2u_j
                    logger.debug(f'Updated max value: {i2:0.5f} (voltage)')
                # Compute the limit from the maximum allowable motor shaft speed
                i2w_j = self.gear_ratio_speed_bounds(speed)
                if i2w_j < i2:
                    i2 = i2w_j
                    logger.debug(f'Updated max value: {i2} (speed)')
        except ValueError:
            return 0, 0
        return i1, i2

    def gear_ratio_voltage_bounds(self, w_e: float, load: float) -> tuple[float, float]:
        """Get the range of allowable gear ratios.

        Args:
            w_e: equivalent speed at the given point.
            load: load at the given point.

        Returns:
            Minimum and maximum allowable gear ratios.

        Raises:
            ValueError: The supplied geometry or dimensions are invalid.
        """
        from .logger import logger

        width_square = 1 - (4 * w_e * self.r_a * load) / (self.Defaults.EFFICIENCY * self.k_m * self.k_w * self.w_i**2)
        try:
            width = sqrt(width_square)
        except ValueError:
            logger.warning(f'Cannot take the square root of {width_square}')
            raise
        with np.errstate(divide='ignore'):
            middle = self.w_i / (2 * w_e)
        if np.isnan(middle) or np.isinf(middle):
            return 0, inf
        return abs(middle * (1 - width)), abs(middle * (1 + width))

    def gear_ratio_torque_bounds(self, load: float, acceleration: float) -> tuple[float, float]:
        """Get the range of allowable gear ratios.

        Args:
            load: load at the given point.
            acceleration: acceleration at the given point.

        Returns:
            Minimum and maximum allowable gear ratios.

        Raises:
            ValueError: The supplied geometry or dimensions are invalid.
        """
        from .logger import logger

        width_square = 1 - (4 * self.inertia * acceleration * load) / (self.Defaults.EFFICIENCY * self.M_a**2)
        try:
            width = sqrt(width_square)
        except ValueError:
            logger.warning(f'Cannot take the square root of {width_square}')
            raise
        with np.errstate(divide='ignore'):
            middle = self.M_a / (2 * self.inertia * acceleration)
        if np.isnan(middle) or np.isinf(middle):
            return 0, inf
        return abs(middle * (1 - width)), abs(middle * (1 + width))

    def gear_ratio_speed_bounds(
        self,
        speed: float,
    ) -> float:
        """Get the upper bound imposed by motor speed.

        Args:
            speed: speed at the given point.

        Returns:
            Maximum allowable gear ratio.
        """
        with np.errstate(divide='ignore'):
            return self.w_a / abs(speed)

    @property
    def linear_transfer_function(self) -> TransferFunction:
        """Linear motor acceleration transfer function.

        Returns:
            Motor transfer function without nonlinearities.
        """
        t_m = self.J_sum * self.r_a / (self.k_m * self.k_w)
        return TransferFunction(
            gain=1 / (self.k_w * self.gearbox.i),
            numerator=[0, 1],
            denominator=[1, t_m, self.T_e * t_m],
        )

    def get_bode_points(
        self,
        plot: bool = False,
        ax: Axes | None = None,
    ) -> tuple[list[int], list[float], list[float]]:
        """Get Bode magnitude plot points.

        Returns:
            Initial slope, frequencies and magnitudes.
        """
        tf = self.linear_transfer_function * Integrator() ** 2
        return tf.get_bode_points(plot, ax)

    @property
    def file_line(self) -> str:
        """Format the data as a file row."""
        return f'{self.name},{self.u_n},{self.i_n},{self.r_a},{self.l_a},{self.k_m},{self.k_w},{self.inertia}'


class KUBOMotor(Motor):
    """Motor model."""

    FILEPATH = './data/drives.csv'

    def __init__(
        self,
        name: str,
        p_n: float,
        m_n: float,
        m_s: float,
        n_n: float,
        i_n: float,
        u_n: float,
        k_m: float,
        k_w: float,
        k_p: float,
        r_a: float,
        l_a: float,
        efficiency: float,
        inertia: float,
        l_sm: float = 1,
        l_mm: float = 2.8,
    ) -> None:
        """Initialize a brushless DC motor from KUBO.

        Args:
            name: motor name.
            p_n: rated motor power, W.
            m_n: rated motor torque, N m.
            m_s: starting torque, N m.
            n_n: rated motor speed, rev/min.
            i_n: rated motor current, A.
            u_n: rated motor voltage, V.
            k_m: motor torque constant, N m/A.
            k_w: motor speed constant, V/(krpm).
            k_p: motor constant, N m/(W)^(1/2).
            r_a: phase-to-phase resistance, ohm.
            l_a: phase-to-phase inductance, mH.
            efficiency: rated efficiency, %.
            inertia: motor inertia, g*cm^2.
            l_sm: maximum motor speed factor.
            l_mm: maximum motor torque factor.
        """
        super().__init__(
            name,
            u_n,
            i_n,
            r_a,
            l_a / 10**3,
            k_m,
            k_w * 3 / (100 * pi),
            inertia / 10**4,
            l_sm,
            l_mm,
        )
        for name, attribute, value, unit in [
            ('power', 'p_n', p_n, 'W'),
            ('rated torque', 'm_n', m_n, 'N m'),
            ('rated speed', 'w_n', n_n * RADPS_IN_RPM, 'rad/s'),
            ('Efficiency', 'efficiency', efficiency / 100, '-'),
            ('starting torque', 'm_s', m_s, 'N m'),
        ]:
            self.logger.debug(
                f'Replacing computed value: {name} ({unit}) {getattr(self, attribute):,.2f} -> {value:,.2f}',
            )
            setattr(self, attribute, value)
        self.k_p = k_p
        self.logger.debug(f'Initialized motor KUBO {self.__repr__()}')

    @classmethod
    def from_file(cls, filename: str) -> list['KUBOMotor']:
        """Load motor specifications from a CSV file.

        Args:
            filename: file name.

        Returns:
            List of configured motors.
        """
        with pathlib.Path(filename).open('r', newline='') as file:
            reader = csv.reader(file)
            return [KUBOMotor(line.pop(0), *[float(item) for item in line]) for line in reader]

    @property
    def file_line(self) -> str:
        """Format the data as a file row."""
        return (
            f'{self.name},{self.p_n},{self.m_n},{self.m_s},{self.w_n / RADPS_IN_RPM},'
            f'{self.i_n},{self.u_n},{self.k_m},{self.k_w * 100 * pi / 3},{self.k_p},{self.r_a},'
            f'{self.l_a * 10**3},{self.efficiency * 100},{self.inertia * 10**4}'
        )
