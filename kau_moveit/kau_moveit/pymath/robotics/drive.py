"""Моделирование привода."""

import csv
import pathlib
from collections.abc import Callable, Iterable, Sequence
from functools import reduce
from math import log10, sin
from typing import TYPE_CHECKING, Literal, Optional

import numpy as np
from matplotlib import pyplot as plt

from ..algorythms import Functional, GradientDescent
from ..exceptions import WrongArgumentValueError
from ..math import Integrator, TransferFunction
from ..math.geometry.plane import Line, Point, Rectangle
from ..math.transfer_functions import DB_PER_DECADE
from ..urdf.joints import Joint
from ..utils import ResponseModel
from .exceptions import MotorNoTransferFunctionoundError
from .motor import KUBOMotor, Motor

if TYPE_CHECKING:
    from matplotlib.pyplot import Axes

    from .manipulator.links import Link


class Drive(ResponseModel):
    """Модель привода."""

    _POSSIBLE_MEASURES = Literal['output', 'error', 'torque']
    _MEASURE: _POSSIBLE_MEASURES = 'output'
    LINEAR = False

    def __init__(
        self,
        name: str,
        type: Literal['fixed', 'prismatic', 'revolute', 'continuous', 'floating', 'planar'] = 'revolute',
        boarders: tuple[float, float] = (0, 0),
        parent: Optional['Link'] = None,
        child: Optional['Link'] = None,
        motor: Motor | None = None,
        serial: TransferFunction | None = None,
        parallel: TransferFunction | None = None,
        depends_on: tuple['Drive', float] | None = None,
    ) -> None:
        """Инициализировать модель привода.

        Args:
            motor: модель двигателя.
            gearbox: модель редуктора.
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
        self.boarders = boarders
        self.parent = parent
        self.child = child
        self.depends_on = depends_on

    @property
    def MEASURE(self) -> _POSSIBLE_MEASURES:
        """Получить используемую измеряемую величину."""
        return self._MEASURE

    @MEASURE.setter
    def MEASURE(self, value: _POSSIBLE_MEASURES) -> None:
        """Задать значение для измеряемой величины."""
        self._MEASURE = value
        if value == 'torque':
            self.motor.MEASURE = 'torque'
        else:
            self.motor.MEASURE = 'acceleration'

    @property
    def is_rotational(self) -> bool:
        """Проверить, что двигатель является вращательным."""
        return self.type == 'revolute'

    @property
    def urdf(self) -> Joint:
        """Получить urdf-представление двигателя."""
        if not self.parent or not self.child:
            raise WrongArgumentValueError('Не заданы родительское и дочернее звено')
        if not self._motor:
            return Joint(
                self.name,
                parent=self.parent.name,
                child=self.child.name,
                boarders=self.boarders,
                type=self.type,
                origin=self.parent.origin,
                depends_on=(self.depends_on[0].urdf, self.depends_on[1]) if self.depends_on else None,
            )
        return Joint(
            self.name,
            parent=self.parent.name,
            child=self.child.name,
            boarders=self.boarders,
            max_speed=self.motor.w_a / self.motor.gearbox.i,
            max_load=self.motor.M_a * self.motor.gearbox.i,
            type=self.type,
            origin=self.parent.origin,
            depends_on=(self.depends_on[0].urdf, self.depends_on[1]) if self.depends_on else None,
        )

    @property
    def motor(self) -> 'Motor':
        """Получить двигатель из текущего привода."""
        if not self._motor:
            raise WrongArgumentValueError('Мотор не был задан до этого')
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
        """Линейная передаточная функция двигателя."""
        if not self._motor_linear:
            raise WrongArgumentValueError('Мотор не был задан до этого')
        return self._motor_linear

    @property
    def linear(self) -> TransferFunction:
        """Линейная передаточная функция привода."""
        if not self._linear:
            raise WrongArgumentValueError('Мотор не был задан до этого')
        return self._linear

    def __call__(self, input_value: float | Sequence[float]) -> float:
        """Задать желаемое положение привода.

        Args:
            input_value: желаемое положение привода (или желаемое положение и ускорение привода).

        Returns:
            Итоговое положение привода
        """
        if self._MEASURE == 'torque':
            if isinstance(input_value, (int, float)):
                raise Exception('Получено неверное значение для расчёта момента')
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
        """Обнулить все показатели двигателя."""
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
        """Получить строковое представление привода.

        Returns:
            Строку с описанием двигателя и редуктора.
        """
        repr = 'Привод'
        if self._motor:
            repr += f' с двигателем {self.motor.name} и п/о {self.motor.gearbox.i:0.2f}'
        return repr

    def select_motor_from_points(
        self,
        powers: Iterable[float],
        speeds: Sequence[float],
        accelerations: Sequence[float],
        loads: Sequence[float],
        L_sm: float = 1,
        L_mm: float = 2.8,
        min_power: float | None = None,
        min_ratio: float = 1.2,
    ) -> tuple[float, float]:
        """Получить двигатель из требуемого набор мощностей.

        Args:
            powers: набор мощностей.
            L_sm: максимальный коэффициент двигателя по скорости.
            L_mm: максимальный коэффициент двигателя по моменту.

        Returns:
            Двигатель с подходящей мощностью.
        """
        from .logger import logger

        P_max = max(powers)
        P_min = min(powers)
        P_max = max(P_max, -0.333 * P_min, -0.125 * P_min)
        Pdn2_5 = (0.641 * P_max, P_max)
        Req_power = min_power if min_power is not None else Pdn2_5[0]
        logger.info(f'Требуется мощность {Req_power} Вт')
        with pathlib.Path(KUBOMotor.FILEPATH).open('r') as file:
            data = csv.reader(file)
            next(data)
            for name, P_n, *other_items in data:
                if float(P_n) < Req_power:
                    pass  # continue
                motor = KUBOMotor(
                    name,
                    float(P_n),
                    *([float(item) for item in [*other_items]] + [L_sm, L_mm]),
                )
                logger.info(f'Проверяется: {motor}')
                i1, i2 = motor.get_optimal_gear_ratio_boarders(
                    speeds,
                    accelerations,
                    loads,
                )
                logger.info(f'Найден диапазон от {i1} до {i2}')
                if (i1 == 0 and i2 != 0) or (i1 != 0 and i2 / i1 >= min_ratio):
                    self.motor = motor
                    return i1, i2
        raise MotorNoTransferFunctionoundError('Двигатель для заданного массива мощностей не найден')

    def get_equivalent_sin(
        self,
        max_speed: float,
        max_acceleration: float,
    ) -> tuple[Callable[[float], float], float, float]:
        """Получить эквивалентный синус.

        Args:
            max_speed: максимальная скорость.
            max_acceleration: максимальное ускорение.

        Returns:
            Функция, принимающая на вход время и возвращающая значение эквивалентного синуса.
        """
        Ar = abs(max_speed) ** 2 / abs(max_acceleration)
        wr = abs(max_acceleration) / abs(max_speed)

        def equivalent_sin(current_time: float) -> float:
            """Эквивалентный синус.

            Args:
                current_time: текущее время.

            Returns:
                Значение эквивалентного синуса в заданной точке.
            """
            return Ar * sin(wr * current_time)

        return equivalent_sin, Ar, wr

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
        """Применить параллельную коррекцию частотным методом.

        Args:
            max_speed: максимальная скорость движения.
            max_acceleration: максимальное ускорение движения.
            dynamic_error: динамическая ошибка привода.
            middle_incline: средний наклон желаемой части.
            middle_height_db: высота средней точки перехода на -1 наклон.
            plot: вывести график полученных расчётов.
            use_cached: использовать кэшированные значения.
        """
        ax: Axes | None = None
        if plot:
            fig = plt.figure()
            ax = fig.add_subplot()

        _, Ar, wr = self.get_equivalent_sin(max_speed, max_acceleration)

        original_tf = self.motor.linear_transfer_function * Integrator() ** 2
        self.logger.info(f'Исходная передаточная функция:\n{original_tf}')
        original_inclines, _original_speeds, _original_amplitudes = original_tf.get_bode_points(plot=plot, ax=ax)
        Wr = 20 * log10(Ar / dynamic_error) + additional_db
        K_desired_db = Wr + log10(wr) * DB_PER_DECADE
        K_desired = 10 ** (K_desired_db / DB_PER_DECADE)
        raised_tf = TransferFunction(
            K_desired,
            original_tf.numenator,
            original_tf.denominator,
        )
        self.logger.info(f'Передаточная функция, поднятая по требованиям точности:\n{raised_tf}')
        _raised_inclines, raised_speeds, raised_amplitudes = raised_tf.get_bode_points(plot=plot, ax=ax)
        if ax:
            ax.plot([wr, wr], [0, Wr], 'o--')
            ax.annotate(
                f'{Wr:0.2f}',
                (wr, Wr),
                xytext=(wr - 0.5, Wr + 2),
            )
            ax.annotate(f'{wr:0.2f}', (wr, 0), xytext=(wr, 5))
        if middle_height_db < 10:
            raise WrongArgumentValueError(
                f'Возможна неустойчивость. Логарифмическая амплитуда перед -1 наклоном всего {middle_height_db} дБ',
            )
        w_middle_before = 10 ** (log10(wr) + (middle_height_db - Wr) / (DB_PER_DECADE * middle_incline))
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
                'Не удалось совместить желаемую часть с неизменяемой на высоких частотах',
            )
        if cross_point.y > -10:
            self.logger.info(
                'Возможна неустойчивость. '
                f'Логарифмическая амплитуда после -1 наклона больше -10 дБ ({cross_point.y} дБ)',
            )
        new_incline = incline - (-1)
        _, desired_tf = reduce(
            lambda a, b: (b[0], a[1] * TransferFunction(denominator=[1, 1 / b[1]]) ** (a[0] - b[0])),
            zip(original_inclines[asymptote_number:], raised_speeds[asymptote_number:], strict=False),
            (
                incline,
                Integrator() ** -original_inclines[0]
                * TransferFunction(K_desired)
                * TransferFunction(
                    numenator=[1, 1 / w_middle_before],
                    denominator=[1, 1 / wr],
                )
                ** (original_inclines[0] - middle_incline)
                * TransferFunction(
                    denominator=[1, 1 / 10**cross_point.x],
                )
                ** -new_incline,
            ),
        )
        self.logger.info(f'Желаемая передаточная функция:\n{desired_tf}')
        _desired_inclines, _desired_speeds, _desired_amplitudes = desired_tf.get_bode_points(plot=plot, ax=ax)
        K_series = desired_tf.K / original_tf.K
        parallel_correction = (
            TransferFunction(K=10 ** (-(Wr - middle_incline * DB_PER_DECADE * log10(wr)) / (DB_PER_DECADE * K_series)))
            * TransferFunction(numenator=[0, 1]) ** (-middle_incline)
            * TransferFunction(
                denominator=[1, 1 / w_middle_before],
            )
            ** ((-1) - middle_incline)
        )
        self.logger.info(f'Параллельная коррекция:\n{parallel_correction}')
        _parallel_inclines, _parallel_speeds, _parallel_amplitudes = parallel_correction.get_bode_points(
            plot=plot, ax=ax
        )
        self.parallel = parallel_correction * Integrator() ** 2

        inner_contour = self.motor.linear_transfer_function * parallel_correction
        self.logger.info(f'Внутренний контур:\n{inner_contour}')
        hurwitz = inner_contour.hurwitz
        self.logger.info(f'Матрица Гурвица:\n{hurwitz}')
        for i in range(1, hurwitz.shape[0] + 1):
            minor = hurwitz[:i, :i]
            self.logger.info(f'Минор матрицы Гурвица:\n{minor}')
            determinant = np.linalg.det(minor)
            self.logger.info(f'Определитель: {determinant:.2e}')
            if determinant < 0:
                raise WrongArgumentValueError('Внутренний контур не устойчив')
        self.serial = TransferFunction(K=K_series)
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
        """Применить последовательную коррекцию параметрическим способом.

        Args:
            tf_type: вид передаточной функции, которая используется.
            overshoot: значение перерегулирования в долях.
            undershoot: величина отхождения от финального значения в сторону уменьшения в долях.
            rise_time: время достижения желаемой трубки.
            max_time: максимальное время моделирования.
            final_value: конечное значение.
            plot: вывести график полученных расчётов.
            skip_optimizing: пропустить оптимизацию.
            by: проводить оптимизацию по синусу / единичной функции.
        """
        self._MEASURE = 'error' if custom_signal else 'output'
        self.reset()
        if not tf_type:
            tf_type = TransferFunction(self.serial.K if self.serial else 1, [1, 1.01], [1, 1.02])

        self.serial = tf_type

        variables = [tf_type.K, *tf_type.numenator[1:], *tf_type.denominator[1:]]
        variables_amount = len(variables)

        OBSTACLES = (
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
            for obstacle in OBSTACLES:
                obstacle.plot(axes=ax)
            ax.set_xlim(0, max_time)
            plt.pause(0.0001)

        class J(Functional[list[float]]):
            """Функционал для оптимизации последовательной коррекции."""

            def __init__(self, drive: 'Drive') -> None:
                """Инициализировать функционал.

                Args:
                    drive: обработчик двигателя.
                """
                self.drive = drive

            def __call__(self, input: list[float]) -> float:
                """Функция определения значения функционала для заданных переменных.

                Args:
                    input: заданные переменные, для которых рассчитывается функционал.

                Returns:
                    Числовое значение, соответствующее заданным переменным.
                """
                if not tf_type:
                    raise WrongArgumentValueError('Не задана передаточная функция')
                self.drive.reset()
                k = input[0]
                num = [1, *input[1 : len(tf_type.numenator)]]
                den = [1, *input[len(tf_type.numenator) :]]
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
                                obstacle.get_deep(current_time, current_output)
                                for current_time, current_output in zip(times, output, strict=False)
                            ],
                        )
                        for obstacle in OBSTACLES
                    ],
                )

        if not skip_optimizing:
            result_coords = GradientDescent(
                J(self),
                boarders=[(0.001, None)] * variables_amount,
            ).start(1e-4, variables)

            tf_type.K = result_coords[0]
            tf_type.numenator = [1, *result_coords[1 : len(tf_type.numenator)]]
            tf_type.denominator = [1, *result_coords[len(tf_type.numenator) :]]
            self.serial = tf_type
            self.logger.info(f'Последовательная коррекция:\n{tf_type}')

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
            for obstacle in OBSTACLES:
                obstacle.plot(axes=ax)
            ax.set_xlim(0, max_time)
            plt.show()
