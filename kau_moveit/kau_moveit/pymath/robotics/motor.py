"""Моделирование БДПТ."""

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
    """Базовая модель двигателя."""

    MEASURE: Literal['torque', 'acceleration'] = 'acceleration'

    class Defaults:
        """Значения по-умолчанию."""

        T_EM = 0.05  # электро-механическая постоянная времени
        EFFICIENCY = 0.8  # КПД редуктора

    def __init__(
        self,
        name: str,
        U_n: float,
        I_n: float,
        R_a: float,
        L_a: float,
        K_m: float,
        K_w: float,
        J: float,
        L_sm: float,
        L_mm: float,
    ) -> None:
        """Инициализировать обработчик двигателя.

        Args:
            name: название двигателя.
            U_n: номинальное напряжение двигателя, В.
            L_sm: максимальный кожффициент двигателя по скорости.
            R_a: сопротивление обмотки двигателя, Ом.
            L_a: индуктивность двигателя, Гн.
            K_m: коэффициент двигателя по моменту, Нм/А.
            K_w: коэффициент двигателя по скорости, рад/с.
            I_n: номинальный ток двигателя, А.
            L_mm: максимальный коэффициент двигателя по номинальному току.
            J: момент инерции ротора двигателя, кг*м^2.
        """
        # запись известных значений
        super().__init__()
        self.name = name
        self.U_n = U_n
        self.U_max = L_sm * U_n
        self.U_min = -L_sm * U_n
        self.R_a = R_a
        self.L_a = L_a
        self.K_m = K_m
        self.K_w = K_w
        self.I_n = I_n
        self.I_max = L_mm * I_n
        self.I_min = -L_mm * I_n
        self.J = J

        # расчёт остальных значений
        self.M_n = I_n * K_m
        self.w_i = U_n / K_w
        self.w_n = self.w_i - self.I_n * self.R_a / self.K_w
        self.P_n = self.M_n * self.w_n
        self.KPD = self.K_m / self.K_w
        self.M_s = U_n * K_m / R_a

        # расчёт допустимых значений
        self.M_a = self.M_n * L_mm
        self.w_a = self.U_max / self.K_w + self.R_a * self.M_a / (self.K_w * self.K_w)

        # создание переменных для расчёта
        self.LR_TransferFunction = TransferFunction(1, [1], [R_a, L_a])
        self.integrator = Integrator()
        self.output: list[float] = [0]
        self._gearbox = GearBox(i=1, J=0, KPD=0.8, backlash=0)
        self.J_sum = J
        self._J_load: float = 0

        self.L_sm = L_sm
        self.L_mm = L_mm

        # Постоянные времени
        self.T_em = self.J * self.R_a / (self.K_m * self.K_w)
        self.T_e = self.L_a / self.R_a

    def __call__(self, input_value: float | Sequence[float]) -> float:
        """Задать текущее управляющее напряжение двигателя.

        Args:
            input: управляющее напряжение.
        """
        if self.MEASURE == 'torque':
            if isinstance(input_value, (int, float)):
                raise Exception('Получено единичное значение, а нужно получить ещё и обратную связь по скорости')
            control_voltage, backlash_speed = input_value
        else:
            control_voltage = input_value if isinstance(input_value, (int, float)) else input_value[0]
            backlash_speed = self.integrator(self.output)
        I_theor = self.LR_TransferFunction(
            saturation(control_voltage, self.U_min, self.U_max) - self.K_w * backlash_speed,
        )
        control_torque = saturation(I_theor, self.I_min, self.I_max) * self.K_m
        if self.MEASURE == 'torque':
            return control_torque * self._gearbox.i
        self.output = [control_torque / self.J_sum]
        return self.output[0] / self._gearbox.i

    def reset(self) -> None:
        """Обнулить показатели мотора."""
        self.LR_TransferFunction.reset()
        self.integrator.reset()
        self.output = [0]
        self.gearbox.integrators.reset()

    @property
    def gearbox(self) -> GearBox:
        """Получить редуктор.

        Returns:
            Используемые параметры редуктора в виде объекта GearBox.
        """
        return self._gearbox

    @gearbox.setter
    def gearbox(self, value: GearBox) -> None:
        """Задать используемый редуктор.

        Args:
            value: объект GearBox с используемыми параметрами редуктора.
        """
        self._gearbox = value
        self.J_sum = self.J + self._gearbox.J + self._J_load / (self._gearbox.i**2 * self._gearbox.KPD)

    @property
    def load(self) -> float:
        """Получить момент инерции нагрузки.

        Returns:
            Используемый момент инерции редуктора.
        """
        return self._J_load

    @load.setter
    def load(self, value: float) -> None:
        """Задать используемый момент инерции нагрузки.

        Args:
            value: момент инерции нагрузки.
        """
        self._J_load = value
        self.J_sum = self.J + self.gearbox.J + self._J_load / (self._gearbox.i**2 * self._gearbox.KPD)

    def __repr__(self) -> str:
        """Получить строковое представление работы двигателя.

        Returns:
            Строковое представление с названием и основными параметрами двигателя.
        """
        return f'Двигатель {self.name} на {self.P_n:,.2f} Вт, {self.M_n:,.2f} Нм, {self.w_n:,.2f} рад/с'

    def get_max_values(self, load: float, acceleration: float, speed: float) -> tuple[float, float, float]:
        """Получить максимальные значения ограниченных параметров двигателя при заданных внешних параметрах.

        Args:
            load: нагрузка на привод.
            acceleration: ускорение привода.
            speed: скорость привода.

        Returns:
            Кортеж из максимального значаения момента, максимального значения напряжения
            и максимального значения скорости.
        """
        max_torque = load / (self.gearbox.i * self.Defaults.EFFICIENCY) + self.J * self.gearbox.i * acceleration
        max_speed = speed * self.gearbox.i
        max_voltage = self.R_a / self.K_m * max_torque + self.K_w * max_speed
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
        """Вывести все приводы в виде графиков."""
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

            torque_plot, *_ = torque_ax.plot(i, np.array(max_torques) / self.M_n, color='r', label='$M_{ДД}$, Нм')
            torque_ax.axhline(y=self.L_mm, color='r', linestyle='--')
            torque_ax.set_ylabel('Момент на валу двигателя $M_{ДД}$, Нм')
            voltage_plot, *_ = voltage_ax.plot(i, np.array(max_voltages) / self.U_n, color='b', label='$U_{ДД}$, В')
            voltage_ax.axhline(y=self.L_sm, color='b', linestyle='--')
            voltage_ax.set_ylabel('Напрядение питания $U_{ДД}$, В')
            speed_plot, *_ = speed_ax.plot(i, np.array(max_speeds) / self.w_n, color='g', label=r'$\omega_{ДД}$, рад/с')
            speed_ax.axhline(y=self.w_a / self.w_n, color='g', linestyle='--')
            speed_ax.set_ylabel(r'Скорость вращения вала двигателя $\omega_{ДД}$, рад/с')
            speed_ax.spines.right.set_position(('axes', 1.2))
            torque_ax.set_title('Значения ограниченных показателей привода')
            torque_ax.grid(True)

            torque_ax.legend(handles=[torque_plot, voltage_plot, speed_plot])
            plt.show()
        return {
            'torque': i[min(range(len(i)), key=max_torques.__getitem__)],
            'voltage': i[min(range(len(i)), key=max_voltages.__getitem__)],
            'speed': i[min(range(len(i)), key=max_speeds.__getitem__)],
        }

    def get_optimal_gear_ratio_boarders(
        self,
        speeds: Sequence[float],
        accelerations: Sequence[float],
        loads: Sequence[float],
    ) -> tuple[float, float]:
        """Задать оптимальное по определённому каритерию передаточное отношение редуктора.

        Args:
            speeds: скорости точечных режимов.
            accelerations: ускорения точечных режимов.
            loads: нагрузки точечных режимов двигателя.
        """
        try:
            from .logger import logger

            i1 = 0.0
            i2 = inf
            for speed, acceleration, load in zip(speeds, accelerations, loads, strict=False):
                # получить границы из условия по моменту в текущей точке
                i1m_j, i2m_j = self.gear_ratio_torque_boarders(load, acceleration)
                if i1m_j > i1:
                    i1 = i1m_j
                    logger.debug(f'Обновлено min значение: {i1:0.5f} (момент)')
                if i2m_j < i2:
                    i2 = i2m_j
                    logger.debug(f'Обновлено max значение: {i2:0.5f} (момент)')
                # получить границы из условия по напряжению питания в текущей точке
                i1u_j, i2u_j = self.gear_ratio_voltage_boarders(
                    speed + acceleration * self.Defaults.T_EM,
                    load,
                )
                if i1u_j > i1:
                    i1 = i1u_j
                    logger.debug(f'Обновлено min значение: {i1:0.5f} (напряжение)')
                if i2u_j < i2:
                    i2 = i2u_j
                    logger.debug(f'Обновлено max значение: {i2:0.5f} (напряжение)')
                # получить границу из условия по максимальной допустимой скорости на валу двигателя
                i2w_j = self.gear_ratio_speed_boarders(speed)
                if i2w_j < i2:
                    i2 = i2w_j
                    logger.debug(f'Обновлено max значение: {i2} (скорость)')
            return i1, i2
        except ValueError:
            return 0, 0

    def gear_ratio_voltage_boarders(self, w_e: float, load: float) -> tuple[float, float]:
        """Получить границы допустимого диапазона передаточных отношений.

        Args:
            w_e: эквивалентная скорость в заданной точке.
            load: нагрузка в заданной точке.

        Returns:
            Кортеж из минимального и максимального допустимого значения передаточного отношения.
        """
        from .logger import logger

        width_square = 1 - (4 * w_e * self.R_a * load) / (self.Defaults.EFFICIENCY * self.K_m * self.K_w * self.w_i**2)
        try:
            width = sqrt(width_square)
        except ValueError:
            logger.warning(f'Не удаётся найти корень от числа {width_square}')
            raise
        with np.errstate(divide='ignore'):
            middle = self.w_i / (2 * w_e)
        if np.isnan(middle) or np.isinf(middle):
            return 0, inf
        return abs(middle * (1 - width)), abs(middle * (1 + width))

    def gear_ratio_torque_boarders(self, load: float, acceleration: float) -> tuple[float, float]:
        """Получить границы допустимого диапазона передаточных отношений.

        Args:
            w_e: эквивалентная скорость в заданной точке.
            load: нагрузка в заданной точке.
            acceleration: ускорение в заданной точке.

        Returns:
            Кортеж из минимального и максимального допустимого значения передаточного отношения.
        """
        from .logger import logger

        width_square = 1 - (4 * self.J * acceleration * load) / (self.Defaults.EFFICIENCY * self.M_a**2)
        try:
            width = sqrt(width_square)
        except ValueError:
            logger.warning(f'Не удаётся найти корень от числа {width_square}')
            raise
        with np.errstate(divide='ignore'):
            middle = self.M_a / (2 * self.J * acceleration)
        if np.isnan(middle) or np.isinf(middle):
            return 0, inf
        return abs(middle * (1 - width)), abs(middle * (1 + width))

    def gear_ratio_speed_boarders(
        self,
        speed: float,
    ) -> float:
        """Получить верхнюю границу по условию допустимой скорости вращения двигателя.

        Args:
            speed: скорость в заданной точке.

        Returns:
            Максимальное допустимое значение передаточного отношения.
        """
        with np.errstate(divide='ignore'):
            return self.w_a / abs(speed)

    @property
    def linear_transfer_function(self) -> TransferFunction:
        """Линейная передаточная функция двигателя по ускорению.

        Returns:
            Передаточную функцию двигателя без нелинейностей.
        """
        T_m = self.J_sum * self.R_a / (self.K_m * self.K_w)
        return TransferFunction(
            K=1 / (self.K_w * self.gearbox.i),
            numenator=[0, 1],
            denominator=[1, T_m, self.T_e * T_m],
        )

    def get_bode_points(
        self,
        plot: bool = False,
        ax: Axes | None = None,
    ) -> tuple[list[int], list[float], list[float]]:
        """Получить точки графика ЛАЧХ."""
        tf = self.linear_transfer_function * Integrator() ** 2
        return tf.get_bode_points(plot, ax)

    @property
    def file_line(self) -> str:
        """Получить данные в виде строки файла."""
        return f'{self.name},{self.U_n},{self.I_n},{self.R_a},{self.L_a},{self.K_m},{self.K_w},{self.J}'


class KUBOMotor(Motor):
    """Модель двигателя."""

    FILEPATH = './data/drives.csv'

    def __init__(
        self,
        name: str,
        P_n: float,
        M_n: float,
        M_s: float,
        n_n: float,
        I_n: float,
        U_n: float,
        K_m: float,
        K_w: float,
        K_p: float,
        R_a: float,
        L_a: float,
        KPD: float,
        J: float,
        L_sm: float = 1,
        L_mm: float = 2.8,
    ) -> None:
        """Инициализировать обработчик БДПТ от KUBO.

        Args:
            name: название двигателя.
            P_n: номинальная мощность двигателя, Вт.
            M_n: номинальный момент двигателя, Нм.
            M_s: пусковой момент двигателя, Нм.
            n_n: номинальные обороты двигателя, об/мин.
            I_n: номинальный ток двигателя, А.
            U_n: номинальное напряжение двигателя, В.
            K_m: коэффициент двигателя по моменту, Нм/А.
            K_w: коэффициент двигателя по скорости, В/(Коб/мин).
            K_p: постоянная электродвигателя, Нм/(Вт)^(1/2).
            R_a: сопротивление фаза-фаза, Ом.
            L_a: индуктивность фаза-фаза, мГн.
            KPD: номинальный КПД, %.
            J: инерция двигателя, г*см^2.
            L_sm: максимальный коэффициент двигателя по скорости.
            L_mm: максимальный коэффициент двигателя по моменту.
        """
        super().__init__(
            name,
            U_n,
            I_n,
            R_a,
            L_a / 10**3,
            K_m,
            K_w * 3 / (100 * pi),
            J / 10**4,
            L_sm,
            L_mm,
        )
        for name, attribute, value, unit in [
            ('мощность', 'P_n', P_n, 'Вт'),
            ('номинальный момент', 'M_n', M_n, 'Нм'),
            ('номинальная скорость', 'w_n', n_n * RADPS_IN_RPM, 'рад/с'),
            ('КПД', 'KPD', KPD / 100, '-'),
            ('пусковой момент', 'M_s', M_s, 'Нм'),
        ]:
            self.logger.debug(
                f'Заменяется расчётное значение: {name} ({unit}) {getattr(self, attribute):,.2f} -> {value:,.2f}',
            )
            setattr(self, attribute, value)
        self.K_p = K_p
        self.logger.debug(f'Инициализирован двигатель KUBO {self.__repr__()}')

    @classmethod
    def from_file(cls, filename: str) -> list['KUBOMotor']:
        """Из файла.

        Args:
            filename: имя файла.

        Returns:
            Список сформированных двигателей.
        """
        with pathlib.Path(filename).open('r', newline='') as file:
            reader = csv.reader(file)
            return [KUBOMotor(line.pop(0), *[float(item) for item in line]) for line in reader]

    @property
    def file_line(self) -> str:
        """Получить данные в виде строки файла."""
        return (
            f'{self.name},{self.P_n},{self.M_n},{self.M_s},{self.w_n / RADPS_IN_RPM},'
            f'{self.I_n},{self.U_n},{self.K_m},{self.K_w * 100 * pi / 3},{self.K_p},{self.R_a},'
            f'{self.L_a * 10**3},{self.KPD * 100},{self.J * 10**4}'
        )
