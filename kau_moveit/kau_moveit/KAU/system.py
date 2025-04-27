"""Моделирование системы космический аппарат-манипулятор-ступень."""

import csv
import os
from math import asin, atan, ceil, cos, pi, sin
from typing import Literal, Sequence, TypeGuard

import numpy as np
from matplotlib import pyplot as plt
from numpy.typing import NDArray

from kau_moveit.pymath.bodies import ComplexBody, Cylinder, HollowCylinder
from kau_moveit.pymath.math import MatrixUtils
from kau_moveit.pymath.math.transfer_functions import Integrator, TransferFunction
from kau_moveit.pymath.math.utils import ensure_zeros
from kau_moveit.pymath.robotics import Drive, KUBOMotor, Motor
from kau_moveit.pymath.robotics.manipulator import Link
from kau_moveit.pymath.urdf import URDF, Gazebo, Origin, Plugin
from kau_moveit.pymath.utils import LoggerHandler

from .config import Colors, LinksData, Paths, SpaceCraftData, StageData, Times
from .coords import QShoulder, QTranslational, QWrist
from .exceptions import CoordinateOutOfBoardersError, RequiredActionNotPerformedError
from .manipulator import KAUManipulator
from .stage import Stage


class KAU(ComplexBody):
    """Космический аппарат-утилизатор."""

    def __init__(self) -> None:
        """Инициализировать космический аппарат-утилизатор."""
        super().__init__(
            'KAU',
            bodies=[
                HollowCylinder(
                    SpaceCraftData.MASS,
                    SpaceCraftData.LENGTH,
                    SpaceCraftData.RADIUS,
                    SpaceCraftData.RADIUS - 0.01,
                    origin=Origin(-SpaceCraftData.LENGTH / 2, 0, 0),
                ),
            ],
        )


class KAUSystem(LoggerHandler):
    """Система космического аппарата."""

    times: NDArray[np.float64]
    stage_plane_angles: NDArray[np.float64]
    stage_angles: NDArray[np.float64]
    stage_speeds: NDArray[np.float64]
    stage_acceleration: NDArray[np.float64]
    drives_coords: list[NDArray[np.float64]]
    drives_speeds: list[NDArray[np.float64]]
    drives_accelerations: list[NDArray[np.float64]]
    drives_inertia: list[NDArray[np.float64]]
    drives_loads: list[NDArray[np.float64]]
    drives_powers: list[NDArray[np.float64]]

    STEPS_AMOUNT = 100
    STAGE_ANGLES_AMOUNT = 100

    def __init__(self, nozzle_mesh_path: str, stage_mesh_path: str) -> None:
        """Инициализация системы космический аппарат-манипулятор-ступень."""
        super().__init__()
        self.nozzle_mesh_path = nozzle_mesh_path
        self.stage_mesh_path = stage_mesh_path
        self.manipulator = KAUManipulator()
        self.stage = Stage(
            nozzle_mesh_path,
            stage_mesh_path,
            np.array([[16.8 + StageData.L - StageData.L_NOZZLE], [0], [0]]),
        )

    def get_drives_coords(self, use_cached: bool = False, plot: bool = False) -> None:
        """Получить координаты приводов."""
        os.makedirs(Paths.COORDS, exist_ok=True)
        coords_paths = [
            f'{Paths.COORDS}/{Paths.COORDS_FILENAME.format(i=i, steps=self.STEPS_AMOUNT)}'
            for i in range(self.manipulator.DoF)
        ]
        speeds_paths = [
            f'{Paths.COORDS}/{Paths.SPEEDS_FILENAME.format(i=i, steps=self.STEPS_AMOUNT)}'
            for i in range(self.manipulator.DoF)
        ]
        accelerations_paths = [
            f'{Paths.COORDS}/{Paths.ACCELERATIONS_FILENAME.format(i=i, steps=self.STEPS_AMOUNT)}'
            for i in range(self.manipulator.DoF)
        ]
        stage_plane_path = f'{Paths.COORDS}/{Paths.STAGE_PLANE_ANGLES}'
        stage_angles_path = f'{Paths.COORDS}/{Paths.STAGE_ANGLES}'
        times_path = f'{Paths.COORDS}/{Paths.TIMES}'
        self.dt = Times.CAPTURE / self.STEPS_AMOUNT
        if use_cached and all(
            os.path.exists(path)
            for path in [
                *coords_paths,
                *speeds_paths,
                *accelerations_paths,
            ]
        ):
            self.drives_coords = []
            for drive_number in range(self.manipulator.DoF):
                self.drives_coords.append(MatrixUtils.from_file(coords_paths[drive_number]))
            self.drives_speeds = []
            for drive_number in range(self.manipulator.DoF):
                self.drives_speeds.append(MatrixUtils.from_file(speeds_paths[drive_number]))
            self.drives_accelerations = []
            for drive_number in range(self.manipulator.DoF):
                self.drives_accelerations.append(MatrixUtils.from_file(accelerations_paths[drive_number]))
            self.logger.info('Найдены все необходимые сохранённые данные')
            self.stage_plane_angles = MatrixUtils.from_file(stage_plane_path)[0]
            self.times = MatrixUtils.from_file(times_path)[0]
            self.stage_angles = MatrixUtils.from_file(stage_angles_path)
        else:

            phi0 = (Times.CAPTURE - Times.POSITIONING) * StageData.SPEED

            def phi(t: float) -> float:
                return phi0 - StageData.SPEED * (t - Times.POSITIONING)

            R0 = StageData.L / 2
            R_final = StageData.L / 2 - StageData.L_NOZZLE
            v0 = 2 * (R0 - R_final) / (Times.CAPTURE - Times.POSITIONING)
            a = v0 / (Times.CAPTURE - Times.POSITIONING)

            def R(t: float) -> float:
                return R0 - v0 * (t - Times.POSITIONING) + a * (t - Times.POSITIONING) ** 2 / 2

            L1_MAX = sum(LinksData.L[0]) + LinksData.LB * 3 + LinksData.LD * 2
            L2_MAX = LinksData.LD / 2 + LinksData.L[1]
            S = L1_MAX + L2_MAX + StageData.L / 2 - StageData.L_NOZZLE
            L1_MIN = LinksData.LD * 2 + LinksData.L[0][0] + LinksData.LB

            # Создание сетки
            dal = pi / 2 / self.STAGE_ANGLES_AMOUNT
            self.stage_plane_angles = np.array([number * dal for number in range(ceil(self.STAGE_ANGLES_AMOUNT + 1))])
            MatrixUtils.save_to_file(np.array([self.stage_plane_angles]), stage_plane_path)
            self.times = np.array([number * self.dt for number in range(ceil(self.STEPS_AMOUNT + 1))])
            MatrixUtils.save_to_file(np.array([self.times]), times_path)

            # # Скорость погружения рабочего органаd
            self.stage_angles = np.empty(shape=[len(self.stage_plane_angles), len(self.times)])
            MatrixUtils.save_to_file(np.array(self.stage_angles), stage_angles_path)
            self.drives_coords = [
                np.empty(shape=(len(self.stage_plane_angles), len(self.times))) for _ in range(self.manipulator.DoF)
            ]
            for al_index, al_i in enumerate(self.stage_plane_angles):
                self.logger.info(f'Производится расчёт для угла {al_i} рад')
                phi_stage = []
                q: list[list[float]] = [[] for _ in range(self.manipulator.DoF)]
                phi_alignment = phi(Times.ALIGNMENT)
                R_alignment = R(Times.ALIGNMENT) + L2_MAX

                q1 = QShoulder(
                    get_initial_position=lambda al_st: atan(R0 * sin(phi0) * cos(al_st) / (S - R0 * cos(phi0))),
                    get_aligned_position=lambda al_st: atan(
                        R_alignment * sin(phi_alignment) * cos(al_st) / (S - R_alignment * cos(phi_alignment)),
                    ),
                )
                q1.stage_angle = al_i
                q2 = QShoulder(
                    get_initial_position=lambda al_st: atan(
                        R0 * sin(phi0) * sin(al_st) * cos(q1.initial_position) / (S - R0 * cos(phi0)),
                    ),
                    get_aligned_position=lambda al_st: atan(
                        R_alignment
                        * sin(phi_alignment)
                        * sin(al_st)
                        * cos(q1.aligned_position)
                        / (S - R_alignment * cos(phi_alignment)),
                    ),
                )
                q2.stage_angle = al_i
                q3 = QTranslational(
                    get_initial_position=lambda al_st: (
                        ((S - R0 * cos(phi0)) / (cos(q1.initial_position) * cos(q2.initial_position)) - L1_MIN - L2_MAX)
                    ),
                    get_aligned_position=lambda al_st: (
                        (
                            (S - R_alignment * cos(phi_alignment))
                            / (cos(q1.aligned_position) * cos(q2.aligned_position))
                            - L1_MIN
                        )
                    ),
                    final_position=self.manipulator.drives[2].boarders[1],
                )
                q3.stage_angle = al_i
                q4 = QWrist(
                    get_initial_position=lambda al_st: q2.initial_position,
                    get_aligned_position=lambda al_st: q2.aligned_position
                    + atan(
                        R_alignment
                        * sin(phi_alignment)
                        * sin(al_st)
                        / (
                            S * cos(q1.aligned_position)
                            - (S - R_alignment * cos(phi_alignment)) / cos(q1.aligned_position)
                        ),
                    ),
                )
                q4.stage_angle = al_i
                q5 = QWrist(
                    get_initial_position=lambda al_st: q1.initial_position,
                    get_aligned_position=lambda al_st: asin(S * sin(q1.aligned_position) / R_alignment),
                )
                q5.stage_angle = al_i
                for t_i in self.times:
                    for index, q_i in enumerate([q1, q2, q3, q4, q5]):
                        q_value = q_i(t_i)
                        if round(q_value, 4) < self.manipulator.drives[index].boarders[0]:
                            raise CoordinateOutOfBoardersError(
                                f'Координата привода №{index + 1} {q_value} ниже допустимого значения '
                                f'{self.manipulator.drives[index].boarders[0]}',
                            )
                        if round(q_value, 4) > self.manipulator.drives[index].boarders[1]:
                            raise CoordinateOutOfBoardersError(
                                f'Координата привода №{index + 1} {q_value} выше допустимого значения '
                                f'{self.manipulator.drives[index].boarders[1]}',
                            )
                        q[index].append(q_value)
                    phi_stage.append(phi(t_i))

                self.stage_angles[al_index, :] = phi_stage
                for i in range(self.manipulator.DoF):
                    self.drives_coords[i][al_index, :] = q[i]
            for i in range(len(self.drives_coords)):
                ensure_zeros(self.drives_coords[i])
                coords_path = f'{Paths.COORDS}/{Paths.COORDS_FILENAME.format(i=i, steps=self.STEPS_AMOUNT)}'
                MatrixUtils.save_to_file(self.drives_coords[i], coords_path)

            self.logger.info('Расчёт закончен')
            self.stage_speeds = np.array([np.gradient(angles, self.dt) for angles in self.stage_angles])
            self.logger.info('Получена скорость движения ступени')

            self.stage_acceleration = np.array([np.gradient(speeds, self.dt) for speeds in self.stage_speeds])
            self.logger.info('Получено ускорение движения ступени')
            self.drives_speeds = [
                np.array([np.gradient(coords, self.dt) for coords in drive_coords])
                for drive_coords in self.drives_coords
            ]
            for i in range(len(self.drives_speeds)):
                ensure_zeros(self.drives_speeds[i])
                speeds_path = f'{Paths.COORDS}/{Paths.SPEEDS_FILENAME.format(i=i, steps=self.STEPS_AMOUNT)}'
                MatrixUtils.save_to_file(self.drives_speeds[i], speeds_path)

            self.logger.info('Получены скорости движения двигателей')
            self.drives_accelerations = [
                np.array([np.gradient(speeds, self.dt) for speeds in drive_speeds])
                for drive_speeds in self.drives_speeds
            ]
            for i in range(len(self.drives_accelerations)):
                ensure_zeros(self.drives_accelerations[i])
                accelerations_path = (
                    f'{Paths.COORDS}/{Paths.ACCELERATIONS_FILENAME.format(i=i, steps=self.STEPS_AMOUNT)}'
                )
                MatrixUtils.save_to_file(self.drives_accelerations[i], accelerations_path)
            self.logger.info('Получены ускорения движения двигателей')
        for i in range(self.manipulator.DoF):
            self.logger.info(
                f'Границы положений привода №{i + 1}: '
                f'{self.drives_coords[i].min():0.5f} - {self.drives_coords[i].max():0.5f} '
                f'{"рад" if self.manipulator.drives[i].is_rotational else "м"}',
            )
            self.logger.info(
                f'Границы скоростей привода №{i + 1}: '
                f'{self.drives_speeds[i].min():0.5f} - {self.drives_speeds[i].max():0.5f} '
                f'{"рад" if self.manipulator.drives[i].is_rotational else "м"}/с',
            )
            self.logger.info(
                f'Границы ускорений привода №{i + 1}: '
                f'{self.drives_accelerations[i].min():0.5f} - {self.drives_accelerations[i].max():0.5f} '
                f'{"рад" if self.manipulator.drives[i].is_rotational else "м"}/с^2',
            )
        if plot:
            self.plot_drives_coords()

    def plot_drives_coords(self) -> None:
        """Вывести все приводы в виде графиков."""
        if not hasattr(self, 'drives_coords'):
            raise RequiredActionNotPerformedError('Сначала необходимо выполнить расчёт координат приводов')
        for i in range(self.manipulator.DoF):
            is_rotational = self.manipulator.drives[i].is_rotational
            fig = plt.figure()
            plt.subplots_adjust(top=0.95, bottom=0.05, right=1, left=0, hspace=0, wspace=0)
            ax = fig.add_subplot(2, 2, 1, projection='3d')
            coord_ax = MatrixUtils.plot(self.drives_coords[i], self.times, self.stage_plane_angles, ax)
            coord_ax.set_title(f'Координата привода №{i + 1}')
            coord_ax.set_xlabel('t, с')
            coord_ax.set_ylabel(r'$\alpha_{ст}$, рад')
            coord_ax.set_zlabel(f'$q_{i + 1}$, {"рад" if is_rotational else "м"}')
            ax = fig.add_subplot(2, 2, 2, projection='3d')
            speed_ax = MatrixUtils.plot(self.drives_speeds[i], self.times, self.stage_plane_angles, ax)
            speed_ax.set_title(f'Скорость привода №{i + 1}')
            speed_ax.set_xlabel('t, с')
            speed_ax.set_ylabel(r'$\alpha_{ст}$, рад')
            speed_ax.set_zlabel(rf'$\dot{{q_{i + 1}}}$, {"рад" if is_rotational else "м"}/с')
            ax = fig.add_subplot(2, 1, 2, projection='3d')
            power_ax = MatrixUtils.plot(self.drives_accelerations[i], self.times, self.stage_plane_angles, ax)
            power_ax.set_title(f'Ускорение привода №{i + 1}')
            power_ax.set_xlabel('t, с')
            power_ax.set_ylabel(r'$\alpha_{ст}$, рад')
            power_ax.set_zlabel(rf'$\ddot{{q_{i + 1}}}$, {"рад" if is_rotational else "м"}/$с^2$')
        plt.show()

    def get_drives_loads(self, use_cached: bool = False, plot: bool = False) -> None:
        """Рассчитать мощности двигателей в каждой заданной точке."""
        if not hasattr(self, 'drives_coords'):
            raise RequiredActionNotPerformedError('Сначала необходимо выполнить расчёт приводов')
        os.makedirs(Paths.COORDS, exist_ok=True)
        inertia_paths = [
            f'{Paths.COORDS}/{Paths.INERTIA_FILENAME.format(i=i, steps=self.STEPS_AMOUNT)}'
            for i in range(self.manipulator.DoF)
        ]
        load_paths = [
            f'{Paths.COORDS}/{Paths.LOAD_FILENAME.format(i=i, steps=self.STEPS_AMOUNT)}'
            for i in range(self.manipulator.DoF)
        ]
        power_paths = [
            f'{Paths.COORDS}/{Paths.POWER_FILENAME.format(i=i, steps=self.STEPS_AMOUNT)}'
            for i in range(self.manipulator.DoF)
        ]
        if use_cached:
            if all(os.path.exists(path) for path in [*inertia_paths, *load_paths, *power_paths]):
                self.drives_inertia = []
                self.drives_loads = []
                self.drives_powers = []
                for drive_number in range(self.manipulator.DoF):
                    self.drives_inertia.append(MatrixUtils.from_file(inertia_paths[drive_number]))
                    self.drives_loads.append(MatrixUtils.from_file(load_paths[drive_number]))
                    self.drives_powers.append(MatrixUtils.from_file(power_paths[drive_number]))
                self.logger.info('Найдены все необходимые сохранённые данные')
        else:
            self.drives_inertia = [
                np.empty(shape=(len(self.stage_plane_angles), len(self.times))) for _ in range(self.manipulator.DoF)
            ]
            self.drives_loads = [
                np.empty(shape=(len(self.stage_plane_angles), len(self.times))) for _ in range(self.manipulator.DoF)
            ]
            self.drives_powers = [
                np.empty(shape=(len(self.stage_plane_angles), len(self.times))) for _ in range(self.manipulator.DoF)
            ]
            for al_index in range(len(self.stage_plane_angles)):
                self.logger.info(f'Ведётся расчёт для {al_index} точки')
                for t_index in range(len(self.times)):
                    self.manipulator.q = tuple(
                        [self.drives_coords[dof][al_index, t_index] for dof in range(self.manipulator.DoF)],
                    )
                    inertia_matrix = self.manipulator.inertia_matrix
                    inertia_diagonal = np.diagonal(inertia_matrix)
                    speeds = np.array(
                        [self.drives_speeds[dof][al_index, t_index] for dof in range(self.manipulator.DoF)],
                    ).reshape(-1, 1)
                    accelerations = np.array(
                        [self.drives_accelerations[dof][al_index, t_index] for dof in range(self.manipulator.DoF)],
                    ).reshape(-1, 1)
                    forces = inertia_matrix @ accelerations + self.manipulator.get_coriolis_matrix(self.dt) @ speeds
                    powers = [
                        force * (speed + Motor.Defaults.T_EM * acceleration) / Motor.Defaults.EFFICIENCY
                        for force, speed, acceleration in zip(forces[:, 0], speeds[:, 0], accelerations[:, 0])
                    ]
                    for drive_number in range(self.manipulator.DoF):
                        self.drives_inertia[drive_number][al_index, t_index] = inertia_diagonal[drive_number]
                        self.drives_loads[drive_number][al_index, t_index] = forces[:, 0][drive_number]
                        self.drives_powers[drive_number][al_index, t_index] = powers[drive_number]
            for drive_number in range(self.manipulator.DoF):
                self.drives_inertia[drive_number][abs(self.drives_inertia[drive_number]) < 1e-7] = 0
                self.drives_loads[drive_number][abs(self.drives_loads[drive_number]) < 1e-7] = 0
                self.drives_powers[drive_number][abs(self.drives_powers[drive_number]) < 1e-7] = 0
            for i in range(self.manipulator.DoF):
                inertia_filename = f'{Paths.COORDS}/{Paths.INERTIA_FILENAME.format(i=i, steps=self.STEPS_AMOUNT)}'
                MatrixUtils.save_to_file(self.drives_inertia[i], inertia_filename)
                load_filename = f'{Paths.COORDS}/{Paths.LOAD_FILENAME.format(i=i, steps=self.STEPS_AMOUNT)}'
                MatrixUtils.save_to_file(self.drives_loads[i], load_filename)
                power_filename = f'{Paths.COORDS}/{Paths.POWER_FILENAME.format(i=i, steps=self.STEPS_AMOUNT)}'
                MatrixUtils.save_to_file(self.drives_powers[i], power_filename)
        for i in range(self.manipulator.DoF):
            self.logger.info(
                f'Границы инерционных параметров привода №{i + 1}: '
                f'{self.drives_inertia[i].min():0.5f} - {self.drives_inertia[i].max():0.5f} '
                f'{"кг*м^2" if self.manipulator.drives[i].is_rotational else "кг"}',
            )
            self.logger.info(
                f'Границы нагрузок привода №{i + 1}: '
                f'{self.drives_loads[i].min():0.5f} - {self.drives_loads[i].max():0.5f} '
                f'{"Н*м" if self.manipulator.drives[i].is_rotational else "Н"}',
            )
            self.logger.info(
                f'Границы мощностей привода №{i + 1}: '
                f'{self.drives_powers[i].min():0.5f} - {self.drives_powers[i].max():0.5f} '
                f'Вт',
            )
        if plot:
            self.plot_drives_loads()

    def plot_drives_loads(self) -> None:
        """Вывести все приводы в виде графиков."""
        if not hasattr(self, 'drives_inertia'):
            raise RequiredActionNotPerformedError('Сначала необходимо выполнить расчёт нагрузок приводов')
        for i in range(self.manipulator.DoF):
            is_rotational = self.manipulator.drives[i].is_rotational
            fig = plt.figure()
            plt.subplots_adjust(top=0.95, bottom=0.05, right=1, left=0, hspace=0, wspace=0)
            ax = fig.add_subplot(2, 2, 1, projection='3d')
            inertia_ax = MatrixUtils.plot(self.drives_inertia[i], self.times, self.stage_plane_angles, ax)
            inertia_ax.set_title(f'Инерция привода №{i + 1}')
            inertia_ax.set_xlabel('t, с')
            inertia_ax.set_ylabel(r'$\alpha_{ст}$, рад')
            inertia_ax.set_zlabel(f'${"J" if is_rotational else "m"}_{i + 1}$, {"$кг*м^2$" if is_rotational else "м"}')
            ax = fig.add_subplot(2, 2, 2, projection='3d')
            load_ax = MatrixUtils.plot(self.drives_loads[i], self.times, self.stage_plane_angles, ax)
            load_ax.set_title(f'Нагрузка на привод №{i + 1}')
            load_ax.set_xlabel('t, с')
            load_ax.set_ylabel(r'$\alpha_{ст}$, рад')
            load_ax.set_zlabel(rf'${"M" if is_rotational else "F"}_{i + 1}$, {"Н*м" if is_rotational else "Н"}')
            ax = fig.add_subplot(2, 1, 2, projection='3d')
            power_ax = MatrixUtils.plot(self.drives_powers[i], self.times, self.stage_plane_angles, ax)
            power_ax.set_title(f'Мощность №{i + 1}')
            power_ax.set_xlabel('t, с')
            power_ax.set_ylabel(r'$\alpha_{ст}$, рад')
            power_ax.set_zlabel(rf'$P_{i + 1}$, Вт')
        plt.show()

    def _check_drives(self, drives: tuple[Drive, ...] | None) -> TypeGuard[tuple[Drive]]:
        """Проверить наличие всех собранных двигателей.

        Args:
            drives: список собранных двигателей.

        Returns:
            Логическое значение в зависимости от того, собраны ли все двигатели.
        """
        return isinstance(drives, tuple) and all(isinstance(drive, Drive) for drive in drives)

    def select_drives(
        self,
        use_cached: bool = True,
        plot_gear_ratio: bool = False,
        select_ratio: bool = True,
        gear_ratio_criterio: Literal['torque', 'voltage', 'speed'] = 'torque',
        min_ratio: float = 1.2,
    ) -> None:
        """Выбрать двигатели."""
        if use_cached and os.path.exists(Paths.SELECTED_DRIVES):
            for drive, motor in zip(
                self.manipulator.drives,
                KUBOMotor.from_file(Paths.SELECTED_DRIVES),
            ):
                drive.motor = motor
            for drive_number, drive in enumerate(self.manipulator.drives):
                i1, i2 = drive.motor.get_optimal_gear_ratio_boarders(
                    [speed for row in self.drives_speeds[drive_number] for speed in row],
                    [acceleration for row in self.drives_accelerations[drive_number] for acceleration in row],
                    [load for row in self.drives_loads[drive_number] for load in row],
                )
                self.logger.info(f'Диапазон передаточных отношений: от {i1:0.5f} до {i2:0.5f}')
                optimal_ratios = drive.motor.get_optimal_gear_ratios(
                    i1,
                    i2,
                    [load for row in self.drives_loads[drive_number] for load in row],
                    [acceleration for row in self.drives_accelerations[drive_number] for acceleration in row],
                    [speed for row in self.drives_speeds[drive_number] for speed in row],
                    plot=plot_gear_ratio,
                )
                if select_ratio:
                    drive.motor.gearbox.i = optimal_ratios[gear_ratio_criterio]
                self.logger.info(f'Для привода {drive_number + 1} установлен двигатель: {drive}')
            return
        for drive_number, drive in enumerate(self.manipulator.drives):
            powers = self.drives_powers[drive_number].reshape((1, -1))[0]
            speeds = self.drives_speeds[drive_number].reshape((1, -1))[0]
            accelerations = self.drives_accelerations[drive_number].reshape((1, -1))[0]
            loads = self.drives_loads[drive_number].reshape((1, -1))[0]
            i1, i2 = drive.select_motor_from_points(powers, speeds, accelerations, loads, min_ratio=min_ratio)
            self.logger.info(f'Границы передаточного отношения: от {i1:0.5f} до {i2:0.5f}')
            optimal_ratios = drive.motor.get_optimal_gear_ratios(
                i1,
                i2,
                [load for row in self.drives_loads[drive_number] for load in row],
                [acceleration for row in self.drives_accelerations[drive_number] for acceleration in row],
                [speed for row in self.drives_speeds[drive_number] for speed in row],
                plot=plot_gear_ratio,
            )
            if select_ratio:
                drive.motor.gearbox.i = optimal_ratios[gear_ratio_criterio]
            self.logger.info(f'Для привода №{drive_number + 1} выбран двигатель {drive.motor}')
            self.manipulator.drives = tuple(
                [
                    drive if index == drive_number else original_drive
                    for index, original_drive in enumerate(self.manipulator.drives)
                ],
            )
        os.makedirs(os.path.dirname(Paths.SELECTED_DRIVES), exist_ok=True)
        with open(Paths.SELECTED_DRIVES, 'w') as file:
            file.write('\n'.join([motor.motor.file_line for motor in self.manipulator.drives]))

    def apply_corrections(
        self,
        dynamic_errors: Sequence[float],
        expected_settling_times: Sequence[float],
        by: Sequence[Literal['sin', 'step']],
        additional_db: list[int],
        use_cached_values: list[bool],
        plot_values: list[bool],
        refresh_values: list[bool],
    ) -> tuple[list[float], list[float]]:
        """Приманить коррекцию к приводам.

        Args:
            dynamic_errors: динамические ошибки системы.
            use_cached: использовать кэшированные значения.
            refresh: обновить рассчитанные значения.
            plot: выводить графики в процессе расчётов.
        """
        max_speeds = []
        max_accelerations = []
        if not self._check_drives(self.manipulator.drives):
            raise Exception('Не найдены двигатели')
        if any(use_cached_values) and os.path.exists(Paths.SELECTED_CORRECTIONS):
            with open(Paths.SELECTED_CORRECTIONS) as file:
                corrections_data = [[float(element) for element in line] for line in csv.reader(file)]
            serials: list[TransferFunction] = []
            parallels: list[TransferFunction] = []
            for drive, (Ks, Ts1, Ts2, Kz, Tz) in zip(self.manipulator.drives, corrections_data):
                serials.append(TransferFunction(K=Ks, numenator=[1, Ts1], denominator=[1, Ts2]))
                parallels.append(TransferFunction(K=Kz, denominator=[1, 2 * Tz, Tz**2]))
        for drive_number, drive in enumerate(self.manipulator.drives):
            self.logger.info(f'Применение коррекции к двигателю №{drive_number}')
            use_cached = use_cached_values[drive_number]
            plot = plot_values[drive_number]
            refresh = refresh_values[drive_number]
            dynamic_error = dynamic_errors[drive_number]
            max_load = abs(
                max(self.drives_inertia[drive_number].min(), self.drives_inertia[drive_number].max(), key=abs),
            )
            drive.motor.load = max_load
            self.logger.info(f'Передаточное отношение привода: {drive.motor.gearbox.i}')
            self.logger.info(f'Максимальная нагрузка двигателя: {drive.motor.load}')
            if plot:
                (drive.motor.linear_transfer_function * Integrator() ** 2).bode()
                # drive.step(max_time=expected_settling_times[drive_number] * 2, plot=plot)

            max_speed = abs(
                max(self.drives_speeds[drive_number].min(), self.drives_speeds[drive_number].max(), key=abs),
            )
            max_speeds.append(max_speed)
            max_acceleration = abs(
                max(
                    self.drives_accelerations[drive_number].min(),
                    self.drives_accelerations[drive_number].max(),
                    key=abs,
                ),
            )
            max_accelerations.append(max_acceleration)

            drive.LINEAR = True
            equivalent_sin, _, wr = drive.get_equivalent_sin(max_speed, max_acceleration)
            if plot:
                drive.custom_signal(
                    equivalent_sin,
                    max_time=1 / wr * 2 * pi * 3,
                    value_name=f'x(t), {"м" if drive.LINEAR else "рад"}',
                    title='Реакция системы на эквивалентный синус',
                    plot=plot,
                )
                drive.MEASURE = 'error'
                drive.custom_signal(
                    equivalent_sin,
                    max_time=1 / wr * 2 * pi * 3,
                    title='Динамическая ошибка системы',
                    value_name=f'x(t), {"м" if drive.LINEAR else "рад"}',
                    boarders={r'$\epsilon_{max}$': dynamic_error, r'$-\epsilon_{max}$': -dynamic_error},
                    plot=plot,
                )
                drive.MEASURE = 'output'
                drive.step(
                    expected_settling_times[drive_number] * 2,
                    value_name=f'x(t), {"м" if drive.LINEAR else "рад"}',
                    title='Реакция системы на ступенчатое воздействие',
                    plot=plot,
                )

            if use_cached or refresh:
                drive.parallel = parallels[drive_number]
                drive.serial = TransferFunction(K=serials[drive_number].K)
            if not use_cached or refresh:
                drive.apply_parallel_correction(
                    max_speed=max_speed,
                    max_acceleration=max_acceleration,
                    dynamic_error=dynamic_error,
                    middle_incline=-3,
                    middle_height_db=10,
                    additional_db=additional_db[drive_number],
                    plot=plot,
                )
            if plot:
                drive.custom_signal(
                    equivalent_sin,
                    max_time=1 / wr * 2 * pi * 3,
                    value_name=f'x(t), {"м" if drive.LINEAR else "рад"}',
                    title='Реакция системы на эквивалентный синус',
                    plot=plot,
                )
                drive.MEASURE = 'error'
                drive.custom_signal(
                    equivalent_sin,
                    max_time=1 / wr * 2 * pi * 3,
                    title='Динамическая ошибка системы',
                    value_name=f'x(t), {"м" if drive.LINEAR else "рад"}',
                    boarders={r'$\epsilon_{max}$': dynamic_error, r'$-\epsilon_{max}$': -dynamic_error},
                    plot=plot,
                )
                drive.MEASURE = 'output'
                drive.step(
                    expected_settling_times[drive_number] * 2,
                    title='Реакция системы на ступенчатое воздействие',
                    plot=plot,
                )

            # Построение графиков с нелинейностями
            drive.LINEAR = False
            if plot:
                drive.custom_signal(
                    equivalent_sin,
                    max_time=1 / wr * 2 * pi * 3,
                    value_name=f'x(t), {"м" if drive.LINEAR else "рад"}',
                    title='Реакция системы на эквивалентный синус',
                    plot=plot,
                )
                drive.MEASURE = 'error'
                drive.custom_signal(
                    equivalent_sin,
                    max_time=1 / wr * 2 * pi * 3,
                    title='Динамическая ошибка системы',
                    value_name=f'x(t), {"м" if drive.LINEAR else "рад"}',
                    boarders={r'$\epsilon_{max}$': dynamic_error, r'$-\epsilon_{max}$': -dynamic_error},
                    plot=plot,
                )
                drive.MEASURE = 'output'
                drive.step(
                    expected_settling_times[drive_number] * 2,
                    title='Реакция системы на ступенчатое воздействие',
                    value_name=f'x(t), {"м" if drive.LINEAR else "рад"}',
                    plot=plot,
                )
            if not drive.serial:
                raise Exception('Не задана последовательная коррекция')

            if use_cached or refresh:
                drive.serial = serials[drive_number]
            if not use_cached or refresh:
                if by[drive_number] == 'step':
                    drive.apply_serial_correction(
                        plot=plot,
                        # custom_signal=equivalent_sin,
                        tf_type=(
                            serials[drive_number]
                            if use_cached
                            else TransferFunction(drive.serial.K, [1, 1.01], [1, 1.02])
                        ),
                        max_time=expected_settling_times[drive_number] * 2,
                        rise_time=expected_settling_times[drive_number],
                        overshoot=0,
                        undershoot=0.05,
                        skip_optimizing=False,
                    )
                else:
                    drive.apply_serial_correction(
                        plot=plot,
                        custom_signal=equivalent_sin,
                        tf_type=(
                            serials[drive_number]
                            if use_cached
                            else TransferFunction(drive.serial.K, [1, 1.01], [1, 1.02])
                        ),
                        max_time=1 / wr * 2 * pi * 6,
                        rise_time=expected_settling_times[drive_number],
                        overshoot=dynamic_error,
                        undershoot=dynamic_error,
                        skip_optimizing=False,
                    )

            if plot:
                drive.MEASURE = 'output'
                drive.custom_signal(
                    equivalent_sin,
                    max_time=1 / wr * 2 * pi * 3,
                    value_name=f'x(t), {"м" if drive.LINEAR else "рад"}',
                    title='Реакция системы на эквивалентный синус',
                    plot=plot,
                )
                drive.MEASURE = 'error'
                drive.custom_signal(
                    equivalent_sin,
                    max_time=1 / wr * 2 * pi * 3,
                    title='Динамическая ошибка системы',
                    value_name=f'x(t), {"м" if drive.LINEAR else "рад"}',
                    boarders={r'$\epsilon_{max}$': 0.05, r'$-\epsilon_{max}$': -0.05},
                    plot=plot,
                )
                drive.MEASURE = 'output'
                drive.step(
                    expected_settling_times[drive_number] * 2,
                    title='Реакция системы на ступенчатое воздействие',
                    value_name=f'x(t), {"м" if drive.LINEAR else "рад"}',
                    plot=plot,
                )
                drive.linear.bode()
        os.makedirs(os.path.dirname(Paths.SELECTED_CORRECTIONS), exist_ok=True)
        with open(Paths.SELECTED_CORRECTIONS, 'w') as file:
            file.write(
                '\n'.join(
                    [
                        ','.join(
                            [
                                str(motor.serial.K),
                                str(motor.serial.numenator[1]),
                                str(motor.serial.denominator[1]),
                                str(motor.parallel.K),
                                str(motor.parallel.denominator[1] / 2),
                            ],
                        )
                        for motor in self.manipulator.drives
                    ],
                ),
            )
        return max_speeds, max_accelerations

    @property
    def urdf(self) -> URDF:
        """Получить представление системы в URDF."""
        world = Link(
            'base_link',
            lengths=(0, 0, 0),
            angles=(0, pi / 2, 0),
            is_abstract=True,
        )
        space_craft = Link(
            'space_craft',
            lengths=(0, 0, SpaceCraftData.LENGTH / 2),
            angles=(0, -pi / 2, 0),
            bodies=[
                Cylinder(
                    mass=SpaceCraftData.MASS,
                    length=SpaceCraftData.LENGTH,
                    radius=SpaceCraftData.RADIUS,
                    material=Colors.SPACE_CRAFT,
                ),
            ],
        )
        free_floating_spacecraft = Drive(
            'free_floating_kau_joint',
            type='fixed',
            parent=world,
            child=space_craft,
        )
        L1_MAX = sum(LinksData.L[0]) + LinksData.LB * 3 + LinksData.LD * 2
        L2_MAX = LinksData.LD / 2 + LinksData.L[1]
        S = L1_MAX + L2_MAX + StageData.L / 2 - StageData.L_NOZZLE

        stage_position = Link(
            'stage_position',
            lengths=(0, 0, S + SpaceCraftData.LENGTH / 2),
        )
        stage_position_joint = Drive(
            'stage_position_joint',
            type='fixed',
            parent=world,
            child=stage_position,
        )
        # base = Link(
        #     'base',
        #     lengths=(0, 0, 0),
        #     angles=(0, 0, 0),
        # )
        # default_orientation = Drive(
        #     'default_orientation',
        #     parent=world,
        #     child=base,
        #     type='fixed',
        # )
        self.manipulator.drives[0].parent = space_craft
        self.stage.drives[0].parent = stage_position
        return URDF(
            'KAU',
            materials=list(
                {
                    body.visual.material
                    for link in [space_craft, *self.manipulator.links, *self.stage.links]
                    for body in link.bodies
                    if body.visual and body.visual.material
                },
            ),
            links=[
                world.urdf,
                space_craft.urdf,
                stage_position.urdf,
                *[link.urdf for link in self.manipulator._urdf_links],
                *[link.urdf for link in self.stage.links],
            ],
            joints=[
                stage_position_joint.urdf,
                free_floating_spacecraft.urdf,
                *[drive.urdf for drive in self.manipulator._urdf_drives],
                *[drive.urdf for drive in self.stage.drives],
            ],
            gazebo=[
                Gazebo(
                    plugin=[
                        Plugin(
                            filename='ignition-gazebo-joint-state-publisher-system',
                            name='ignition::gazebo::systems::JointStatePublisher',
                            values=[('topic', 'joint_states')],
                        ),
                        Plugin(
                            filename='ignition-gazebo-joint-position-controller-system',
                            name='ignition::gazebo::systems::JointPositionController',
                            values=[
                                ('joint_name', drive.name)
                                for drive in [*self.manipulator.drives, *self.stage.drives]
                                if not drive.depends_on
                            ],
                        ),
                    ],
                ),
            ],
        )
