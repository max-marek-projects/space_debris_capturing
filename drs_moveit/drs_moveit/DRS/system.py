"""Model of the spacecraft, manipulator and stage."""

import csv
import pathlib
from collections.abc import Sequence
from math import asin, atan, ceil, cos, pi, sin
from typing import Literal

import numpy as np
from matplotlib import pyplot as plt
from numpy.typing import NDArray

from drs_moveit.pymath.bodies import ComplexBody, Cylinder, HollowCylinder
from drs_moveit.pymath.math import MatrixUtils
from drs_moveit.pymath.math.transfer_functions import Integrator, TransferFunction
from drs_moveit.pymath.math.utils import ensure_zeros
from drs_moveit.pymath.robotics import Drive, KUBOMotor, Motor
from drs_moveit.pymath.robotics.manipulator import Link
from drs_moveit.pymath.urdf import Gazebo, Origin, Plugin, Robot
from drs_moveit.pymath.utils import LoggerHandler

from .config import Colors, LinksData, Paths, SpaceCraftData, StageData, Times
from .coords import QShoulder, QTranslational, QWrist
from .exceptions import CoordinateOutOfBoundsError, RequiredActionNotPerformedError
from .manipulator import DRSManipulator
from .stage import Stage


class DRS(ComplexBody):
    """Debris removal spacecraft."""

    def __init__(self) -> None:
        """Initialize the debris removal spacecraft."""
        super().__init__(
            'DRS',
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


class DRSSystem(LoggerHandler):
    """Spacecraft system."""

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

    def __init__(self, nozzle_mesh_path: str) -> None:
        """Initialize the spacecraft, manipulator and stage."""
        super().__init__()
        self.nozzle_mesh_path = nozzle_mesh_path
        self.manipulator = DRSManipulator()
        self.stage = Stage(
            nozzle_mesh_path,
            np.array([[16.8 + StageData.L - StageData.L_NOZZLE], [0], [0]]),
        )

    def get_drives_coords(self, use_cached: bool = False, plot: bool = False) -> None:
        """Compute joint coordinates.

        Raises:
            CoordinateOutOfBoundsError: A joint exceeds its travel limits.
        """
        cache = pathlib.Path(Paths.COORDS) / f'{self.STEPS_AMOUNT}x{self.STAGE_ANGLES_AMOUNT}'
        cache.mkdir(exist_ok=True, parents=True)
        coords_paths = [
            f'{cache}/{Paths.COORDS_FILENAME.format(i=i, steps=self.STEPS_AMOUNT)}' for i in range(self.manipulator.dof)
        ]
        speeds_paths = [
            f'{cache}/{Paths.SPEEDS_FILENAME.format(i=i, steps=self.STEPS_AMOUNT)}' for i in range(self.manipulator.dof)
        ]
        accelerations_paths = [
            f'{cache}/{Paths.ACCELERATIONS_FILENAME.format(i=i, steps=self.STEPS_AMOUNT)}'
            for i in range(self.manipulator.dof)
        ]
        stage_plane_path = f'{cache}/{Paths.STAGE_PLANE_ANGLES}'
        stage_angles_path = f'{cache}/{Paths.STAGE_ANGLES}'
        times_path = f'{cache}/{Paths.TIMES}'
        self.dt = Times.CAPTURE / self.STEPS_AMOUNT
        if use_cached and all(
            pathlib.Path(path).exists()
            for path in [
                stage_plane_path,
                stage_angles_path,
                times_path,
                *coords_paths,
                *speeds_paths,
                *accelerations_paths,
            ]
        ):
            self.drives_coords = [MatrixUtils.from_file(path) for path in coords_paths]
            self.drives_speeds = [MatrixUtils.from_file(path) for path in speeds_paths]
            self.drives_accelerations = [MatrixUtils.from_file(path) for path in accelerations_paths]
            self.logger.info('Found all required cached data')
            self.stage_plane_angles = MatrixUtils.from_file(stage_plane_path)[0]
            self.times = MatrixUtils.from_file(times_path)[0]
            self.stage_angles = MatrixUtils.from_file(stage_angles_path)
        else:
            phi0 = (Times.CAPTURE - Times.POSITIONING) * StageData.SPEED

            def phi(t: float) -> float:
                return phi0 - StageData.SPEED * (t - Times.POSITIONING)

            initial_radius = StageData.L / 2
            r_final = StageData.L / 2 - StageData.L_NOZZLE
            v0 = 2 * (initial_radius - r_final) / (Times.CAPTURE - Times.POSITIONING)
            a = v0 / (Times.CAPTURE - Times.POSITIONING)

            def radius(t: float) -> float:
                return initial_radius - v0 * (t - Times.POSITIONING) + a * (t - Times.POSITIONING) ** 2 / 2

            l1_max = sum(LinksData.L[0]) + LinksData.LB * 3 + LinksData.LD * 2
            l2_max = LinksData.LD / 2 + LinksData.L[1]
            separation = l1_max + l2_max + StageData.L / 2 - StageData.L_NOZZLE
            l1_min = LinksData.LD * 2 + LinksData.L[0][0] + LinksData.LB

            # Create the grid
            dal = pi / 2 / self.STAGE_ANGLES_AMOUNT
            self.stage_plane_angles = np.array([number * dal for number in range(ceil(self.STAGE_ANGLES_AMOUNT + 1))])
            MatrixUtils.save_to_file(np.array([self.stage_plane_angles]), stage_plane_path)
            self.times = np.array([number * self.dt for number in range(ceil(self.STEPS_AMOUNT + 1))])
            MatrixUtils.save_to_file(np.array([self.times]), times_path)

            self.stage_angles = np.empty(shape=[len(self.stage_plane_angles), len(self.times)])
            self.drives_coords = [
                np.empty(shape=(len(self.stage_plane_angles), len(self.times))) for _ in range(self.manipulator.dof)
            ]

            def joint_profiles(al_i: float) -> tuple[QShoulder, QShoulder, QTranslational, QWrist, QWrist]:
                phi_alignment = phi(Times.ALIGNMENT)
                r_alignment = radius(Times.ALIGNMENT) + l2_max

                q1 = QShoulder(
                    get_initial_position=lambda al_st: atan(
                        initial_radius * sin(phi0) * cos(al_st) / (separation - initial_radius * cos(phi0))
                    ),
                    get_aligned_position=lambda al_st: atan(
                        r_alignment * sin(phi_alignment) * cos(al_st) / (separation - r_alignment * cos(phi_alignment)),
                    ),
                )
                q1.stage_angle = al_i
                q2 = QShoulder(
                    get_initial_position=lambda al_st: atan(
                        initial_radius
                        * sin(phi0)
                        * sin(al_st)
                        * cos(q1.initial_position)
                        / (separation - initial_radius * cos(phi0)),
                    ),
                    get_aligned_position=lambda al_st: atan(
                        r_alignment
                        * sin(phi_alignment)
                        * sin(al_st)
                        * cos(q1.aligned_position)
                        / (separation - r_alignment * cos(phi_alignment)),
                    ),
                )
                q2.stage_angle = al_i
                q3 = QTranslational(
                    get_initial_position=lambda al_st: (
                        (separation - initial_radius * cos(phi0))
                        / (cos(q1.initial_position) * cos(q2.initial_position))
                        - l1_min
                        - l2_max
                    ),
                    get_aligned_position=lambda al_st: (
                        (separation - r_alignment * cos(phi_alignment))
                        / (cos(q1.aligned_position) * cos(q2.aligned_position))
                        - l1_min
                    ),
                    final_position=self.manipulator.drives[2].bounds[1],
                )
                q3.stage_angle = al_i
                q4 = QWrist(
                    get_initial_position=lambda al_st: q2.initial_position,
                    get_aligned_position=lambda al_st: (
                        q2.aligned_position
                        + atan(
                            r_alignment
                            * sin(phi_alignment)
                            * sin(al_st)
                            / (
                                separation * cos(q1.aligned_position)
                                - (separation - r_alignment * cos(phi_alignment)) / cos(q1.aligned_position)
                            ),
                        )
                    ),
                )
                q4.stage_angle = al_i
                q5 = QWrist(
                    get_initial_position=lambda al_st: q1.initial_position,
                    get_aligned_position=lambda al_st: asin(separation * sin(q1.aligned_position) / r_alignment),
                )
                q5.stage_angle = al_i
                return q1, q2, q3, q4, q5

            for al_index, al_i in enumerate(self.stage_plane_angles):
                self.logger.info(f'Computing motion for angle {al_i} rad')
                phi_stage = []
                q: list[list[float]] = [[] for _ in range(self.manipulator.dof)]
                profiles = joint_profiles(al_i)
                for t_i in self.times:
                    for index, q_i in enumerate(profiles):
                        q_value = q_i(t_i)
                        if round(q_value, 4) < self.manipulator.drives[index].bounds[0]:
                            raise CoordinateOutOfBoundsError(
                                f'Joint coordinate #{index + 1} {q_value} below the lower limit '
                                f'{self.manipulator.drives[index].bounds[0]}',
                            )
                        if round(q_value, 4) > self.manipulator.drives[index].bounds[1]:
                            raise CoordinateOutOfBoundsError(
                                f'Joint coordinate #{index + 1} {q_value} above the upper limit '
                                f'{self.manipulator.drives[index].bounds[1]}',
                            )
                        q[index].append(q_value)
                    phi_stage.append(phi(t_i))

                self.stage_angles[al_index, :] = phi_stage
                for i in range(self.manipulator.dof):
                    self.drives_coords[i][al_index, :] = q[i]
            MatrixUtils.save_to_file(self.stage_angles, stage_angles_path)
            for i in range(len(self.drives_coords)):
                ensure_zeros(self.drives_coords[i])
                MatrixUtils.save_to_file(self.drives_coords[i], coords_paths[i])

            self.logger.info('Calculation complete')
            self.drives_speeds = [
                np.array([np.gradient(coords, self.dt) for coords in drive_coords])
                for drive_coords in self.drives_coords
            ]
            for i in range(len(self.drives_speeds)):
                ensure_zeros(self.drives_speeds[i])
                MatrixUtils.save_to_file(self.drives_speeds[i], speeds_paths[i])

            self.logger.info('Computed motor speeds')
            self.drives_accelerations = [
                np.array([np.gradient(speeds, self.dt) for speeds in drive_speeds])
                for drive_speeds in self.drives_speeds
            ]
            for i in range(len(self.drives_accelerations)):
                ensure_zeros(self.drives_accelerations[i])
                MatrixUtils.save_to_file(self.drives_accelerations[i], accelerations_paths[i])
            self.logger.info('Computed motor accelerations')
        self.stage_speeds = np.gradient(self.stage_angles, self.dt, axis=1)
        self.stage_acceleration = np.gradient(self.stage_speeds, self.dt, axis=1)
        for i in range(self.manipulator.dof):
            self.logger.info(
                f'Joint position limits #{i + 1}: '
                f'{self.drives_coords[i].min():0.5f} - {self.drives_coords[i].max():0.5f} '
                f'{"rad" if self.manipulator.drives[i].is_rotational else "m"}',
            )
            self.logger.info(
                f'Joint speed limits #{i + 1}: '
                f'{self.drives_speeds[i].min():0.5f} - {self.drives_speeds[i].max():0.5f} '
                f'{"rad" if self.manipulator.drives[i].is_rotational else "m"}/s',
            )
            self.logger.info(
                f'Joint acceleration limits #{i + 1}: '
                f'{self.drives_accelerations[i].min():0.5f} - {self.drives_accelerations[i].max():0.5f} '
                f'{"rad" if self.manipulator.drives[i].is_rotational else "m"}/s^2',
            )
        if plot:
            self.plot_drives_coords()

    def plot_drives_coords(self) -> None:
        """Plot all joint profiles.

        Raises:
            RequiredActionNotPerformedError: Compute joint coordinates first.
        """
        if not hasattr(self, 'drives_coords'):
            raise RequiredActionNotPerformedError('Compute joint coordinates first')
        for i in range(self.manipulator.dof):
            is_rotational = self.manipulator.drives[i].is_rotational
            fig = plt.figure()
            plt.subplots_adjust(top=0.95, bottom=0.05, right=1, left=0, hspace=0, wspace=0)
            ax = fig.add_subplot(2, 2, 1, projection='3d')
            coord_ax = MatrixUtils.plot(self.drives_coords[i], self.times, self.stage_plane_angles, ax)
            coord_ax.set_title(f'Joint coordinate #{i + 1}')
            coord_ax.set_xlabel('t, s')
            coord_ax.set_ylabel(r'$\alpha_{stage}$, rad')
            coord_ax.set_zlabel(f'$q_{i + 1}$, {"rad" if is_rotational else "m"}')
            ax = fig.add_subplot(2, 2, 2, projection='3d')
            speed_ax = MatrixUtils.plot(self.drives_speeds[i], self.times, self.stage_plane_angles, ax)
            speed_ax.set_title(f'Joint speed #{i + 1}')
            speed_ax.set_xlabel('t, s')
            speed_ax.set_ylabel(r'$\alpha_{stage}$, rad')
            speed_ax.set_zlabel(rf'$\dot{{q_{i + 1}}}$, {"rad" if is_rotational else "m"}/s')
            ax = fig.add_subplot(2, 1, 2, projection='3d')
            power_ax = MatrixUtils.plot(self.drives_accelerations[i], self.times, self.stage_plane_angles, ax)
            power_ax.set_title(f'Joint acceleration #{i + 1}')
            power_ax.set_xlabel('t, s')
            power_ax.set_ylabel(r'$\alpha_{stage}$, rad')
            power_ax.set_zlabel(rf'$\ddot{{q_{i + 1}}}$, {"rad" if is_rotational else "m"}/$s^2$')
        plt.show()

    def get_drives_loads(self, use_cached: bool = False, plot: bool = False) -> None:
        """Calculate motor power at each sample.

        Raises:
            RequiredActionNotPerformedError: Compute drive parameters first.
        """
        if not hasattr(self, 'drives_coords'):
            raise RequiredActionNotPerformedError('Compute drive parameters first')
        cache = pathlib.Path(Paths.COORDS) / f'{self.STEPS_AMOUNT}x{self.STAGE_ANGLES_AMOUNT}'
        cache.mkdir(exist_ok=True, parents=True)
        inertia_paths = [
            f'{cache}/{Paths.INERTIA_FILENAME.format(i=i, steps=self.STEPS_AMOUNT)}'
            for i in range(self.manipulator.dof)
        ]
        load_paths = [
            f'{cache}/{Paths.LOAD_FILENAME.format(i=i, steps=self.STEPS_AMOUNT)}' for i in range(self.manipulator.dof)
        ]
        power_paths = [
            f'{cache}/{Paths.POWER_FILENAME.format(i=i, steps=self.STEPS_AMOUNT)}' for i in range(self.manipulator.dof)
        ]
        if use_cached and all(pathlib.Path(path).exists() for path in [*inertia_paths, *load_paths, *power_paths]):
            self.drives_inertia = []
            self.drives_loads = []
            self.drives_powers = []
            for drive_number in range(self.manipulator.dof):
                self.drives_inertia.append(MatrixUtils.from_file(inertia_paths[drive_number]))
                self.drives_loads.append(MatrixUtils.from_file(load_paths[drive_number]))
                self.drives_powers.append(MatrixUtils.from_file(power_paths[drive_number]))
            self.logger.info('Found all required cached data')
        else:
            self.drives_inertia = [
                np.empty(shape=(len(self.stage_plane_angles), len(self.times))) for _ in range(self.manipulator.dof)
            ]
            self.drives_loads = [
                np.empty(shape=(len(self.stage_plane_angles), len(self.times))) for _ in range(self.manipulator.dof)
            ]
            self.drives_powers = [
                np.empty(shape=(len(self.stage_plane_angles), len(self.times))) for _ in range(self.manipulator.dof)
            ]
            for al_index in range(len(self.stage_plane_angles)):
                self.logger.info(f'Computing sample {al_index} points')
                for t_index in range(len(self.times)):
                    self.manipulator.q = tuple(
                        [self.drives_coords[dof][al_index, t_index] for dof in range(self.manipulator.dof)],
                    )
                    inertia_matrix = self.manipulator.inertia_matrix
                    inertia_diagonal = np.diagonal(inertia_matrix)
                    speeds = np.array(
                        [self.drives_speeds[dof][al_index, t_index] for dof in range(self.manipulator.dof)],
                    ).reshape(-1, 1)
                    accelerations = np.array(
                        [self.drives_accelerations[dof][al_index, t_index] for dof in range(self.manipulator.dof)],
                    ).reshape(-1, 1)
                    forces = inertia_matrix @ accelerations + self.manipulator.get_coriolis_matrix(self.dt) @ speeds
                    powers = [
                        force * (speed + Motor.Defaults.T_EM * acceleration) / Motor.Defaults.EFFICIENCY
                        for force, speed, acceleration in zip(
                            forces[:, 0], speeds[:, 0], accelerations[:, 0], strict=False
                        )
                    ]
                    for drive_number in range(self.manipulator.dof):
                        self.drives_inertia[drive_number][al_index, t_index] = inertia_diagonal[drive_number]
                        self.drives_loads[drive_number][al_index, t_index] = forces[:, 0][drive_number]
                        self.drives_powers[drive_number][al_index, t_index] = powers[drive_number]
            for drive_number in range(self.manipulator.dof):
                self.drives_inertia[drive_number][abs(self.drives_inertia[drive_number]) < 1e-7] = 0
                self.drives_loads[drive_number][abs(self.drives_loads[drive_number]) < 1e-7] = 0
                self.drives_powers[drive_number][abs(self.drives_powers[drive_number]) < 1e-7] = 0
            for i in range(self.manipulator.dof):
                MatrixUtils.save_to_file(self.drives_inertia[i], inertia_paths[i])
                MatrixUtils.save_to_file(self.drives_loads[i], load_paths[i])
                MatrixUtils.save_to_file(self.drives_powers[i], power_paths[i])
        for i in range(self.manipulator.dof):
            self.logger.info(
                f'Drive inertia limits #{i + 1}: '
                f'{self.drives_inertia[i].min():0.5f} - {self.drives_inertia[i].max():0.5f} '
                f'{"kg*m^2" if self.manipulator.drives[i].is_rotational else "kg"}',
            )
            self.logger.info(
                f'Drive load limits #{i + 1}: '
                f'{self.drives_loads[i].min():0.5f} - {self.drives_loads[i].max():0.5f} '
                f'{"N*m" if self.manipulator.drives[i].is_rotational else "N"}',
            )
            self.logger.info(
                f'Drive power limits #{i + 1}: '
                f'{self.drives_powers[i].min():0.5f} - {self.drives_powers[i].max():0.5f} '
                f'W',
            )
        if plot:
            self.plot_drives_loads()

    def plot_drives_loads(self) -> None:
        """Plot all joint profiles.

        Raises:
            RequiredActionNotPerformedError: Compute drive loads first.
        """
        if not hasattr(self, 'drives_inertia'):
            raise RequiredActionNotPerformedError('Compute drive loads first')
        for i in range(self.manipulator.dof):
            is_rotational = self.manipulator.drives[i].is_rotational
            fig = plt.figure()
            plt.subplots_adjust(top=0.95, bottom=0.05, right=1, left=0, hspace=0, wspace=0)
            ax = fig.add_subplot(2, 2, 1, projection='3d')
            inertia_ax = MatrixUtils.plot(self.drives_inertia[i], self.times, self.stage_plane_angles, ax)
            inertia_ax.set_title(f'Drive inertia #{i + 1}')
            inertia_ax.set_xlabel('t, s')
            inertia_ax.set_ylabel(r'$\alpha_{stage}$, rad')
            inertia_ax.set_zlabel(f'${"J" if is_rotational else "m"}_{i + 1}$, {"$kg*m^2$" if is_rotational else "m"}')
            ax = fig.add_subplot(2, 2, 2, projection='3d')
            load_ax = MatrixUtils.plot(self.drives_loads[i], self.times, self.stage_plane_angles, ax)
            load_ax.set_title(f'Drive load #{i + 1}')
            load_ax.set_xlabel('t, s')
            load_ax.set_ylabel(r'$\alpha_{stage}$, rad')
            load_ax.set_zlabel(rf'${"M" if is_rotational else "F"}_{i + 1}$, {"N*m" if is_rotational else "N"}')
            ax = fig.add_subplot(2, 1, 2, projection='3d')
            power_ax = MatrixUtils.plot(self.drives_powers[i], self.times, self.stage_plane_angles, ax)
            power_ax.set_title(f'Power #{i + 1}')
            power_ax.set_xlabel('t, s')
            power_ax.set_ylabel(r'$\alpha_{stage}$, rad')
            power_ax.set_zlabel(rf'$P_{i + 1}$, W')
        plt.show()

    def _check_drives(self, drives: tuple[Drive, ...] | None) -> bool:
        """Check that all motors are assembled.

        Args:
            drives: list of assembled motors.

        Returns:
            Boolean indicating whether, all motors are assembled.
        """
        return isinstance(drives, tuple) and all(isinstance(drive, Drive) for drive in drives)

    def select_drives(
        self,
        use_cached: bool = True,
        plot_gear_ratio: bool = False,
        select_ratio: bool = True,
        gear_ratio_criterion: Literal['torque', 'voltage', 'speed'] = 'torque',
        min_ratio: float = 1.2,
    ) -> None:
        """Select motors."""
        if use_cached and pathlib.Path(Paths.SELECTED_DRIVES).exists():
            for drive, motor in zip(
                self.manipulator.drives,
                KUBOMotor.from_file(Paths.SELECTED_DRIVES),
                strict=False,
            ):
                drive.motor = motor
            for drive_number, drive in enumerate(self.manipulator.drives):
                i1, i2 = drive.motor.get_optimal_gear_ratio_bounds(
                    [speed for row in self.drives_speeds[drive_number] for speed in row],
                    [acceleration for row in self.drives_accelerations[drive_number] for acceleration in row],
                    [load for row in self.drives_loads[drive_number] for load in row],
                )
                self.logger.info(f'Gear ratio range: from {i1:0.5f} to {i2:0.5f}')
                optimal_ratios = drive.motor.get_optimal_gear_ratios(
                    i1,
                    i2,
                    [load for row in self.drives_loads[drive_number] for load in row],
                    [acceleration for row in self.drives_accelerations[drive_number] for acceleration in row],
                    [speed for row in self.drives_speeds[drive_number] for speed in row],
                    plot=plot_gear_ratio,
                )
                if select_ratio:
                    drive.motor.gearbox.i = optimal_ratios[gear_ratio_criterion]
                self.logger.info(f'For drive {drive_number + 1} installed motor: {drive}')
            return
        for drive_number, drive in enumerate(self.manipulator.drives):
            powers = self.drives_powers[drive_number].reshape((1, -1))[0]
            speeds = self.drives_speeds[drive_number].reshape((1, -1))[0]
            accelerations = self.drives_accelerations[drive_number].reshape((1, -1))[0]
            loads = self.drives_loads[drive_number].reshape((1, -1))[0]
            i1, i2 = drive.select_motor_from_points(powers, speeds, accelerations, loads, min_ratio=min_ratio)
            self.logger.info(f'Gear ratio limits: from {i1:0.5f} to {i2:0.5f}')
            optimal_ratios = drive.motor.get_optimal_gear_ratios(
                i1,
                i2,
                [load for row in self.drives_loads[drive_number] for load in row],
                [acceleration for row in self.drives_accelerations[drive_number] for acceleration in row],
                [speed for row in self.drives_speeds[drive_number] for speed in row],
                plot=plot_gear_ratio,
            )
            if select_ratio:
                drive.motor.gearbox.i = optimal_ratios[gear_ratio_criterion]
            self.logger.info(f'For drive #{drive_number + 1} selected motor {drive.motor}')
            self.manipulator.drives = tuple(
                [
                    drive if index == drive_number else original_drive
                    for index, original_drive in enumerate(self.manipulator.drives)
                ],
            )
        pathlib.Path(Paths.SELECTED_DRIVES).parent.mkdir(exist_ok=True, parents=True)
        with pathlib.Path(Paths.SELECTED_DRIVES).open('w') as file:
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
        """Apply drive compensation.

        Args:
            additional_db: extra gain margin in decibels.
            by: reference signal for each drive.
            expected_settling_times: target settling time for each drive.
            plot_values: whether to plot each response.
            refresh_values: whether to recompute each response.
            use_cached_values: whether to use cached compensation for each drive.
            dynamic_errors: dynamic system errors.

        Returns:
            Maximum speeds and accelerations for each drive.

        Raises:
            RuntimeError: Missing motors or series compensation.
        """
        max_speeds = []
        max_accelerations = []
        if not self._check_drives(self.manipulator.drives):
            raise RuntimeError('No motors found')
        if any(use_cached_values) and pathlib.Path(Paths.SELECTED_CORRECTIONS).exists():
            with pathlib.Path(Paths.SELECTED_CORRECTIONS).open() as file:
                corrections_data = [[float(element) for element in line] for line in csv.reader(file)]
            serials: list[TransferFunction] = []
            parallels: list[TransferFunction] = []
            for _drive, (ks, ts1, ts2, kz, tz) in zip(self.manipulator.drives, corrections_data, strict=False):
                serials.append(TransferFunction(gain=ks, numerator=[1, ts1], denominator=[1, ts2]))
                parallels.append(TransferFunction(gain=kz, denominator=[1, 2 * tz, tz**2]))
        for drive_number, drive in enumerate(self.manipulator.drives):
            self.logger.info(f'Applying compensation to motor #{drive_number}')
            use_cached = use_cached_values[drive_number]
            plot = plot_values[drive_number]
            refresh = refresh_values[drive_number]
            dynamic_error = dynamic_errors[drive_number]
            max_load = abs(
                max(self.drives_inertia[drive_number].min(), self.drives_inertia[drive_number].max(), key=abs),
            )
            drive.motor.load = max_load
            self.logger.info(f'Drive gear ratio: {drive.motor.gearbox.i}')
            self.logger.info(f'Maximum motor load: {drive.motor.load}')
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
                    value_name=f'x(t), {"m" if drive.LINEAR else "rad"}',
                    title='System response to an equivalent sinusoid',
                    plot=plot,
                )
                drive.measure = 'error'
                drive.custom_signal(
                    equivalent_sin,
                    max_time=1 / wr * 2 * pi * 3,
                    title='Dynamic system error',
                    value_name=f'x(t), {"m" if drive.LINEAR else "rad"}',
                    bounds={r'$\epsilon_{max}$': dynamic_error, r'$-\epsilon_{max}$': -dynamic_error},
                    plot=plot,
                )
                drive.measure = 'output'
                drive.step(
                    expected_settling_times[drive_number] * 2,
                    value_name=f'x(t), {"m" if drive.LINEAR else "rad"}',
                    title='System step response',
                    plot=plot,
                )

            if use_cached or refresh:
                drive.parallel = parallels[drive_number]
                drive.serial = TransferFunction(gain=serials[drive_number].gain)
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
                    value_name=f'x(t), {"m" if drive.LINEAR else "rad"}',
                    title='System response to an equivalent sinusoid',
                    plot=plot,
                )
                drive.measure = 'error'
                drive.custom_signal(
                    equivalent_sin,
                    max_time=1 / wr * 2 * pi * 3,
                    title='Dynamic system error',
                    value_name=f'x(t), {"m" if drive.LINEAR else "rad"}',
                    bounds={r'$\epsilon_{max}$': dynamic_error, r'$-\epsilon_{max}$': -dynamic_error},
                    plot=plot,
                )
                drive.measure = 'output'
                drive.step(
                    expected_settling_times[drive_number] * 2,
                    title='System step response',
                    plot=plot,
                )

            # Plotting nonlinear effects
            drive.LINEAR = False
            if plot:
                drive.custom_signal(
                    equivalent_sin,
                    max_time=1 / wr * 2 * pi * 3,
                    value_name=f'x(t), {"m" if drive.LINEAR else "rad"}',
                    title='System response to an equivalent sinusoid',
                    plot=plot,
                )
                drive.measure = 'error'
                drive.custom_signal(
                    equivalent_sin,
                    max_time=1 / wr * 2 * pi * 3,
                    title='Dynamic system error',
                    value_name=f'x(t), {"m" if drive.LINEAR else "rad"}',
                    bounds={r'$\epsilon_{max}$': dynamic_error, r'$-\epsilon_{max}$': -dynamic_error},
                    plot=plot,
                )
                drive.measure = 'output'
                drive.step(
                    expected_settling_times[drive_number] * 2,
                    title='System step response',
                    value_name=f'x(t), {"m" if drive.LINEAR else "rad"}',
                    plot=plot,
                )
            if not drive.serial:
                raise RuntimeError('Series compensation is undefined')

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
                            else TransferFunction(drive.serial.gain, [1, 1.01], [1, 1.02])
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
                            else TransferFunction(drive.serial.gain, [1, 1.01], [1, 1.02])
                        ),
                        max_time=1 / wr * 2 * pi * 6,
                        rise_time=expected_settling_times[drive_number],
                        overshoot=dynamic_error,
                        undershoot=dynamic_error,
                        skip_optimizing=False,
                    )

            if plot:
                drive.measure = 'output'
                drive.custom_signal(
                    equivalent_sin,
                    max_time=1 / wr * 2 * pi * 3,
                    value_name=f'x(t), {"m" if drive.LINEAR else "rad"}',
                    title='System response to an equivalent sinusoid',
                    plot=plot,
                )
                drive.measure = 'error'
                drive.custom_signal(
                    equivalent_sin,
                    max_time=1 / wr * 2 * pi * 3,
                    title='Dynamic system error',
                    value_name=f'x(t), {"m" if drive.LINEAR else "rad"}',
                    bounds={r'$\epsilon_{max}$': 0.05, r'$-\epsilon_{max}$': -0.05},
                    plot=plot,
                )
                drive.measure = 'output'
                drive.step(
                    expected_settling_times[drive_number] * 2,
                    title='System step response',
                    value_name=f'x(t), {"m" if drive.LINEAR else "rad"}',
                    plot=plot,
                )
                drive.linear.bode()
        pathlib.Path(pathlib.Path(Paths.SELECTED_CORRECTIONS).parent).mkdir(exist_ok=True, parents=True)
        with pathlib.Path(Paths.SELECTED_CORRECTIONS).open('w') as file:
            file.write(
                '\n'.join(
                    [
                        ','.join(
                            [
                                str(motor.serial.gain),
                                str(motor.serial.numerator[1]),
                                str(motor.serial.denominator[1]),
                                str(motor.parallel.gain),
                                str(motor.parallel.denominator[1] / 2),
                            ],
                        )
                        for motor in self.manipulator.drives
                    ],
                ),
            )
        return list(map(float, max_speeds)), list(map(float, max_accelerations))

    @property
    def urdf(self) -> Robot:
        """Represent the system in URDF."""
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
            'free_floating_drs_joint',
            type='fixed',
            parent=world,
            child=space_craft,
        )
        self.manipulator.drives[0].parent = space_craft
        return Robot(
            'DRS',
            materials=list(
                {
                    visual.material
                    for link in [space_craft, *self.manipulator.links, *self.stage.links]
                    for body in link.bodies
                    for visual in body.visual
                    if visual.material
                },
            ),
            links=[
                world.urdf,
                space_craft.urdf,
                *[link.urdf for link in self.manipulator._urdf_links],
            ],
            joints=[
                free_floating_spacecraft.urdf,
                *[drive.urdf for drive in self.manipulator._urdf_drives],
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
                                for drive in [*self.manipulator.drives]
                                if not drive.depends_on
                            ],
                        ),
                    ],
                ),
            ],
        )
