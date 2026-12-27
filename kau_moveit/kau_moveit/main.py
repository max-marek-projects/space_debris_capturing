"""Исполняемый файл."""

import pathlib
import sys

import matplotlib.pyplot as plt

from kau_moveit.KAU import KAUSystem
from kau_moveit.KAU.config import Times
from kau_moveit.pymath import logging_config
from kau_moveit.pymath.logging import Levels, get_logger

if __name__ == '__main__':
    STEPS_AMOUNT = 100
    USE_CACHED = True
    PLOT = False

    logging_config.LEVEL = Levels.INFO
    logger = get_logger('KAU')

    system = KAUSystem(nozzle_mesh_path='file://$(find kau_description)/urdf/meshes/nozzle.stl')
    # jacobian_equations = system.manipulator.get_jacobian_equations()
    logger.info(f'Якобиан:\n{system.manipulator.jacobian}')
    system.STEPS_AMOUNT = STEPS_AMOUNT
    system.STAGE_ANGLES_AMOUNT = STEPS_AMOUNT
    system.get_drives_coords(use_cached=USE_CACHED, plot=PLOT)
    if PLOT:
        system.manipulator.plot_working_zone()
        fig, ax, anim = system.manipulator.plot_animation(
            coords=[
                [system.drives_coords[dof][0][time_index] for dof in range(system.manipulator.DoF)]
                for time_index in range(len(system.times))
            ],
            frame_step=Times.CAPTURE / STEPS_AMOUNT,
        )
        ax.set_xlim(-1, 19)
        ax.set_ylim(-10, 10)
        ax.set_zlim(-10, 10)
        plt.show()
    system.get_drives_loads(use_cached=USE_CACHED, plot=PLOT)
    system.select_drives(use_cached=USE_CACHED, plot_gear_ratio=PLOT)
    max_speeds, max_accelerations = system.apply_corrections(
        dynamic_errors=[0.003623, 0.003623, 0.05, 0.01388, 0.01388],
        expected_settling_times=[8.5, 8.5, 3.5, 2, 2],
        by=['step', 'step', 'sin', 'step', 'step'],
        additional_db=[5, 5, 5, 5, 5],
        use_cached_values=[USE_CACHED, USE_CACHED, USE_CACHED, USE_CACHED, USE_CACHED],
        plot_values=[PLOT, PLOT, PLOT, PLOT, PLOT],
        refresh_values=[False, False, False, False, False],
    )
    with pathlib.Path('./robot.urdf').open('wb') as file:
        system.urdf.get_tree().write(file)
    with pathlib.Path('./stage.sdf').open('wb') as file:
        system.stage.urdf.get_tree(sdf=True).write(file)
    with pathlib.Path('./robot_control.urdf').open('wb') as file:
        system.manipulator.urdf.get_urdf_control(
            'kau_ros2_control',
            interfaces={
                'drive1': ('effort', ('effort', 'acceleration', 'velocity', 'position')),
                'drive2': ('effort', ('effort', 'acceleration', 'velocity', 'position')),
                'drive3': ('effort', ('effort', 'acceleration', 'velocity', 'position')),
                'drive31': ('position', ('position',)),
                'drive32': ('position', ('position',)),
                'drive4': ('effort', ('effort', 'acceleration', 'velocity', 'position')),
                'drive5': ('effort', ('effort', 'acceleration', 'velocity', 'position')),
            },
        ).write(file)
        sys.exit()
    for drive_number, drive in enumerate(system.manipulator.drives):
        if drive_number == 2:
            drive.motor.gearbox.calculate_gears(
                i=drive.motor.gearbox.i,
                max_load=max(
                    [
                        drive.motor.M_s * drive.motor.gearbox.i,
                        max([abs(force) for row in system.drives_loads[drive_number] for force in row]),
                    ],
                ),
                max_speed=max_speeds[drive_number],
                plot=PLOT,
            )
