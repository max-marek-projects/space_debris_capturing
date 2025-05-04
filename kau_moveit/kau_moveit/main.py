"""Исполняемый файл."""

import sys

import matplotlib.pyplot as plt

from kau_moveit.KAU import KAUSystem
from kau_moveit.KAU.config import Times
from kau_moveit.pymath import logging_config
from kau_moveit.pymath.logging import Levels

if __name__ == '__main__':

    STEPS_AMOUNT = 100
    USE_CACHED = True
    PLOT = False

    logging_config.LEVEL = Levels.INFO

    system = KAUSystem(nozzle_mesh_path='file://$(find kau_description)/urdf/meshes/nozzle.stl')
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
    with open('./robot.urdf', 'wb') as file:
        system.urdf.get_tree().write(file)
    with open('./stage.sdf', 'wb') as file:
        system.stage.urdf.get_tree(sdf=True).write(file)
    with open('./robot_control.urdf', 'wb') as file:
        system.manipulator.urdf.get_urdf_control('kau_ros2_control').write(file)
        sys.exit()
    max_speeds, max_accelerations = system.apply_corrections(
        [0.003623, 0.003623, 0.05, 0.01388, 0.01388],
        [8.5, 8.5, 3.5, 2, 2],
        ['step', 'step', 'sin', 'step', 'step'],
        [5, 5, 5, 5, 5],
        [True, True, True, True, True],
        [True, True, True, True, True],
        [False, False, False, False, False],
    )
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
