"""Compute a small trajectory and the corresponding joint loads without ROS."""

import logging

import numpy as np

from .DRS import DRSSystem


def main() -> None:
    """Write joint samples to the local cache and report peak loads."""
    system = DRSSystem('package://drs_description/urdf/meshes/nozzle.stl')
    system.STEPS_AMOUNT = 30
    system.STAGE_ANGLES_AMOUNT = 3
    system.get_drives_coords()
    system.get_drives_loads()
    for drive, loads in zip(system.manipulator.drives, system.drives_loads, strict=True):
        unit = 'N m' if drive.is_rotational else 'N'
        logging.info('%s peak absolute load = %.3f %s', drive.name, np.max(np.abs(loads)), unit)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    main()
