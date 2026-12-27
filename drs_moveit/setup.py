"""Package initialization."""

import os
from collections.abc import Sequence
from pathlib import Path

from setuptools import find_packages, setup

package_name = 'drs_moveit'


# 1) Marker and package.xml
data_files: list[tuple[str, Sequence[str]]] = [
    ('share/ament_index/resource_index/packages', [f'resource/{package_name}']),
    (f'share/{package_name}', ['package.xml', 'LICENSE', 'LICENSE.BSD-3-Clause']),
]

# 2) Resources, preserving the subdirectory structure
resource_dirs = ['launch', 'config', 'models', 'worlds', 'urdf', 'rviz', 'scripts', 'data']
for resource in resource_dirs:
    for root, directories, files in os.walk(resource):
        directories[:] = [name for name in directories if name != '__pycache__']
        if not files:
            continue
        # Build the destination path, preserving nesting
        dest = str(Path('share', package_name, root))
        # List relative file paths
        file_list = [str(Path(root, f)) for f in files]
        data_files.append((dest, file_list))

setup(
    name=package_name,
    version='0.0.0',
    maintainer='Maksim Ermoshin',
    maintainer_email='maksim.ermoshin2000@gmail.com',
    license='MIT',
    packages=find_packages(),
    data_files=data_files,
    entry_points={
        'console_scripts': [
            'arm_loop_controller = scripts.arm_loop_controller:main',
        ],
    },
    package_data={
        'drs_moveit': ['py.typed'],
        'drs_moveit.pymath': ['py.typed'],
        'drs_moveit.DRS': ['py.typed'],
        'drs_moveit.pymath.algorithms': ['py.typed'],
        'drs_moveit.pymath.logging': ['py.typed'],
        'drs_moveit.pymath.materials': ['py.typed'],
        'drs_moveit.pymath.math': ['py.typed'],
        'drs_moveit.pymath.pictures': ['py.typed'],
        'drs_moveit.pymath.robotics': ['py.typed'],
        'drs_moveit.pymath.math.geometry': ['py.typed'],
        'drs_moveit.pymath.robotics.gearbox': ['py.typed'],
        'drs_moveit.pymath.robotics.manipulator': ['py.typed'],
        'drs_moveit.pymath.urdf': ['py.typed'],
    },
    install_requires=['setuptools', 'pandas'],
    zip_safe=True,
)
