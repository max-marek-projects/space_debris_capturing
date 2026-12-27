"""Файл для инициализации пакетов."""

import os

from setuptools import find_packages, setup

package_name = 'kau_moveit'


# 1) Маркер и package.xml
data_files = [
    ('share/ament_index/resource_index/packages', [f'resource/{package_name}']),
    (f'share/{package_name}', ['package.xml']),
]

# 2) Ресурсы, сохраняющие структуру подпапок
resource_dirs = ['launch', 'config', 'models', 'worlds', 'urdf', 'rviz', 'scripts', 'data']
for resource in resource_dirs:
    for root, _, files in os.walk(resource):
        if not files:
            continue
        # формируем путь назначения, сохраняя вложенность
        dest = os.path.join('share', package_name, root)
        # полный список относительных путей к файлам
        file_list = [os.path.join(root, f) for f in files]
        data_files.append((dest, file_list))

setup(
    name=package_name,
    packages=find_packages(),
    data_files=data_files,
    entry_points={
        'console_scripts': [
            'arm_loop_controller = scripts.arm_loop_controller:main',
        ],
    },
    package_data={
        'kau_moveit': ['py.typed', 'data'],
        'kau_moveit.pymath': ['py.typed'],
        'kau_moveit.KAU': ['py.typed'],
        'kau_moveit.pymath.algorythms': ['py.typed'],
        'kau_moveit.pymath.logging': ['py.typed'],
        'kau_moveit.pymath.materials': ['py.typed'],
        'kau_moveit.pymath.math': ['py.typed'],
        'kau_moveit.pymath.pictures': ['py.typed'],
        'kau_moveit.pymath.robotics': ['py.typed'],
        'kau_moveit.pymath.urdf': ['py.typed'],
    },
    install_requires=['setuptools', 'pandas'],
    zip_safe=True,
)
