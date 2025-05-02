"""Моделирование ступени."""

from math import atan, pi, sqrt
from typing import Any, Callable, Iterable, Optional, Sequence

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.pyplot import Figure
from mpl_toolkits.mplot3d.art3d import Line3D  # type: ignore[import-untyped]
from mpl_toolkits.mplot3d.axes3d import Axes3D  # type: ignore[import-untyped]
from numpy.typing import NDArray

from kau_moveit.pymath.bodies import Body, Cylinder
from kau_moveit.pymath.math.matrices import T
from kau_moveit.pymath.robotics import Drive
from kau_moveit.pymath.robotics.manipulator.links import Link
from kau_moveit.pymath.urdf import URDF, Collision, Geometry, Mesh, Origin, Visual

from .config import Materials, StageData


class Stage:
    """Отработавшая ступень."""

    NOZZLE_DOTS_AMOUNT = 10

    def __init__(
        self,
        nozzle_mesh_path: str,
        stage_mesh_path: str,
        position: NDArray[np.float64],
        plane_angle: float = pi / 2,
    ) -> None:
        """Инициализировать класс ступени.

        Args:
            position: положение ступени.
            plane_angle: угол наклона плоскости вращения ступени.
        """
        self.bodies = [
            Cylinder(  # внешний outline, задающий инерцию
                StageData.MASS,
                StageData.L,
                StageData.R,
                material=Materials.YELLOW_TRANSLUSENT,
                add_collision=False,
            ),
            Body(  # обрамление для моделирования столкновений
                visual=Visual(
                    geometry=Geometry(mesh=Mesh(filename=stage_mesh_path, scale=(0.001, 0.001, 0.001))),
                    origin=Origin(0, 0, (StageData.L - StageData.L_CYLINDER) / 2, pitch=pi / 2),
                    material=Materials.WHITE_TRANSLUSENT,
                ),
                collision=Collision(
                    geometry=Geometry(mesh=Mesh(filename=stage_mesh_path, scale=(0.001, 0.001, 0.001))),
                    origin=Origin(0, 0, (StageData.L - StageData.L_CYLINDER) / 2, pitch=pi / 2),
                ),
            ),
            Body(  # сопло для моделирования столкновений
                visual=Visual(
                    geometry=Geometry(mesh=Mesh(filename=nozzle_mesh_path, scale=(0.001, 0.001, 0.001))),
                    origin=Origin(0, 0, -StageData.L / 2),
                    material=Materials.WHITE_TRANSLUSENT,
                ),
                collision=Collision(
                    geometry=Geometry(mesh=Mesh(filename=nozzle_mesh_path, scale=(0.001, 0.001, 0.001))),
                    origin=Origin(0, 0, -StageData.L / 2),
                ),
            ),
        ]
        self.position = position
        self.plane_angle = plane_angle
        self.angle: float = 0
        self.links = [
            Link('stage_plane'),
            Link('stage_angle', angles=(0, pi / 2, 0)),
            Link('stage_direction', angles=(0, -pi / 2, 0)),
            Link('stage_link', bodies=self.bodies, lengths=(0, 0, -(StageData.L / 2 - StageData.L_NOZZLE))),
            Link('stage_ee'),
        ]
        self.drives = [
            Drive(name='stage_joint', type='fixed', child=self.links[0]),
            Drive(
                name='stage_plane_joint',
                type='revolute',
                parent=self.links[0],
                child=self.links[1],
                boarders=(-pi, pi),
            ),
            Drive(
                name='stage_angle_joint',
                type='revolute',
                parent=self.links[1],
                child=self.links[2],
                boarders=(-pi, pi),
            ),
            Drive(name='stage_direction_joint', type='fixed', parent=self.links[2], child=self.links[3]),
            Drive(name='stage_ee_position', type='fixed', parent=self.links[3], child=self.links[4]),
        ]

    @property
    def fkine(self) -> NDArray[np.float64]:
        """Решить прямую задачу кинематики для ступени.

        Returns:
            Матрицу перехода для сопла ступени.
        """
        return (
            T.transl(*self.position)
            @ T.trotx(self.plane_angle)
            @ T.trotz(self.angle)
            @ T.transl(StageData.L / 2 - StageData.L_NOZZLE)
        )

    @property
    def _graph_position(self) -> tuple[list[list[np.floating[Any]]], list[list[np.floating[Any]]]]:
        nozzle_coords: list[list[np.floating[Any]]] = [[], [], []]
        angle_step = 2 * pi / self.NOZZLE_DOTS_AMOUNT
        nozzle_angle = atan(StageData.R_NOZZLE / StageData.L_NOZZLE)
        nozzle_sile_lengh = sqrt(StageData.R_NOZZLE**2 + StageData.L_NOZZLE**2)
        for i in range(self.NOZZLE_DOTS_AMOUNT + 1):
            vector = (self.fkine @ T.trotx(angle_step * i) @ T.troty(nozzle_angle) @ T.trotx(nozzle_sile_lengh))[
                0:3,
                3,
            ]
            for coords, new_coord in zip(nozzle_coords, vector):
                coords.append(new_coord)
        return [
            [nozzle_coord, stage_coord] for nozzle_coord, stage_coord in zip(self.fkine[0:3, 3], self.position)
        ], nozzle_coords

    def plot_position(self, ax: Optional[Axes3D] = None) -> tuple[Axes3D, Sequence[Line3D]]:
        """Вывести положение ступени в заданный момент времени.

        Args:
            angle: угол поворота ступени.
            ax: оси координат, куда нужно разместить ступени.
        """
        if ax is None:
            fig = plt.figure()
            ax = fig.add_subplot(111, projection='3d')
        stage_coords, nozzle_coords = self._graph_position

        stage_line = ax.plot(
            *stage_coords,
            'o-',
            linewidth=1,
            markersize=2,
        )[0]
        nozzle_line = ax.plot(
            *nozzle_coords,
            '--',
            linewidth=1,
        )[0]
        return ax, [stage_line, nozzle_line]

    def plot_trajectory(self, angles: Iterable[float], ax: Optional[Axes3D] = None) -> Axes3D:
        """Вывести траекторию ступени из заданных положений.

        Args:
            angles: уголы поворота ступени.
            ax: оси координат, куда нужно разместить ступени.
        """
        if ax is None:
            fig = plt.figure()
            ax = fig.add_subplot(111, projection='3d')
        final_positions = []
        for angle in angles:
            self.angle = angle
            self.plot_position(ax)
            final_positions.append(self.fkine[0:3, 3].transpose())
        ax.plot(
            *[list(dim) for dim in zip(*final_positions)],
            'o--',
            linewidth=1,
            markersize=2,
        )
        return ax

    def get_animation_function(
        self,
        angles: Sequence[float],
        ax: Axes3D,
    ) -> Callable[[int], Iterable[Line3D]]:
        """Получить функцию для анимации движения ступени.

        Args:
            angles: углы вопорота ступени от времени.
            ax: оси, на которых необходимо вывести анимацию.

        Returns:
            Функцию для вывода анимации на оси.
        """
        ax, (stage_line, nozzle_line) = self.plot_position(ax)

        def update(frame: int) -> Iterable[Line3D]:
            self.angle = angles[frame]
            stage_data, nozzle_data = self._graph_position
            stage_line.set_xdata(stage_data[0])
            stage_line.set_ydata(stage_data[1])
            stage_line.set_3d_properties(stage_data[2])
            nozzle_line.set_xdata(nozzle_data[0])
            nozzle_line.set_ydata(nozzle_data[1])
            nozzle_line.set_3d_properties(nozzle_data[2])
            return (stage_line, nozzle_line)

        return update

    def plot_animation(
        self,
        angles: Sequence[float],
        fig_axes: Optional[tuple[Figure, Axes3D]] = None,
    ) -> tuple[Figure, Axes3D, FuncAnimation]:
        """Вывести анимацию движения ступени.

        Args:
            angles: углы вопорота ступени от времени.
            fig_ax: фигура и оси, на которых необходимо вывести анимацию.

        Returns:
            Фигуру и оси с анимацией, переменную анимации.
        """
        if not fig_axes:
            fig = plt.figure()
            ax = fig.add_subplot(111, projection='3d')
        else:
            fig, ax = fig_axes
        anim = FuncAnimation(
            fig=fig,
            func=self.get_animation_function(angles, ax),
            frames=len(angles),
            interval=200,
        )
        return fig, ax, anim

    @property
    def urdf(self) -> URDF:
        """Получить представление ступени в urdf."""
        return URDF(
            'Stage',
            materials=[
                body.visual.material
                for link in self.links
                for body in link.bodies
                if body.visual and body.visual.material
            ],
            links=[link.urdf for link in self.links],
            joints=[drive.urdf for drive in self.drives],
        )
