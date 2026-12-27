"""Моделирование ступени."""

from collections.abc import Callable, Iterable, Sequence
from math import atan, cos, pi, sin, sqrt
from typing import Any

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.pyplot import Figure
from mpl_toolkits.mplot3d.art3d import Line3D  # type: ignore[import-untyped]
from mpl_toolkits.mplot3d.axes3d import Axes3D  # type: ignore[import-untyped]
from numpy.typing import NDArray

from kau_moveit.pymath.bodies import Body, Cylinder, HollowCylinder
from kau_moveit.pymath.math.matrices import T
from kau_moveit.pymath.robotics.drive import Drive
from kau_moveit.pymath.robotics.manipulator.links import Link
from kau_moveit.pymath.urdf import Box, Collision, Geometry, Model, Origin, Visual

from .config import Materials, StageData


class Stage:
    """Отработавшая ступень."""

    NOZZLE_DOTS_AMOUNT = 10

    def __init__(
        self,
        nozzle_mesh_path: str,
        position: NDArray[np.float64],
        plane_angle: float = pi / 2,
    ) -> None:
        """Инициализировать класс ступени.

        Args:
            position: положение ступени.
            plane_angle: угол наклона плоскости вращения ступени.
        """
        sector = 2 * pi / StageData.NOZZLE_SECTORS_AMOUNT
        sector_width = 2 * StageData.R_NOZZLE * sin(sector / 2)
        middle_radius = (StageData.R_NOZZLE + StageData.R_NOZZLE_MIN) / 2 + 0.01
        nozzle_angle = atan(
            (StageData.R_NOZZLE - StageData.R_NOZZLE_MIN) / (StageData.L_NOZZLE - StageData.COMBUSTION_CHANBER_LENGTH),
        )
        nozzle = Body(  # обрамление для моделирования столкновений и сопло
            visual=[
                Visual(
                    name=f'nozzle_visual{i}',
                    geometry=Geometry(
                        box=Box(
                            length=sector_width,  # ось x
                            width=sqrt(
                                (StageData.L_NOZZLE - StageData.COMBUSTION_CHANBER_LENGTH) ** 2
                                + (StageData.R_NOZZLE - StageData.R_NOZZLE_MIN) ** 2,
                            ),  # ось y
                            height=0.02,  # ось z
                        ),
                    ),
                    origin=Origin(
                        0,
                        0,
                        -StageData.L / 2 + (StageData.L_NOZZLE - StageData.COMBUSTION_CHANBER_LENGTH) / 2,
                    )
                    + Origin(
                        x=middle_radius * cos(sector * i),
                        y=middle_radius * sin(sector * i),
                        yaw=sector * i,
                    )
                    + Origin(pitch=-nozzle_angle),
                    material=Materials.WHITE_TRANSLUSENT,
                )
                for i in range(StageData.NOZZLE_SECTORS_AMOUNT)
            ],
            collision=[
                Collision(
                    name=f'nozzle_collision{i}',
                    geometry=Geometry(
                        box=Box(
                            length=sector_width,  # ось x
                            width=sqrt(
                                (StageData.L_NOZZLE - StageData.COMBUSTION_CHANBER_LENGTH) ** 2
                                + (StageData.R_NOZZLE - StageData.R_NOZZLE_MIN) ** 2,
                            ),  # ось y
                            height=0.02,  # ось z
                        ),
                    ),
                    origin=Origin(
                        0,
                        0,
                        -StageData.L / 2 + (StageData.L_NOZZLE - StageData.COMBUSTION_CHANBER_LENGTH) / 2,
                    )
                    + Origin(
                        x=middle_radius * cos(sector * i),
                        y=middle_radius * sin(sector * i),
                        yaw=sector * i,
                    )
                    + Origin(pitch=-nozzle_angle),
                )
                for i in range(StageData.NOZZLE_SECTORS_AMOUNT)
            ],
        )
        self.bodies = [
            Cylinder(  # внешний outline, задающий инерцию
                StageData.MASS,
                StageData.L,
                StageData.R,
                material=Materials.YELLOW_TRANSLUSENT,
                add_collision=False,
                name='stage_outline',
            ),
            HollowCylinder(
                0,
                StageData.L_CYLINDER,
                StageData.R,
                StageData.R - 0.1,
                origin=Origin(0, 0, (StageData.L - StageData.L_CYLINDER) / 2),
                material=Materials.WHITE_TRANSLUSENT,
                name='stage_boarders',
            ),
            nozzle,
        ]
        self.position = position
        self.plane_angle = plane_angle
        self.angle: float = 0
        self.links = [
            Link('stage_link', bodies=self.bodies, lengths=(0, 0, -(StageData.L / 2 - StageData.L_NOZZLE))),
            Link('stage_ee'),
        ]
        self.drives = [
            Drive(name='stage_ee_position', type='fixed', parent=self.links[0], child=self.links[1]),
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
            for coords, new_coord in zip(nozzle_coords, vector, strict=False):
                coords.append(new_coord)
        return [
            [nozzle_coord, stage_coord]
            for nozzle_coord, stage_coord in zip(self.fkine[0:3, 3], self.position, strict=False)
        ], nozzle_coords

    def plot_position(self, ax: Axes3D | None = None) -> tuple[Axes3D, Sequence[Line3D]]:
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

    def plot_trajectory(self, angles: Iterable[float], ax: Axes3D | None = None) -> Axes3D:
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
            *[list(dim) for dim in zip(*final_positions, strict=False)],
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
        fig_axes: tuple[Figure, Axes3D] | None = None,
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
    def urdf(self) -> Model:
        """Получить представление ступени в urdf."""
        return Model(
            'stage',
            links=[link.urdf for link in self.links],
            joints=[drive.urdf for drive in self.drives],
        )
