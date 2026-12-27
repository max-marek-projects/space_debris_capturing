"""Моделирование манипулятора."""

from collections.abc import Callable, Iterable
from functools import reduce
from itertools import product
from operator import add, matmul
from typing import Any

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.pyplot import Figure
from mpl_toolkits.mplot3d.art3d import Line3D  # type: ignore[import-untyped]
from mpl_toolkits.mplot3d.axes3d import Axes3D  # type: ignore[import-untyped]
from numpy.typing import NDArray
from sympy import (  # type: ignore[import-untyped]
    Expr,
    Float,
    Integer,
    Matrix,
    diff,
    eye,
    pretty,
    simplify,
    symbols,
    trigsimp,
)

from ... import config
from ...math.matrices import R, T
from ...math.utils import ensure_zeros
from ...urdf import Robot
from ...utils import LoggerHandler
from ..drive import Drive
from .links import Link


class Manipulator(LoggerHandler):
    """Модель манипулятора."""

    def __init__(
        self,
        drives: tuple[Drive, ...],
        q_initial: tuple[float, ...] | None = None,
    ) -> None:
        """Инициализировать модель манипулятора.

        Args:
            links: список звеньев, используемых в роботе.
            q_initial: начальные координаты приводов.
        """
        super().__init__()
        self._drives = tuple([drive for drive in drives if not drive.depends_on])
        links_data: dict[Drive, Link] = {}
        for drive in drives:
            if drive.depends_on:
                if drive.child:
                    links_data[drive.depends_on[0]] += drive.child * drive.depends_on[1] ** 2
            else:
                if drive.child:
                    links_data[drive] = drive.child
        self._links = tuple(links_data.values())
        self._q: tuple[float, ...] = q_initial if q_initial is not None else tuple([0] * self._DoF)
        ee_link = Link('ee_link')
        ee_joint = Drive('ee_joint', parent=self.links[-1], child=ee_link, type='fixed')
        self._urdf_drives = (*drives, ee_joint)
        self._urdf_links = tuple([drive.child for drive in drives if drive.child] + [ee_link])
        self._update()

    @property
    def links(self) -> tuple[Link, ...]:
        """Звенья манипулятора."""
        return self._links

    @links.setter
    def links(self, value: tuple[Link, ...]) -> None:
        """Задать параметры звеньев."""
        self._links = value
        self._update()

    @property
    def drives(self) -> tuple[Drive, ...]:
        """Двигатели манипулятора."""
        return self._drives

    @drives.setter
    def drives(self, value: tuple[Drive, ...]) -> None:
        """Задать параметры двигателей."""
        self._drives = value
        self._update()

    @property
    def q(self) -> tuple[float, ...]:
        """координаты приводов манипулятора."""
        return tuple([q for q, drive in zip(self._q, self._drives, strict=False) if not drive.depends_on])

    @q.setter
    def q(self, value: tuple[float, ...]) -> None:
        """Задать координаты приводов манипулятора."""
        self._old_q = self._q
        self._q = value
        self._update()

    @property
    def urdf(self) -> Robot:
        """Модель для генерации файла URDF манипулятора."""
        base_link = Link('base_link')
        self._urdf_drives[0].parent = base_link
        return Robot(
            name=self.__class__.__name__,
            materials=list(
                {
                    visual.material
                    for link in self._urdf_links
                    for body in link.bodies
                    for visual in body.visual
                    if visual.material
                },
            ),
            links=[base_link.urdf] + [link.urdf for link in self._urdf_links],
            joints=[drive.urdf for drive in self._urdf_drives],
        )

    def _update(self) -> None:
        """Обновить параметры манипулятора."""
        self._update_initial_rotation_matrices()
        self._update_rotation_matrices()
        self._update_base_rotation_matrices()
        self._update_drive_axis_directions()
        self._update_angular_jacobian()
        self._update_links_radiuses()
        self._update_base_inertia_tensors()
        self._update_linear_jacobian()
        self._update_inertia_matrix()

    @property
    def _DoF(self) -> int:
        """Количество степеней свободы для внутренних расчётов робота."""
        return len(self._drives)

    @property
    def DoF(self) -> int:
        """Количество степеней свободы."""
        return len([drive for drive in self._drives if not drive.depends_on])

    def _update_initial_rotation_matrices(self) -> None:
        """Обновить данные об относительных матрицах поворота без учёта поворотов звеньев."""
        self._initial_rotation_matrices = np.array(
            [R.rotx(link.angles[0]) @ R.roty(link.angles[1]) @ R.rotz(link.angles[2]) for link in self._links],
        )
        ensure_zeros(self._initial_rotation_matrices)

    @property
    def initial_rotation_matrices(self) -> NDArray[np.float64]:
        """Получить данные об относительных матрицах поворота без учёта поворотов звеньев."""
        return self._initial_rotation_matrices

    def _update_rotation_matrices(self) -> None:
        """Обновить данные о матрицах поворота."""
        self._rotation_matrices = np.array(
            [
                (R.rotz(drive.is_rotational * q) @ initial_rotation_matrix)
                for q, drive, initial_rotation_matrix in zip(
                    self._q, self._drives, self._initial_rotation_matrices, strict=False
                )
            ],
        )
        ensure_zeros(self._rotation_matrices)

    @property
    def rotation_matrices(self) -> NDArray[np.float64]:
        """Получить матрицу инерции манипулятора.

        Returns:
            Матрица инерции манипулятора в текущем положении.
        """
        return self._rotation_matrices

    def _update_base_rotation_matrices(self) -> None:
        """Обновить данные о матрицах поворота в системе координат основания."""
        self._base_rotation_matrices = np.array(
            [reduce(matmul, self._rotation_matrices[: i + 1]) for i in range(self._DoF)],
        )
        ensure_zeros(self._base_rotation_matrices)

    @property
    def base_rotation_matrices(self) -> NDArray[np.float64]:
        """Матрицы поворота в систему координат основания."""
        return self._base_rotation_matrices

    def _update_drive_axis_directions(self) -> None:
        """Обновить данные о направлении манипулятора."""
        self._drive_axis_directions = np.array(
            [
                eps_i @ np.array([[0, 0, 1]]).transpose()
                for eps_i in [np.identity(3), *self._base_rotation_matrices][:-1]
            ],
        )
        ensure_zeros(self._drive_axis_directions)

    @property
    def drive_axis_directions(self) -> NDArray[np.float64]:
        """Направление оси двигателя."""
        return self._drive_axis_directions

    def _update_angular_jacobian(self) -> None:
        """Обновить данные о линейной составляющей якобиана."""
        self._angular_jacobian = np.array(
            [self._drive_axis_directions[i] * self._drives[i].is_rotational for i in range(self._DoF)],
        )
        ensure_zeros(self._angular_jacobian)

    @property
    def angular_jacobian(self) -> NDArray[np.float64]:
        """Линейные составляющие матрицы Якоби."""
        return self._angular_jacobian

    def _update_links_radiuses(self) -> None:
        """Обновить данные о радиусах звеньев."""
        empty_vector = np.zeros([3, 1])
        empty_vector[:] = np.nan
        self._links_radiuses = np.array(
            [
                [
                    (
                        (
                            reduce(
                                add,
                                [
                                    (self._base_rotation_matrices[k - 1] if k > 0 else np.identity(3))
                                    @ self._links[k].lengths
                                    + self._drive_axis_directions[k] * self._q[k] * (1 - self._drives[k].is_rotational)
                                    for k in range(j, i)
                                ],
                                np.zeros([3, 1]),
                            )
                            + (self._base_rotation_matrices[i - 1] if i > 0 else np.identity(3)) @ self._links[i].radius
                        )
                        if i >= j
                        else empty_vector
                    )
                    for j in range(self._DoF)
                ]
                for i in range(self._DoF)
            ],
        )
        ensure_zeros(self._links_radiuses)

    @property
    def links_radiuses(self) -> NDArray[np.float64]:
        """Данные о радиусах до звеньев манипулятора."""
        return self._links_radiuses

    def _update_base_inertia_tensors(self) -> None:
        """Обновить данные о тензорах инерции в системе координат основания."""
        self._base_inertia_tensors = np.array(
            [
                (self._base_rotation_matrices[i - 1] if i > 0 else np.identity(3))
                @ self._links[i].inertia_tensor
                @ np.linalg.inv(self._base_rotation_matrices[i - 1] if i > 0 else np.identity(3))
                for i in range(self._DoF)
            ],
        )
        ensure_zeros(self._base_inertia_tensors)

    @property
    def base_inertia_tensors(self) -> NDArray[np.float64]:
        """Получить данные о тензорах иненции в системе координат основания."""
        return self._base_inertia_tensors

    def _update_linear_jacobian(self) -> None:
        """Обновить данные о угловых состовляющих якобиана."""
        self._linear_jacobian = np.array(
            [
                [
                    (
                        np.array(
                            [np.cross(self._angular_jacobian[j, :, 0], self._links_radiuses[i, j, :, 0])],
                        ).transpose()
                        + (self._drive_axis_directions[j] * (1 - self._drives[j].is_rotational))
                    )
                    for j in range(self._DoF)
                ]
                for i in range(self._DoF)
            ],
        )
        ensure_zeros(self._linear_jacobian)

    @property
    def linear_jacobian(self) -> NDArray[np.float64]:
        """Получить угловые составляющие якобиана."""
        return self._linear_jacobian

    def _update_inertia_matrix(self) -> None:
        """Обновить данные о матрице инерции."""
        self._inertia_matrix = np.array(
            [
                [
                    (
                        (
                            self._angular_jacobian[i].transpose()
                            @ reduce(add, self._base_inertia_tensors[max(i, j) :])
                            @ self._angular_jacobian[j]
                        )[0, 0]
                        + reduce(
                            add,
                            [
                                (
                                    (self._linear_jacobian[k, i].transpose() * self._links[k].mass)
                                    @ self._linear_jacobian[k, j]
                                )[0, 0]
                                for k in range(max(i, j), self._DoF)
                            ],
                        )
                    )
                    for j in range(self._DoF)
                ]
                for i in range(self._DoF)
            ],
        )
        ensure_zeros(self._inertia_matrix)

    @property
    def inertia_matrix(self) -> np.ndarray[Any, np.dtype[np.floating[Any]]]:
        """Получить матрицу инерции манипулятора в заданном положении.

        Returns:
            Квадратную матрицу инерции размером степени свободы манипулятора.
        """
        return self._inertia_matrix

    def get_coriolis_matrix(self, dt: float) -> np.ndarray[Any, np.dtype[np.floating[Any]]]:
        """Рассчитать матрицу кориолисовых сил."""
        original_inertia_matrix = self._inertia_matrix
        current_q = self._q
        inertia_matrices_diff: list[np.ndarray[Any, np.dtype[np.floating[Any]]]] = []
        for i in range(self.DoF):
            self._q = tuple([q + config.STEP if index == i else q for index, q in enumerate(current_q)])
            self._update()
            inertia_matrix_diff = (self._inertia_matrix - original_inertia_matrix) / config.STEP
            ensure_zeros(inertia_matrix_diff)
            inertia_matrices_diff.append(inertia_matrix_diff)
        self._q = current_q
        coriolis_matrix = np.zeros((self.DoF, self.DoF))
        self._update()
        q_diff = (np.array(self._q) - np.array(self._old_q)) / dt
        for i in range(self.DoF):
            for j in range(self.DoF):
                coriolis_matrix[i, j] = sum(
                    [
                        0.5
                        * (
                            inertia_matrices_diff[k][i, j]
                            + inertia_matrices_diff[j][i, k]
                            - inertia_matrices_diff[i][j, k]
                        )
                        * q_diff[k]
                        for k in range(self.DoF)
                    ],
                )
        ensure_zeros(coriolis_matrix)
        return coriolis_matrix

    @property
    def jacobian(self) -> np.ndarray[Any, np.dtype[np.floating[Any]]]:
        """Матрица Якоби манипулятора.

        Returns:
            Матрицу производных положения рабочего органа манипулятора от координат его приводов.
        """
        current_fkine = self.fkine
        current_q = self._q
        jacobian_data = np.zeros([6, self._DoF])
        for i in range(self._DoF):
            self.q = tuple([q + config.STEP if index == i else q for index, q in enumerate(current_q)])
            new_fkine = self.fkine
            jacobian_data[0, i] = (new_fkine[0, 3] - current_fkine[0, 3]) / config.STEP
            jacobian_data[1, i] = (new_fkine[1, 3] - current_fkine[1, 3]) / config.STEP
            jacobian_data[2, i] = (new_fkine[2, 3] - current_fkine[2, 3]) / config.STEP
            jacobian_data[3, i] = (new_fkine[0, 2] - current_fkine[0, 2]) / config.STEP
            jacobian_data[4, i] = (new_fkine[1, 2] - current_fkine[1, 2]) / config.STEP
            jacobian_data[5, i] = (new_fkine[2, 2] - current_fkine[2, 2]) / config.STEP
        self.q = current_q
        return jacobian_data

    @property
    def jacobian_angles(self) -> np.ndarray[Any, np.dtype[np.floating[Any]]]:
        """Матрица Якоби манипулятора с угловыми скоростями.

        Returns:
            Матрицу производных положения рабочего органа манипулятора от координат его приводов.
        """
        return np.array(
            [
                *[[self._linear_jacobian[i, n] for i in range(self._DoF)] for n in range(3)],
                *[[self._angular_jacobian[i, self._DoF - 1, n] for i in range(self._DoF)] for n in range(3)],
            ],
        )

    @property
    def transformation_matrices(self) -> list[NDArray[np.float64]]:
        """Получить матрицы однородных преобразований манипулятора.

        Returns:
            Присок матриц однородных преобразований манипулятора.
        """
        return [
            T.transl(x=0, y=0, z=(1 - drive.is_rotational) * q)
            @ T.trotz(drive.is_rotational * q)
            @ T.transl(*link.lengths[:, 0])
            @ T.trotx(link.angles[0])
            @ T.troty(link.angles[1])
            @ T.trotz(link.angles[2])
            for link, q, drive in zip(self._links, self._q, self._drives, strict=False)
        ]

    @property
    def fkine(self) -> NDArray[np.float64]:
        """Получить матрицу однородного преобразования, соответствующую положению рабочего органа.

        Returns:
            Матрицу однородного преобразования.
        """
        return reduce(matmul, self.transformation_matrices)

    @property
    def fkine_drives(self) -> list[NDArray[np.float64]]:
        """Получить матрицу однородного преобразования для каждого двигателя.

        Returns:
            Матрицу однородного преобразования для каждого двигателя.
        """
        transformation_matrices = self.transformation_matrices
        return [reduce(matmul, transformation_matrices[:i], np.identity(4)) for i in range(self._DoF + 1)]

    @property
    def _graph_position(self) -> list[list[float]]:
        return [
            list(dim)
            for dim in zip(*[list(fkine_drive[0:3, 3].transpose()) for fkine_drive in self.fkine_drives], strict=False)
        ]

    def plot_position(self, ax: Axes3D | None = None) -> tuple[Axes3D, Line3D]:
        """Вывести положение манипулятора на график.

        Args:
            ax: оси, на которые необходимо вывести график.
        """
        if not ax:
            fig = plt.figure()
            ax = fig.add_subplot(111, projection='3d')
        manip_line = ax.plot(
            *self._graph_position,
            'o-',
            linewidth=1,
            markersize=2,
        )[0]
        return ax, manip_line

    def plot_trajectory(self, coords: list[list[float]], ax: Axes3D | None = None) -> Axes3D:
        """Вывести положение манипулятора в заданных координатах.

        Args:
            ax: оси, на которые необходимо вывести график.
            coords: координаты, для которых необходимо вывести траекторию манипулятора.
            animation: в режиме анимации.
        """
        if ax is None:
            fig = plt.figure()
            ax = fig.add_subplot(111, projection='3d')
        ax.set_xlabel('X, м')
        ax.set_ylabel('Y, м')
        ax.set_zlabel('Z, м')  # type: ignore[union-attr]
        final_positions = []
        for coord_item in coords:
            self.q = tuple(coord_item)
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
        coords: list[list[float]],
        ax: Axes3D,
    ) -> Callable[[int], Iterable[Line3D]]:
        """Получить функцию для анимации.

        Args:
            coords: координаты привода.
            ax: оси, на которых необходимо расположить анимацию.

        Returns:
            Функция для анимации манипулятора на графике.
        """
        ax, manipulator_line = self.plot_position(ax)

        def update(frame: int) -> Iterable[Line3D]:
            self.q = tuple(coords[frame])
            data = self._graph_position
            manipulator_line.set_xdata(data[0])
            manipulator_line.set_ydata(data[1])
            manipulator_line.set_3d_properties(data[2])
            return (manipulator_line,)

        return update

    def plot_animation(
        self,
        coords: list[list[float]],
        fig_axes: tuple[Figure, Axes3D] | None = None,
        plot: bool = False,
        frame_step: float = 200,
    ) -> tuple[Figure, Axes3D, FuncAnimation]:
        """Вывести анимацию движения манипулятора.

        Args:
            coords: координаты привода.
            fig_axes: фигура и оси, на которых необходимо расположить анимацию.
        """
        if not fig_axes:
            fig = plt.figure()
            ax = fig.add_subplot(111, projection='3d')
        else:
            fig, ax = fig_axes
        anim = FuncAnimation(
            fig=fig,
            func=self.get_animation_function(coords, ax),
            frames=len(coords),
            interval=frame_step,
        )
        if plot:
            plt.show()
        return fig, ax, anim

    def plot_working_zone(self, ax: Axes3D | None = None, steps_amount: int = 4) -> None:
        """Вывести рабочюю зону манипулятора.

        Args:
            ax: оси, на которые необходимо вывести график.
            steps_amount: количество шагов для вывода информации.
        """
        if not ax:
            fig = plt.figure()
            ax = fig.add_subplot(111, projection='3d')
        q_combinations = [
            [
                drive.boarders[0] + (drive.boarders[1] - drive.boarders[0]) / (steps_amount - 1) * q_step
                for q_step in range(steps_amount)
            ]
            for drive in self.drives
        ]
        combinations_amount = steps_amount**self._DoF
        combinations_log_length = steps_amount ** (self._DoF - 1)
        for index, combination in enumerate(product(*q_combinations)):
            if index % (combinations_log_length - 1) == 0:
                self.logger.info(f'Закончил расчёт на {100 / (combinations_amount - 1) * index:0.0f}%')
            self.q = tuple(combination)
            fkine = self.fkine
            ax.quiver(*fkine[0:3, 3], *fkine[0:3, 2])
        plt.show()

    def get_fkine_equations(self) -> Matrix:
        """Получить уравнения для прямой задачи кинематики."""
        q = symbols(f'q1:{len(self.q) + 1}')
        fkine_equations = eye(4)
        for drive_number, drive in enumerate(self._drives):
            drive_matrix = T.trotz(q[drive_number]) if drive.is_rotational else T.transl(x=0, y=0, z=q[drive_number])
            fkine_equations @= drive_matrix
            link = drive.child
            if not link:
                raise Exception('Нельзя получить уравнения прямой кинематики')
            fkine_equations = (
                fkine_equations
                @ T.transl(*link.lengths[:, 0])
                @ T.trotx(link.angles[0])
                @ T.troty(link.angles[1])
                @ T.trotz(link.angles[2])
            )
            fkine_equations = fkine_equations.subs({Float(1.0): Integer(1), Float(-1.0): Integer(-1)})
            fkine_equations = fkine_equations.applyfunc(simplify)
            fkine_equations = fkine_equations.applyfunc(trigsimp)
        for column_number, variables in enumerate(
            (('x_x', 'x_y', 'x_z'), ('y_x', 'y_y', 'y_z'), ('z_x', 'z_y', 'z_z'), ('x', 'y', 'z')),
        ):
            for variable, equation in zip(variables, fkine_equations[:, column_number], strict=False):
                self.logger.info(f'{variable} =\n{pretty(equation)}')
        return fkine_equations

    def get_jacobian_equations(self) -> list[Expr]:
        """Получить уравнения для Якобиана."""
        fkine_equations = self.get_fkine_equations()
        q = symbols(f'q1:{len(self.q) + 1}')  # координаты всех приводов
        jacobian_equations = []
        for column_number, variables in enumerate(
            (('x_x', 'x_y', 'x_z'), ('y_x', 'y_y', 'y_z'), ('z_x', 'z_y', 'z_z'), ('x', 'y', 'z')),
        ):
            for variable, equation in zip(variables, fkine_equations[:, column_number], strict=False):
                for q_i in q:
                    jacobian_equation = diff(equation, q_i).simplify()
                    self.logger.info(f'd {variable} / d {q_i} = \n{pretty(jacobian_equation)}')
                    jacobian_equations.append(jacobian_equation)
        return jacobian_equations
