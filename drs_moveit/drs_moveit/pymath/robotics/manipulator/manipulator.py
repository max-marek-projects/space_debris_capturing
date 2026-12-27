"""Manipulator simulation."""

from collections.abc import Callable, Iterable
from functools import reduce
from itertools import product
from operator import add, matmul

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.pyplot import Figure
from mpl_toolkits.mplot3d.art3d import Line3D
from mpl_toolkits.mplot3d.axes3d import Axes3D
from numpy.typing import NDArray
from sympy import (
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
    """Manipulator model."""

    def __init__(
        self,
        drives: tuple[Drive, ...],
        q_initial: tuple[float, ...] | None = None,
    ) -> None:
        """Initialize the manipulator model.

        Args:
            drives: ordered joint drives.
            q_initial: initial joint coordinates.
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
        self._q: tuple[float, ...] = q_initial if q_initial is not None else tuple([0] * self._dof)
        ee_link = Link('ee_link')
        ee_joint = Drive('ee_joint', parent=self.links[-1], child=ee_link, type='fixed')
        self._urdf_drives = (*drives, ee_joint)
        self._urdf_links = tuple([drive.child for drive in drives if drive.child] + [ee_link])
        self._update()

    @property
    def links(self) -> tuple[Link, ...]:
        """Manipulator links."""
        return self._links

    @links.setter
    def links(self, value: tuple[Link, ...]) -> None:
        """Set link parameters."""
        self._links = value
        self._update()

    @property
    def drives(self) -> tuple[Drive, ...]:
        """Manipulator motors."""
        return self._drives

    @drives.setter
    def drives(self, value: tuple[Drive, ...]) -> None:
        """Set motor parameters."""
        self._drives = value
        self._update()

    @property
    def q(self) -> tuple[float, ...]:
        """Manipulator joint coordinates."""
        return tuple([q for q, drive in zip(self._q, self._drives, strict=False) if not drive.depends_on])

    @q.setter
    def q(self, value: tuple[float, ...]) -> None:
        """Set the manipulator joint coordinates."""
        self._old_q = self._q
        self._q = value
        self._update()

    @property
    def urdf(self) -> Robot:
        """File generation model for the URDF manipulator."""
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
        """Update manipulator parameters."""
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
    def _dof(self) -> int:
        """Degrees of freedom for internal calculations."""
        return len(self._drives)

    @property
    def dof(self) -> int:
        """Degrees of freedom."""
        return len([drive for drive in self._drives if not drive.depends_on])

    def _update_initial_rotation_matrices(self) -> None:
        """Update relative rotation matrices before link rotations."""
        self._initial_rotation_matrices = np.array(
            [R.rotx(link.angles[0]) @ R.roty(link.angles[1]) @ R.rotz(link.angles[2]) for link in self._links],
        )
        ensure_zeros(self._initial_rotation_matrices)

    @property
    def initial_rotation_matrices(self) -> NDArray[np.float64]:
        """Relative rotation matrices before link rotations."""
        return self._initial_rotation_matrices

    def _update_rotation_matrices(self) -> None:
        """Update rotation matrices."""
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
        """Manipulator inertia matrix.

        Returns:
            Manipulator inertia matrix at the current configuration.
        """
        return self._rotation_matrices

    def _update_base_rotation_matrices(self) -> None:
        """Update rotation matrices in the base frame."""
        self._base_rotation_matrices = np.array(
            [reduce(matmul, self._rotation_matrices[: i + 1]) for i in range(self._dof)],
        )
        ensure_zeros(self._base_rotation_matrices)

    @property
    def base_rotation_matrices(self) -> NDArray[np.float64]:
        """Rotation matrices into the base frame."""
        return self._base_rotation_matrices

    def _update_drive_axis_directions(self) -> None:
        """Update the manipulator direction."""
        self._drive_axis_directions = np.array(
            [
                eps_i @ np.array([[0, 0, 1]]).transpose()
                for eps_i in [np.identity(3), *self._base_rotation_matrices][:-1]
            ],
        )
        ensure_zeros(self._drive_axis_directions)

    @property
    def drive_axis_directions(self) -> NDArray[np.float64]:
        """Motor axis direction."""
        return self._drive_axis_directions

    def _update_angular_jacobian(self) -> None:
        """Update the linear Jacobian components."""
        self._angular_jacobian = np.array(
            [self._drive_axis_directions[i] * self._drives[i].is_rotational for i in range(self._dof)],
        )
        ensure_zeros(self._angular_jacobian)

    @property
    def angular_jacobian(self) -> NDArray[np.float64]:
        """Linear Jacobian components."""
        return self._angular_jacobian

    def _update_links_radiuses(self) -> None:
        """Update link radii."""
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
                    for j in range(self._dof)
                ]
                for i in range(self._dof)
            ],
        )
        ensure_zeros(self._links_radiuses)

    @property
    def links_radiuses(self) -> NDArray[np.float64]:
        """Manipulator link radius vectors."""
        return self._links_radiuses

    def _update_base_inertia_tensors(self) -> None:
        """Update inertia tensors in the base frame."""
        self._base_inertia_tensors = np.array(
            [
                (self._base_rotation_matrices[i - 1] if i > 0 else np.identity(3))
                @ self._links[i].inertia_tensor
                @ np.linalg.inv(self._base_rotation_matrices[i - 1] if i > 0 else np.identity(3))
                for i in range(self._dof)
            ],
        )
        ensure_zeros(self._base_inertia_tensors)

    @property
    def base_inertia_tensors(self) -> NDArray[np.float64]:
        """Inertia tensors in the base frame."""
        return self._base_inertia_tensors

    def _update_linear_jacobian(self) -> None:
        """Update the angular Jacobian components."""
        self._linear_jacobian = np.array(
            [
                [
                    (
                        np.array(
                            [np.cross(self._angular_jacobian[j, :, 0], self._links_radiuses[i, j, :, 0])],
                        ).transpose()
                        + (self._drive_axis_directions[j] * (1 - self._drives[j].is_rotational))
                    )
                    for j in range(self._dof)
                ]
                for i in range(self._dof)
            ],
        )
        ensure_zeros(self._linear_jacobian)

    @property
    def linear_jacobian(self) -> NDArray[np.float64]:
        """Angular Jacobian components."""
        return self._linear_jacobian

    def _update_inertia_matrix(self) -> None:
        """Update the inertia matrix."""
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
                                for k in range(max(i, j), self._dof)
                            ],
                        )
                    )
                    for j in range(self._dof)
                ]
                for i in range(self._dof)
            ],
        )
        ensure_zeros(self._inertia_matrix)

    @property
    def inertia_matrix(self) -> np.ndarray[tuple[int, ...], np.dtype[np.float64]]:
        """Manipulator inertia matrix at the specified configuration.

        Returns:
            Square inertia matrix with one row per degree of freedom.
        """
        return self._inertia_matrix

    def get_coriolis_matrix(self, dt: float) -> np.ndarray[tuple[int, ...], np.dtype[np.float64]]:
        """Calculate the Coriolis matrix.

        Returns:
            Coriolis matrix at the current configuration.
        """
        original_inertia_matrix = self._inertia_matrix
        current_q = self._q
        inertia_matrices_diff: list[np.ndarray[tuple[int, ...], np.dtype[np.float64]]] = []
        for i in range(self.dof):
            self._q = tuple([q + config.STEP if index == i else q for index, q in enumerate(current_q)])
            self._update()
            inertia_matrix_diff = (self._inertia_matrix - original_inertia_matrix) / config.STEP
            ensure_zeros(inertia_matrix_diff)
            inertia_matrices_diff.append(inertia_matrix_diff)
        self._q = current_q
        coriolis_matrix = np.zeros((self.dof, self.dof))
        self._update()
        q_diff = (np.array(self._q) - np.array(self._old_q)) / dt
        for i in range(self.dof):
            for j in range(self.dof):
                coriolis_matrix[i, j] = sum(
                    [
                        0.5
                        * (
                            inertia_matrices_diff[k][i, j]
                            + inertia_matrices_diff[j][i, k]
                            - inertia_matrices_diff[i][j, k]
                        )
                        * q_diff[k]
                        for k in range(self.dof)
                    ],
                )
        ensure_zeros(coriolis_matrix)
        return coriolis_matrix

    @property
    def jacobian(self) -> np.ndarray[tuple[int, ...], np.dtype[np.float64]]:
        """Manipulator Jacobian.

        Returns:
            Derivatives of the end effector position with respect to joint coordinates.
        """
        current_fkine = self.fkine
        current_q = self._q
        jacobian_data = np.zeros([6, self._dof])
        for i in range(self._dof):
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
    def jacobian_angles(self) -> np.ndarray[tuple[int, ...], np.dtype[np.float64]]:
        """Manipulator Jacobian including angular velocities.

        Returns:
            Derivatives of the end effector position with respect to joint coordinates.
        """
        return np.array(
            [
                *[[self._linear_jacobian[i, n] for i in range(self._dof)] for n in range(3)],
                *[[self._angular_jacobian[i, self._dof - 1, n] for i in range(self._dof)] for n in range(3)],
            ],
        )

    @property
    def transformation_matrices(self) -> list[NDArray[np.float64]]:
        """Homogeneous transformations for the manipulator.

        Returns:
            List of homogeneous transformations for the manipulator.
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
        """Homogeneous transformation for the end effector pose.

        Returns:
            Homogeneous transformation matrix.
        """
        return reduce(matmul, self.transformation_matrices)

    @property
    def fkine_drives(self) -> list[NDArray[np.float64]]:
        """Homogeneous transformation for each motor.

        Returns:
            Homogeneous transformation for each motor.
        """
        transformation_matrices = self.transformation_matrices
        return [reduce(matmul, transformation_matrices[:i], np.identity(4)) for i in range(self._dof + 1)]

    @property
    def _graph_position(self) -> list[list[float]]:
        return [
            list(dim)
            for dim in zip(*[list(fkine_drive[0:3, 3].transpose()) for fkine_drive in self.fkine_drives], strict=False)
        ]

    def plot_position(self, ax: Axes3D | None = None) -> tuple[Axes3D, Line3D]:
        """Plot the manipulator pose.

        Args:
            ax: axes for the plot.

        Returns:
            Axes and the plotted geometry.

        Raises:
            TypeError: Expected a 3D manipulator line.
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
        if not isinstance(manip_line, Line3D):
            raise TypeError('Expected a 3D manipulator line')
        return ax, manip_line

    def plot_trajectory(self, coords: list[list[float]], ax: Axes3D | None = None) -> Axes3D:
        """Plot the manipulator at the given coordinates.

        Args:
            ax: axes for the plot.
            coords: coordinates, for plotting the manipulator trajectory.

        Returns:
            Axes containing the trajectory.
        """
        if ax is None:
            fig = plt.figure()
            ax = fig.add_subplot(111, projection='3d')
        ax.set_xlabel('X, m')
        ax.set_ylabel('Y, m')
        ax.set_zlabel('Z, m')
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
        """Create an animation callback.

        Args:
            coords: joint coordinates.
            ax: axes for displaying the animation.

        Returns:
            Manipulator animation callback.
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
        """Animate the manipulator motion.

        Args:
            frame_step: interval between frames in milliseconds.
            plot: whether to display the plot.
            coords: joint coordinates.
            fig_axes: figure and axes for displaying the animation.

        Returns:
            Figure, axes and animation object.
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
        """Plot the manipulator workspace.

        Args:
            ax: axes for the plot.
            steps_amount: number of sampling steps.
        """
        if not ax:
            fig = plt.figure()
            ax = fig.add_subplot(111, projection='3d')
        q_combinations = [
            [
                drive.bounds[0] + (drive.bounds[1] - drive.bounds[0]) / (steps_amount - 1) * q_step
                for q_step in range(steps_amount)
            ]
            for drive in self.drives
        ]
        combinations_amount = steps_amount**self._dof
        combinations_log_length = steps_amount ** (self._dof - 1)
        for index, combination in enumerate(product(*q_combinations)):
            if index % (combinations_log_length - 1) == 0:
                self.logger.info(f'Calculation progress {100 / (combinations_amount - 1) * index:0.0f}%')
            self.q = tuple(combination)
            fkine = self.fkine
            ax.quiver(*fkine[0:3, 3], *fkine[0:3, 2])
        plt.show()

    def get_fkine_equations(self) -> Matrix:
        """Derive forward kinematics equations.

        Returns:
            Symbolic transformation from the base to the end effector.

        Raises:
            RuntimeError: Cannot derive forward kinematics equations.
        """
        q = symbols(f'q1:{len(self.q) + 1}')
        fkine_equations = eye(4)
        for drive_number, drive in enumerate(self._drives):
            drive_matrix = eye(4)
            if drive.is_rotational:
                drive_matrix[:3, :3] = R.rotz(q[drive_number])
            else:
                drive_matrix[2, 3] = q[drive_number]
            fkine_equations @= drive_matrix
            link = drive.child
            if not link:
                raise RuntimeError('Cannot derive forward kinematics equations')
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
        """Derive the Jacobian equations.

        Returns:
            Partial derivatives with respect to each joint coordinate.
        """
        fkine_equations = self.get_fkine_equations()
        q = symbols(f'q1:{len(self.q) + 1}')  # all joint coordinates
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
