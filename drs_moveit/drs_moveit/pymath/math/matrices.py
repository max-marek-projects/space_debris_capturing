"""Matrix utilities."""

import csv
import math
import pathlib
from typing import overload

import numpy as np
import sympy
from matplotlib import pyplot as plt
from mpl_toolkits.mplot3d.axes3d import Axes3D
from numpy.typing import NDArray

from .utils import ensure_zeros


class MatrixUtils:
    """Matrix operations."""

    @staticmethod
    def from_file(filename: str) -> NDArray[np.float64]:
        """Load a matrix from a file.

        Args:
            filename: file name.

        Returns:
            Matrix containing the loaded data.
        """
        with pathlib.Path(filename).open('r', newline='') as file:
            reader = csv.reader(file)
            return np.array([[float(item) for item in row] for row in reader])

    # Plotting

    @staticmethod
    def plot(
        matrix: NDArray[np.float64],
        x_values: NDArray[np.float64],
        y_values: NDArray[np.float64],
        ax: Axes3D | None = None,
    ) -> Axes3D:
        """Plot the matrix as a 3D surface.

        Args:
            matrix: matrix of samples.
            x_values: values along axis x.
            y_values: values along axis y.
            ax: axes, on which to draw the plot.

        Returns:
            Axes containing the surface.
        """
        if ax is None:
            fig = plt.figure()
            ax = fig.add_subplot(111, projection='3d')
        x_mesh, y_mesh = np.meshgrid(x_values, y_values)
        ax.plot_surface(
            x_mesh,
            y_mesh,
            matrix,
            cmap='YlGnBu_r',
        )
        return ax

    @staticmethod
    def save_to_file(
        matrix: NDArray[np.float64],
        filename: str,
        precision: float = 5,
    ) -> None:
        """Save to a file.

        Args:
            matrix: matrix of samples.
            precision: precision of the result.
            filename: output file name.
        """
        np.savetxt(filename, matrix, fmt=f'%.{precision}f', delimiter=',')


class R:
    """Rotation matrices."""

    @staticmethod
    def _rotation(theta: float | sympy.Expr, axis: int) -> NDArray[np.float64] | sympy.Matrix:
        """Rotate in the plane perpendicular to the selected axis.

        Returns:
            Numeric or symbolic rotation matrix.
        """
        i, j = (axis + 1) % 3, (axis + 2) % 3
        if isinstance(theta, sympy.Expr):
            symbolic = sympy.eye(3)
            symbolic[i, i] = symbolic[j, j] = sympy.cos(theta)
            symbolic[i, j] = -sympy.sin(theta)
            symbolic[j, i] = sympy.sin(theta)
            return symbolic
        numeric = np.eye(3, dtype=np.float64)
        numeric[i, i] = numeric[j, j] = math.cos(theta)
        numeric[i, j] = -math.sin(theta)
        numeric[j, i] = math.sin(theta)
        return ensure_zeros(numeric)

    @classmethod
    @overload
    def rotx(cls, theta: float) -> NDArray[np.float64]: ...

    @classmethod
    @overload
    def rotx(cls, theta: sympy.Expr) -> sympy.Matrix: ...

    @classmethod
    def rotx(cls, theta: float | sympy.Expr) -> NDArray[np.float64] | sympy.Matrix:
        """Build a rotation about the x axis.

        Returns:
            Rotation matrix about the x axis.
        """
        return cls._rotation(theta, 0)

    @classmethod
    @overload
    def roty(cls, theta: float) -> NDArray[np.float64]: ...

    @classmethod
    @overload
    def roty(cls, theta: sympy.Expr) -> sympy.Matrix: ...

    @classmethod
    def roty(cls, theta: float | sympy.Expr) -> NDArray[np.float64] | sympy.Matrix:
        """Build a rotation about the y axis.

        Returns:
            Rotation matrix about the y axis.
        """
        return cls._rotation(theta, 1)

    @classmethod
    @overload
    def rotz(cls, theta: float) -> NDArray[np.float64]: ...

    @classmethod
    @overload
    def rotz(cls, theta: sympy.Expr) -> sympy.Matrix: ...

    @classmethod
    def rotz(cls, theta: float | sympy.Expr) -> NDArray[np.float64] | sympy.Matrix:
        """Build a rotation about the z axis.

        Returns:
            Rotation matrix about the z axis.
        """
        return cls._rotation(theta, 2)

    @staticmethod
    def to_rpy(rotational: NDArray[np.float64]) -> tuple[float, float, float]:
        """Extract roll, pitch and yaw from a rotation matrix.

        Returns:
            Roll, pitch and yaw in radians.

        Raises:
            ValueError: Matrix dimensions must be 3x3.
        """
        if len(rotational) != 3 or any(len(row) != 3 for row in rotational):
            raise ValueError('Matrix dimensions must be 3x3')

        # Compute angle pitch (θ)
        pitch = math.asin(-rotational[2][0])

        # Check for singularities (cos(pitch) == 0)
        if abs(math.cos(pitch)) < 1e-6:
            # Singular case (pitch = ±90°)
            roll = math.atan2(-rotational[1][2], rotational[1][1])
            yaw = 0.0
        else:
            # General case
            roll = math.atan2(rotational[2][1], rotational[2][2])
            yaw = math.atan2(rotational[1][0], rotational[0][0])

        return (roll, pitch, yaw)

    @staticmethod
    def from_quaternions(qx: float = 0, qy: float = 0, qz: float = 0, qw: float = 6) -> NDArray[np.float64]:
        """Convert a quaternion to a rotation matrix.

        Returns:
            Rotation matrix 3x3.
        """
        # First row of the rotation matrix
        r00 = 1 - 2 * (qy**2 + qz**2)
        r01 = 2 * (qx * qy - qz * qw)
        r02 = 2 * (qx * qz + qy * qw)

        # Second row of the rotation matrix
        r10 = 2 * (qx * qy + qz * qw)
        r11 = 1 - 2 * (qx**2 + qz**2)
        r12 = 2 * (qy * qz - qx * qw)

        # Third row of the rotation matrix
        r20 = 2 * (qx * qz - qy * qw)
        r21 = 2 * (qy * qz + qx * qw)
        r22 = 1 - 2 * (qx**2 + qy**2)

        # 3x3 rotation matrix
        rot_matrix = np.array([[r00, r01, r02], [r10, r11, r12], [r20, r21, r22]])
        return ensure_zeros(rot_matrix)


class T:
    """Homogeneous transformation matrices."""

    @staticmethod
    @overload
    def transl(x: float = 0, y: float = 0, z: float = 0) -> NDArray[np.float64]: ...

    @staticmethod
    @overload
    def transl(
        x: sympy.Expr | float = 0, y: sympy.Expr | float = 0, z: sympy.Expr | float = 0
    ) -> sympy.Matrix | NDArray[np.float64]: ...

    @staticmethod
    def transl(
        x: float | sympy.Expr = 0,
        y: float | sympy.Expr = 0,
        z: float | sympy.Expr = 0,
    ) -> NDArray[np.float64] | sympy.Matrix:
        """Build a homogeneous translation matrix.

        Returns:
            Homogeneous translation matrix.
        """
        t = [x, y, z]

        transform = (
            sympy.eye(4)
            if any(isinstance(value, sympy.Expr) for value in (x, y, z))
            else np.identity(4, dtype=np.float64)
        )
        transform[:3, 3] = t
        return transform

    @staticmethod
    @overload
    def from_rotational(
        rotational: NDArray[np.float64],
        x: float = 0,
        y: float = 0,
        z: float = 0,
    ) -> NDArray[np.float64]: ...

    @staticmethod
    @overload
    def from_rotational(
        rotational: sympy.Matrix,
        x: sympy.Expr | float = 0,
        y: sympy.Expr | float = 0,
        z: sympy.Expr | float = 0,
    ) -> sympy.Matrix: ...

    @staticmethod
    def from_rotational(
        rotational: NDArray[np.float64] | sympy.Matrix,
        x: float | sympy.Expr = 0,
        y: float | sympy.Expr = 0,
        z: float | sympy.Expr = 0,
    ) -> NDArray[np.float64] | sympy.Matrix:
        """Build a homogeneous transformation from a rotation matrix.

        Returns:
            Homogeneous transformation with the specified rotation and translation.
        """
        if isinstance(rotational, sympy.Matrix):
            result = sympy.eye(4)
            result[:3, :3] = rotational
            result[:3, 3] = [x, y, z]
            return result
        transform = np.identity(4, dtype=rotational.dtype)
        for i, value in zip(range(3), (x, y, z), strict=False):
            transform[i, 3] = value
        transform[:3, :3] = rotational
        return transform

    @classmethod
    def trotx(cls, theta: float) -> NDArray[np.float64]:
        """Homogeneous rotation about axis x.

        Returns:
            Homogeneous rotation about the x axis.
        """
        return cls.from_rotational(R.rotx(theta))

    @classmethod
    def troty(cls, theta: float) -> NDArray[np.float64]:
        """Homogeneous rotation about axis y.

        Returns:
            Homogeneous rotation about the y axis.
        """
        return cls.from_rotational(R.roty(theta))

    @classmethod
    def trotz(cls, theta: float) -> NDArray[np.float64]:
        """Homogeneous rotation about axis z.

        Returns:
            Homogeneous rotation about the z axis.
        """
        return cls.from_rotational(R.rotz(theta))

    @classmethod
    def to_rpy(cls, matrix: NDArray[np.float64]) -> tuple[float, float, float, float, float, float]:
        """Convert a matrix to xyz rpy.

        Returns:
            Roll, pitch, yaw and Cartesian position.
        """
        return (*R.to_rpy(matrix[:3, :3]), float(matrix[0, 3]), float(matrix[1, 3]), float(matrix[2, 3]))
