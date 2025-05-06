"""Дополнительный функционал для матриц."""

import csv
from math import asin, atan2, cos, sin

import numpy as np
from matplotlib import pyplot as plt
from mpl_toolkits.mplot3d.axes3d import Axes3D  # type: ignore[import-untyped]
from numpy.typing import NDArray

from .utils import ensure_zeros


class MatrixUtils:
    """Функции для матриц."""

    @staticmethod
    def from_file(filename: str) -> NDArray[np.float64]:
        """Из файла.

        Args:
            filename: имя файла.

        Returns:
            Матрица со считанными из файла данными.
        """
        with open(filename, 'r', newline='') as file:
            reader = csv.reader(file)
            return np.array([[float(item) for item in row] for row in reader])

    # Вывод на график

    @staticmethod
    def plot(
        matrix: NDArray[np.float64],
        x_values: NDArray[np.float64],
        y_values: NDArray[np.float64],
        ax: Axes3D | None = None,
    ) -> Axes3D:
        """Вывести матрицу в виде 3д графика.

        Args:
            x_values: значения по оси x.
            y_values: значения по оси y.
            ax: оси, куда необходимо изобразить график.
        """
        if ax is None:
            fig = plt.figure()
            ax = fig.add_subplot(111, projection='3d')
        x_mesh, y_mesh = np.meshgrid(x_values, y_values)
        ax.plot_surface(  # type: ignore[union-attr]
            x_mesh,
            y_mesh,
            matrix,
            cmap=plt.cm.YlGnBu_r,  # type: ignore[attr-defined]
        )
        return ax

    @staticmethod
    def save_to_file(
        matrix: NDArray[np.float64],
        filename: str,
        precision: float = 5,
    ) -> None:
        """Сохранить в файл.

        Args:
            filename: имя файла для сохранения матрицы.
        """
        np.savetxt(filename, matrix, fmt=f'%.{precision}f', delimiter=',')


class R:
    """Матрицы поворота."""

    @staticmethod
    def rotx(theta: float) -> NDArray[np.float64]:
        """Получить матрицу поворота вокруг оси x."""
        ct = cos(theta)
        st = sin(theta)
        return ensure_zeros(np.array([[1, 0, 0], [0, ct, -st], [0, st, ct]], dtype=np.float64))

    @staticmethod
    def roty(theta: float) -> NDArray[np.float64]:
        """Получить матрицу поворота вокруг оси x."""
        ct = cos(theta)
        st = sin(theta)
        return ensure_zeros(np.array([[ct, 0, st], [0, 1, 0], [-st, 0, ct]], dtype=np.float64))

    @staticmethod
    def rotz(theta: float) -> NDArray[np.float64]:
        """Получить матрицу поворота вокруг оси x."""
        ct = cos(theta)
        st = sin(theta)
        return ensure_zeros(np.array([[ct, -st, 0], [st, ct, 0], [0, 0, 1]], dtype=np.float64))

    @staticmethod
    def to_rpy(rotational: NDArray[np.float64]) -> tuple[float, float, float]:
        """Преобразовать матрицу поворота в углы rpy."""
        if len(rotational) != 3 or any(len(row) != 3 for row in rotational):
            raise ValueError('Матрица должна быть 3x3')

        # Вычисление угла pitch (θ)
        pitch = asin(-rotational[2][0])

        # Проверка на сингулярность (cos(pitch) == 0)
        if abs(cos(pitch)) < 1e-6:
            # Сингулярный случай (pitch = ±90°)
            roll = atan2(-rotational[1][2], rotational[1][1])
            yaw = 0.0
        else:
            # Общий случай
            roll = atan2(rotational[2][1], rotational[2][2])
            yaw = atan2(rotational[1][0], rotational[0][0])

        return (roll, pitch, yaw)

    @staticmethod
    def from_quaternions(qx: float = 0, qy: float = 0, qz: float = 0, qw: float = 6) -> NDArray[np.float64]:
        """Конвертировать набор кватернионов в матрицу поворота.

        Returns:
            Матрицу поворота 3x3.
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
    """Однородные матрицы преобразования."""

    @staticmethod
    def transl(x: float = 0, y: float = 0, z: float = 0) -> NDArray[np.float64]:
        """Получить однородную матрицу преобразования для перемещений."""
        t = np.array([x, y, z], dtype=np.float64)

        T = np.identity(4, dtype=t.dtype)
        T[:3, 3] = t
        return T

    @staticmethod
    def from_rotational(
        rotational: NDArray[np.float64],
        x: float = 0,
        y: float = 0,
        z: float = 0,
    ) -> NDArray[np.float64]:
        """ПОлучить матрицу однородного преобразования из матрицы поворота."""
        T = np.identity(4, dtype=rotational.dtype)
        for i, value in zip(range(3), (x, y, z)):
            T[i, 3] = value
        T[:3, :3] = rotational
        return T

    @classmethod
    def trotx(cls, theta: float) -> NDArray[np.float64]:
        """Матрица однородного преобразования с поворотом вопрук оси x."""
        return cls.from_rotational(R.rotx(theta))

    @classmethod
    def troty(cls, theta: float) -> NDArray[np.float64]:
        """Матрица однородного преобразования с поворотом вопрук оси y."""
        return cls.from_rotational(R.roty(theta))

    @classmethod
    def trotz(cls, theta: float) -> NDArray[np.float64]:
        """Матрица однородного преобразования с поворотом вопрук оси z."""
        return cls.from_rotational(R.rotz(theta))

    @classmethod
    def to_rpy(cls, matrix: NDArray[np.float64]) -> tuple[float, float, float, float, float, float]:
        """Преобразовать матрицу к виду xyz rpy."""
        return (*R.to_rpy(matrix[:3, :3]), *matrix[:3, 3])
