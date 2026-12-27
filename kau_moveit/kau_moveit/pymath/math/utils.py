"""Дополнительные функции для работы с математическими функциями."""

from typing import Any, TypeVar

import numpy as np
from numpy.typing import NDArray


def get_tensor(
    vector: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Получить тензор из вектора."""
    vector = vector[:, 0]
    try:
        return np.array(
            [
                [vector[1] ** 2 + vector[2] ** 2, -vector[0] * vector[1], -vector[0] * vector[2]],
                [-vector[0] * vector[1], vector[0] ** 2 + vector[2] ** 2, -vector[1] * vector[2]],
                [-vector[0] * vector[2], -vector[1] * vector[2], vector[0] ** 2 + vector[1] ** 2],
            ],
        )
    except IndexError:
        raise


Matrix = TypeVar('Matrix', bound=NDArray[np.floating[Any]])


def ensure_zeros[Matrix: NDArray[np.floating[Any]]](matrix: Matrix) -> Matrix:
    """Удалить все минимальные значения из матрицы, оставив только нули."""
    matrix[abs(matrix) < 1e-7] = 0
    return matrix
