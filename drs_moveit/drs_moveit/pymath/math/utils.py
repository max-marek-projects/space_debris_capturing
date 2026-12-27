"""Mathematical utilities."""

from typing import TypeVar

import numpy as np
from numpy.typing import NDArray


def get_tensor(
    vector: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute the tensor from a vector.

    Returns:
        Inertia tensor for a unit mass at the given position.
    """
    vector = vector[:, 0]
    return np.array(
        [
            [vector[1] ** 2 + vector[2] ** 2, -vector[0] * vector[1], -vector[0] * vector[2]],
            [-vector[0] * vector[1], vector[0] ** 2 + vector[2] ** 2, -vector[1] * vector[2]],
            [-vector[0] * vector[2], -vector[1] * vector[2], vector[0] ** 2 + vector[1] ** 2],
        ],
    )


Matrix = TypeVar('Matrix', bound=NDArray[np.float64])


def ensure_zeros[Matrix: NDArray[np.float64]](matrix: Matrix) -> Matrix:
    """Replace small matrix entries, with zeros.

    Returns:
        Input matrix with near-zero entries set to zero.
    """
    matrix[abs(matrix) < 1e-7] = 0
    return matrix
