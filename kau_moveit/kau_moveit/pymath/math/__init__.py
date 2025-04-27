"""Пакет для работы с математикой."""

from .discontinuities import Backlash, saturation
from .equations import Polinomial
from .fundamentals import PascalTriangle
from .matrices import MatrixUtils
from .transfer_functions import Integrator, TransferFunction
from .utils import get_tensor

__all__ = (
    'TransferFunction',
    'Integrator',
    'PascalTriangle',
    'saturation',
    'Backlash',
    'Polinomial',
    'get_tensor',
    'MatrixUtils',
)
