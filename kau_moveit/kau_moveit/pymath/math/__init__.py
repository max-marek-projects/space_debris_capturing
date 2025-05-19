"""Пакет для работы с математикой."""

from .discontinuities import Backlash, saturation
from .equations import Polinomial
from .fundamentals import PascalTriangle
from .matrices import MatrixUtils
from .transfer_functions import PID, Integrator, TransferFunction
from .utils import get_tensor

__all__ = (
    'TransferFunction',
    'PID',
    'Integrator',
    'PascalTriangle',
    'saturation',
    'Backlash',
    'Polinomial',
    'get_tensor',
    'MatrixUtils',
)
