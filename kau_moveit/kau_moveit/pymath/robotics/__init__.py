"""Пакет для работы с робототехникой."""

from .drive import Drive
from .gearbox import GearBox
from .motor import KUBOMotor, Motor

__all__ = ('Motor', 'KUBOMotor', 'GearBox', 'Drive')
