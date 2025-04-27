"""Базовый функционал URDF."""

import xml.etree.ElementTree as ET
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Iterator, final
from xml.etree.ElementTree import Element, ElementTree


class URDFBasic(ABC):
    """Базовый функионал URDF."""

    @property
    @abstractmethod
    def TAG(self) -> str:
        """Название тега."""
        ...

    @property
    def tree(self) -> ElementTree:
        """Получить дерево для URDF."""
        tree = ElementTree(element=self.to_urdf())
        ET.indent(tree)
        return tree

    def to_urdf(self, short: bool = False) -> Element:
        """Получить urdf-представление элемента."""
        element = Element(self.TAG, self._get_urdf_params(short))
        for child in self._get_urdf_children(short):
            element.append(child)
        return element

    def _get_urdf_params(self, short: bool = False) -> dict[str, str]:
        """Получить параметря для URDF-файла."""
        return {}

    def _get_urdf_children(self, short: bool = False) -> list[Element]:
        """Получить дочерние элементы."""
        return []


@final
@dataclass
class Origin(URDFBasic):
    """Положение элемента."""

    x: float = 0
    y: float = 0
    z: float = 0
    roll: float = 0
    pitch: float = 0
    yaw: float = 0

    TAG = 'origin'

    def _get_urdf_params(self, short: bool = False) -> dict[str, str]:
        return {
            'xyz': f'{self.x:.5g} {self.y:.5g} {self.z:.5g}',
            'rpy': f'{self.roll:.5g} {self.pitch:.5g} {self.yaw:.5g}',
        }

    def __add__(self, other: 'Origin') -> 'Origin':
        """Сложить с другим положением."""
        return Origin(
            self.x + other.x,
            self.y + other.y,
            self.z + other.z,
            self.roll + other.roll,
            self.pitch + other.pitch,
            self.yaw + other.yaw,
        )

    def __iter__(self) -> Iterator:
        """Проитерировать параметры положения."""
        for param in [self.x, self.y, self.z, self.roll, self.pitch, self.yaw]:
            yield param
