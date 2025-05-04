"""Базовый функционал URDF."""

import xml.etree.ElementTree as ET
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Iterator, final
from xml.etree.ElementTree import Element, ElementTree

import numpy as np
from numpy.typing import NDArray
from typing_extensions import Self, Unpack

from kau_moveit.pymath.math.matrices import R, T

from .types import UrdfTypesParams


class URDFBasic(ABC):
    """Базовый функионал URDF."""

    @property
    @abstractmethod
    def TAG(self) -> str:
        """Название тега."""
        ...

    def _get_tag_name(self, **kwargs: Unpack[UrdfTypesParams]) -> str:
        """Получить название тега по условиям."""
        return self.TAG

    def get_tree(self, **kwargs: Unpack[UrdfTypesParams]) -> ElementTree:
        """Получить дерево для URDF."""
        tree = ElementTree(element=self.to_urdf(**kwargs))
        ET.indent(tree)
        return tree

    def to_urdf(self, **kwargs: Unpack[UrdfTypesParams]) -> Element:
        """Получить urdf-представление элемента."""
        element = Element(self._get_tag_name(**kwargs), self._get_urdf_params(**kwargs))
        text = self._get_urdf_text(**kwargs)
        if text is not None:
            element.text = text
        element.extend(self._get_urdf_children(**kwargs))
        return element

    def _get_urdf_params(self, **kwargs: Unpack[UrdfTypesParams]) -> dict[str, str]:
        """Получить параметря для URDF-файла."""
        return {}

    def _get_urdf_children(self, **kwargs: Unpack[UrdfTypesParams]) -> list[Element]:
        """Получить дочерние элементы."""
        return []

    def _get_urdf_text(self, **kwargs: Unpack[UrdfTypesParams]) -> str | None:
        """Получить текст элемента."""
        return None


@dataclass
class PositionBasic(URDFBasic):
    """Базовый класс положения."""

    x: float = 0
    y: float = 0
    z: float = 0
    roll: float = 0
    pitch: float = 0
    yaw: float = 0

    @property
    def transformation_matrix(self) -> NDArray[np.float64]:
        """Получить матрицу однородного преобразования."""
        return T.transl(self.x, self.y, self.z) @ T.trotx(self.roll) @ T.troty(self.pitch) @ T.trotz(self.yaw)

    @classmethod
    def from_transformation_matrix(cls, matrix: NDArray[np.float64]) -> Self:
        """Получить из однородной матрицы преобразований."""
        return cls(matrix[0, 3], matrix[1, 3], matrix[2, 3], *R.to_rpy(matrix[:3, :3]))

    def __add__(self, other: Self) -> Self:
        """Сложить с другим положением."""
        return self.__class__.from_transformation_matrix(self.transformation_matrix @ other.transformation_matrix)


@final
class Origin(PositionBasic):
    """Положение элемента."""

    TAG = 'origin'

    def _get_tag_name(self, **kwargs: Unpack[UrdfTypesParams]) -> str:
        """Получить название тега."""
        if kwargs.get('sdf'):
            return 'pose'
        return super()._get_tag_name(**kwargs)

    def _get_urdf_params(self, **kwargs: Unpack[UrdfTypesParams]) -> dict[str, str]:
        """Получить параметры для тега."""
        if kwargs.get('sdf'):
            return {}
        return {
            'xyz': f'{self.x:.5g} {self.y:.5g} {self.z:.5g}',
            'rpy': f'{self.roll:.5g} {self.pitch:.5g} {self.yaw:.5g}',
        }

    def _get_urdf_text(self, **kwargs: Unpack[UrdfTypesParams]) -> str | None:
        """Получить текст тега."""
        if kwargs.get('sdf'):
            return f'{self.x:.5g} {self.y:.5g} {self.z:.5g} {self.roll:.5g} {self.pitch:.5g} {self.yaw:.5g}'
        return super()._get_urdf_text(**kwargs)

    def __iter__(self) -> Iterator:
        """Проитерировать параметры положения."""
        for param in [self.x, self.y, self.z, self.roll, self.pitch, self.yaw]:
            yield param
