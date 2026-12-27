"""Файл с типизацией работы с URDF."""

from typing import NotRequired, TypedDict


class UrdfTypesParams(TypedDict):
    """Параметры типов URDF-тегов."""

    short: NotRequired[bool]
    sdf: NotRequired[bool]
