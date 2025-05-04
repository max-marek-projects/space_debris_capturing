"""Файл с типизацией работы с URDF."""

from typing import TypedDict

from typing_extensions import NotRequired


class UrdfTypesParams(TypedDict):
    """Параметры типов URDF-тегов."""

    short: NotRequired[bool]
    sdf: NotRequired[bool]
