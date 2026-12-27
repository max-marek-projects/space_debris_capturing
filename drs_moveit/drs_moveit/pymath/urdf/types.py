"""Type definitions for URDF."""

from typing import NotRequired, TypedDict


class UrdfTypesParams(TypedDict):
    """URDF serialization options."""

    short: NotRequired[bool]
    sdf: NotRequired[bool]
