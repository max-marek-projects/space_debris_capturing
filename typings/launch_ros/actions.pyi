from collections.abc import Mapping, Sequence

from launch import Action, Value
from launch.conditions import IfCondition

from .parameter_descriptions import ParameterValue

class Node(Action):
    def __init__(
        self,
        *,
        package: str,
        executable: str,
        name: str = ...,
        output: str = ...,
        arguments: Sequence[Value] = ...,
        parameters: Sequence[Mapping[str, Value | ParameterValue | bool | float] | Value] = ...,
        condition: IfCondition = ...,
        remappings: Sequence[tuple[Value, Value]] = ...,
    ) -> None: ...
