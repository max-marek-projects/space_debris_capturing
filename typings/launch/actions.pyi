from collections.abc import Iterable, Sequence

from . import Action, Value
from .conditions import IfCondition
from .event_handlers import OnProcessExit
from .launch_description_sources import PythonLaunchDescriptionSource

class DeclareLaunchArgument(Action):
    def __init__(
        self,
        name: str,
        *,
        default_value: Value | Sequence[Value] = ...,
        description: str = ...,
        choices: Sequence[str] = ...,
    ) -> None: ...

class ExecuteProcess(Action):
    def __init__(self, *, cmd: Sequence[Value], output: str = ...) -> None: ...

class RegisterEventHandler(Action):
    def __init__(self, event_handler: OnProcessExit) -> None: ...

class IncludeLaunchDescription(Action):
    def __init__(
        self,
        launch_description_source: PythonLaunchDescriptionSource,
        *,
        launch_arguments: Iterable[tuple[str, Value | Sequence[Value]]] = ...,
        condition: IfCondition = ...,
    ) -> None: ...

class AppendEnvironmentVariable(Action):
    def __init__(self, name: str, value: Value) -> None: ...
