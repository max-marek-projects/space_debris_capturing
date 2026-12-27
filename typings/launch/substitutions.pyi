from collections.abc import Sequence

from . import Substitution, Value

class Command(Substitution):
    def __init__(self, command: Sequence[Value]) -> None: ...

class LaunchConfiguration(Substitution):
    def __init__(self, variable_name: str, *, default: Value | None = ...) -> None: ...

class PathJoinSubstitution(Substitution):
    def __init__(self, substitutions: Sequence[Value]) -> None: ...
