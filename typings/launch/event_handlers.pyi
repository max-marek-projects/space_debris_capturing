from collections.abc import Sequence

from . import Action

class OnProcessExit:
    def __init__(self, *, target_action: Action, on_exit: Sequence[Action]) -> None: ...
