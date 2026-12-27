from collections.abc import Sequence

class JointState:
    name: Sequence[str]
    position: Sequence[float]
    velocity: Sequence[float]
