class Vector3:
    x: float
    y: float
    z: float

class Quaternion:
    x: float
    y: float
    z: float
    w: float

class Pose:
    position: Vector3
    orientation: Quaternion

class PoseArray:
    poses: list[Pose]

class Transform:
    translation: Vector3
    rotation: Quaternion

class TransformStamped:
    transform: Transform
