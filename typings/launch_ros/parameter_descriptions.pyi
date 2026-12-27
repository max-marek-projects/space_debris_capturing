from launch import Value

class ParameterValue:
    def __init__(self, value: Value, *, value_type: type[str]) -> None: ...
