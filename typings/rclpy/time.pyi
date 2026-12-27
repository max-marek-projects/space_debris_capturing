from .duration import Duration

class Time:
    nanoseconds: int
    def __sub__(self, other: Time) -> Duration: ...
