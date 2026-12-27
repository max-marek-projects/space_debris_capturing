"""DRS manipulator exceptions."""


class RequiredActionNotPerformedError(Exception):
    """A prerequisite operation has not run."""

    pass


class CoordinateOutOfBoundsError(Exception):
    """Coordinate outside the permitted range."""

    pass
