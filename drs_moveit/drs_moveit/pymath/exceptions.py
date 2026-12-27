"""Project exceptions."""


class WrongArgumentValueError(Exception):
    """Invalid function argument."""

    pass


class AlgorithmFailureError(Exception):
    """Algorithm failed."""

    pass


class MutuallyExclusiveArgumentsError(Exception):
    """Mutually exclusive arguments supplied."""

    pass
