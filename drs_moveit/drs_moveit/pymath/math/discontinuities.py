"""General utilities."""


def saturation(value: float, min_value: float | None = None, max_value: float | None = None) -> float:
    """Clamp a value between the lower and upper bounds.

    Args:
        value: input value.
        max_value: upper bound.
        min_value: lower bound.

    Returns:
        Input clipped to the specified bounds.
    """
    if min_value is not None:
        value = max(value, min_value)
    if max_value is not None:
        value = min(value, max_value)
    return value


class Backlash:
    """Backlash model."""

    def __init__(self, deadzone: float) -> None:
        """Initialize the backlash model.

        Args:
            deadzone: dead zone width.
        """
        self.deadzone = deadzone
        self.deadzone_up = self.deadzone / 2
        self.deadzone_down = -self.deadzone / 2
        self.backlash_position: float = 0
        self.input: float = 0
        self.output: float = 0

    def __call__(self, input_value: float) -> float:
        """Set the current position.

        Args:
            input_value: input value.

        Returns:
            Output after accounting for backlash.
        """
        increase = input_value - self.input
        self.input = input_value
        self.backlash_position += increase
        if self.backlash_position > self.deadzone_up:
            self.output += self.backlash_position - self.deadzone_up
            self.backlash_position = self.deadzone_up
        elif self.backlash_position < self.deadzone_down:
            self.output += self.backlash_position - self.deadzone_down
            self.backlash_position = self.deadzone_down
        return self.output
