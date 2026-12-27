"""Joint coordinate calculation."""

from collections.abc import Callable

from drs_moveit.pymath.exceptions import WrongArgumentValueError
from drs_moveit.pymath.math import Polynomial

from .config import Times


class Q:
    """Joint motion profile."""

    initial_position: float
    aligned_position: float

    positioning: Polynomial
    alignment: Polynomial
    capturing: Polynomial

    def __init__(
        self,
        get_initial_position: Callable[[float], float],
        get_aligned_position: Callable[[float], float],
    ) -> None:
        """Initialize the shoulder joint profile.

        Args:
            get_initial_position: function computing the initial joint position.
            get_aligned_position: function computing the aligned joint position.
        """
        self.get_initial_position = get_initial_position
        self.get_aligned_position = get_aligned_position
        self._stage_angle: float = 0
        self.refresh()

    def refresh(self) -> None:
        """Update the joint profile parameters."""
        self.initial_position = self.get_initial_position(self.stage_angle)
        self.aligned_position = self.get_aligned_position(self.stage_angle)

    @property
    def stage_angle(self) -> float:
        """Inclination of the stage rotation plane.

        Returns:
            Inclination of the rotation plane in radians.
        """
        return self._stage_angle

    @stage_angle.setter
    def stage_angle(self, value: float) -> None:
        """Set the inclination of the stage rotation plane.

        Args:
            value: inclination of the stage rotation plane.
        """
        self._stage_angle = value
        self.refresh()

    def __call__(self, t: float) -> float:
        """Evaluate the trajectory at a given time.

        Args:
            t: evaluation time.

        Returns:
            Joint coordinate at the given time.

        Raises:
            WrongArgumentValueError: Time must be at least 0.
        """
        if t < 0:
            raise WrongArgumentValueError('Time must be at least 0')
        if t < Times.POSITIONING:
            return self.positioning(t)
        if t < Times.ALIGNMENT:
            return self.alignment(t)
        return self.capturing(t)


class QShoulder(Q):
    """Shoulder joint coordinate."""

    def refresh(self) -> None:
        """Update the joint profile parameters."""
        super().refresh()
        self.positioning = Polynomial.from_points(
            times=[0, 0, Times.POSITIONING, Times.POSITIONING],
            is_derivative=[False, True, False, True],
            values=[0, 0, self.initial_position, 0],
        )
        self.alignment = Polynomial.from_points(
            times=[Times.POSITIONING, Times.POSITIONING, Times.ALIGNMENT],
            is_derivative=[False, True, False],
            values=[self.initial_position, 0, self.aligned_position],
        )
        self.capturing = Polynomial.from_points(
            times=[Times.ALIGNMENT, Times.ALIGNMENT, Times.CAPTURE],
            is_derivative=[False, True, False],
            values=[
                self.aligned_position,
                self.alignment.derivative(Times.ALIGNMENT),
                0,
            ],
        )


class QTranslational(Q):
    """Telescopic joint coordinate."""

    def __init__(
        self,
        get_initial_position: Callable[[float], float],
        get_aligned_position: Callable[[float], float],
        final_position: float,
    ) -> None:
        """Initialize the shoulder joint profile.

        Args:
            final_position: final joint coordinate.
            get_initial_position: function computing the initial joint position.
            get_aligned_position: function computing the aligned joint position.
        """
        self.final_position = final_position
        super().__init__(get_initial_position, get_aligned_position)

    def refresh(self) -> None:
        """Update the joint profile parameters."""
        super().refresh()
        self.positioning = Polynomial.from_points(
            times=[0, 0, Times.POSITIONING],
            is_derivative=[False, True, False],
            values=[0, 0, self.initial_position],
        )
        self.capturing = Polynomial.from_points(
            times=[Times.ALIGNMENT, Times.CAPTURE, Times.CAPTURE],
            is_derivative=[False, False, True],
            values=[self.aligned_position, self.final_position, 0],
        )
        self.alignment = Polynomial.from_points(
            times=[
                Times.POSITIONING,
                Times.POSITIONING,
                Times.ALIGNMENT,
                Times.ALIGNMENT,
            ],
            is_derivative=[False, True, False, True],
            values=[
                self.initial_position,
                self.positioning.derivative(Times.POSITIONING),
                self.aligned_position,
                self.capturing.derivative(Times.ALIGNMENT),
            ],
        )


class QWrist(Q):
    """Telescopic joint coordinate."""

    def refresh(self) -> None:
        """Update the joint profile parameters."""
        super().refresh()
        self.positioning = Polynomial.from_points(
            times=[0, 0, Times.POSITIONING],
            is_derivative=[False, True, False],
            values=[0, 0, self.initial_position],
        )
        self.alignment = Polynomial.from_points(
            times=[
                Times.POSITIONING,
                Times.POSITIONING,
                Times.ALIGNMENT,
                Times.ALIGNMENT,
            ],
            is_derivative=[False, True, False, True],
            values=[self.initial_position, 0, self.aligned_position, 0],
        )
        self.capturing = Polynomial.from_points(
            times=[Times.ALIGNMENT, Times.ALIGNMENT, Times.CAPTURE],
            is_derivative=[False, True, False],
            values=[self.aligned_position, 0, 0],
        )
