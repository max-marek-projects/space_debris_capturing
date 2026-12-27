"""System configuration."""

from collections.abc import Iterator

from drs_moveit.pymath.urdf.materials import Material


class StageData:
    """Stage data."""

    # Masses
    MASS = 9000

    # Lengths
    L = 11.5
    L_CYLINDER = 10.41
    L_NOZZLE = 2.7

    # Widths
    R = 1.95
    R_NOZZLE = 0.95
    R_NOZZLE_MIN = 0.075
    COMBUSTION_CHAMBER_LENGTH = 0.30

    NOZZLE_SECTORS_AMOUNT = 8

    # Speeds
    SPEED = 0.21


class LinksData:
    """Link data."""

    # Lengths

    DENSITY = 772  # kg/m^3

    L = ((2.9, 2.5, 2.5, 2.9), 3.3)
    LD = 0.6
    LB = 0.4
    LH = 1.6
    LEE = 2.7
    initial_length_1 = 4.5

    # Widths
    R_OUTER = ((0.125, 0.1, 0.075, 0.05), 0.05)
    R_INNER = ((0.123, 0.098, 0.073, 0.04), 0.04)

    # Masses
    MEE = 100
    MD = 100
    MB = 25


class SpaceCraftData:
    """Spacecraft data."""

    LENGTH = 11.5
    RADIUS = 1.5
    FUEL_MASS = 5822
    BREAK_ENGINE_MASS = 464
    MASS = 15560
    MASS_EMPTY = 4170


class CapturingData:
    """Capture parameters."""

    GAP = 0.5


class Times:
    """Capture timeline."""

    POSITIONING = 7
    ALIGNMENT = 8.5
    CAPTURE = 9.5


class Paths:
    """File paths."""

    COORDS = './data/system/coords/'
    COORDS_FILENAME = 'q_{i}_{steps}.csv'
    SPEEDS_FILENAME = 'v_{i}_{steps}.csv'
    ACCELERATIONS_FILENAME = 'a_{i}_{steps}.csv'
    INERTIA_FILENAME = 'J_{i}_{steps}.csv'
    LOAD_FILENAME = 'F_{i}_{steps}.csv'
    POWER_FILENAME = 'P_{i}_{steps}.csv'
    STAGE_PLANE_ANGLES = 'stage_plane_angles.csv'
    STAGE_ANGLES = 'stage_angles.csv'
    TIMES = 'times.csv'

    SELECTED_DRIVES = './data/system/drives/drives.csv'
    SELECTED_CORRECTIONS = './data/system/drives/corrections.csv'


class Materials:
    """Materials, used in the project."""

    RED = Material('red', color=(0.8, 0, 0, 1))
    GREEN = Material('green', color=(0, 0.8, 0, 1))
    BLUE = Material('blue', color=(0, 0, 0.8, 1))
    YELLOW = Material('yellow', color=(0.8, 0.8, 0, 1))
    YELLOW_TRANSLUSENT = Material('yellow_translusent', color=(0.8, 0.8, 0, 0.2))
    WHITE_TRANSLUSENT = Material('white', color=(1, 1, 1, 0.5))
    BLACK = Material('black', color=(0, 0, 0, 1))
    GRAY = Material('gray', color=(0.5, 0.5, 0.5, 1))

    def __iter__(self) -> Iterator[Material]:
        """Get all colors defined by this class.

        Yields:
            Pose components in transformation order.
        """
        for _, value in vars(self).items():
            if isinstance(value, Material):
                yield value


class Colors:
    """All colors, used in URDF."""

    SPACE_CRAFT = Materials.RED
    DRIVE = Materials.BLACK
    LINK = Materials.BLUE
    CONNECTION = Materials.GRAY
    EE = Materials.GREEN
    STAGE = Materials.WHITE_TRANSLUSENT
