"""Model of the manipulator aboard the debris removal spacecraft."""

from math import cos, pi, sin

import numpy as np

from drs_moveit.pymath.bodies import Cylinder, HollowCylinder, Point
from drs_moveit.pymath.robotics import Drive
from drs_moveit.pymath.robotics.manipulator import Link, Manipulator
from drs_moveit.pymath.urdf import Origin

from .config import Colors, LinksData


class DRSManipulator(Manipulator):
    """Manipulator aboard the debris removal spacecraft."""

    def __init__(self) -> None:
        """Initialize the spacecraft manipulator model."""
        link1 = Link(
            'link1',
            (0, 0, 0),
            angles=(pi / 2, 0, 0),
        )
        link2 = Link(
            'link2',
            (
                LinksData.LD * 1.5 + LinksData.L[0][0] + LinksData.LB,
                0,
                0,
            ),
            bodies=[
                Cylinder(
                    LinksData.MD / 2,
                    LinksData.LD / 2,
                    LinksData.R_OUTER[0][0],
                    origin=Origin(x=LinksData.LD / 4, pitch=pi / 2),
                    material=Colors.DRIVE,
                    add_collision=False,
                ),
                Cylinder(
                    LinksData.MD,
                    LinksData.LD,
                    LinksData.R_OUTER[0][0],
                    origin=Origin(x=LinksData.LD, pitch=pi / 2),
                    material=Colors.DRIVE,
                ),
                HollowCylinder.from_density(
                    LinksData.DENSITY,
                    LinksData.L[0][0],
                    LinksData.R_OUTER[0][0],
                    LinksData.R_INNER[0][0],
                    origin=Origin(x=LinksData.LD * 1.5 + LinksData.L[0][0] / 2, pitch=pi / 2),
                    material=Colors.LINK,
                    add_collision=False,
                ),
                Cylinder(
                    LinksData.MB / 2,
                    LinksData.LB,
                    LinksData.R_OUTER[0][0],
                    origin=Origin(x=LinksData.LD * 1.5 + LinksData.L[0][0] + LinksData.LB / 2, pitch=pi / 2),
                    material=Colors.CONNECTION,
                    add_collision=False,
                ),
            ],
            angles=(pi / 2, pi / 2, 0),
        )
        link31 = Link(
            'link31',
            (0, 0, 0),
            bodies=[
                Cylinder(
                    LinksData.MB / 2,
                    LinksData.LB,
                    LinksData.R_OUTER[0][1],
                    material=Colors.CONNECTION,
                    origin=Origin(0, 0, -(LinksData.LB / 2 + LinksData.L[0][1] + LinksData.LB)),
                    add_collision=False,
                ),
                HollowCylinder.from_density(
                    LinksData.DENSITY,
                    LinksData.L[0][1],
                    LinksData.R_OUTER[0][1],
                    LinksData.R_INNER[0][1],
                    material=Colors.LINK,
                    origin=Origin(
                        0,
                        0,
                        -(LinksData.L[0][1] / 2 + LinksData.LB),
                    ),
                    add_collision=False,
                ),
                Cylinder(
                    LinksData.MB / 2,
                    LinksData.LB,
                    LinksData.R_OUTER[0][1],
                    material=Colors.CONNECTION,
                    origin=Origin(0, 0, -(LinksData.LB / 2)),
                    add_collision=False,
                ),
            ],
        )
        link32 = Link(
            'link32',
            (0, 0, 0),
            bodies=[
                Cylinder(
                    LinksData.MB / 2,
                    LinksData.LB,
                    LinksData.R_OUTER[0][2],
                    material=Colors.CONNECTION,
                    origin=Origin(
                        0,
                        0,
                        -(LinksData.LB / 2 + LinksData.L[0][2] + LinksData.LB),
                    ),
                    add_collision=False,
                ),
                HollowCylinder.from_density(
                    LinksData.DENSITY,
                    LinksData.L[0][2],
                    LinksData.R_OUTER[0][2],
                    LinksData.R_INNER[0][2],
                    material=Colors.LINK,
                    origin=Origin(0, 0, -(LinksData.L[0][2] / 2 + LinksData.LB)),
                    add_collision=False,
                ),
                Cylinder(
                    LinksData.MB / 2,
                    LinksData.LB,
                    LinksData.R_OUTER[0][2],
                    material=Colors.CONNECTION,
                    origin=Origin(0, 0, -(LinksData.LB / 2)),
                    add_collision=False,
                ),
            ],
        )
        link3 = Link(
            'link33',
            (0, 0, LinksData.LD / 2),
            bodies=[
                Cylinder(
                    LinksData.MB / 2,
                    LinksData.LB,
                    LinksData.R_OUTER[0][3],
                    material=Colors.CONNECTION,
                    origin=Origin(z=-(LinksData.LB / 2 + LinksData.L[0][3])),
                    add_collision=False,
                ),
                HollowCylinder.from_density(
                    LinksData.DENSITY,
                    LinksData.L[0][3],
                    LinksData.R_OUTER[0][3],
                    LinksData.R_INNER[0][3],
                    material=Colors.LINK,
                    origin=Origin(z=-(LinksData.L[0][3] / 2)),
                ),
                Cylinder(
                    LinksData.MD / 2,
                    LinksData.LD / 2,
                    LinksData.R_OUTER[0][0],
                    material=Colors.DRIVE,
                    origin=Origin(z=LinksData.LD / 4),
                    add_collision=False,
                ),
            ],
            angles=(pi / 2, 0, 0),
        )
        link4 = Link('link4', (0, 0, 0), angles=(-pi / 2, -pi / 2, 0))
        link5 = Link(
            'link5',
            (LinksData.LD / 2 + LinksData.L[1], 0, 0),
            bodies=[
                Cylinder(
                    LinksData.MD / 2,
                    LinksData.LD / 2,
                    LinksData.R_OUTER[0][0],
                    origin=Origin(x=LinksData.LD / 4, pitch=pi / 2),
                    material=Colors.DRIVE,
                ),
                HollowCylinder.from_density(
                    LinksData.DENSITY,
                    LinksData.L[1],
                    LinksData.R_OUTER[1],
                    LinksData.R_INNER[1],
                    origin=Origin(x=LinksData.LD / 2 + LinksData.L[1] / 2, pitch=pi / 2),
                    material=Colors.LINK,
                ),
                Point(
                    LinksData.MEE,
                    origin=Origin(x=LinksData.LD / 2 + LinksData.LEE, pitch=pi / 2),
                    material=Colors.EE,
                    add_collision=False,
                ),
                Cylinder(
                    LinksData.MD,
                    LinksData.LD,
                    LinksData.R_OUTER[0][0],
                    origin=Origin(x=LinksData.LH, pitch=pi / 2),
                    material=Colors.DRIVE,
                    add_collision=False,
                ),
            ],
            angles=(pi / 2, pi / 2, 0),
        )
        drive1 = Drive('drive1', bounds=(-pi / 2, pi / 2), child=link1)
        drive2 = Drive('drive2', bounds=(-pi / 2, pi / 2), parent=link1, child=link2)
        drive3 = Drive('drive3', bounds=(0, 8.7), parent=link2, child=link3, type='prismatic')
        drive31 = Drive(
            'drive31',
            parent=link2,
            child=link31,
            type='prismatic',
            depends_on=(drive3, 1 / 3),
        )
        drive32 = Drive(
            'drive32',
            parent=link2,
            child=link32,
            type='prismatic',
            depends_on=(drive3, 2 / 3),
        )
        drive4 = Drive('drive4', bounds=(-pi, pi), parent=link3, child=link4)
        drive5 = Drive('drive5', bounds=(-pi, pi), parent=link4, child=link5)
        super().__init__(
            drives=(drive1, drive2, drive3, drive31, drive32, drive4, drive5),
        )

    @property
    def jacobian(self) -> np.typing.NDArray[np.float64]:
        """Manipulator Jacobian.

        Returns:
            Derivatives of the end effector position with respect to joint coordinates.
        """
        jacobian_data = np.zeros([6, self._dof])
        initial_length_1 = LinksData.L[0][0] + LinksData.LD * 2 + LinksData.LB
        initial_length_2 = LinksData.L[1] + LinksData.LD / 2

        q1, q2, q3, q4, q5 = self.q

        # -------------------------------
        # Derivatives x with respect to qi
        # -------------------------------
        # dx/dq1 = -(q3 + 4.5)*sin(q1)*cos(q2)
        #           - 3.6*sin(q1)*cos(q5)*cos(q2 - q4)
        #           + 3.6*sin(q5)*cos(q1)
        jacobian_data[0, 0] = (
            -(q3 + initial_length_1) * sin(q1) * cos(q2)
            - initial_length_2 * sin(q1) * cos(q5) * cos(q2 - q4)
            + initial_length_2 * sin(q5) * cos(q1)
        )

        # dx/dq2 = ((-q3 - 4.5)*sin(q2) - 3.6*sin(q2 - q4)*cos(q5)) * cos(q1)
        jacobian_data[0, 1] = ((-q3 - initial_length_1) * sin(q2) - initial_length_2 * sin(q2 - q4) * cos(q5)) * cos(q1)

        # dx/dq3 = cos(q1) * cos(q2)
        jacobian_data[0, 2] = cos(q1) * cos(q2)

        # dx/dq4 = 3.6 * sin(q2 - q4) * cos(q1) * cos(q5)
        jacobian_data[0, 3] = initial_length_2 * sin(q2 - q4) * cos(q1) * cos(q5)

        # dx/dq5 = 3.6*sin(q1)*cos(q5) - 3.6*sin(q5)*cos(q1)*cos(q2 - q4)
        jacobian_data[0, 4] = initial_length_2 * sin(q1) * cos(q5) - initial_length_2 * sin(q5) * cos(q1) * cos(q2 - q4)

        # -------------------------------
        # Derivatives y with respect to qi
        # -------------------------------
        # dy/dq1 = (q3 + 4.5)*cos(q1)*cos(q2)
        #           + 3.6*sin(q1)*sin(q5)
        #           + 3.6*cos(q1)*cos(q5)*cos(q2 - q4)
        jacobian_data[1, 0] = (
            (q3 + initial_length_1) * cos(q1) * cos(q2)
            + initial_length_2 * sin(q1) * sin(q5)
            + initial_length_2 * cos(q1) * cos(q5) * cos(q2 - q4)
        )

        # dy/dq2 = ((-q3 - 4.5)*sin(q2) - 3.6*sin(q2 - q4)*cos(q5)) * sin(q1)
        jacobian_data[1, 1] = ((-q3 - initial_length_1) * sin(q2) - initial_length_2 * sin(q2 - q4) * cos(q5)) * sin(q1)

        # dy/dq3 = sin(q1) * cos(q2)
        jacobian_data[1, 2] = sin(q1) * cos(q2)

        # dy/dq4 = 3.6 * sin(q1) * sin(q2 - q4) * cos(q5)
        jacobian_data[1, 3] = initial_length_2 * sin(q1) * sin(q2 - q4) * cos(q5)

        # dy/dq5 = -3.6*sin(q1)*sin(q5)*cos(q2 - q4) - 3.6*cos(q1)*cos(q5)
        jacobian_data[1, 4] = -initial_length_2 * sin(q1) * sin(q5) * cos(q2 - q4) - initial_length_2 * cos(q1) * cos(
            q5
        )

        # -------------------------------
        # Derivatives z with respect to qi
        # -------------------------------
        # dz/dq1 = 0
        jacobian_data[2, 0] = 0

        # dz/dq2 = (q3 + 4.5)*cos(q2) + 3.6*cos(q5)*cos(q2 - q4)
        jacobian_data[2, 1] = (q3 + initial_length_1) * cos(q2) + initial_length_2 * cos(q5) * cos(q2 - q4)

        # dz/dq3 = sin(q2)
        jacobian_data[2, 2] = sin(q2)

        # dz/dq4 = -3.6*cos(q5)*cos(q2 - q4)
        jacobian_data[2, 3] = -initial_length_2 * cos(q5) * cos(q2 - q4)

        # dz/dq5 = -3.6*sin(q5)*sin(q2 - q4)
        jacobian_data[2, 4] = -initial_length_2 * sin(q5) * sin(q2 - q4)

        # -------------------------------
        # Derivatives a_x with respect to qi
        # -------------------------------
        # da_x/dq1 = -sin(q1)*cos(q5)*cos(q2 - q4) + sin(q5)*cos(q1)
        jacobian_data[3, 0] = -sin(q1) * cos(q5) * cos(q2 - q4) + sin(q5) * cos(q1)

        # da_x/dq2 = -sin(q2 - q4)*cos(q1)*cos(q5)
        jacobian_data[3, 1] = -sin(q2 - q4) * cos(q1) * cos(q5)

        # da_x/dq3 = 0
        jacobian_data[3, 2] = 0

        # da_x/dq4 = sin(q2 - q4)*cos(q1)*cos(q5)
        jacobian_data[3, 3] = sin(q2 - q4) * cos(q1) * cos(q5)

        # da_x/dq5 = sin(q1)*cos(q5) - sin(q5)*cos(q1)*cos(q2 - q4)
        jacobian_data[3, 4] = sin(q1) * cos(q5) - sin(q5) * cos(q1) * cos(q2 - q4)

        # -------------------------------
        # Derivatives a_y with respect to qi
        # -------------------------------
        # da_y/dq1 = sin(q1)*sin(q5) + cos(q1)*cos(q5)*cos(q2 - q4)
        jacobian_data[4, 0] = sin(q1) * sin(q5) + cos(q1) * cos(q5) * cos(q2 - q4)

        # da_y/dq2 = -sin(q1)*sin(q2 - q4)*cos(q5)
        jacobian_data[4, 1] = -sin(q1) * sin(q2 - q4) * cos(q5)

        # da_y/dq3 = 0
        jacobian_data[4, 2] = 0

        # da_y/dq4 = sin(q1)*sin(q2 - q4)*cos(q5)
        jacobian_data[4, 3] = sin(q1) * sin(q2 - q4) * cos(q5)

        # da_y/dq5 = -sin(q1)*sin(q5)*cos(q2 - q4) - cos(q1)*cos(q5)
        jacobian_data[4, 4] = -sin(q1) * sin(q5) * cos(q2 - q4) - cos(q1) * cos(q5)

        # -------------------------------
        # Derivatives a_z with respect to qi
        # -------------------------------
        # da_z/dq1 = 0
        jacobian_data[5, 0] = 0

        # da_z/dq2 = cos(q5)*cos(q2 - q4)
        jacobian_data[5, 1] = cos(q5) * cos(q2 - q4)

        # da_z/dq3 = 0
        jacobian_data[5, 2] = 0

        # da_z/dq4 = -cos(q5)*cos(q2 - q4)
        jacobian_data[5, 3] = -cos(q5) * cos(q2 - q4)

        # da_z/dq5 = -sin(q5)*sin(q2 - q4)
        jacobian_data[5, 4] = -sin(q5) * sin(q2 - q4)
        return jacobian_data
