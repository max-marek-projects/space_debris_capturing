"""Моделирование манипулятора на борту космического аппарата-утилизатора."""

from math import pi

from kau_moveit.pymath.bodies import Cylinder, HollowCylinder, Point
from kau_moveit.pymath.robotics import Drive
from kau_moveit.pymath.robotics.manipulator import Link, Manipulator
from kau_moveit.pymath.urdf import Origin

from .config import Colors, LinksData


class KAUManipulator(Manipulator):
    """Манипулятор на борту космического аппарата-утилизатора."""

    def __init__(self) -> None:
        """Инициализировать модель манипулятора на борту космического аппарата-утилизатора."""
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
        drive1 = Drive('drive1', boarders=(-pi / 2, pi / 2), child=link1)
        drive2 = Drive('drive2', boarders=(-pi / 2, pi / 2), parent=link1, child=link2)
        drive3 = Drive('drive3', boarders=(0, 8.7), parent=link2, child=link3, type='prismatic')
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
        drive4 = Drive('drive4', boarders=(-pi, pi), parent=link3, child=link4)
        drive5 = Drive('drive5', boarders=(-pi, pi), parent=link4, child=link5)
        super().__init__(
            drives=(drive1, drive2, drive3, drive31, drive32, drive4, drive5),
        )
