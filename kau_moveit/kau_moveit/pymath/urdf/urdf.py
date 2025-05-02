"""Главный тег urdf."""

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from xml.etree.ElementTree import Element, ElementTree

from .basic import URDFBasic
from .gazebo import Gazebo
from .joints import Joint
from .links import Link
from .materials import Material


@dataclass
class URDF(URDFBasic):
    """Главный тег URDF."""

    name: str
    links: list[Link] = field(default_factory=list)
    joints: list[Joint] = field(default_factory=list)
    materials: list[Material] = field(default_factory=list)
    gazebo: list[Gazebo] = field(default_factory=list)

    TAG = 'robot'

    def _get_urdf_params(self, short: bool = False) -> dict[str, str]:
        """Все параметры тега для URDF."""
        return {'name': self.name, 'xmlns:xacro': 'http://wiki.ros.org/xacro'}

    def _get_urdf_children(self, short: bool = False) -> list[Element]:
        """Все дочерние теги для текущего."""
        return [element.to_urdf() for element in [*self.materials, *self.links, *self.joints, *self.gazebo]]

    def get_urdf_control(self, macro_name: str) -> ElementTree:
        """Преобразовать в URDF для контроля двигателей."""
        ros2_control = Element('ros2_control', name='RobotSystem', type='system')
        hardware = Element('hardware')
        plugin = Element('plugin')
        plugin.text = 'gz_ros2_control/GazeboSimSystem'
        hardware.append(plugin)
        ros2_control.append(hardware)
        for joint in self.joints:
            if joint.type in ('prismatic', 'revolute'):
                control_urdf = joint.get_command_urdf('position', 'position')
                if control_urdf:
                    ros2_control.append(control_urdf)
        xacro = Element('xacro:macro', {'name': macro_name})
        xacro.append(ros2_control)
        robot = Element('robot', {'xmlns:xacro': 'http://wiki.ros.org/xacro'})
        robot.append(xacro)
        tree = ElementTree(element=robot)
        ET.indent(tree)
        return tree
