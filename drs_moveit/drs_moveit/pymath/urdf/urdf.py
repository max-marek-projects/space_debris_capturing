"""URDF root element."""

from abc import ABC
from dataclasses import dataclass, field
from typing import ClassVar, Unpack, final

from .basic import URDFBasic
from .elements import Element, ElementTree, indent
from .gazebo import Gazebo
from .joints import Joint
from .links import Link
from .materials import Material
from .types import UrdfTypesParams


@dataclass
class URDF(URDFBasic, ABC):
    """URDF root element."""

    name: str
    links: list[Link] = field(default_factory=list)
    joints: list[Joint] = field(default_factory=list)
    gazebo: list[Gazebo] = field(default_factory=list)

    def _get_urdf_params(self, **kwargs: Unpack[UrdfTypesParams]) -> dict[str, str]:
        """All tag parameters for URDF.

        Returns:
            XML attributes for this element.
        """
        return {'name': self.name, 'xmlns:xacro': 'http://wiki.ros.org/xacro'}

    def _get_urdf_children(self, **kwargs: Unpack[UrdfTypesParams]) -> list[Element]:
        """Build child tags for this model.

        Returns:
            Child elements in serialization order.
        """
        return [element.to_urdf(**kwargs) for element in [*self.links, *self.joints, *self.gazebo]]

    def get_urdf_control(
        self,
        macro_name: str,
        interfaces: (
            dict[str, tuple[Joint._ALLOWED_COMMAND_INTERFACES, tuple[Joint._ALLOWED_STATE_INTERFACES, ...]]] | None
        ) = None,
    ) -> ElementTree:
        """Convert to URDF for motor control.

        Returns:
            Control configuration element.
        """
        ros2_control = Element('ros2_control', name='RobotSystem', type='system')
        hardware = Element('hardware')
        plugin = Element('plugin')
        plugin.text = 'gz_ros2_control/GazeboSimSystem'
        hardware.append(plugin)
        ros2_control.append(hardware)
        for joint in self.joints:
            if joint.type in ('prismatic', 'revolute'):
                ros2_control.append(
                    joint.get_command_urdf(
                        command_interface_name=(
                            interfaces[joint.name][0] if interfaces and interfaces.get(joint.name) else 'position'
                        ),
                        state_interfaces_names=(
                            interfaces[joint.name][1] if interfaces and interfaces.get(joint.name) else ('position',)
                        ),
                    ),
                )
        xacro = Element('xacro:macro', {'name': macro_name})
        xacro.append(ros2_control)
        robot = Element('robot', {'xmlns:xacro': 'http://wiki.ros.org/xacro'})
        robot.append(xacro)
        tree = ElementTree(element=robot)
        indent(tree)
        return tree


@final
@dataclass
class Robot(URDF):
    """URDF robot builder."""

    TAG: ClassVar[str] = 'robot'
    materials: list[Material] = field(default_factory=list)

    def _get_urdf_children(self, **kwargs: Unpack[UrdfTypesParams]) -> list[Element]:
        """Build child tags for this model.

        Returns:
            Child elements in serialization order.
        """
        return [element.to_urdf(**kwargs) for element in [*self.materials, *self.links, *self.joints, *self.gazebo]]


@final
class Model(URDF):
    """SDF model builder."""

    TAG: ClassVar[str] = 'model'

    def to_urdf(self, **kwargs: Unpack[UrdfTypesParams]) -> Element:
        """Serialize the model as SDF.

        Returns:
            Generated robot description element.
        """
        kwargs['sdf'] = True
        sdf = Element('sdf', version='1.6')
        sdf.append(super().to_urdf(**kwargs))
        return sdf
