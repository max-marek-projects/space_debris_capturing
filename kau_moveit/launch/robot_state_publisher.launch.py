#!/usr/bin/env python3
"""Launch RViz visualization for the mycobot robot.

This launch file sets up the complete visualization environment for the mycobot robot,
including robot state publisher, joint state publisher, and RViz2. It handles loading
and processing of URDF/XACRO files and controller configurations.

:author: Addison Sears-Collins
:date: November 15, 2024
"""

from launch import LaunchDescription  # type: ignore[import-untyped]
from launch.actions import DeclareLaunchArgument  # type: ignore[import-untyped]
from launch.conditions import IfCondition  # type: ignore[import-untyped]

# from launch.conditions import UnlessCondition
from launch.substitutions import Command, LaunchConfiguration, PathJoinSubstitution  # type: ignore[import-untyped]
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare

# Define the arguments for the XACRO file
ARGUMENTS = [
    DeclareLaunchArgument('robot_name', default_value='kau_manipulator', description='Name of the robot'),
    DeclareLaunchArgument('prefix', default_value='', description='Prefix for robot joints and links'),
    DeclareLaunchArgument(
        'add_world',
        default_value='true',
        choices=['true', 'false'],
        description='Whether to add world link',
    ),
    DeclareLaunchArgument('base_link', default_value='base_link', description='Name of the base link'),
    DeclareLaunchArgument('base_type', default_value='g_shape', description='Type of the base'),
    DeclareLaunchArgument('flange_link', default_value='link6_flange', description='Name of the flange link'),
    DeclareLaunchArgument('gripper_type', default_value='adaptive_gripper', description='Type of the gripper'),
    DeclareLaunchArgument(
        'use_gazebo',
        default_value='false',
        choices=['true', 'false'],
        description='Whether to use Gazebo simulation',
    ),
    DeclareLaunchArgument(
        'use_gripper',
        default_value='true',
        choices=['true', 'false'],
        description='Whether to attach a gripper',
    ),
]


def generate_launch_description() -> LaunchDescription:
    """Generate the launch description for the mycobot robot visualization.

    This function sets up all necessary nodes and parameters for visualizing
    the mycobot robot in RViz, including:
    - Robot state publisher for broadcasting transforms
    - Joint state publisher for simulating joint movements
    - RViz for visualization

    Returns:
        LaunchDescription: Complete launch description for the visualization setup
    """
    # Define filenames
    urdf_package = 'kau_moveit'
    urdf_filename = 'kau.urdf.xacro'
    rviz_config_filename = 'kau.rviz'

    # Set paths to important files
    pkg_share_description = FindPackageShare(urdf_package)
    default_urdf_model_path = PathJoinSubstitution([pkg_share_description, 'urdf', urdf_filename])
    default_rviz_config_path = PathJoinSubstitution([pkg_share_description, 'rviz', rviz_config_filename])

    # Launch configuration variables
    # jsp_gui = LaunchConfiguration('jsp_gui')
    rviz_config_file = LaunchConfiguration('rviz_config_file')
    urdf_model = LaunchConfiguration('urdf_model')
    use_rviz = LaunchConfiguration('use_rviz')
    use_sim_time = LaunchConfiguration('use_sim_time')

    # Declare the launch arguments
    # declare_jsp_gui_cmd = DeclareLaunchArgument(
    #     name='jsp_gui',
    #     default_value='true',
    #     choices=['true', 'false'],
    #     description='Flag to enable joint_state_publisher_gui',
    # )

    declare_rviz_config_file_cmd = DeclareLaunchArgument(
        name='rviz_config_file',
        default_value=default_rviz_config_path,
        description='Full path to the RVIZ config file to use',
    )

    declare_urdf_model_path_cmd = DeclareLaunchArgument(
        name='urdf_model',
        default_value=default_urdf_model_path,
        description='Absolute path to robot urdf file',
    )

    declare_use_rviz_cmd = DeclareLaunchArgument(
        name='use_rviz',
        default_value='true',
        description='Whether to start RVIZ',
    )

    declare_use_sim_time_cmd = DeclareLaunchArgument(
        name='use_sim_time',
        default_value='true',
        description='Use simulation (Gazebo) clock if true',
    )

    robot_description_content = ParameterValue(Command(['xacro', ' ', urdf_model]), value_type=str)

    # Subscribe to the joint states of the robot, and publish the 3D pose of each link.
    start_robot_state_publisher_cmd = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        output='screen',
        parameters=[{'use_sim_time': use_sim_time, 'robot_description': robot_description_content}],
    )

    # # Publish the joint state values for the non-fixed joints in the URDF file.
    # start_joint_state_publisher_cmd = Node(
    #     package='joint_state_publisher',
    #     executable='joint_state_publisher',
    #     name='joint_state_publisher',
    #     parameters=[{'use_sim_time': use_sim_time}],
    #     condition=UnlessCondition(jsp_gui),
    # )

    # # Depending on gui parameter, either launch joint_state_publisher or joint_state_publisher_gui
    # start_joint_state_publisher_gui_cmd = Node(
    #     package='joint_state_publisher_gui',
    #     executable='joint_state_publisher_gui',
    #     name='joint_state_publisher_gui',
    #     parameters=[{'use_sim_time': use_sim_time}],
    #     condition=IfCondition(jsp_gui),
    # )

    # Launch RViz
    start_rviz_cmd = Node(
        condition=IfCondition(use_rviz),
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        output='screen',
        arguments=['-d', rviz_config_file],
        parameters=[{'use_sim_time': use_sim_time}],
    )

    # Create the launch description and populate
    ld = LaunchDescription(ARGUMENTS)

    # Process the controller configuration before starting nodes
    # ld.add_action(OpaqueFunction(function=process_ros2_controllers_config))

    # Declare the launch options
    # ld.add_action(declare_jsp_gui_cmd)
    ld.add_action(declare_rviz_config_file_cmd)
    ld.add_action(declare_urdf_model_path_cmd)
    ld.add_action(declare_use_rviz_cmd)
    ld.add_action(declare_use_sim_time_cmd)

    # Add any actions
    # ld.add_action(start_joint_state_publisher_cmd)
    # ld.add_action(start_joint_state_publisher_gui_cmd)
    ld.add_action(start_robot_state_publisher_cmd)
    ld.add_action(start_rviz_cmd)

    return ld
