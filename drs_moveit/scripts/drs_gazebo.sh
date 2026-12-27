#!/bin/bash
# Let ROS launch manage the lifetime of its own child processes.
exec ros2 launch drs_moveit drs_manipulator_gazebo.launch.py "$@"
