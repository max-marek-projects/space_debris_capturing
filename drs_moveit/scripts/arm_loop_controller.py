#!/usr/bin/env python3
"""Control robot arm and gripper to perform repetitive movements between positions.

Uses a single FollowJointTrajectory goal built from DRSSystem.

:author: Addison Sears-Collins (adapted)
:date: April 27, 2025
"""

import numpy as np
import rclpy
from drs_moveit.DRS import DRSSystem

# from drs_moveit.DRS import config as DRS_config
from drs_moveit.pymath import config
from drs_moveit.pymath.math import PID, Integrator
from drs_moveit.pymath.math.matrices import R, T, ensure_zeros

# from control_msgs.action import FollowJointTrajectory
# from control_msgs.action._follow_joint_trajectory import (
#     FollowJointTrajectory_FeedbackMessage,
# )
from geometry_msgs.msg import PoseArray
from matplotlib import pyplot as plt

# from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time

# from rclpy.task import Future
# from trajectory_msgs.msg import JointTrajectoryPoint
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
from tf2_ros import Buffer, TransformListener


class RealTimeTorqueController(Node):
    """Timer-based joint trajectory controller."""

    GLOBAL_PID = PID(Kp=3, Ki=1, Kd=0, value=np.array([[0, 0, 0, 0, 0, 0]], dtype=np.float64).transpose())

    QUEUE_DEPTH = 10

    def __init__(self) -> None:
        """Initialize the node, subscribe to poses and schedule periodic checks."""
        super().__init__('realtime_torque_controller')
        self.GLOBAL_PID.time_source = lambda: self.get_clock().now().nanoseconds * 1e-9
        self.get_logger().info(
            f'Using simulation time? {self.get_parameter("use_sim_time").get_parameter_value().bool_value}',
        )
        # self.get_logger().info(f'Current path: {os.getcwd()}')

        # Parameters
        self.effort_joints = ['drive1', 'drive2', 'drive3', 'drive4', 'drive5']
        self.position_joints = ['drive31', 'drive32']
        self.dt = config.STEP

        # Joint state subscription
        self.joint_sub = self.create_subscription(
            JointState,
            '/joint_states',
            self.joint_state_callback,
            self.QUEUE_DEPTH,
        )

        # Publishers
        self.effort_pub = self.create_publisher(
            Float64MultiArray,
            '/effort_controller/commands',
            self.QUEUE_DEPTH,
        )

        self.position_pub = self.create_publisher(
            Float64MultiArray,
            '/position_controller/commands',
            self.QUEUE_DEPTH,
        )

        # Feedback data
        self.current = {
            'position': np.zeros(len(self.effort_joints)),
            'velocity': np.zeros(len(self.effort_joints)),
            'acceleration': np.zeros(len(self.effort_joints)),
        }
        self.current_timestamp: Time | None = None

        # Control timer
        self.control_timer = self.create_timer(
            self.dt,
            self.control_cycle,
        )

        # link order in PoseArray
        self.links_order = (
            # models
            'stage',
            'drs_manipulator',
            # stage links
            'stage_link',
            'stage_ee',
            # manipulator links
            'base_link',
            'link1',
            'link2',
            'link33',
            'link4',
            'link5',
            'link31',
            'link32',
        )

        # logging buffers
        self.time_data: list[float] = []
        self.desired_data: list[list[float]] = []
        self.actual_data: list[list[float]] = []
        self.ee_positions: list[list[float]] = []
        self.ee_dir_vectors: list[list[float]] = []

        self.ee_pose_sub = self.create_subscription(
            PoseArray,
            '/world/default/dynamic_pose/info',
            self.save_actual_positions,
            self.QUEUE_DEPTH,
        )
        self.stage = 0

        # 1) create the buffer and attach a listener
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # Prepare the system and trajectory
        steps_amount, use_cached, plot = 100, True, False
        self.system = DRSSystem(nozzle_mesh_path='package://drs_description/urdf/meshes/nozzle.stl')
        self.system.STEPS_AMOUNT = steps_amount
        self.system.STAGE_ANGLES_AMOUNT = steps_amount
        self.system.get_drives_coords(use_cached=use_cached, plot=plot)
        self.system.get_drives_loads(use_cached=use_cached, plot=plot)
        self.system.select_drives(use_cached=use_cached, plot_gear_ratio=plot)
        self.system.apply_corrections(
            dynamic_errors=[0.003623, 0.003623, 0.05, 0.01388, 0.01388],
            expected_settling_times=[8.5, 8.5, 3.5, 2, 2],
            by=['step', 'step', 'sin', 'step', 'step'],
            additional_db=[5, 5, 5, 5, 5],
            use_cached_values=[use_cached, use_cached, use_cached, use_cached, use_cached],
            plot_values=[plot, plot, plot, plot, plot],
            refresh_values=[False, False, False, False, False],
        )

        for drive in self.system.manipulator.drives:
            drive.measure = 'torque'

        self.drives_integrators = [
            Integrator(max_output=drive.bounds[1], min_output=drive.bounds[0])
            for drive in self.system.manipulator.drives
        ]

    def joint_state_callback(self, msg: JointState) -> None:
        """Update joint states and compute accelerations."""
        now = self.get_clock().now()

        for idx, name in enumerate(msg.name):
            if name in self.effort_joints:
                joint_idx = self.effort_joints.index(name)

                # Differentiate velocity numerically
                if self.current_timestamp is not None:
                    dt = (now - self.current_timestamp).nanoseconds * 1e-9
                    if dt > 0:
                        self.current['acceleration'][joint_idx] = (
                            msg.velocity[idx] - self.current['velocity'][joint_idx]
                        ) / dt

                # Update state
                self.current['position'][joint_idx] = msg.position[idx]
                self.current['velocity'][joint_idx] = msg.velocity[idx]
        self.current_timestamp = now

    def save_actual_positions(self, msg: PoseArray) -> None:
        """Save the latest PoseArray to check the stage position."""
        self.pose_msg = msg

    def generate_trajectory(self) -> tuple[list[float] | None, list[float] | None]:
        """Generate target accelerations.

        Returns:
            Joint efforts and telescopic positions, or two null values before initialization.
        """
        if not hasattr(self, 'pose_msg'):
            return None, None
        desired_rel = self.pose_msg.poses[self.links_order.index('stage_ee')]
        desired_rel_t = T.from_rotational(
            R.from_quaternions(
                desired_rel.orientation.x,
                desired_rel.orientation.y,
                desired_rel.orientation.z,
                desired_rel.orientation.w,
            ),
            desired_rel.position.x,
            desired_rel.position.y,
            desired_rel.position.z,
        )
        # if self.stage == 0:
        #     desired_rel_t @= T.transl(z=-DRS_config.StageData.L_NOZZLE)
        stage = self.pose_msg.poses[self.links_order.index('stage')]
        stage_t = T.from_rotational(
            R.from_quaternions(
                stage.orientation.x,
                stage.orientation.y,
                stage.orientation.z,
                stage.orientation.w,
            ),
            stage.position.x,
            stage.position.y,
            stage.position.z,
        )
        desired_t = stage_t @ desired_rel_t

        # Compute desired and actual end effector transforms and their errors
        # (unchanged code)
        actual_rel = self.tf_buffer.lookup_transform(
            'base_link',  # target_frame
            'ee_link',  # source_frame
            Time(),  # latest
            timeout=Duration(seconds=1.0),
        ).transform
        actual_rel_t = T.from_rotational(
            R.from_quaternions(
                actual_rel.rotation.x,
                actual_rel.rotation.y,
                actual_rel.rotation.z,
                actual_rel.rotation.w,
            ),
            actual_rel.translation.x,
            actual_rel.translation.y,
            actual_rel.translation.z,
        )
        manip = self.pose_msg.poses[self.links_order.index('drs_manipulator')]
        manip_t = T.from_rotational(
            R.from_quaternions(
                manip.orientation.x,
                manip.orientation.y,
                manip.orientation.z,
                manip.orientation.w,
            ),
            manip.position.x,
            manip.position.y,
            manip.position.z,
        )
        actual_t = manip_t @ actual_rel_t

        ee_position = np.array(
            [d - a for d, a in zip(desired_t[:3, 3], actual_t[:3, 3], strict=False)], dtype=np.float64
        )
        distance = np.linalg.norm(ee_position)
        # # if self.stage == 0 and distance < 0.5:
        # #     self.stage = 1
        # #     self.GLOBAL_PID.reset()
        # #     self.GLOBAL_PID.Kp = 50
        # #     self.GLOBAL_PID.Kd = 20
        # #     self.GLOBAL_PID.Ki = 0
        self.get_logger().info(
            f'Distance - {distance}, m ',  # + 'Phase: ' + ('Approach' if self.stage == 0 else 'Capture'),
        )
        err_dir = (np.array([1, 0, 0]) if distance > 1 else desired_t[:3, :3].dot([0, 0, 1])) - actual_t[:3, :3].dot(
            [0, 0, 1],
        )
        differences_vector = np.array([[*ee_position, *err_dir]]).transpose()

        desired_speeds = self.GLOBAL_PID(differences_vector)

        self.system.manipulator.q = tuple(self.current['position'])
        jacobian = self.system.manipulator.jacobian
        inverse_jacobian = ensure_zeros(
            ensure_zeros(np.linalg.inv(jacobian.transpose() @ jacobian)) @ jacobian.transpose(),
        )
        desired_drives_velocities = inverse_jacobian @ desired_speeds

        efforts: list[float] = []
        desired_data: list[float] = []
        for drive_number, drive in enumerate(self.system.manipulator.drives):
            desired_position = self.drives_integrators[drive_number](desired_drives_velocities[drive_number])
            desired_data.append(desired_position)
            efforts.append(
                drive(
                    [
                        desired_position,
                        self.current['acceleration'][drive_number],
                        self.current['velocity'][drive_number],
                        self.current['position'][drive_number],
                    ],
                ),
            )
        self.desired_data.append(desired_data)
        self.actual_data.append(list(self.current['position']))
        self.ee_positions.append(ee_position.tolist())
        self.ee_dir_vectors.append(err_dir.tolist())
        self.time_data.append(self.get_clock().now().nanoseconds * 1e-9)
        return efforts, [self.current['position'][2] * constant for constant in (1 / 3, 2 / 3)]

    def control_cycle(self) -> None:
        """Main control loop."""
        # Get the target state
        target_efforts, target_positions = self.generate_trajectory()
        if self.time_data:
            self.get_logger().info(f'Time: {self.time_data[-1]:.5g} s.')
        self.get_logger().info(
            'Current position: ' + ', '.join([f'{position:.5g}' for position in self.current['position']]),
        )
        self.get_logger().info(
            'Current position: ' + ', '.join([f'{position:.5g}' for position in self.current['velocity']]),
        )
        self.get_logger().info(
            'Current position: ' + ', '.join([f'{position:.5g}' for position in self.current['acceleration']]),
        )
        if not target_efforts:
            return
        self.get_logger().info(f'Sent commands at {self.get_clock().now().nanoseconds * 1e-9:.5g} s.')
        # Send torques

        self.send_efforts(target_efforts)

        if not target_positions:
            return
        # Compute and send positions for gripper
        self.send_positions(target_positions)

    def send_efforts(self, efforts: list[float]) -> None:
        """Send torques to the drives."""
        msg = Float64MultiArray()
        msg.data = [float(e) for e in efforts]
        self.get_logger().info(
            'Sent efforts: ' + ', '.join([f'{position:.5g}' for position in efforts]),
        )
        self.effort_pub.publish(msg)

    def send_positions(self, positions: list[float]) -> None:
        """Send positions to telescopic links."""
        msg = Float64MultiArray()
        msg.data = positions
        self.get_logger().info(
            'Sent positions: ' + ', '.join([f'{position:.5g}' for position in positions]),
        )
        self.position_pub.publish(msg)

    def plot_results(self) -> None:
        """Plot joint trajectories and end effector position and orientation errors."""
        _fig, axes = plt.subplots(
            self.system.manipulator.dof + 2,
            1,
            figsize=(8, 2 * (self.system.manipulator.dof + 2)),
            sharex=True,
        )

        for drive_number in range(self.system.manipulator.dof):
            ax = axes[drive_number]
            des = [p[drive_number] for p in self.desired_data]
            act = [p[drive_number] for p in self.actual_data]
            ax.plot(self.time_data, des, label='Target')
            ax.plot(self.time_data, act, label='Actual')
            ax.set_ylabel(
                f'q{drive_number + 1}, '
                + ('rad' if self.system.manipulator.drives[drive_number].is_rotational else 'm'),
            )
            ax.legend(loc='best')
            ax.grid(True)

        axp = axes[-2]
        xe, ye, ze = zip(*self.ee_positions, strict=False)
        time_data_length = len(self.time_data)
        axp.plot(self.time_data, xe[:time_data_length], label='dX')
        axp.plot(self.time_data, ye[:time_data_length], label='dY')
        axp.plot(self.time_data, ze[:time_data_length], label='dZ')
        axp.set_ylabel('Position error\nof the end effector, m')
        axp.legend(loc='best')
        axp.grid(True)

        axd = axes[-1]
        dx, dy, dz = zip(*self.ee_dir_vectors, strict=False)
        axd.plot(self.time_data, dx[:time_data_length], label='da_x')
        axd.plot(self.time_data, dy[:time_data_length], label='da_y')
        axd.plot(self.time_data, dz[:time_data_length], label='da_z')
        axd.set_ylabel('Orientation error\nof the end effector')
        axd.legend(loc='best')
        axd.grid(True)

        axes[-1].set_xlabel('Time, s')
        plt.tight_layout()
        plt.show()


def main(args: list[str] | None = None) -> None:
    """Run the controller."""
    rclpy.init(args=args)
    controller = RealTimeTorqueController()
    try:
        rclpy.spin(controller)
    except (Exception, KeyboardInterrupt) as ex:
        controller.get_logger().info(f'Shutdown: {ex}')
        controller.plot_results()
    finally:
        controller.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main(['--ros-args', '-p', 'use_sim_time:=true'])
