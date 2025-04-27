#!/usr/bin/env python3
"""Control robot arm and gripper to perform repetitive movements between positions.

Uses a single FollowJointTrajectory goal built from KAUSystem.

:author: Addison Sears-Collins (adapted)
:date: April 27, 2025
"""

import rclpy
from builtin_interfaces.msg import Duration  # type: ignore[import-untyped]
from control_msgs.action import FollowJointTrajectory  # type: ignore[import-untyped]
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.task import Future
from trajectory_msgs.msg import JointTrajectoryPoint  # type: ignore[import-untyped]

from kau_moveit.KAU import KAUSystem


class ArmLoopController(Node):
    """Контроллер для приводов."""

    def __init__(self) -> None:
        """Инициализировать контроллер приводов."""
        super().__init__('arm_loop_controller')

        # создаём клиент для FollowJointTrajectory
        self.arm_client = ActionClient(
            self,
            FollowJointTrajectory,
            '/arm_controller/follow_joint_trajectory',
        )
        self.get_logger().info('Waiting for FollowJointTrajectory server...')
        self.arm_client.wait_for_server()
        self.get_logger().info('Action server connected!')

        # вычисляем всю траекторию с помощью KAUSystem
        STEPS_AMOUNT = 100
        USE_CACHED = True
        PLOT = False

        self.system = KAUSystem(
            nozzle_mesh_path='package://kau_description/urdf/meshes/nozzle.stl',
            stage_mesh_path='package://kau_description/urdf/meshes/stage.stl',
        )
        self.system.STEPS_AMOUNT = STEPS_AMOUNT
        self.system.STAGE_ANGLES_AMOUNT = STEPS_AMOUNT
        self.system.get_drives_coords(use_cached=USE_CACHED, plot=PLOT)

        # подготавливаем goal
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = [f'drive{i + 1}' for i in range(self.system.manipulator.DoF)]

        # заполняем все точки из drives_coords
        n_pts = self.system.drives_coords[0].shape[1]
        dt = self.system.dt
        for idx in range(n_pts):
            pt = JointTrajectoryPoint()
            # позиции всех суставов в этой точке
            pt.positions = [self.system.drives_coords[j][0, idx] for j in range(self.system.manipulator.DoF)]
            # суммарное время от старта
            t = idx * dt
            pt.time_from_start = Duration(
                sec=int(t),
                nanosec=int((t % 1) * 1e9),
            )
            goal.trajectory.points.append(pt)

        # шлём goal на выполнение
        self.get_logger().info(f'Sending full trajectory with {n_pts} points...')
        send_future = self.arm_client.send_goal_async(goal)
        send_future.add_done_callback(self.on_goal_response)

    def on_goal_response(self, future: Future) -> None:
        """здесь можно отследить, приняли ли goal, и подписаться на результат."""
        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().error('Goal rejected :(')
            rclpy.shutdown()
            return
        self.get_logger().info('Goal accepted, waiting for result...')
        result_future = goal_handle.get_result_async()
        result_future.add_done_callback(self.on_result)

    def on_result(self, future: Future) -> None:
        """Что сделать в результате."""
        result = future.result().result
        if result.error_code == 0:
            self.get_logger().info('Trajectory execution succeeded!')
        else:
            self.get_logger().error(f'Trajectory failed with code: {result.error_code}')
        # при желании можно зациклить:
        # self.send_next_cycle()
        rclpy.shutdown()


def main(args: list[str] | None = None) -> None:
    """Исполняемая функция."""
    rclpy.init(args=args)
    node = ArmLoopController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('Shutdown requested by user')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
