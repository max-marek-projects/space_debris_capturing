#!/usr/bin/env python3
"""Control robot arm and gripper to perform repetitive movements between positions.

Uses a single FollowJointTrajectory goal built from KAUSystem.

:author: Addison Sears-Collins (adapted)
:date: April 27, 2025
"""

import matplotlib.pyplot as plt
import rclpy
from builtin_interfaces.msg import Duration  # type: ignore[import-untyped]
from control_msgs.action import FollowJointTrajectory  # type: ignore[import-untyped]
from control_msgs.action._follow_joint_trajectory import (  # type: ignore[import-untyped]
    FollowJointTrajectory_FeedbackMessage,
)
from geometry_msgs.msg import TransformStamped  # type: ignore[import-untyped]
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.task import Future
from tf2_ros import Buffer, TransformListener  # type: ignore[import-untyped]
from trajectory_msgs.msg import JointTrajectoryPoint  # type: ignore[import-untyped]

from kau_moveit.KAU import KAUSystem
from kau_moveit.pymath.math.matrices import R


class ArmController(Node):
    """Контроллер для приводов."""

    def __init__(self) -> None:
        """Инициализировать контроллер приводов."""
        super().__init__('system_controller')

        # --- TF2 для получения положения ЭО ---
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # 1) Массивы для хранения времени и положений
        self.time_data: list[float] = []
        self.desired_data: list[list[float]] = []  # список списков: [[q1,q2,...], [q1,q2,...], ...]
        self.actual_data: list[list[float]] = []
        # массивы для хранения ЭО-позиций и ориентаций/направлений
        self.ee_positions: list[list[float]] = []  # [[x,y,z], ...]
        # Или для визуализации: направление локальной Z-оси (или X/Y) в базовом фрейме
        self.ee_dir_vectors: list[list[float]] = []  # [[dx,dy,dz], ...]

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

        # создаём action-клиент
        self.arm_client = ActionClient(
            self,
            FollowJointTrajectory,
            '/arm_controller/follow_joint_trajectory',
        )
        self.get_logger().info('Waiting for FollowJointTrajectory server...')
        self.arm_client.wait_for_server()
        self.get_logger().info('Action server connected!')

        # формируем goal
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = [f'drive{i + 1}' for i in range(self.system.manipulator.DoF)] + [
            'stage_plane_joint',
            'stage_angle_joint',
        ]

        # заполняем все точки из drives_coords
        n_pts = self.system.drives_coords[0].shape[1]
        dt = self.system.dt
        for idx in range(n_pts):
            pt = JointTrajectoryPoint()
            # позиции всех суставов в этой точке
            pt.positions = [self.system.drives_coords[j][0, idx] for j in range(self.system.manipulator.DoF)] + [
                self.system.stage_plane_angles[0],
                self.system.stage_angles[0, idx],
            ]
            # суммарное время от старта
            t = idx * dt
            pt.time_from_start = Duration(sec=int(t), nanosec=int((t % 1) * 1e9))
            goal.trajectory.points.append(pt)

        # сохраняем стартовое время и отправляем goal вместе с feedback-коллбэком
        self.start_time = self.get_clock().now().nanoseconds * 1e-9
        self.get_logger().info(f'Sending full trajectory with {n_pts} points...')
        send_goal_future = self.arm_client.send_goal_async(
            goal,
            feedback_callback=self.feedback_callback,
        )
        send_goal_future.add_done_callback(self.on_goal_response)

    def feedback_callback(self, feedback_msg: FollowJointTrajectory_FeedbackMessage) -> None:
        """Этот метод вызывается при каждом feedback от сервера."""
        fb = feedback_msg.feedback
        now = self.get_clock().now().nanoseconds * 1e-9
        t = now - self.start_time

        # fb.desired и fb.actual — это JointTrajectoryPoint
        self.time_data.append(t)
        self.desired_data.append(list(fb.desired.positions))
        self.actual_data.append(list(fb.actual.positions))

        actual_ee_frame: TransformStamped = self.tf_buffer.lookup_transform(
            'base_link',
            'ee_link',
            rclpy.time.Time(),  # ваш базовый фрейм  # фрейм рабочего органа
        )
        desired_ee_frame: TransformStamped = self.tf_buffer.lookup_transform(
            'base_link',
            'stage_ee',
            rclpy.time.Time(),  # ваш базовый фрейм  # фрейм рабочего органа
        )

        # 1) время и позиция ЭО
        actual_ee_pos = actual_ee_frame.transform.translation
        desired_ee_pos = desired_ee_frame.transform.translation
        self.ee_positions.append(
            [
                desired_ee_pos.x - actual_ee_pos.x,
                desired_ee_pos.y - actual_ee_pos.y,
                desired_ee_pos.z - actual_ee_pos.z,
            ],
        )

        # 2) рукастендная матрица из кватерниона
        actual_ee_quat = actual_ee_frame.transform.rotation
        desired_ee_quat = desired_ee_frame.transform.rotation
        actual_ee_rot = R.from_quaternions(actual_ee_quat.x, actual_ee_quat.y, actual_ee_quat.z, actual_ee_quat.w)
        desired_ee_rot = R.from_quaternions(
            desired_ee_quat.x,
            desired_ee_quat.y,
            desired_ee_quat.z,
            desired_ee_quat.w,
        )

        # направление локальной Z-оси в базовом фрейме
        actual_ee_dir = actual_ee_rot.dot([0.0, 0.0, 1.0])
        desired_ee_dir = desired_ee_rot.dot([0.0, 0.0, 1.0])
        self.ee_dir_vectors.append((desired_ee_dir - actual_ee_dir).tolist())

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

        # Построим графики после завершения
        self.plot_results()
        rclpy.shutdown()

    def plot_results(self) -> None:
        """Рисуем кривые для каждого привода и для ЭО."""
        num_joints = len(self.desired_data[0])
        fig, axes = plt.subplots(num_joints + 2, 1, figsize=(8, 2 * (num_joints + 2)), sharex=True)

        # 1) суставы
        for i in range(num_joints):
            ax = axes[i]
            des = [p[i] for p in self.desired_data]
            act = [p[i] for p in self.actual_data]
            ax.plot(self.time_data, des, label='Заданное')
            ax.plot(self.time_data, act, label='Реальное')
            ax.set_ylabel(f'joint {i + 1}')
            ax.legend(loc='best')
            ax.grid(True)

        # subplot для позиции ЭО
        axp = axes[num_joints]
        xe, ye, ze = zip(*self.ee_positions)
        axp.plot(self.time_data, xe, label='X')
        axp.plot(self.time_data, ye, label='Y')
        axp.plot(self.time_data, ze, label='Z')
        axp.set_ylabel('EE pos (m)')
        axp.legend(loc='best')
        axp.grid(True)

        # subplot для векторов направления
        axd = axes[num_joints + 1]
        dx, dy, dz = zip(*self.ee_dir_vectors)
        axd.plot(self.time_data, dx, label='dir_x')
        axd.plot(self.time_data, dy, label='dir_y')
        axd.plot(self.time_data, dz, label='dir_z')
        axd.set_ylabel('EE dir (unit)')
        axd.legend(loc='best')
        axd.grid(True)

        axes[-1].set_xlabel('Время, с')
        plt.tight_layout()
        plt.show()


def main(args: list[str] | None = None) -> None:
    """Исполняемая функция."""
    rclpy.init(args=args)
    node = ArmController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('Shutdown requested by user')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
