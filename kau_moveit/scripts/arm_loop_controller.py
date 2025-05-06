#!/usr/bin/env python3
"""Control robot arm and gripper to perform repetitive movements between positions.

Uses a single FollowJointTrajectory goal built from KAUSystem.

:author: Addison Sears-Collins (adapted)
:date: April 27, 2025
"""

import matplotlib.pyplot as plt
import rclpy
from control_msgs.action import FollowJointTrajectory  # type: ignore[import-untyped]
from control_msgs.action._follow_joint_trajectory import (  # type: ignore[import-untyped]
    FollowJointTrajectory_FeedbackMessage,
)
from geometry_msgs.msg import PoseArray  # type: ignore[import-untyped]
from rclpy.action import ActionClient
from rclpy.duration import Duration  # type: ignore[import-untyped]
from rclpy.node import Node
from rclpy.task import Future
from tf2_ros import Buffer, TransformListener  # type: ignore[import-untyped]
from trajectory_msgs.msg import JointTrajectoryPoint  # type: ignore[import-untyped]

from kau_moveit.KAU import KAUSystem
from kau_moveit.pymath.math.matrices import R, T


class ArmController(Node):
    """Контроллер для приводов с отложенной отправкой траектории через таймер."""

    def __init__(self) -> None:
        """Инициализировать узел, подписаться на топик позы и запланировать таймер проверки."""
        super().__init__('system_controller')

        # порядок ссылок для чтения из PoseArray
        self.links_order = (
            # модели
            'stage',
            'kau_manipulator',
            # звенья ступени
            'stage_link',
            'stage_ee',
            # звенья манипулятора
            'base_link',
            'link1',
            'link2',
            'link33',
            'link4',
            'link5',
            'link31',
            'link32',
        )

        # буферы для логирования
        self.time_data: list[float] = []
        self.desired_data: list[list[float]] = []
        self.actual_data: list[list[float]] = []
        self.ee_positions: list[list[float]] = []
        self.ee_dir_vectors: list[list[float]] = []

        self.ee_pose_sub = self.create_subscription(
            PoseArray,
            '/world/default/dynamic_pose/info',
            self.save_actual_positions,
            10,
        )

        # 1) create the buffer and attach a listener
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # подготовка системы и траектории
        STEPS_AMOUNT, USE_CACHED, PLOT = 100, False, False
        self.system = KAUSystem(nozzle_mesh_path='package://kau_description/urdf/meshes/nozzle.stl')
        self.system.STEPS_AMOUNT = STEPS_AMOUNT
        self.system.STAGE_ANGLES_AMOUNT = STEPS_AMOUNT
        self.system.get_drives_coords(use_cached=USE_CACHED, plot=PLOT)

        # инициализация action-клиента для управления приводами
        self.arm_client = ActionClient(
            self,
            FollowJointTrajectory,
            '/arm_controller/follow_joint_trajectory',
        )
        self.get_logger().info('Waiting for FollowJointTrajectory server...')
        self.arm_client.wait_for_server()
        self.get_logger().info('Action server connected!')

        # подготовка Goal, но отправка отложена до проверки позиции
        self.goal = self._make_trajectory_goal()

        # создаём таймер для проверки угла ступени каждые 0.1 с
        self.stage_timer = self.create_timer(0.1, self._on_stage_check)

    def _make_trajectory_goal(self) -> FollowJointTrajectory.Goal:
        """Сформировать FollowJointTrajectory.Goal на основе данных из KAUSystem."""
        goal = FollowJointTrajectory.Goal()
        joint_names = [f'drive{i + 1}' for i in range(self.system.manipulator.DoF)] + ['drive31', 'drive32']
        goal.trajectory.joint_names = joint_names

        n_pts = self.system.drives_coords[0].shape[1]
        dt = self.system.dt
        for idx in range(n_pts):
            pt = JointTrajectoryPoint()
            # задаём позиции всех приводов
            pt.positions = [self.system.drives_coords[j][0, idx] for j in range(self.system.manipulator.DoF)] + [
                self.system.drives_coords[2][0, idx] / 3,
                self.system.drives_coords[2][0, idx] * 2 / 3,
            ]
            t = idx * dt
            pt.time_from_start = Duration(seconds=int(t), nanoseconds=int((t % 1) * 1e9)).to_msg()
            goal.trajectory.points.append(pt)
        return goal

    def save_actual_positions(self, msg: PoseArray) -> None:
        """Сохранить последнее сообщение PoseArray для проверки позиции ступени."""
        self.pose_msg = msg

    def _on_stage_check(self) -> None:
        """Проверить угол "stage" и отправить траекторию, когда достигнута позиция."""
        if not hasattr(self, 'pose_msg'):
            return

        # вычисляем текущий угол из кватерниона
        q = self.pose_msg.poses[self.links_order.index('stage')].orientation
        current_angle = R.to_rpy(R.from_quaternions(q.x, q.y, q.z, q.w))[0]
        self.get_logger().info(f'Текущий угол положения ступени: {current_angle:<5g}')

        # когда близко к целевой позиции — отправляем траекторию
        if abs(current_angle - 1.8) < 0.02:
            self.get_logger().info('Stage in correct position, sending trajectory...')
            self.destroy_timer(self.stage_timer)
            self.start_time = self.get_clock().now().nanoseconds * 1e-9
            send_future = self.arm_client.send_goal_async(
                self.goal,
                feedback_callback=self.feedback_callback,
            )
            send_future.add_done_callback(self.on_goal_response)

    def feedback_callback(self, feedback_msg: FollowJointTrajectory_FeedbackMessage) -> None:
        """Обработка каждого feedback: логирование позиций и ошибок ЭО."""
        fb = feedback_msg.feedback
        now = self.get_clock().now().nanoseconds * 1e-9
        elapsed = now - self.start_time
        self.time_data.append(elapsed)
        self.desired_data.append(list(fb.desired.positions))
        self.actual_data.append(list(fb.actual.positions))

        # рассчитываем желаемую и фактическую трансформации ЭО и их ошибки
        # (код без изменений)
        desired_rel = self.pose_msg.poses[self.links_order.index('stage_ee')]
        desired_rel_T = T.from_rotational(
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
        stage = self.pose_msg.poses[self.links_order.index('stage')]
        stage_T = T.from_rotational(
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
        desired_T = stage_T @ desired_rel_T

        # рассчитываем желаемую и фактическую трансформации ЭО и их ошибки
        # (код без изменений)
        actual_rel = self.tf_buffer.lookup_transform(
            'base_link',  # target_frame
            'ee_link',  # source_frame
            rclpy.time.Time(),  # latest
            timeout=Duration(seconds=1.0),
        ).transform
        actual_rel_T = T.from_rotational(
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
        manip = self.pose_msg.poses[self.links_order.index('kau_manipulator')]
        manip_T = T.from_rotational(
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
        actual_T = manip_T @ actual_rel_T

        self.ee_positions.append([d - a for d, a in zip(desired_T[:3, 3], actual_T[:3, 3])])
        err_dir = desired_T[:3, :3].dot([0, 0, 1]) - actual_T[:3, :3].dot([0, 0, 1])
        self.ee_dir_vectors.append(err_dir.tolist())

    def on_goal_response(self, future: Future) -> None:
        """Подписаться на результат или завершить."""
        handle = future.result()
        if not handle.accepted:
            self.get_logger().error('Goal rejected :(')
            rclpy.shutdown()
            return
        self.get_logger().info('Goal accepted, waiting for result...')
        result_future = handle.get_result_async()
        result_future.add_done_callback(self.on_result)

    def on_result(self, future: Future) -> None:
        """Обработать результат выполнения траектории и завершить узел."""
        result = future.result().result
        if result.error_code == 0:
            self.get_logger().info('Trajectory execution succeeded!')
        else:
            self.get_logger().error(f'Trajectory failed: {result.error_code}')
        self.plot_results()
        rclpy.shutdown()

    def plot_results(self) -> None:
        """Рисуем кривые для каждого привода и для ошибок положения и ориентации ЭО."""
        fig, axes = plt.subplots(
            self.system.manipulator.DoF + 2,
            1,
            figsize=(8, 2 * (self.system.manipulator.DoF + 2)),
            sharex=True,
        )

        for drive_number, data_number in ((0, 0), (1, 1), (2, 2), (3, 5), (4, 6)):
            ax = axes[drive_number]
            des = [p[data_number] for p in self.desired_data]
            act = [p[data_number] for p in self.actual_data]
            ax.plot(self.time_data, des, label='Заданное')
            ax.plot(self.time_data, act, label='Реальное')
            ax.set_ylabel(f'Двигатель №{drive_number + 1}')
            ax.legend(loc='best')
            ax.grid(True)

        axp = axes[-2]
        xe, ye, ze = zip(*self.ee_positions)
        axp.plot(self.time_data, xe, label='dX')
        axp.plot(self.time_data, ye, label='dY')
        axp.plot(self.time_data, ze, label='dZ')
        axp.set_ylabel('Ошибка положения рабочего органа (м)')
        axp.legend(loc='best')
        axp.grid(True)

        axd = axes[-1]
        dx, dy, dz = zip(*self.ee_dir_vectors)
        axd.plot(self.time_data, dx, label='da_x')
        axd.plot(self.time_data, dy, label='da_y')
        axd.plot(self.time_data, dz, label='da_z')
        axd.set_ylabel('Ошибка направления рабочего органа')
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
