#!/usr/bin/env python3
"""Control robot arm and gripper to perform repetitive movements between positions.

Uses a single FollowJointTrajectory goal built from KAUSystem.

:author: Addison Sears-Collins (adapted)
:date: April 27, 2025
"""

from typing import TYPE_CHECKING

import numpy as np
import rclpy

# from control_msgs.action import FollowJointTrajectory
# from control_msgs.action._follow_joint_trajectory import (
#     FollowJointTrajectory_FeedbackMessage,
# )
from geometry_msgs.msg import PoseArray
from kau_moveit.KAU import KAUSystem

# from kau_moveit.KAU import config as KAU_config
from kau_moveit.pymath import config
from kau_moveit.pymath.math import PID, Integrator
from kau_moveit.pymath.math.matrices import R, T, ensure_zeros
from matplotlib import pyplot as plt

# from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.node import Node

# from rclpy.task import Future
# from trajectory_msgs.msg import JointTrajectoryPoint
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray
from tf2_ros import Buffer, TransformListener

if TYPE_CHECKING:
    from rclpy.time import Time


class RealTimeTorqueController(Node):
    """Контроллер для приводов с отложенной отправкой траектории через таймер."""

    GLOBAL_PID = PID(Kp=3, Ki=1, Kd=0, value=np.array([[0, 0, 0, 0, 0, 0]], dtype=np.float64).transpose())

    QUEUE_DEPTH = 10

    def __init__(self) -> None:
        """Инициализировать узел, подписаться на топик позы и запланировать таймер проверки."""
        super().__init__('realtime_torque_controller')
        self.GLOBAL_PID.time_source = lambda: self.get_clock().now().nanoseconds * 1e-9
        self.get_logger().info(
            f'Используется ли время симуляции? {self.get_parameter("use_sim_time").get_parameter_value().bool_value}',
        )
        # self.get_logger().info(f'Текущий путь: {os.getcwd()}')

        # Параметры
        self.effort_joints = ['drive1', 'drive2', 'drive3', 'drive4', 'drive5']
        self.position_joints = ['drive31', 'drive32']
        self.dt = config.STEP

        # Подписка на состояния суставов
        self.joint_sub = self.create_subscription(
            JointState,
            '/joint_states',
            self.joint_state_callback,
            self.QUEUE_DEPTH,
        )

        # Публикаторы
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

        # Данные обратной связи
        self.current = {
            'position': np.zeros(len(self.effort_joints)),
            'velocity': np.zeros(len(self.effort_joints)),
            'acceleration': np.zeros(len(self.effort_joints)),
        }
        self.current_timestamp: Time | None = None

        # Таймер управления
        self.control_timer = self.create_timer(
            self.dt,
            self.control_cycle,
        )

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
            self.QUEUE_DEPTH,
        )
        self.stage = 0

        # 1) create the buffer and attach a listener
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # подготовка системы и траектории
        STEPS_AMOUNT, USE_CACHED, PLOT = 100, True, False
        self.system = KAUSystem(nozzle_mesh_path='package://kau_description/urdf/meshes/nozzle.stl')
        self.system.STEPS_AMOUNT = STEPS_AMOUNT
        self.system.STAGE_ANGLES_AMOUNT = STEPS_AMOUNT
        self.system.get_drives_coords(use_cached=USE_CACHED, plot=PLOT)
        self.system.get_drives_loads(use_cached=USE_CACHED, plot=PLOT)
        self.system.select_drives(use_cached=USE_CACHED, plot_gear_ratio=PLOT)
        self.system.apply_corrections(
            dynamic_errors=[0.003623, 0.003623, 0.05, 0.01388, 0.01388],
            expected_settling_times=[8.5, 8.5, 3.5, 2, 2],
            by=['step', 'step', 'sin', 'step', 'step'],
            additional_db=[5, 5, 5, 5, 5],
            use_cached_values=[USE_CACHED, USE_CACHED, USE_CACHED, USE_CACHED, USE_CACHED],
            plot_values=[PLOT, PLOT, PLOT, PLOT, PLOT],
            refresh_values=[False, False, False, False, False],
        )

        for drive in self.system.manipulator.drives:
            drive.MEASURE = 'torque'

        self.drives_integrators = [
            Integrator(max_output=drive.boarders[1], min_output=drive.boarders[0])
            for drive in self.system.manipulator.drives
        ]

    def joint_state_callback(self, msg: JointState) -> None:
        """Обработчик состояний суставов с расчетом ускорений."""
        now = self.get_clock().now()

        for idx, name in enumerate(msg.name):
            if name in self.effort_joints:
                joint_idx = self.effort_joints.index(name)

                # Численное дифференцирование скорости
                if self.current_timestamp is not None:
                    dt = (now - self.current_timestamp).nanoseconds * 1e-9
                    if dt > 0:
                        self.current['acceleration'][joint_idx] = (
                            msg.velocity[idx] - self.current['velocity'][joint_idx]
                        ) / dt

                # Обновление данных
                self.current['position'][joint_idx] = msg.position[idx]
                self.current['velocity'][joint_idx] = msg.velocity[idx]
        self.current_timestamp = now

    def save_actual_positions(self, msg: PoseArray) -> None:
        """Сохранить последнее сообщение PoseArray для проверки позиции ступени."""
        self.pose_msg = msg

    def generate_trajectory(self) -> tuple[list[float] | None, list[float] | None]:
        """Генератор целевых ускорений."""
        if not hasattr(self, 'pose_msg'):
            return None, None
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
        # if self.stage == 0:
        #     desired_rel_T @= T.transl(z=-KAU_config.StageData.L_NOZZLE)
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

        ee_position = np.array(
            [d - a for d, a in zip(desired_T[:3, 3], actual_T[:3, 3], strict=False)], dtype=np.float64
        )
        distance = np.linalg.norm(ee_position)
        # # if self.stage == 0 and distance < 0.5:
        # #     self.stage = 1
        # #     self.GLOBAL_PID.reset()
        # #     self.GLOBAL_PID.Kp = 50
        # #     self.GLOBAL_PID.Kd = 20
        # #     self.GLOBAL_PID.Ki = 0
        self.get_logger().info(
            f'Расстояние - {distance}, м ',  # + 'Стадия: ' + ('Сближения' if self.stage == 0 else 'Захват'),
        )
        err_dir = (np.array([1, 0, 0]) if distance > 1 else desired_T[:3, :3].dot([0, 0, 1])) - actual_T[:3, :3].dot(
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
        """Основной цикл управления."""
        # Получение целевого состояния
        target_efforts, target_positions = self.generate_trajectory()
        if self.time_data:
            self.get_logger().info(f'Время: {self.time_data[-1]:.5g} с.')
        self.get_logger().info(
            'Текущее положение: ' + ', '.join([f'{position:.5g}' for position in self.current['position']]),
        )
        self.get_logger().info(
            'Текущее положение: ' + ', '.join([f'{position:.5g}' for position in self.current['velocity']]),
        )
        self.get_logger().info(
            'Текущее положение: ' + ', '.join([f'{position:.5g}' for position in self.current['acceleration']]),
        )
        if not target_efforts:
            return
        self.get_logger().info(f'Отправлено управление в {self.get_clock().now().nanoseconds * 1e-9:.5g} с.')
        # Отправка моментов

        self.send_efforts(target_efforts)

        if not target_positions:
            return
        # Расчет и отправка позиций для gripper
        self.send_positions(target_positions)

    def send_efforts(self, efforts: list[float]) -> None:
        """Отправка моментов на приводы."""
        msg = Float64MultiArray()
        msg.data = [float(e) for e in efforts]
        self.get_logger().info(
            'Отправлены effort-ы: ' + ', '.join([f'{position:.5g}' for position in efforts]),
        )
        self.effort_pub.publish(msg)

    def send_positions(self, positions: list[float]) -> None:
        """Отправка позиций на телескопические звенья."""
        msg = Float64MultiArray()
        msg.data = positions
        self.get_logger().info(
            'Отправлены position-ы: ' + ', '.join([f'{position:.5g}' for position in positions]),
        )
        self.position_pub.publish(msg)

    def plot_results(self) -> None:
        """Рисуем кривые для каждого привода и для ошибок положения и ориентации ЭО."""
        _fig, axes = plt.subplots(
            self.system.manipulator.DoF + 2,
            1,
            figsize=(8, 2 * (self.system.manipulator.DoF + 2)),
            sharex=True,
        )

        for drive_number in range(self.system.manipulator.DoF):
            ax = axes[drive_number]
            des = [p[drive_number] for p in self.desired_data]
            act = [p[drive_number] for p in self.actual_data]
            ax.plot(self.time_data, des, label='Заданное')
            ax.plot(self.time_data, act, label='Реальное')
            ax.set_ylabel(
                f'q{drive_number + 1}, '
                + ('рад' if self.system.manipulator.drives[drive_number].is_rotational else 'м'),
            )
            ax.legend(loc='best')
            ax.grid(True)

        axp = axes[-2]
        xe, ye, ze = zip(*self.ee_positions, strict=False)
        time_data_length = len(self.time_data)
        axp.plot(self.time_data, xe[:time_data_length], label='dX')
        axp.plot(self.time_data, ye[:time_data_length], label='dY')
        axp.plot(self.time_data, ze[:time_data_length], label='dZ')
        axp.set_ylabel('Ошибка положения\nрабочего органа, м')
        axp.legend(loc='best')
        axp.grid(True)

        axd = axes[-1]
        dx, dy, dz = zip(*self.ee_dir_vectors, strict=False)
        axd.plot(self.time_data, dx[:time_data_length], label='da_x')
        axd.plot(self.time_data, dy[:time_data_length], label='da_y')
        axd.plot(self.time_data, dz[:time_data_length], label='da_z')
        axd.set_ylabel('Ошибка направления\nрабочего органа')
        axd.legend(loc='best')
        axd.grid(True)

        axes[-1].set_xlabel('Время, с')
        plt.tight_layout()
        plt.show()


def main(args: list[str] | None = None) -> None:
    """Исполняемая функция."""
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
