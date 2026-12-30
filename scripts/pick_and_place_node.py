#!/usr/bin/env python3
"""
Autonomous Pick-and-Place Sequencer ROS 2 Node:
Integrates Perception, Antipodal Grasp Synthesis, Trajectory Planning,
and Gripper Sequencing with optional closed-loop joint/object feedback gating.
"""

import rclpy
from rclpy.node import Node
import numpy as np

from std_msgs.msg import String
from nav_msgs.msg import Odometry
from sensor_msgs.msg import JointState, PointCloud2
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point

from manipulation_grasping.fsm import PickAndPlaceFSM, FSMState
from manipulation_grasping.perception import unpack_pointcloud2_xyz


class PickAndPlaceNode(Node):
    def __init__(self):
        super().__init__('pick_and_place_node')

        self.declare_parameter('require_joint_feedback', False)
        self.declare_parameter('publish_preview_joint_states', True)
        self.declare_parameter('state_timeout_s', 10.0)
        self.declare_parameter('joint_tol_rad', 0.08)
        self.declare_parameter('tcp_tol_m', 0.02)
        self.declare_parameter('min_lift_m', 0.04)

        self.require_joint_feedback = bool(self.get_parameter('require_joint_feedback').value)
        self.publish_preview_joint_states = bool(
            self.get_parameter('publish_preview_joint_states').value
        )
        self.state_timeout_s = float(self.get_parameter('state_timeout_s').value)
        self.joint_tol_rad = float(self.get_parameter('joint_tol_rad').value)
        self.tcp_tol_m = float(self.get_parameter('tcp_tol_m').value)
        self.min_lift_m = float(self.get_parameter('min_lift_m').value)

        self.fsm = PickAndPlaceFSM()
        self.joint_names = [
            'shoulder_pan_joint',
            'shoulder_lift_joint',
            'elbow_joint',
            'wrist_1_joint',
            'wrist_2_joint',
            'wrist_3_joint',
        ]
        self.gripper_joint_names = [
            'gripper_left_finger_joint',
            'gripper_right_finger_joint',
        ]

        # Closed-loop execution tracking
        self._external_joint_states_seen = False
        self._object_feedback_seen = False
        self._waiting_for_motion = False
        self._wait_started_ns = 0
        self._waiting_completed_state = None
        self._preview_q = self.fsm.context.home_q.copy()
        self._preview_gripper = self.fsm.context.gripper_state

        # Publishers
        self.status_pub = self.create_publisher(String, '/manipulation/fsm_status', 10)
        self.joint_state_pub = self.create_publisher(JointState, '/joint_states', 10)
        self.traj_pub = self.create_publisher(
            JointTrajectory, '/joint_trajectory_controller/joint_trajectory', 10
        )
        self.grasp_marker_pub = self.create_publisher(
            MarkerArray, '/manipulation/grasp_markers', 10
        )

        # Subscribers
        self.joint_state_sub = self.create_subscription(
            JointState, '/joint_states', self.joint_state_callback, 10
        )
        self.pc_sub = self.create_subscription(
            PointCloud2, '/camera/points', self.pointcloud_callback, 10
        )
        self.cube_sub = self.create_subscription(
            Odometry, '/measure/cube', self.cube_odom_callback, 10
        )

        # 10 Hz feedback-gated tick (replaces blind 0.8 s wall-timer jumps)
        self.fsm_timer = self.create_timer(0.1, self.fsm_step_callback)
        self.get_logger().info('PickAndPlaceNode started. FSM initialized to IDLE.')

    def _has_external_joint_state_publisher(self) -> bool:
        try:
            infos = self.get_publishers_info_by_topic('/joint_states')
        except Exception:
            return False
        own_name = self.get_name()
        return any(info.node_name != own_name for info in infos)

    def joint_state_callback(self, msg: JointState):
        if not self._has_external_joint_state_publisher():
            return

        name_to_pos = {name: pos for name, pos in zip(msg.name, msg.position)}
        if not all(j in name_to_pos for j in self.joint_names):
            return

        q_meas = np.array([name_to_pos[j] for j in self.joint_names], dtype=np.float64)
        gripper_meas = None
        if self.gripper_joint_names[0] in name_to_pos:
            gripper_meas = float(name_to_pos[self.gripper_joint_names[0]])

        self._external_joint_states_seen = True
        self.fsm.update_feedback(measured_q=q_meas, measured_gripper=gripper_meas)

    def pointcloud_callback(self, msg: PointCloud2):
        if self.fsm.state not in (FSMState.IDLE, FSMState.PERCEIVE):
            return
        try:
            cloud = unpack_pointcloud2_xyz(msg)
        except ValueError as exc:
            self.get_logger().warn(f'Ignoring malformed PointCloud2 message: {exc}')
            return
        if len(cloud.points) > 0:
            self.fsm.context.raw_cloud = cloud

    def cube_odom_callback(self, msg: Odometry):
        pos = msg.pose.pose.position
        self._object_feedback_seen = True
        self.fsm.update_feedback(
            measured_object_pos=np.array([pos.x, pos.y, pos.z], dtype=np.float64)
        )

    def _now_ns(self) -> int:
        return int(self.get_clock().now().nanoseconds)

    def _publish_status(self, state: FSMState):
        status_msg = String()
        status_msg.data = f'STATE: {state.name} | Cycle: {self.fsm.context.cycle_count}'
        self.status_pub.publish(status_msg)

    def _publish_preview_joint_states(self):
        if not self.publish_preview_joint_states:
            return
        if self._external_joint_states_seen or self._has_external_joint_state_publisher():
            return
        js_msg = JointState()
        js_msg.header.stamp = self.get_clock().now().to_msg()
        js_msg.name = self.joint_names + self.gripper_joint_names
        js_msg.position = list(self._preview_q) + [self._preview_gripper, self._preview_gripper]
        js_msg.velocity = [0.0] * 8
        js_msg.effort = [0.0] * 8
        self.joint_state_pub.publish(js_msg)

    def _publish_command_trajectory(self):
        ctx = self.fsm.context
        if ctx.commanded_q_goal is None:
            return

        traj_msg = JointTrajectory()
        traj_msg.header.stamp = self.get_clock().now().to_msg()
        traj_msg.joint_names = self.joint_names + self.gripper_joint_names
        grip_val = float(ctx.gripper_state)

        if ctx.active_trajectory:
            for pt in ctx.active_trajectory:
                jt_pt = JointTrajectoryPoint()
                jt_pt.time_from_start.sec = int(pt.time)
                jt_pt.time_from_start.nanosec = int((pt.time - int(pt.time)) * 1e9)
                jt_pt.positions = list(pt.positions) + [grip_val, grip_val]
                jt_pt.velocities = list(pt.velocities) + [0.0, 0.0]
                jt_pt.accelerations = list(pt.accelerations) + [0.0, 0.0]
                traj_msg.points.append(jt_pt)
        else:
            dur = max(0.1, float(ctx.commanded_duration_s))
            jt_pt = JointTrajectoryPoint()
            jt_pt.time_from_start.sec = int(dur)
            jt_pt.time_from_start.nanosec = int((dur - int(dur)) * 1e9)
            jt_pt.positions = list(ctx.commanded_q_goal) + [grip_val, grip_val]
            jt_pt.velocities = [0.0] * 8
            jt_pt.accelerations = [0.0] * 8
            traj_msg.points.append(jt_pt)

        self.traj_pub.publish(traj_msg)

    def fsm_step_callback(self):
        now_ns = self._now_ns()

        # Wait for the active motion/gripper command to complete before advancing
        if self._waiting_for_motion:
            elapsed_s = max(0.0, (now_ns - self._wait_started_ns) * 1e-9)
            use_feedback = self.require_joint_feedback or self._external_joint_states_seen

            if use_feedback:
                ctx = self.fsm.context
                if ctx.measured_q is not None and ctx.commanded_q_goal is not None:
                    converged, max_q_err, tcp_err = self.fsm.check_motion_converged(
                        ctx.commanded_q_goal,
                        ctx.measured_q,
                        joint_tol_rad=self.joint_tol_rad,
                        tcp_tol_m=self.tcp_tol_m,
                    )
                    if converged and elapsed_s >= min(0.2, ctx.commanded_duration_s):
                        self._waiting_for_motion = False
                    elif elapsed_s >= self.state_timeout_s:
                        self.fsm.context.error_message = (
                            f'Timeout waiting for {self._waiting_completed_state.name} '
                            f'(max_q_err={max_q_err:.3f} rad, tcp_err={tcp_err:.3f} m)'
                        )
                        self.fsm.set_state(FSMState.FAILED)
                        self._waiting_for_motion = False
                    else:
                        self._publish_status(self.fsm.state)
                        return
                elif elapsed_s >= self.state_timeout_s:
                    self.fsm.context.error_message = (
                        f'Timeout waiting for /joint_states feedback during '
                        f'{self._waiting_completed_state.name}'
                    )
                    self.fsm.set_state(FSMState.FAILED)
                    self._waiting_for_motion = False
                else:
                    self._publish_status(self.fsm.state)
                    return
            else:
                if elapsed_s < max(0.1, self.fsm.context.commanded_duration_s):
                    self._publish_preview_joint_states()
                    self._publish_status(self.fsm.state)
                    return
                self._waiting_for_motion = False

            # Post-lift grasp verification when object odometry or gripper feedback is present
            if (
                self._waiting_completed_state == FSMState.LIFT_OBJECT
                and self.fsm.state != FSMState.FAILED
                and (self._object_feedback_seen or self._external_joint_states_seen)
            ):
                if not self.fsm.check_grasp_and_lift(min_lift_m=self.min_lift_m):
                    self.fsm.context.error_message = (
                        'Post-lift check failed: object did not rise or gripper collapsed.'
                    )
                    self.fsm.set_state(FSMState.FAILED)

            self._waiting_completed_state = None
            if self.fsm.state == FSMState.SUCCESS:
                self.get_logger().info('Pick-and-place completed successfully! Resetting to IDLE...')
                self.fsm.set_state(FSMState.IDLE)
                return
            if self.fsm.state == FSMState.FAILED:
                self.get_logger().warn(
                    f'Pick-and-place failed: {self.fsm.context.error_message}. Retrying...'
                )
                self.fsm.set_state(FSMState.IDLE)
                return

        old_state = self.fsm.state
        new_state = self.fsm.step()
        self._publish_status(new_state)

        if old_state != new_state:
            self.get_logger().info(f'Transition: {old_state.name} -> {new_state.name}')

        if self.fsm.context.active_grasp is not None:
            self.publish_grasp_markers(self.fsm.context.active_grasp)

        # Publish each commanded trajectory/gripper action once and wait for completion
        if self.fsm.context.commanded_q_goal is not None and new_state != FSMState.FAILED:
            self._publish_command_trajectory()
            self._preview_q = self.fsm.context.commanded_q_goal.copy()
            self._preview_gripper = float(self.fsm.context.gripper_state)
            self._publish_preview_joint_states()
            self._waiting_for_motion = True
            self._waiting_completed_state = old_state
            self._wait_started_ns = now_ns
            return

        if new_state == FSMState.SUCCESS:
            self.get_logger().info('Pick-and-place completed successfully! Resetting to IDLE...')
            self.fsm.set_state(FSMState.IDLE)
        elif new_state == FSMState.FAILED:
            self.get_logger().warn(
                f'Pick-and-place failed: {self.fsm.context.error_message}. Retrying...'
            )
            self.fsm.set_state(FSMState.IDLE)

    def publish_grasp_markers(self, grasp):
        ma = MarkerArray()

        # Approach Arrow
        arrow = Marker()
        arrow.header.frame_id = 'base_link'
        arrow.header.stamp = self.get_clock().now().to_msg()
        arrow.ns = 'grasp_approach'
        arrow.id = 0
        arrow.type = Marker.ARROW
        arrow.action = Marker.ADD

        p_start = Point(
            x=float(grasp.pre_grasp_position[0]),
            y=float(grasp.pre_grasp_position[1]),
            z=float(grasp.pre_grasp_position[2]),
        )
        p_end = Point(
            x=float(grasp.position[0]),
            y=float(grasp.position[1]),
            z=float(grasp.position[2]),
        )
        arrow.points = [p_start, p_end]
        arrow.scale.x = 0.012  # shaft diameter
        arrow.scale.y = 0.02   # head diameter
        arrow.scale.z = 0.03   # head length
        arrow.color.r = 1.0
        arrow.color.g = 0.8
        arrow.color.b = 0.0
        arrow.color.a = 0.95
        ma.markers.append(arrow)

        # Grasp Contact Points (spheres)
        for i, p_contact in enumerate([grasp.contact_p1, grasp.contact_p2]):
            sphere = Marker()
            sphere.header.frame_id = 'base_link'
            sphere.header.stamp = self.get_clock().now().to_msg()
            sphere.ns = 'grasp_contacts'
            sphere.id = i
            sphere.type = Marker.SPHERE
            sphere.action = Marker.ADD
            sphere.pose.position.x = float(p_contact[0])
            sphere.pose.position.y = float(p_contact[1])
            sphere.pose.position.z = float(p_contact[2])
            sphere.scale.x = 0.015
            sphere.scale.y = 0.015
            sphere.scale.z = 0.015
            sphere.color.r = 0.9
            sphere.color.g = 0.1
            sphere.color.b = 0.1
            sphere.color.a = 0.9
            ma.markers.append(sphere)

        self.grasp_marker_pub.publish(ma)


def main(args=None):
    rclpy.init(args=args)
    node = PickAndPlaceNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
