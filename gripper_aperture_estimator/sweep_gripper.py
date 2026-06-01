"""
Gripper Sweep Node
==================
Drives the RoboMaster EP arm into camera view and repeatedly opens/closes
the gripper so that the data_collector node can capture labelled images.

Usage:
    ros2 run gripper_aperture_estimator sweep_gripper [--ros-args -p n_cycles:=100]
"""
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.parameter import Parameter
import time

from robomaster_msgs.action import MoveArm, GripperControl


class GripperSweeper(Node):
    def __init__(self):
        super().__init__('gripper_sweeper')

        # Tunable via ROS parameter  (default: 100 cycles ≈ 4 000 images at 10 Hz)
        self.declare_parameter('n_cycles', 100)
        self.declare_parameter('arm_x', 0.15)
        self.declare_parameter('arm_z', 0.05)

        self.n_cycles = self.get_parameter('n_cycles').value
        arm_x = self.get_parameter('arm_x').value
        arm_z = self.get_parameter('arm_z').value

        self.arm_client = ActionClient(self, MoveArm, '/rm0/move_arm')
        self.gripper_client = ActionClient(self, GripperControl, '/rm0/gripper')

        self.get_logger().info(
            f'Gripper Sweeper ready — will run {self.n_cycles} open/close cycles')

        # Position the arm so the gripper is fully in camera view
        self.get_logger().info('Positioning arm into camera view …')
        self._send_arm(arm_x, arm_z)
        time.sleep(1.0)

        # Sweep
        self.get_logger().info(
            f'Starting {self.n_cycles} gripper sweep cycles for data collection …')

        for cycle in range(self.n_cycles):
            self.get_logger().info(f'Cycle {cycle + 1}/{self.n_cycles}')
            self._send_gripper(1)   # OPEN
            self._send_gripper(2)   # CLOSE

        self.get_logger().info(
            f'Sweep complete — {self.n_cycles} cycles finished.')

    # helpers

    def _send_arm(self, x: float, z: float):
        self.arm_client.wait_for_server()
        goal = MoveArm.Goal()
        goal.x = float(x)
        goal.z = float(z)
        goal.relative = False
        fut = self.arm_client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, fut)
        if not fut.result().accepted:
            self.get_logger().error('Arm rejected!')
            return
        rclpy.spin_until_future_complete(self, fut.result().get_result_async())

    def _send_gripper(self, state: int):
        """Send a gripper open (1) or close (2) command and wait for completion."""
        self.gripper_client.wait_for_server()
        goal = GripperControl.Goal()
        goal.target_state = state
        goal.power = 0.5
        fut = self.gripper_client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, fut)
        if not fut.result().accepted:
            self.get_logger().warn('Gripper rejected — continuing')
            return
        rclpy.spin_until_future_complete(self, fut.result().get_result_async())


def main(args=None):
    rclpy.init(args=args)
    node = GripperSweeper()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
