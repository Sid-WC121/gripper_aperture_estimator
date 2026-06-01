"""
Sweep-and-Roam Node
===================
Combines the working gripper sweep (from sweep_gripper.py, unchanged) with
the proper wall-avoidance navigation from robomaster-tof-solution.

Architecture
────────────
Two separate ROS 2 nodes run inside one process on a MultiThreadedExecutor:

  GripperSweepNode 
    Identical to sweep_gripper.py.  Sequentially calls                   
    rclpy.spin_until_future_complete on its OWN SingleThreadedExecutor.   
    Runs in a background thread so it never touches the main executor.    

  ExploreNode 
    Ported from robomaster-tof-solution/explore_controller.py.            
    State machine: FORWARD → BACKUP → ROTATING, driven by a 20 Hz timer. 
    Subscribes to /rm0/range_0 … range_3 (4 TOF sensors).                 
    Publishes Twist to /rm0/cmd_vel.                                      
    Spun by the main MultiThreadedExecutor — pure callback-driven,        
    no blocking calls, no executor conflict.                              


Run alongside the existing (unchanged) data_collector:

    Terminal 1:  ros2 run gripper_aperture_estimator data_collector
    Terminal 2:  ros2 run gripper_aperture_estimator sweep_and_roam

ROS parameters (on the sweep_and_roam node)
────────────────────────────────────────────
  n_cycles    int    200   Total gripper open/close cycles
  arm_x       float  0.15  Arm X position [m]
  arm_z       float  0.05  Arm Z position [m]
"""

import random
import sys
import threading
import time
from enum import Enum

import rclpy
from rclpy.executors import MultiThreadedExecutor, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.action import ActionClient

from geometry_msgs.msg import Twist
from sensor_msgs.msg import Range

from robomaster_msgs.action import MoveArm, GripperControl



class RMState(Enum):
    FORWARD = 1   # drive straight until wall
    BACKUP = 2   # reverse if stopped too close
    ROTATING = 3   # spin until clear


class ExploreNode(Node):
    """
    Wall-avoidance explorer copied from robomaster-tof-solution.
    Uses a 20 Hz timer callback (no blocking calls → safe with any executor).
    """

    UPDATE_STEP = 1 / 20  # 20 Hz  (verbatim from explore_controller.py)
    OUT_OF_RANGE = 10.0
    TARGET_DISTANCE = 0.3 # stop when front sensors see wall this close [m]
    TOO_CLOSE = 0.2 # back up if front sensor is still this close [m]
    MIN_FREE_SPACE = 0.5 # resume forward when both front sensors this clear [m]

    def __init__(self):
        super().__init__('explore_node', namespace='rm0')

        # Sensor names match robomaster_ep_tof.launch.xml
        self.sensor_names = {
            'rear_right': 'range_0',
            'front_right': 'range_1',
            'rear_left': 'range_2',
            'front_left': 'range_3',
        }
        self.front_sensors = [self.sensor_names['front_left'],self.sensor_names['front_right']]
        self.rear_sensors  = [self.sensor_names['rear_left'],self.sensor_names['rear_right']]
        self.range_sensors = self.front_sensors + self.rear_sensors

        self.range_readings: dict[str, float] = {}

        # cmd_vel publisher (relative — resolves to /rm0/cmd_vel)
        self.vel_publisher = self.create_publisher(Twist, 'cmd_vel', 10)

        # TOF subscriptions
        for sensor in self.range_sensors:
            self.create_subscription(
                Range, sensor,
                self._make_range_cb(sensor), 10)

        # State machine
        self.current_state = None
        self.next_state = RMState.FORWARD
        self.turn_direction = 1

        # 20 Hz update timer
        self.create_timer(self.UPDATE_STEP, self._update)

        self.get_logger().info('ExploreNode started — FORWARD → BACKUP → ROTATING state machine')

    def _make_range_cb(self, sensor: str):
        def cb(msg: Range):
            val = msg.range if msg.range >= 0.0 else float('inf')
            self.range_readings[sensor] = val
        return cb

    def stop(self):
        self.vel_publisher.publish(Twist())

    # 20 Hz update (state machine)
    def _update(self):
        # Wait until we have readings from all sensors
        if len(self.range_readings) < len(self.range_sensors):
            return

        # State transitions - same logic as explore_controller.py
        if self.next_state != self.current_state:
            self.get_logger().info(
                f'Nav: {self.current_state} → {self.next_state}')
            if self.next_state == RMState.FORWARD:
                self.stop()
            elif self.next_state == RMState.BACKUP:
                self.stop()
            elif self.next_state == RMState.ROTATING:
                self.stop()
                self.turn_direction = random.choice([-1, 1])
            self.current_state = self.next_state

        if self.current_state == RMState.FORWARD:
            self._update_forward()
        elif self.current_state == RMState.BACKUP:
            self._update_backup()
        elif self.current_state == RMState.ROTATING:
            self._update_rotating()

    def _update_forward(self):
        # Verbatim from explore_controller.py - front sensors only
        if any(self.range_readings.get(s, self.OUT_OF_RANGE) < self.TARGET_DISTANCE
               for s in self.front_sensors):
            self.next_state = RMState.BACKUP
            return
        cmd = Twist()
        cmd.linear.x = 0.2
        cmd.angular.z = 0.0
        self.vel_publisher.publish(cmd)

    def _update_backup(self):
        # Verbatim from explore_controller.py - back up until front sensors clear
        if all(self.range_readings.get(s, self.OUT_OF_RANGE) > self.TOO_CLOSE
               for s in self.front_sensors):
            self.next_state = RMState.ROTATING
            return
        cmd = Twist()
        cmd.linear.x = -0.1
        cmd.angular.z = 0.0
        self.vel_publisher.publish(cmd)

    def _update_rotating(self):
        # Verbatim from explore_controller.py — resume only when front sensors clear
        if all(self.range_readings.get(s, self.OUT_OF_RANGE) >= self.MIN_FREE_SPACE
               for s in self.front_sensors):
            self.next_state = RMState.FORWARD
            return
        cmd = Twist()
        cmd.linear.x = 0.0
        cmd.angular.z = self.turn_direction * 0.5
        self.vel_publisher.publish(cmd)

# Gripper sweep node
class GripperSweepNode(Node):
    """
    Positions the arm and sweeps the gripper open/close.
    Uses its OWN SingleThreadedExecutor so rclpy.spin_until_future_complete
    never conflicts with the main executor.
    """

    def __init__(self, n_cycles: int, arm_x: float, arm_z: float):
        super().__init__('gripper_sweep')

        self._n_cycles = n_cycles
        self._arm_x = arm_x
        self._arm_z = arm_z

        self._arm_client = ActionClient(self, MoveArm, '/rm0/move_arm')
        self._gripper_client = ActionClient(self, GripperControl, '/rm0/gripper')

        # Private executor — all spin_until_future_complete calls go here
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self)

    def run(self):
        """Block until all cycles are done.  Call this from a background thread."""
        self.get_logger().info('Positioning arm into camera view …')
        self._send_arm(self._arm_x, self._arm_z)
        time.sleep(1.0)

        self.get_logger().info(
            f'Starting {self._n_cycles} gripper sweep cycles …')

        for cycle in range(self._n_cycles):
            self.get_logger().info(f'Gripper cycle {cycle + 1}/{self._n_cycles}')
            self._send_gripper(1)   # OPEN
            self._send_gripper(2)   # CLOSE

        self.get_logger().info('Gripper sweep complete.')

    # ── Helpers — verbatim from sweep_gripper.py ──────────────────────────────

    def _send_arm(self, x: float, z: float):
        self._arm_client.wait_for_server()
        goal = MoveArm.Goal()
        goal.x = float(x)
        goal.z = float(z)
        goal.relative = False
        fut = self._arm_client.send_goal_async(goal)
        self._executor.spin_until_future_complete(fut)
        if not fut.result().accepted:
            self.get_logger().error('Arm goal rejected!')
            return
        self._executor.spin_until_future_complete(fut.result().get_result_async())

    def _send_gripper(self, state: int):
        """Open (1) or close (2) — identical to sweep_gripper.py."""
        self._gripper_client.wait_for_server()
        goal = GripperControl.Goal()
        goal.target_state = state
        goal.power = 0.5
        fut = self._gripper_client.send_goal_async(goal)
        self._executor.spin_until_future_complete(fut)
        if not fut.result().accepted:
            self.get_logger().warn('Gripper goal rejected — continuing')
            return
        self._executor.spin_until_future_complete(fut.result().get_result_async())


# Entry point

def main(args=None):
    rclpy.init(args=args)

    # Parameters from a temporary node
    param_node = rclpy.create_node('sweep_and_roam')
    param_node.declare_parameter('n_cycles', 200)
    param_node.declare_parameter('arm_x',    0.15)
    param_node.declare_parameter('arm_z',    0.05)
    n_cycles = param_node.get_parameter('n_cycles').value
    arm_x    = param_node.get_parameter('arm_x').value
    arm_z    = param_node.get_parameter('arm_z').value
    param_node.destroy_node()

    # Create both nodes
    explore_node = ExploreNode()
    gripper_node = GripperSweepNode(n_cycles, arm_x, arm_z)

    # Main executor: drives ExploreNode callbacks
    # GripperSweepNode has its OWN executor and is NOT added here.
    main_executor = MultiThreadedExecutor()
    main_executor.add_node(explore_node)

    # Gripper sweep runs in a background thread
    done_event = threading.Event()

    def gripper_thread():
        gripper_node.run()
        done_event.set()

    t = threading.Thread(target=gripper_thread, daemon=True)
    t.start()

    # Spin until gripper sweep finishes
    try:
        while not done_event.is_set():
            main_executor.spin_once(timeout_sec=0.1)
    except KeyboardInterrupt:
        explore_node.get_logger().info('Interrupted.')
    finally:
        explore_node.stop()
        explore_node.destroy_node()
        gripper_node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
