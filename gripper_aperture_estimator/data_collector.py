"""
Data Collector Node
===================
Subscribes to the robot's camera and joint states, then saves labelled
JPEG frames for training the gripper-aperture CNN.

Usage:
    ros2 run gripper_aperture_estimator data_collector
"""
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, JointState
from cv_bridge import CvBridge
import cv2
import csv
import os
from rclpy.qos import qos_profile_sensor_data

# Joint range from CoppeliaSim Prismatic_joint: -0.0229 m (closed) … +0.00098 m (open)
J_MIN = -0.0229
J_MAX =  0.00098

# Physical max opening distance between gripper fingertips
APERTURE_MAX_MM = 87.0


class DataCollectorNode(Node):
    def __init__(self):
        super().__init__('data_collector')

        workspace = os.path.expanduser('~/Desktop/Robotics/robotics-lab-usi-robomaster')
        base_dir = os.path.join(workspace, 'src', 'gripper_aperture_estimator', 'data', 'sim')
        self.img_dir  = os.path.join(base_dir, 'images')
        self.csv_path = os.path.join(base_dir, 'labels.csv')
        os.makedirs(self.img_dir, exist_ok=True)

        if not os.path.exists(self.csv_path):
            with open(self.csv_path, 'w', newline='') as f:
                csv.writer(f).writerow(['image_filename', 'aperture_m', 'aperture_norm'])

        # state
        self.bridge = CvBridge()
        self.latest_image = None
        self.aperture_m = 0.0      
        self.aperture_norm = 0.0     
        self.image_counter = 0
        self._joint_logged = False

        self.sim = None
        self.joint_handle = None

        # subscriptions
        self.create_subscription(
            Image, '/rm0/camera/image_color', self._on_image, qos_profile_sensor_data)
        self.create_subscription(
            JointState, '/rm0/joint_states', self._on_joints, 10)

        # capture timer  (10 Hz) 
        self.create_timer(0.1, self._save)

        self.get_logger().info(
            'Data Collector started — waiting for camera + joint states …')

    #callbacks 

    def _on_joints(self, msg: JointState):
        try:
            if not self._joint_logged:
                self._joint_logged = True
                self.get_logger().info(
                    f'Joint names from /rm0/joint_states: {list(msg.name)}')

            # Use the prismatic motor joint which directly represents finger gap
            for i, name in enumerate(msg.name):
                if 'gripper_m_joint' in name:
                    gripper_pos = float(msg.position[i])
                    self.aperture_m    = gripper_pos
                    self.aperture_norm = max(0.0, min(
                        1.0, (gripper_pos - J_MIN) / (J_MAX - J_MIN)))
                    return

        except Exception as exc:
            self.get_logger().error(f'Joint callback error: {exc}')

    def _on_image(self, msg: Image):
        try:
            self.latest_image = self.bridge.imgmsg_to_cv2(
                msg, desired_encoding='bgr8')
        except Exception as exc:
            self.get_logger().error(f'Image callback error: {exc}')

    def _save(self):
        if self.latest_image is None:
            return

        # Lazy ZMQ Remote API initialization if not already connected
        if self.sim is None:
            try:
                import sys
                if '/Applications/coppeliaSim.app/Contents/Resources/programming/zmqRemoteApi/clients/python/src' not in sys.path:
                    sys.path.append('/Applications/coppeliaSim.app/Contents/Resources/programming/zmqRemoteApi/clients/python/src')
                from coppeliasim_zmqremoteapi_client import RemoteAPIClient
                self.zmq_client = RemoteAPIClient()
                self.sim = self.zmq_client.getObject('sim')
                gripper = self.sim.getObject('/RoboMaster/gripper_link_respondable')
                self.joint_handle = self.sim.getObject('./Prismatic_joint', {'proxy': gripper})
                self.get_logger().info('Lazy-connected to CoppeliaSim ZMQ API for continuous gripper joint tracking!')
            except Exception:
                pass

        # Query ZMQ for exact, real-time continuous joint position if available
        if self.sim is not None and self.joint_handle is not None:
            try:
                gripper_pos = self.sim.getJointPosition(self.joint_handle)
                self.aperture_m = gripper_pos
                self.aperture_norm = max(0.0, min(1.0, (gripper_pos - J_MIN) / (J_MAX - J_MIN)))
            except Exception as exc:
                # Handle simulator restarts cleanly
                self.sim = None
                self.joint_handle = None

        fname = f'sim_{self.image_counter:05d}.jpg'
        cv2.imwrite(os.path.join(self.img_dir, fname), self.latest_image)

        with open(self.csv_path, 'a', newline='') as f:
            csv.writer(f).writerow(
                [fname,
                 round(self.aperture_m, 6),
                 round(self.aperture_norm, 4)])

        self.get_logger().info(
            f'[{self.image_counter:05d}] {fname}  '
            f'aperture={self.aperture_norm * APERTURE_MAX_MM:.1f} mm  '
            f'norm={self.aperture_norm:.3f}')
        self.image_counter += 1


def main(args=None):
    rclpy.init(args=args)
    node = DataCollectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info(
            f'Stopped — {node.image_counter} frames saved.')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
