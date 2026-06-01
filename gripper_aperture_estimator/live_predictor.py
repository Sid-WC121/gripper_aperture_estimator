#!/usr/bin/env python3
"""
Live Gripper Aperture Predictor
================================
Subscribes to the robot's camera and joint states, runs the trained CNN on
every frame, and opens an OpenCV window showing:

  • The live camera image
  • CNN-predicted aperture (green bar)
  • Ground-truth aperture from joint states (blue bar)
  • Numeric values and absolute error

Usage (with ROS driver already running):

    cd robotics-lab-usi-robomaster
    source install/setup.bash
    python3 src/gripper_aperture_estimator/scripts/live_predictor.py \
        --model src/gripper_aperture_estimator/aperture_cnn_sim.pth

Press  Q  or  Esc  in the OpenCV window to quit.

Dependencies (all available in the pixi env):
    rclpy, sensor_msgs, cv_bridge, opencv-python, torch, numpy
"""

import argparse
import collections
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, JointState
from cv_bridge import CvBridge

import torch
import torch.nn as nn


APERTURE_MAX_MM = 87.0

class ImprovedRegressionCNN(nn.Module):
    def __init__(self, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 128), nn.ReLU(),
            nn.Linear(128, 32), nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.regressor(self.features(x))


def preprocess(bgr_frame: np.ndarray) -> torch.Tensor:
    # Bottom-half crop — must match training preprocessing exactly 
    h = bgr_frame.shape[0]
    bgr_frame = bgr_frame[h // 2:, :]  # discard top half
    rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (128, 128))
    tensor = torch.from_numpy(resized).float() / 255.0  # [0, 1]
    tensor = tensor.permute(2, 0, 1).unsqueeze(0)  # (1, 3, 128, 128)
    return tensor


# Joint-state constants (same as data_collector.py)
# Joint range from CoppeliaSim Prismatic_joint: -0.0229 m (closed) … +0.00098 m (open)
J_MIN = -0.0229
J_MAX =  0.00098

# Physical max opening distance between the gripper fingertips
APERTURE_MAX_MM = 87.0


def joint_to_norm(pos: float) -> float:
    return float(max(0.0, min(1.0, (pos - J_MIN) / (J_MAX - J_MIN))))



# ROS2 node
class LivePredictorNode(Node):

    def __init__(self, model: nn.Module, device: torch.device):
        super().__init__('live_predictor')

        self._model  = model
        self._device = device
        self._bridge = CvBridge()

        # Shared state (written by callbacks, read by display loop)
        self._lock        = threading.Lock()
        self._frame: np.ndarray | None = None
        self._pred: float  = 0.0
        self._gt:   float  = 0.0
        self._fps_times: list[float] = []
        # Rolling history for time-series chart (last 150 frames)
        self._history: collections.deque = collections.deque(maxlen=150)

        # ZMQ state for continuous GT (same approach as data_collector.py)
        self._sim         = None
        self._joint_handle = None

        self.create_subscription(
            Image, '/rm0/camera/image_color', self._on_image, 10)
        self.create_subscription(
            JointState, '/rm0/joint_states', self._on_joints, 10)

        # 20 Hz timer — polls ZMQ for smooth GT when CoppeliaSim is running
        self.create_timer(1 / 20, self._update_gt_from_zmq)

        self.get_logger().info('LivePredictor ready — waiting for camera …')


    def _update_gt_from_zmq(self):
        """20 Hz timer: read the Prismatic_joint directly from CoppeliaSim ZMQ.
        This gives a smooth, continuous GT instead of the binary open/closed
        value from joint_states.
        """
        # Lazy connect
        if self._sim is None:
            try:
                zmq_path = ('/Applications/coppeliaSim.app/Contents/Resources'
                            '/programming/zmqRemoteApi/clients/python/src')
                if zmq_path not in sys.path:
                    sys.path.append(zmq_path)
                from coppeliasim_zmqremoteapi_client import RemoteAPIClient
                client = RemoteAPIClient()
                self._sim = client.getObject('sim')
                gripper = self._sim.getObject('/RoboMaster/gripper_link_respondable')
                self._joint_handle = self._sim.getObject(
                    './Prismatic_joint', {'proxy': gripper})
                self.get_logger().info('Connected to CoppeliaSim ZMQ — smooth GT enabled')
            except Exception:
                return   # CoppeliaSim not available; fall back to joint_states

        if self._sim is not None and self._joint_handle is not None:
            try:
                pos = self._sim.getJointPosition(self._joint_handle)
                gt  = joint_to_norm(pos)
                with self._lock:
                    self._gt = gt
            except Exception:
                self._sim = None
                self._joint_handle = None

    def _on_joints(self, msg: JointState):
        """Fallback GT from ROS joint_states (binary open/closed).
        Overridden by ZMQ when CoppeliaSim is reachable.
        """
        if self._sim is not None:
            return   # ZMQ is active - ignore joint_states
        for i, name in enumerate(msg.name):
            if 'gripper_m_joint' in name:
                with self._lock:
                    self._gt = joint_to_norm(float(msg.position[i]))
                return

    def _on_image(self, msg: Image):
        try:
            bgr = self._bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().error(f'cv_bridge: {e}')
            return

        # Run inference
        tensor = preprocess(bgr).to(self._device)
        with torch.no_grad():
            pred = float(self._model(tensor).item())
        pred = max(0.0, min(1.0, pred))

        with self._lock:
            self._frame = bgr.copy()
            self._pred  = pred
            now = time.monotonic()
            self._fps_times.append(now)
            self._fps_times = [t for t in self._fps_times if now - t < 2.0]
            self._history.append((pred, self._gt))

    # Display 
    def get_display_frame(self):
        """Return an annotated BGR image for OpenCV display, or None."""
        with self._lock:
            if self._frame is None:
                return None
            frame   = self._frame.copy()
            pred    = self._pred
            gt      = self._gt
            fps     = len(self._fps_times) / 2.0
            history = list(self._history)

        return _annotate(frame, pred, gt, fps, history)



# Colour palette
_GREEN = (50, 200, 50)
_BLUE = (220, 120, 30)
_RED = (40, 40, 220)
_WHITE = (255, 255, 255)
_BLACK = (0, 0, 0)
_GRAY = (60, 60, 60)
_PANEL = (25, 25, 25)

_FONT = cv2.FONT_HERSHEY_SIMPLEX

# Rolling chart dimensions (rendered inside the side panel)
_CHART_H = 90 # pixels tall
_CHART_M = 6 # margin


def _draw_chart(canvas, x, y, w, h, history):
    """Draw a rolling aperture_norm time-series (CNN=green, GT=blue)."""
    # Background
    cv2.rectangle(canvas, (x, y), (x + w, y + h), (15, 15, 15), -1)
    cv2.rectangle(canvas, (x, y), (x + w, y + h), _GRAY, 1)
    # Grid lines at 0.25, 0.5, 0.75
    for v in [0.25, 0.5, 0.75]:
        gy = y + h - int(v * h)
        cv2.line(canvas, (x, gy), (x + w, gy), (45, 45, 45), 1)
    # Labels
    cv2.putText(canvas, '1.0', (x - 22, y + 7), _FONT, 0.28, _GRAY, 1)
    cv2.putText(canvas, '0.5', (x - 22, y + h // 2 + 4), _FONT, 0.28, _GRAY, 1)
    cv2.putText(canvas, '0', (x - 10, y + h - 1), _FONT, 0.28, _GRAY, 1)
    if len(history) < 2:
        return
    n = len(history)
    for col_idx, colour in enumerate([_GREEN, _BLUE]):
        pts = []
        for i, pair in enumerate(history):
            val = pair[col_idx]
            px = x + int(i / (n - 1) * (w - 1)) if n > 1 else x
            py = y + h - 1 - int(max(0.0, min(1.0, val)) * (h - 1))
            pts.append((px, py))
        for i in range(1, len(pts)):
            cv2.line(canvas, pts[i - 1], pts[i], colour, 1, cv2.LINE_AA)
def _bar(img, x, y, w, h, value, colour, label, value_str):
    """Draw a labelled horizontal progress bar."""
    # Background
    cv2.rectangle(img, (x, y), (x + w, y + h), _GRAY, -1)
    # Fill
    filled = int(w * max(0.0, min(1.0, value)))
    if filled > 0:
        cv2.rectangle(img, (x, y), (x + filled, y + h), colour, -1)
    # Border
    cv2.rectangle(img, (x, y), (x + w, y + h), _WHITE, 1)
    # Label left
    cv2.putText(img, label, (x - 2, y + h - 4), _FONT, 0.45, _WHITE, 1, cv2.LINE_AA)
    # Value right
    cv2.putText(img, value_str, (x + w + 6, y + h - 4), _FONT, 0.45, colour, 1, cv2.LINE_AA)


def _annotate(frame: np.ndarray, pred: float, gt: float,
              fps: float, history: list) -> np.ndarray:
    h, w = frame.shape[:2]
    error = abs(pred - gt)

    # Side panel
    panel_w = 280
    chart_total_h = _CHART_H + _CHART_M * 2 + 14  # chart + margin + label
    canvas  = np.zeros((h + chart_total_h, w + panel_w, 3), dtype=np.uint8)
    canvas[:h, :w] = frame
    canvas[:, w:] = _PANEL

    px = w + 12
    bar_w = panel_w - 56

    # Title
    cv2.putText(canvas, 'Gripper Aperture', (px, 30),
                _FONT, 0.55, _WHITE, 1, cv2.LINE_AA)
    cv2.putText(canvas, 'Live Predictor', (px, 52),
                _FONT, 0.45, (160, 160, 160), 1, cv2.LINE_AA)

    # Divider
    cv2.line(canvas, (px, 62), (w + panel_w - 12, 62), _GRAY, 1)

    # Bars 
    _bar(canvas, px, 80, bar_w, 22, pred, _GREEN, 'CNN', f'{pred:.3f}')
    _bar(canvas, px, 120, bar_w, 22, gt, _BLUE, 'GT', f'{gt:.3f}')

    # Numeric readout
    cv2.line(canvas, (px, 158), (w + panel_w - 12, 158), _GRAY, 1)

    err_colour = _GREEN if error < 0.05 else (_WHITE if error < 0.10 else _RED)
    for txt, val, col, yy in [
        ('Predicted', pred, _GREEN, 185),
        ('Ground truth', gt, _BLUE, 210),
        ('|Error|', error, err_colour, 235),
    ]:
        cv2.putText(canvas, txt, (px, yy), _FONT, 0.42, (160, 160, 160), 1, cv2.LINE_AA)
        cv2.putText(canvas, f'{val:.4f}', (px + 110, yy), _FONT, 0.48, col, 1, cv2.LINE_AA)

    # Aperture in mm
    cv2.line(canvas, (px, 255), (w + panel_w - 12, 255), _GRAY, 1)
    pred_mm = pred * APERTURE_MAX_MM
    gt_mm = gt * APERTURE_MAX_MM
    cv2.putText(canvas, f'CNN {pred_mm:.1f} mm', (px, 278), _FONT, 0.44, _GREEN, 1, cv2.LINE_AA)
    cv2.putText(canvas, f'GT {gt_mm:.1f} mm', (px, 300), _FONT, 0.44, _BLUE, 1, cv2.LINE_AA)

    # State label 
    if error < 0.05:
        state, scol = 'GOOD', _GREEN
    elif error < 0.10:
        state, scol = 'OK', _WHITE
    else:
        state, scol = 'HIGH ERROR', _RED
    cv2.line(canvas, (px, 318), (w + panel_w - 12, 318), _GRAY, 1)
    cv2.putText(canvas, state, (px, 342), _FONT, 0.55, scol, 1, cv2.LINE_AA)

    # FPS (Top Right)
    cv2.putText(canvas, f'{fps:.1f} fps', (px + 180, 30), _FONT, 0.40,
                (160, 160, 160), 1, cv2.LINE_AA)

    # Rolling time-series chart
    chart_title_y = h + 14
    chart_y = h + 24
    chart_w = w + panel_w - _CHART_M * 2
    cv2.putText(canvas, 'Aperture over time  (green=CNN  blue=GT)',
                (_CHART_M, chart_title_y), _FONT, 0.4, (160, 160, 160), 1, cv2.LINE_AA)
    _draw_chart(canvas, _CHART_M + 24, chart_y, chart_w - 28, _CHART_H, history)

    # On frame overlay (tiny text)
    for i, (txt, col) in enumerate([
        (f'CNN: {pred:.3f}', _GREEN),
        (f'GT:  {gt:.3f}', _BLUE),
    ]):
        cv2.putText(canvas, txt, (8, 22 + i * 22), _FONT, 0.55, _BLACK, 3, cv2.LINE_AA)
        cv2.putText(canvas, txt, (8, 22 + i * 22), _FONT, 0.55, col, 1, cv2.LINE_AA)

    return canvas


# Entry point
def main():
    parser = argparse.ArgumentParser(description='Live gripper aperture predictor')
    parser.add_argument('--model', required=True,
                        help='Absolute or relative path to the .pth state-dict file')
    parser.add_argument('--cpu', action='store_true',
                        help='Force CPU inference (default: use GPU/MPS if available)')
    args, ros_args = parser.parse_known_args()

    # Device
    if args.cpu:
        device = torch.device('cpu')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')   # Apple Silicon
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')
    print(f'Using device: {device}')

    # Load model
    model_path = Path(args.model)
    if not model_path.exists():
        sys.exit(f'[ERROR] Model file not found: {model_path}')

    model = ImprovedRegressionCNN()
    state_dict = torch.load(model_path, map_location='cpu')
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    print(f'Model loaded from: {model_path}')


    rclpy.init(args=sys.argv)
    node = LivePredictorNode(model, device)
    node.get_logger().info(f'Subscribing to /rm0/camera/image_color')
    node.get_logger().info(f'Subscribing to /rm0/joint_states')

    # Spin in a background thread so OpenCV imshow() runs on the main thread
    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    print('OpenCV window opening — press Q or Esc to quit.')
    cv2.namedWindow('Gripper Aperture — Live', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Gripper Aperture — Live', 920, 480)

    try:
        while rclpy.ok():
            annotated = node.get_display_frame()

            if annotated is not None:
                cv2.imshow('Gripper Aperture — Live', annotated)
            else:
                # Waiting for first frame — show placeholder
                placeholder = np.zeros((240, 640, 3), dtype=np.uint8)
                cv2.putText(placeholder, 'Waiting for camera feed …',
                            (60, 120), _FONT, 0.8, _WHITE, 1, cv2.LINE_AA)
                cv2.putText(placeholder, '(/rm0/camera/image_color)',
                            (100, 155), _FONT, 0.5, (120, 120, 120), 1, cv2.LINE_AA)
                cv2.imshow('Gripper Aperture — Live', placeholder)

            key = cv2.waitKey(30) & 0xFF
            if key in (ord('q'), ord('Q'), 27):   # Q or Esc
                break

    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()
        print('Done.')


if __name__ == '__main__':
    main()
