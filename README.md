# Gripper Aperture Estimator

Estimate the RoboMaster EP gripper opening distance from a **single RGB frame**, without using the encoder.
A regression CNN is trained on frames captured in CoppeliaSim simulation.

---

## Project Structure

```
src/gripper_aperture_estimator/
├── gripper_aperture_estimator/
│   ├── data_collector.py    # ROS 2 node — captures images + joint labels at 10 Hz
│   ├── sweep_gripper.py     # ROS 2 node — drives gripper open/close (robot stays still)
│   ├── sweep_and_roam.py    # ROS 2 node — gripper sweep + autonomous TOF wall-avoidance
│   └── live_predictor.py    # ROS 2 node — live CNN inference with GT overlay window
├── scripts/
│   └── bg_replace.py        # Offline script — replaces image backgrounds for augmentation
├── aperture_cnn_sim.ipynb   # CNN training notebook (ImprovedRegressionCNN, PyTorch)
├── aperture_cnn_sim.pth     # Trained CNN weights (state dict saved from notebook)
└── data/
    └── sim/
        ├── images/          # sim_00000.jpg … sim_NNNNN.jpg
        └── labels.csv       # image_filename, aperture_m, aperture_norm
```

---

## Dependencies

| Tool | Version | Purpose |
|------|---------|---------|
| CoppeliaSim | 4.10.0 | Physics simulation |
| ROS 2 | Humble | Robot middleware |
| pixi | any | Environment & task runner — manages ALL Python deps |
| Python | 3.10 | All scripts |
| PyTorch | ≥ 2.0 | CNN training & inference (installed via pixi) |

All Python dependencies — including PyTorch and cv_bridge — are managed by **pixi**. No manual `pip install` needed.

---

## Aperture Convention

| Quantity | Range | Meaning |
|----------|-------|---------|
| `aperture_m` | `[-0.0229, +0.00098]` m | Raw `Prismatic_joint` position in CoppeliaSim URDF |
| `aperture_norm` | `[0.0, 1.0]` | Normalised: 0 = fully closed, 1 = fully open |
| aperture_mm | `[0, 87]` mm | Physical fingertip gap: `norm × 87 mm` |

> **Important**: `aperture_m × 1000` does **not** give the physical gap — it gives the raw joint
> position (~24 mm range). The physical fingertip gap is `aperture_norm × 87 mm`, where 87 mm is
> the hardware-specified max aperture of the RoboMaster EP gripper.

---

## Setup

```bash
cd robotics-lab-usi-robomaster

# Install all deps (including PyTorch) into the pixi environment
pixi install

# Build all ROS 2 packages
pixi run colcon build

# Source the workspace — run this in EVERY terminal before ros2 commands
source install/setup.bash
```

---

## Step 1 — Start CoppeliaSim

```bash
pixi run coppelia
```

Launches CoppeliaSim 4.10.0 with the `simRobomaster` plugin. **Keep this terminal open.**

---

## Step 2 — Connect ROS 2 to the Simulated Robot

In a **second terminal**:

```bash
pixi run bash -c "source install/setup.bash && ros2 launch robomaster_example ep_tof.launch"
```

Expected output:

```
[robomaster_driver-1] [INFO] … Found a robot
[robomaster_driver-1] [INFO] … Connected
[robomaster_driver-1] [INFO] … Enabled modules: Arm, Battery, Camera, …, Gripper, …
```

Key topics published:

| Topic | Type | Description |
|-------|------|-------------|
| `/rm0/camera/image_color` | `sensor_msgs/Image` | RGB camera stream |
| `/rm0/joint_states` | `sensor_msgs/JointState` | All joints including `gripper_m_joint` |
| `/rm0/range_0…3` | `sensor_msgs/Range` | Four TOF distance sensors (front-left, front-right, rear-left, rear-right) |
| `/rm0/cmd_vel` | `geometry_msgs/Twist` | Velocity command input |

---

## Step 3 — Start the Data Collector

In a **third terminal**:

```bash
source install/setup.bash
ros2 run gripper_aperture_estimator data_collector
```

- Subscribes to `/rm0/camera/image_color` at **10 Hz**
- Reads `gripper_m_joint` from `/rm0/joint_states` (coarse, binary open/closed)
- Lazily connects to **CoppeliaSim ZMQ API** for smooth continuous GT during motion
- Saves frames to `data/sim/images/sim_XXXXX.jpg`
- Appends to `data/sim/labels.csv` with `aperture_m` and `aperture_norm`

Expected log:

```
[data_collector] Lazy-connected to CoppeliaSim ZMQ API for continuous gripper joint tracking!
[data_collector] [00000] sim_00000.jpg  aperture=87.0 mm  norm=1.000
[data_collector] [00001] sim_00001.jpg  aperture=43.5 mm  norm=0.500
```

---

## Step 4 — Collect Data (choose one mode)

Run one of the following in a **fourth terminal**:

### Mode A — Static Robot (gripper sweep only)

```bash
source install/setup.bash
ros2 run gripper_aperture_estimator sweep_gripper
```

Robot stays still. Gripper opens and closes repeatedly.

```bash
# Custom cycles
ros2 run gripper_aperture_estimator sweep_gripper --ros-args -p n_cycles:=50
```

### Mode B — Roaming Robot (sweep + autonomous navigation)

```bash
pixi run bash -c "source install/setup.bash && ros2 run gripper_aperture_estimator sweep_and_roam"
```

Robot drives autonomously around the environment using TOF sensors for wall avoidance, while simultaneously cycling the gripper. Produces **much more background variety** in the dataset.

Navigation state machine (ported from `robomaster-tof-solution/explore_controller.py`):
- **FORWARD** — drive straight at 0.2 m/s
- **BACKUP** — reverse when front TOF < 0.3 m
- **ROTATING** — spin a random direction until front TOF > 0.5 m

```bash
# Custom parameters
ros2 run gripper_aperture_estimator sweep_and_roam \
    --ros-args -p n_cycles:=200 -p arm_x:=0.15 -p arm_z:=0.05
```

| Parameter | Default | Description |
|-----------|---------|-------------|
| `n_cycles` | 200 | Total gripper open/close cycles |
| `arm_x` | 0.15 m | Arm X position (keeps gripper in camera frame) |
| `arm_z` | 0.05 m | Arm Z position |

---

## Step 5 — Verify the Dataset

```bash
# Count images
ls src/gripper_aperture_estimator/data/sim/images/ | wc -l

# Inspect labels
head -5 src/gripper_aperture_estimator/data/sim/labels.csv
tail -5 src/gripper_aperture_estimator/data/sim/labels.csv
```

---

## Step 6 — Train the CNN

Open **`aperture_cnn_sim.ipynb`** in Jupyter and run all cells.

The notebook trains `ImprovedRegressionCNN`:
- Input: 128 × 128 RGB image, pixel values normalised to `[0, 1]`
- Output: `aperture_norm` ∈ `[0, 1]`
- Architecture: 3 × (Conv → ReLU → MaxPool) → Flatten → FC(128) → FC(1)
- Saves weights to `aperture_cnn_sim.pth` via `torch.save(model.state_dict(), ...)`

---

## Step 7 — Live Predictor (CNN vs Ground Truth)

With CoppeliaSim + `ep_tof.launch` already running, open a **new terminal**:

```bash
source install/setup.bash
ros2 run gripper_aperture_estimator live_predictor -- \
    --model /full/path/to/gripper_aperture_estimator/aperture_cnn_sim.pth
```

> The `--` separates `ros2 run` arguments from the script's own `--model` flag.
> Always use the **full absolute path** to the `.pth` file.

An OpenCV window opens showing the live camera feed with a side panel:

| Element | Colour | Description |
|---------|--------|-------------|
| CNN bar | 🟢 Green | Predicted `aperture_norm` |
| GT bar | 🔵 Blue | Ground-truth `aperture_norm` (from ZMQ — smooth & continuous) |
| mm values | — | `norm × 87 mm` (physical fingertip gap) |
| Status | Green / White / Red | GOOD < 5%, OK < 10%, HIGH ERROR ≥ 10% |

GT is read via **CoppeliaSim ZMQ API** for smooth values during motion (same as `data_collector`).
Falls back to `/rm0/joint_states` (binary open/closed) if CoppeliaSim is unreachable.

Press **Q** or **Esc** to quit.

[Video](https://github.com/Sid-WC121/gripper_aperture_estimator/blob/main/live_predictor.mov)

---

## Background Replacement (Optional Augmentation)

Replace the background behind the gripper with arbitrary images to simulate real environments:

```bash
pixi run python3 src/gripper_aperture_estimator/scripts/bg_replace.py \
    --sim-dir src/gripper_aperture_estimator/data/sim \
    --video /path/to/your/real_robot_video.mp4 \
    --output src/gripper_aperture_estimator/data/augmented
```

Does **not** require a running robot — works on already-collected images offline.

---

## Label Format

| Column | Type | Range | Description |
|--------|------|-------|-------------|
| `image_filename` | str | — | e.g. `sim_00042.jpg` |
| `aperture_m` | float | `[-0.023, +0.001]` | Raw `Prismatic_joint` position (metres) |
| `aperture_norm` | float | `[0.0, 1.0]` | 0 = fully closed, 1 = fully open |

Use `aperture_norm` as the CNN target. To display mm: `aperture_norm × 87`.

---

## Architecture Overview

```
CoppeliaSim ──── simRobomaster plugin ──── ep_tof.launch (robomaster_ros driver)
     │                                              │
     │  ZMQ API                                     │  /rm0/camera/image_color
     │  (Prismatic_joint, continuous)               │  /rm0/joint_states
     │                                              │  /rm0/range_0…3
     │                                              │  /rm0/cmd_vel
     │
     ├── data_collector.py  ◄──── saves frames + labels (ZMQ for smooth GT)
     │
     ├── sweep_gripper.py   ──── open/close gripper, robot stays still
     │
     ├── sweep_and_roam.py
     │     ├── GripperSweepNode  ──── open/close gripper (background thread)
     │     └── ExploreNode       ──── TOF wall-avoidance navigation (20 Hz timer)
     │
     └── live_predictor.py  ──── CNN inference + GT overlay (ZMQ + OpenCV window)
```

---

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| `Found a robot` never appears | Make sure `pixi run coppelia` is running first |
| `Waiting for camera feed…` | Run via `ros2 run`, not `pixi run python3` — DDS discovery requires the sourced ROS 2 env |
| GT bar is binary (0 or 1 only) | ZMQ connection failed — check CoppeliaSim is running and ZMQ port 23000 is free |
| `aperture_m` stuck at 0.0 | Check `gripper_m_joint` appears in the joint names log |
| Camera topic missing | `Camera` must be listed in `Enabled modules` in the driver log |
| Robot stops too far from walls | Expected — MIN_FREE_SPACE is 0.5 m (safety margin from `explore_controller.py`) |
| `ModuleNotFoundError: torch` | Run `pixi install` first — PyTorch is installed via pixi pypi-dependencies |
