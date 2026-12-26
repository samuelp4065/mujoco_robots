# mujoco_robots

Original 7-DOF robot arm models for [MuJoCo](https://mujoco.org), each with Python demos.

| Robot | Description |
|---|---|
| `arm7/` | Anthropomorphic S-R-S arm with an interactive inverse-kinematics demo |
| `cobot7/` | Collaborative arm (~1 m reach, 5 kg payload class) with a gripper, a workbench and a wrist-mounted stereo camera |

## Setup

```bash
pip install mujoco numpy opencv-python
```

## Demos

```bash
python3 arm7/demo_ik.py            # drag the green target (ctrl + right-drag); the arm follows
python3 cobot7/demo_ik.py          # same, and G opens/closes the gripper
python3 cobot7/stereo_demo.py      # left | right | stereo depth | true depth
MUJOCO_GL=egl python3 cobot7/stereo_demo.py --save out   # no window: writes PNGs and a point cloud
```

The IK is damped least squares, with the redundant degree of freedom used to pull the arm
toward its home posture. The stereo demo computes depth with OpenCV SGBM and reports its
error against MuJoCo's depth buffer.
