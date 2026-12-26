"""Simulated stereo camera for MuJoCo.

Two MJCF cameras with the same orientation, offset along the camera x axis, form a
rectified stereo pair, so no extra rectification step is needed. This module renders
the pair, runs OpenCV semi-global block matching (SGBM) to get disparity, and turns that
into metric depth and a world-frame point cloud. MuJoCo's own depth buffer is available as
ground truth to check the result against.

    cam = StereoCamera(model, "stereo_left", "stereo_right")
    left, right = cam.render_pair(data)
    depth = cam.depth_from_stereo(left, right)       # metres, NaN where invalid
    pts   = cam.point_cloud(data, depth)             # (N, 3) in world frame
"""
import numpy as np
import mujoco
import cv2


class StereoCamera:
    def __init__(self, model, left="stereo_left", right="stereo_right",
                 width=640, height=480, num_disparities=192, block_size=5):
        self.model = model
        self.left_id = model.camera(left).id
        self.right_id = model.camera(right).id
        self.w, self.h = width, height
        self.renderer = mujoco.Renderer(model, height, width)
        # Hide geom group 2 (UI helpers such as the mocap target) from the cameras.
        self.scene_option = mujoco.MjvOption()
        self.scene_option.geomgroup[2] = 0

        # Pinhole intrinsics. MuJoCo pixels are square and fovy is the vertical field of view.
        fovy = np.deg2rad(model.cam_fovy[self.left_id])
        self.f = 0.5 * height / np.tan(0.5 * fovy)
        self.cx, self.cy = 0.5 * width, 0.5 * height
        self.K = np.array([[self.f, 0, self.cx], [0, self.f, self.cy], [0, 0, 1]])
        # Baseline = separation of the two camera centres (both are in the same body).
        self.baseline = float(np.linalg.norm(model.cam_pos[self.right_id] - model.cam_pos[self.left_id]))

        self.matcher = cv2.StereoSGBM_create(
            minDisparity=0, numDisparities=num_disparities, blockSize=block_size,
            P1=8 * 3 * block_size ** 2, P2=32 * 3 * block_size ** 2,
            disp12MaxDiff=1, uniquenessRatio=10, speckleWindowSize=100, speckleRange=2,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)

    @property
    def depth_range(self):
        """(min, max) depth in metres that the disparity search can resolve."""
        nd = self.matcher.getNumDisparities()
        return self.f * self.baseline / nd, self.f * self.baseline / 1.0

    def render_pair(self, data):
        """Render the left and right RGB images (uint8, H x W x 3)."""
        out = []
        for cid in (self.left_id, self.right_id):
            self.renderer.update_scene(data, camera=cid, scene_option=self.scene_option)
            out.append(self.renderer.render().copy())
        return out

    def render_true_depth(self, data, cam="left"):
        """MuJoCo's depth buffer (metres along the optical axis), for ground truth."""
        self.renderer.enable_depth_rendering()
        self.renderer.update_scene(data, camera=self.left_id if cam == "left" else self.right_id,
                                   scene_option=self.scene_option)
        depth = self.renderer.render().copy()
        self.renderer.disable_depth_rendering()
        return depth

    def disparity(self, left, right):
        gl = cv2.cvtColor(left, cv2.COLOR_RGB2GRAY)
        gr = cv2.cvtColor(right, cv2.COLOR_RGB2GRAY)
        disp = self.matcher.compute(gl, gr).astype(np.float32) / 16.0  # SGBM returns fixed point
        disp[disp <= 0] = np.nan
        return disp

    def depth_from_stereo(self, left, right):
        """Depth in metres for the left image: Z = f * B / d."""
        return self.f * self.baseline / self.disparity(left, right)

    def point_cloud(self, data, depth, stride=2):
        """Back-project a left-camera depth image into world-frame points (N x 3)."""
        v, u = np.mgrid[0:self.h:stride, 0:self.w:stride]
        z = depth[::stride, ::stride]
        ok = np.isfinite(z)
        u, v, z = u[ok], v[ok], z[ok]
        # OpenCV camera frame (x right, y down, z forward) -> MuJoCo camera frame
        # (x right, y up, looking along -z).
        x = (u - self.cx) * z / self.f
        y = (v - self.cy) * z / self.f
        p_cam = np.stack([x, -y, -z], axis=1)
        R = data.cam_xmat[self.left_id].reshape(3, 3)
        return p_cam @ R.T + data.cam_xpos[self.left_id]
