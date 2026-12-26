"""COBOT7 stereo demo: the arm sweeps over the bench while the wrist stereo camera
computes depth with OpenCV SGBM. The result is compared with MuJoCo's depth buffer.

    python3 stereo_demo.py            # live OpenCV window (left | right | stereo depth | true depth)
    python3 stereo_demo.py --save DIR # no window; writes PNGs and prints the error figures
"""
import argparse, pathlib
import numpy as np
import mujoco
import cv2
from stereo import StereoCamera

ap = argparse.ArgumentParser()
ap.add_argument("--save", metavar="DIR", help="write frames to DIR instead of showing a window")
args = ap.parse_args()

model = mujoco.MjModel.from_xml_path(str(pathlib.Path(__file__).with_name("cobot7.xml")))
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
mujoco.mj_forward(model, data)
cam = StereoCamera(model)
zmin, zmax = cam.depth_range
print(f"f = {cam.f:.1f} px, baseline = {cam.baseline*1000:.0f} mm, usable depth {zmin:.2f} m .. {zmax:.1f} m")

home = model.key("home").ctrl[:7].copy()
# Sweep the base yaw and the wrist pitch so the camera pans across the bench.
waypoints = [home + d for d in (np.zeros(7),
                                np.array([0.35, 0, 0, 0, 0, 0.2, 0]),
                                np.array([-0.35, 0.1, 0, -0.2, 0, 0.3, 0]),
                                np.zeros(7))]


def colorize(depth, lo=0.2, hi=0.8):
    d = np.nan_to_num((depth - lo) / (hi - lo), nan=1.0).clip(0, 1)
    img = cv2.applyColorMap((255 * (1 - d)).astype(np.uint8), cv2.COLORMAP_TURBO)
    img[~np.isfinite(depth)] = 0
    return img


out = pathlib.Path(args.save) if args.save else None
if out:
    out.mkdir(parents=True, exist_ok=True)
frame, steps_per_frame, seg_steps = 0, 50, 1500  # 10 Hz camera, 3 s per waypoint segment
for k in range(len(waypoints) - 1):
    for i in range(seg_steps):
        a = 0.5 - 0.5 * np.cos(np.pi * i / seg_steps)  # smooth blend between waypoints
        data.ctrl[:7] = (1 - a) * waypoints[k] + a * waypoints[k + 1]
        mujoco.mj_step(model, data)
        if i % steps_per_frame:
            continue
        left, right = cam.render_pair(data)
        z_st = cam.depth_from_stereo(left, right)
        z_gt = cam.render_true_depth(data)
        ok = np.isfinite(z_st)
        err = np.abs(z_st[ok] - z_gt[ok])
        line = (f"frame {frame:3d}: valid {ok.mean()*100:4.1f}%  "
                f"median |err| {np.median(err)*1000:5.1f} mm  90th pct {np.percentile(err, 90)*1000:5.1f} mm")
        tile = np.hstack([cv2.cvtColor(left, cv2.COLOR_RGB2BGR), cv2.cvtColor(right, cv2.COLOR_RGB2BGR),
                          colorize(z_st), colorize(z_gt)])
        tile = cv2.resize(tile, None, fx=0.5, fy=0.5)
        if out:
            print(line)
            cv2.imwrite(str(out / f"stereo_{frame:03d}.png"), tile)
        else:
            cv2.putText(tile, line, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.imshow("cobot7 stereo: left | right | stereo depth | true depth", tile)
            if cv2.waitKey(1) == 27:  # Esc quits
                raise SystemExit
        frame += 1

if out:
    pts = cam.point_cloud(data, z_st)
    np.save(out / "cloud_last.npy", pts)
    print(f"saved {frame} frames and a {len(pts)}-point world-frame cloud to {out}")
else:
    cv2.waitKey(0)
