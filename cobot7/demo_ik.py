"""COBOT7 demo: the TCP tracks the green mocap target (ctrl+right-drag it in the viewer).
Press G in the viewer to open or close the gripper.
Damped-least-squares IK on the 7 arm joints; the redundant DOF is spent in the null space
pulling toward the home posture."""
import pathlib, time
import numpy as np
import mujoco, mujoco.viewer

model = mujoco.MjModel.from_xml_path(str(pathlib.Path(__file__).with_name("cobot7.xml")))
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
mujoco.mj_forward(model, data)

NA = 7  # arm joints are the first 7 dofs (fingers and free bodies follow)
tcp = model.site("tcp").id
tgt = model.body("target").mocapid[0]
q_home = model.key("home").qpos[:NA].copy()
lo, hi = model.jnt_range[:NA].T
jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
q_cmd = q_home.copy()
ik = mujoco.MjData(model)  # scratch data for IK so the physics state isn't touched
data.mocap_pos[tgt] = data.site_xpos[tcp]   # start the target at the TCP
data.mocap_quat[tgt] = [0, 0, 1, 0]         # tool pointing down

grip = {"closed": False}
def on_key(key):
    if key == ord("G"):
        grip["closed"] = not grip["closed"]

with mujoco.viewer.launch_passive(model, data, key_callback=on_key) as v:
    while v.is_running():
        t0 = time.time()
        for _ in range(3):
            ik.qpos[:NA] = q_cmd; mujoco.mj_kinematics(model, ik); mujoco.mj_comPos(model, ik)
            mujoco.mj_jacSite(model, ik, jacp, jacr, tcp)
            J = np.vstack([jacp, jacr])[:, :NA]
            ep = data.mocap_pos[tgt] - ik.site_xpos[tcp]
            cur = np.zeros(4); mujoco.mju_mat2Quat(cur, ik.site_xmat[tcp])
            neg = np.zeros(4); mujoco.mju_negQuat(neg, cur)
            dq_ = np.zeros(4); mujoco.mju_mulQuat(dq_, data.mocap_quat[tgt], neg)
            er = np.zeros(3); mujoco.mju_quat2Vel(er, dq_, 1.0)
            e = np.hstack([ep, 0.5 * er])
            Jp = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), np.eye(6))
            null = (np.eye(NA) - Jp @ J) @ (0.1 * (q_home - q_cmd))
            q_cmd = np.clip(q_cmd + Jp @ e + null, lo, hi)
        data.ctrl[:NA] = q_cmd
        data.ctrl[model.actuator("gripper").id] = 0.04 if grip["closed"] else 0.0
        mujoco.mj_step(model, data)
        v.sync()
        time.sleep(max(0, model.opt.timestep - (time.time() - t0)))
