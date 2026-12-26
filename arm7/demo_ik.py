"""ARM7 demo: the end effector tracks the green mocap target (ctrl+right-drag it in the viewer).
Uses damped-least-squares IK; the 7th DOF is spent in the null space pulling toward the home posture."""
import pathlib, time
import numpy as np
import mujoco, mujoco.viewer

model = mujoco.MjModel.from_xml_path(str(pathlib.Path(__file__).with_name("arm7.xml")))
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
mujoco.mj_forward(model, data)

ee = model.site("ee").id
tgt = model.body("target").mocapid[0]
q_home = model.key("home").qpos.copy()
lo, hi = model.jnt_range.T
jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
q_cmd = data.qpos.copy()
ik = mujoco.MjData(model)  # scratch data for IK so physics state isn't touched
data.mocap_pos[tgt] = data.site_xpos[ee]          # start target at the hand
data.mocap_quat[tgt] = [0, 1, 0, 0]               # tool pointing down

with mujoco.viewer.launch_passive(model, data) as v:
    while v.is_running():
        t0 = time.time()
        # IK on a scratch copy of the commanded posture
        for _ in range(3):
            ik.qpos[:] = q_cmd; mujoco.mj_kinematics(model, ik); mujoco.mj_comPos(model, ik)
            mujoco.mj_jacSite(model, ik, jacp, jacr, ee)
            J = np.vstack([jacp, jacr])
            ep = data.mocap_pos[tgt] - ik.site_xpos[ee]
            cur = np.zeros(4); mujoco.mju_mat2Quat(cur, ik.site_xmat[ee])
            neg = np.zeros(4); mujoco.mju_negQuat(neg, cur)
            dq_ = np.zeros(4); mujoco.mju_mulQuat(dq_, data.mocap_quat[tgt], neg)
            er = np.zeros(3); mujoco.mju_quat2Vel(er, dq_, 1.0)
            e = np.hstack([ep, 0.5 * er])
            Jp = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), np.eye(6))
            null = (np.eye(7) - Jp @ J) @ (0.1 * (q_home - q_cmd))
            q_cmd = np.clip(q_cmd + Jp @ e + null, lo, hi)
        data.ctrl[:] = q_cmd
        mujoco.mj_step(model, data)
        v.sync()
        time.sleep(max(0, model.opt.timestep - (time.time() - t0)))
