"""Convert task2 motion.npz (qpos-only) into the tracker npz format.

task2 的 motion.npz 只含 qpos（root pos + quat wxyz + 23 关节，60Hz），而 tracker
的 MotionCommand 需要全身各 link 的世界系位姿与速度。本脚本用 G1-23 的 MJCF 做
MuJoCo FK，逐帧重建全身状态，并把帧率重采样到环境控制频率（默认 50Hz，满足
fps * step_dt == 1 的强校验）。源目录按 <动作组>/<片段编号>/ 组织，
例如 climb_58/0000/motion.npz。输出在动作组目录下成对平铺，
例如 climb_58/climb_58_0000.npz 和 climb_58/climb_58_0000_terrain.json。

用法：
    python scripts/convert_task2_motion.py \
        --mjcf /path/to/g1_23dof.xml \
        --data-dir /path/to/raw/task2 \
        --output-dir src/z_parkour/assets/parkour_data/task2 \
        --control-hz 50
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import mujoco
import numpy as np


def quat_wxyz_to_xyzw(q: np.ndarray) -> np.ndarray:
    return np.concatenate((q[..., 1:4], q[..., 0:1]), axis=-1)


def slerp_free_linear_interp(quats_wxyz: np.ndarray, t_old: np.ndarray, t_new: np.ndarray) -> np.ndarray:
    """线性插值四元数后归一化。60Hz 帧间转角很小，线性插值足够。"""
    out = np.empty((t_new.size, 4), dtype=np.float64)
    for c in range(4):
        out[:, c] = np.interp(t_new, t_old, quats_wxyz[:, c])
    out /= np.linalg.norm(out, axis=-1, keepdims=True)
    # 保证相邻帧符号连续，避免差分跳变
    signs = np.sign((out[:-1] * out[1:]).sum(axis=-1))
    signs[signs == 0] = 1.0
    for i in range(1, out.shape[0]):
        if signs[i - 1] < 0:
            out[i] = -out[i]
            signs[i:] = -signs[i:]
    return out


def quat_log_delta(q1_xyzw: np.ndarray, q2_xyzw: np.ndarray) -> np.ndarray:
    """Return axis-angle rotation from q1 to q2 (xyzw convention)."""
    # 相对旋转 r = q2 ⊗ conj(q1)（Hamilton 约定，xyzw）
    w1v = q1_xyzw[3] * q2_xyzw[:3] - q2_xyzw[3] * q1_xyzw[:3]
    cross = np.cross(q1_xyzw[:3], q2_xyzw[:3])
    r = np.concatenate((w1v + cross, [q2_xyzw @ q1_xyzw]))
    if r[3] < 0:
        r = -r
    angle = 2.0 * np.arctan2(np.linalg.norm(r[:3]), r[3])
    if angle < 1e-12:
        return np.zeros(3)
    axis = r[:3] / max(np.linalg.norm(r[:3]), 1e-12)
    return axis * angle


def forward_kinematics(model: mujoco.MjModel, root_pos: np.ndarray, root_quat_wxyz: np.ndarray, dof_pos: np.ndarray):
    """逐帧设置 qpos 并 mj_forward，返回 (T, B, 3) 位姿与 (T, B, 4) xyzw 四元数。"""
    num_bodies = model.nbody - 1  # 除 world 外全部 link
    body_pos = np.empty((root_pos.shape[0], num_bodies, 3), dtype=np.float32)
    body_quat = np.empty((root_pos.shape[0], num_bodies, 4), dtype=np.float32)
    data = mujoco.MjData(model)
    for i in range(root_pos.shape[0]):
        data.qpos[0:3] = root_pos[i]
        data.qpos[3:7] = root_quat_wxyz[i]
        data.qpos[7:] = dof_pos[i]
        mujoco.mj_forward(model, data)
        # body 0 是 world，跳过
        body_pos[i] = data.xpos[1:]
        body_quat[i] = data.xquat[1:]
    return body_pos, body_quat


def resample_motion(
    fps_in: float,
    fps_out: float,
    qpos: np.ndarray,
    contacts: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """时间轴线性重采样 qpos（前 7 维按位姿处理，其余按关节插值）。"""
    t_old = np.arange(qpos.shape[0]) / fps_in
    duration = qpos.shape[0] / fps_in
    t_new = np.arange(int(np.floor(duration * fps_out))) / fps_out

    root_pos = np.stack([np.interp(t_new, t_old, qpos[:, c]) for c in range(3)], axis=-1)
    root_quat = slerp_free_linear_interp(qpos[:, 3:7], t_old, t_new)
    dof = np.stack([np.interp(t_new, t_old, qpos[:, c]) for c in range(7, qpos.shape[1])], axis=-1)
    resampled = np.concatenate((root_pos, root_quat, dof), axis=-1)

    contacts_out = None
    if contacts is not None:
        idx = np.clip(np.round(t_new * fps_in).astype(int), 0, contacts.shape[0] - 1)
        contacts_out = contacts[idx]
    return resampled.astype(np.float32), contacts_out


def convert_clip(motion_path: Path, model: mujoco.MjModel, control_hz: float, out_path: Path) -> None:
    raw = np.load(motion_path, allow_pickle=True)
    qpos = np.asarray(raw["qpos"], dtype=np.float64)
    fps_in = float(np.asarray(raw["fps"]).reshape(-1)[0])
    dof_names = [str(n) for n in np.asarray(raw["joint_names"]).tolist()]
    contacts = np.asarray(raw["contact_states"]) if "contact_states" in raw.files else None

    if dof_names != [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
        for j in range(1, model.njnt)
    ]:
        raise ValueError(f"{motion_path}: 关节顺序与 MJCF 不一致，需要重排。")

    qpos_rs, contacts_rs = resample_motion(fps_in, control_hz, qpos, contacts)

    dof_pos = qpos_rs[:, 7:]
    dof_vel = np.gradient(dof_pos, 1.0 / control_hz, axis=0).astype(np.float32)

    body_pos, body_quat_xyzw = forward_kinematics(model, qpos_rs[:, 0:3], qpos_rs[:, 3:7], dof_pos)

    dt = 1.0 / control_hz
    body_lin_vel = np.gradient(body_pos.astype(np.float64), dt, axis=0)
    num_frames = body_quat_xyzw.shape[0]
    body_ang_vel = np.zeros_like(body_lin_vel)
    # 角速度由相邻帧四元数对数差分得到（中心差分）
    deltas = np.zeros_like(body_ang_vel)
    for i in range(num_frames - 1):
        for b in range(body_quat_xyzw.shape[1]):
            deltas[i + 1, b] = quat_log_delta(body_quat_xyzw[i, b], body_quat_xyzw[i + 1, b]) / dt
    body_ang_vel[1:-1] = 0.5 * (deltas[1:-1] + deltas[2:])
    body_ang_vel[0] = deltas[1]
    body_ang_vel[-1] = deltas[-1]

    body_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(1, model.nbody)]
    payload = {
        "fps": np.float64(control_hz),
        "root_link_name": np.array([body_names[0]]),
        "dof_names": np.array(dof_names),
        "body_names": np.array(body_names),
        "dof_positions": dof_pos.astype(np.float32),
        "dof_velocities": dof_vel,
        "body_positions": body_pos,
        "body_rotations": body_quat_xyzw,  # xyzw，Isaac 约定
        "body_linear_velocities": body_lin_vel.astype(np.float32),
        "body_angular_velocities": body_ang_vel.astype(np.float32),
        "source_file": np.asarray(raw["source_file"]),
        "source_range": np.asarray(raw["source_range"]),
        "mirrored": np.asarray(raw["mirrored"]),
        "control_hz": np.float64(control_hz),
    }
    if contacts_rs is not None:
        payload["contact_states"] = contacts_rs
    np.savez(out_path, **payload)
    print(f"{motion_path}: {qpos.shape[0]} frames @ {fps_in:g}Hz -> {qpos_rs.shape[0]} frames @ {control_hz:g}Hz")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mjcf", type=Path, required=True, help="G1-23 的 MJCF 模型路径")
    parser.add_argument("--data-dir", type=Path, default=Path("src/z_parkour/assets/parkour_data/task2"))
    parser.add_argument("--output-dir", type=Path, default=Path("src/z_parkour/assets/parkour_data/task2"))
    parser.add_argument("--control-hz", type=float, default=50.0)
    args = parser.parse_args()

    motion_paths = sorted(args.data_dir.glob("*/*/motion.npz"))
    if not motion_paths:
        parser.error(f"未找到原始动作数据：{args.data_dir}/*/*/motion.npz")
    model = mujoco.MjModel.from_xml_path(str(args.mjcf))
    for motion_path in motion_paths:
        terrain_path = motion_path.with_name("terrain.json")
        json.loads(terrain_path.read_text())
        group_name = motion_path.parent.parent.name
        clip_name = f"{group_name}_{motion_path.parent.name}"
        output_dir = args.output_dir / group_name
        output_dir.mkdir(parents=True, exist_ok=True)
        convert_clip(motion_path, model, args.control_hz, output_dir / f"{clip_name}.npz")
        shutil.copyfile(terrain_path, output_dir / f"{clip_name}_terrain.json")


if __name__ == "__main__":
    main()
