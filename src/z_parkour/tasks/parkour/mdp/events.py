"""Newton randomizers and expert-frame reset for the Parkour dynamics context.

合并了原先的 ``dynamics.py``：足部摩擦、躯干质心、编码器偏移、相机外参随机化，
以及从专家动作帧复位的 ``ResetFromExpertMotion``。
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
import warp as wp

from isaaclab.envs.mdp import randomize_rigid_body_material
from isaaclab.managers import ManagerTermBase
from isaaclab.utils import math as math_utils
from isaaclab.utils.math import sample_uniform, sample_uniform_from_ranges
from isaaclab_newton.physics import NewtonCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv
    from isaaclab.managers import EventTermCfg, SceneEntityCfg

__all__ = [
    "ResetFromExpertMotion",
    "randomize_camera_mount",
    "randomize_encoder_bias",
    "randomize_foot_friction",
    "randomize_torso_com",
]


class randomize_foot_friction(randomize_rigid_body_material):
    """Use Isaac Lab's material bindings with a shared friction sample per environment."""

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv) -> None:
        friction_range = cfg.params["friction_range"]
        super().__init__(
            cfg.replace(
                params={
                    "asset_cfg": cfg.params["asset_cfg"],
                    "static_friction_range": friction_range,
                    "dynamic_friction_range": friction_range,
                    "restitution_range": (0.0, 0.0),
                    "num_buckets": 64,
                    "make_consistent": True,
                }
            ),
            env,
        )
        env.parkour_foot_friction = torch.zeros((env.num_envs, 1), device=env.device)

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor | slice | None,
        asset_cfg: SceneEntityCfg,
        friction_range: tuple[float, float],
    ) -> None:
        ids = torch.arange(env.num_envs, device=env.device)[slice(None) if env_ids is None else env_ids]
        if ids.numel() == 0:
            return
        if not isinstance(env.sim.cfg.physics, NewtonCfg):
            raise NotImplementedError("Parkour foot friction randomization requires Newton physics.")
        from newton import ModelFlags, ShapeFlags
        from newton.solvers import SolverKamino

        impl = self._impl
        physics = impl._newton_manager
        friction = wp.to_torch(impl._friction_binding)
        model = physics.get_model()
        flags = wp.to_torch(self.asset.root_view.get_attribute("shape_flags", model)[:, 0])
        shapes = impl._shape_indices.to(friction.device)
        shapes = shapes[(flags[0, shapes] & int(ShapeFlags.COLLIDE_SHAPES)) != 0]
        if not shapes.numel():
            raise ValueError("No collision shapes found for the asset's foot links.")
        if isinstance(physics._solver, SolverKamino):
            value = sample_uniform(*friction_range, (1,), friction.device)
            friction[:, shapes] = value
            env.parkour_foot_friction[:] = value
            values = value.expand(ids.numel())
        else:
            values = sample_uniform(*friction_range, (ids.numel(),), friction.device)
            friction[ids[:, None], shapes] = values[:, None]
        physics.add_model_change(ModelFlags.SHAPE_PROPERTIES)
        env.parkour_foot_friction[ids] = values.to(env.device).unsqueeze(-1)


def randomize_torso_com(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | slice | None,
    asset_cfg: SceneEntityCfg,
    com_range: dict[str, tuple[float, float]],
) -> None:
    """Randomize the torso's link-frame CoM and store the realized offset [m]."""
    robot = env.scene[asset_cfg.name]
    body_ids = asset_cfg.body_ids
    if not hasattr(env, "_parkour_nominal_torso_com"):
        env._parkour_nominal_torso_com = robot.data.body_com_pose_b.torch[:, body_ids].clone()
    nominal = env._parkour_nominal_torso_com
    if isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=robot.device)[env_ids]
    rows = slice(None) if env_ids is None else env_ids
    coms = nominal[rows].clone()
    coms[..., :3] += sample_uniform_from_ranges(com_range, ("x", "y", "z"), coms.shape[0], robot.device).unsqueeze(1)
    robot.set_coms_index(coms=coms, body_ids=body_ids, env_ids=env_ids)
    current = robot.data.body_com_pos_b.torch[:, body_ids]
    env.parkour_com_offset = (current - nominal[..., :3]).squeeze(1)


def randomize_encoder_bias(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | slice | None,
    asset_cfg: SceneEntityCfg,
    bias_range: tuple[float, float],
) -> None:
    """Store persistent encoder biases [rad] in articulation joint order."""
    robot = env.scene[asset_cfg.name]
    bias = torch.zeros((env.num_envs, len(robot.joint_names)), device=env.device)
    env_ids = slice(None) if env_ids is None else env_ids
    selected_bias = bias[env_ids]
    bias[env_ids] = sample_uniform(*bias_range, selected_bias.shape, env.device)
    env.encoder_bias = bias


def randomize_camera_mount(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | slice | None,
    asset_cfg: SceneEntityCfg,
    pose_range: dict[str, tuple[float, float]],
) -> None:
    """Sample each ray-cast camera's link-relative installation from its nominal pose."""
    camera = env.scene[asset_cfg.name]
    rows = slice(None) if env_ids is None else env_ids
    # These per-environment extrinsics are consumed directly by the multi-mesh ray caster.
    positions = wp.to_torch(camera._offset_pos_wp)
    orientations = wp.to_torch(camera._offset_quat_wp)
    delta = math_utils.sample_uniform_from_ranges(
        pose_range, ("x", "y", "z", "roll", "pitch", "yaw"), positions[rows].shape[0], camera.device
    )
    offset = camera.cfg.offset
    quat = math_utils.convert_camera_frame_orientation_convention(
        orientations.new_tensor([offset.rot]), origin=offset.convention, target="world"
    )
    angles = torch.stack(math_utils.euler_xyz_from_quat(quat), dim=-1)
    positions[rows] = positions.new_tensor(offset.pos) + delta[:, :3]
    orientations[rows] = math_utils.quat_from_euler_xyz(*(angles + delta[:, 3:]).unbind(-1))


class ResetFromExpertMotion(ManagerTermBase):
    """Preload expert root and joint states in articulation order for vectorized resets."""

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        self._robot = env.scene[cfg.params["asset_cfg"].name]
        motion_file = Path(cfg.params["motion_file"])
        paths = [motion_file] if motion_file.is_file() else sorted(motion_file.rglob("*.npz"))
        excluded = set(cfg.params["exclude_motion_names"])
        paths = [path for path in paths if path.stem not in excluded]
        if not paths:
            raise FileNotFoundError(f"No eligible expert motion NPZ files at {motion_file}")

        root_name = cfg.params["root_name"]
        self._joint_count = len(self._robot.joint_names)
        clips = []
        for path in paths:
            with np.load(path, allow_pickle=False) as motion:
                fps = float(motion["fps"].item())
                if not math.isclose(fps * env.step_dt, 1.0, rel_tol=1.0e-6):
                    raise ValueError(f"{path}: expert FPS {fps:g} does not match control FPS {1 / env.step_dt:g}")
                bodies = motion["body_names"].tolist()
                joints = motion["dof_names"].tolist()
                try:
                    root = bodies.index(root_name)
                    joint_ids = [joints.index(name) for name in self._robot.joint_names]
                except ValueError as exc:
                    raise ValueError(f"{path}: expert body or joint names do not match the robot: {exc}") from exc
                clip = np.concatenate(
                    (
                        motion["body_positions"][:, root],
                        motion["body_rotations"][:, root],
                        motion["body_linear_velocities"][:, root],
                        motion["body_angular_velocities"][:, root],
                        motion["dof_positions"][:, joint_ids],
                        motion["dof_velocities"][:, joint_ids],
                    ),
                    axis=-1,
                )
                if len(clip) < 2 or not np.isfinite(clip).all():
                    raise ValueError(f"{path}: expected at least two finite expert frames")
                clips.append(clip)
        self._frames = torch.as_tensor(np.concatenate(clips), device=env.device, dtype=torch.float32)
        # Remove accumulated travel in the recording while preserving the sampled pelvis height and twist.
        self._frames[:, :2] = 0.0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: torch.Tensor | slice | None,
        asset_cfg: SceneEntityCfg,
        motion_file: str,
        root_name: str,
        exclude_motion_names: tuple[str, ...],
    ) -> None:
        """Write a random expert frame to each selected environment."""
        if env_ids is None or isinstance(env_ids, slice):
            env_ids = torch.arange(env.num_envs, device=env.device)[slice(None) if env_ids is None else env_ids]
        if env_ids.numel() == 0:
            return
        indices = torch.randint(len(self._frames), (env_ids.numel(),), device=env.device)
        frames = self._frames[indices]
        frames[:, :3] += env.scene.env_origins[env_ids]
        pose, twist, joint_pos, joint_vel = frames.split((7, 6, self._joint_count, self._joint_count), dim=-1)
        lower, upper = self._robot.data.soft_joint_pos_limits.torch[env_ids].unbind(dim=-1)
        self._robot.write_root_link_pose_to_sim_index(root_pose=pose.contiguous(), env_ids=env_ids)
        self._robot.write_root_link_velocity_to_sim_index(root_velocity=twist.contiguous(), env_ids=env_ids)
        self._robot.write_joint_position_to_sim_index(position=joint_pos.clamp(lower, upper), env_ids=env_ids)
        self._robot.write_joint_velocity_to_sim_index(velocity=joint_vel.contiguous(), env_ids=env_ids)
