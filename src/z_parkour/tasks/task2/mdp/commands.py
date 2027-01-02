from __future__ import annotations

import math
import os
from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING, Literal

import numpy as np
import torch

from isaaclab.assets import Articulation
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.markers.config import FRAME_MARKER_CFG
from isaaclab.utils import configclass
from isaaclab.utils.math import (
    matrix_from_quat,
    quat_apply,
    quat_error_magnitude,
    quat_from_euler_xyz,
    quat_inv,
    quat_mul,
    sample_uniform,
    yaw_quat,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _index_by_names(available: Sequence[str], requested: Sequence[str], kind: str) -> list[int]:
    """Map requested names onto a motion-file name list."""
    lookup = {name: index for index, name in enumerate(available)}
    missing = [name for name in requested if name not in lookup]
    if missing:
        raise ValueError(
            f"Motion {kind} names {missing} were not found in the motion file. "
            f"Available {kind} names: {list(available)}"
        )
    return [lookup[name] for name in requested]


class MotionLoader:

    def __init__(
        self,
        motion_file: str | Sequence[str],
        body_names: Sequence[str] | None = None,
        device: str = "cpu",
        clip_offsets: Sequence[tuple[float, float, float]] | None = None,
    ):
        motion_files = [motion_file] if isinstance(motion_file, str) else list(motion_file)
        if not motion_files:
            raise ValueError("At least one motion file is required.")
        for path in motion_files:
            assert os.path.isfile(path), f"Invalid file path: {path}"
        if clip_offsets is not None and len(clip_offsets) != len(motion_files):
            raise ValueError("clip_offsets must provide one offset per motion file.")

        frames = []
        offsets = []
        self.motion_starts = []
        self.motion_ends = []
        self.fps = None
        offset = 0
        for path in motion_files:
            data = np.load(path, allow_pickle=True)
            fps = float(np.asarray(data["fps"]).reshape(-1)[0])
            if fps <= 0.0:
                raise ValueError(f"Motion file '{path}' has a non-positive fps: {fps}")
            if self.fps is None:
                self.fps = fps
            elif not math.isclose(self.fps, fps, rel_tol=1e-5):
                raise ValueError(f"Motion file '{path}' is {fps:g} Hz, expected {self.fps:g} Hz.")
            frames.append(data)
            offsets.append(np.zeros(3) if clip_offsets is None else np.asarray(clip_offsets[len(frames) - 1]))
            count = int(np.asarray(data["dof_positions"]).shape[0] if "dof_positions" in data else data["qpos"].shape[0])
            self.motion_starts.append(offset)
            self.motion_ends.append(offset + count)
            offset += count
        data = frames[0]

        self.root_link_name = (
            str(np.asarray(data["root_link_name"]).reshape(-1)[0]) if "root_link_name" in data else None
        )
        self.joint_pos = torch.tensor(
            np.concatenate([np.asarray(f["dof_positions"]) for f in frames]), dtype=torch.float32, device=device
        )
        self.joint_vel = torch.tensor(
            np.concatenate([np.asarray(f["dof_velocities"]) for f in frames]), dtype=torch.float32, device=device
        )
        self._body_pos_w = torch.tensor(
            np.concatenate([np.asarray(f["body_positions"]) + o for f, o in zip(frames, offsets)]),
            dtype=torch.float32,
            device=device,
        )
        self._body_quat_w = torch.tensor(
            np.concatenate([np.asarray(f["body_rotations"]) for f in frames]), dtype=torch.float32, device=device
        )
        self._body_lin_vel_w = torch.tensor(
            np.concatenate([np.asarray(f["body_linear_velocities"]) for f in frames]),
            dtype=torch.float32,
            device=device,
        )
        self._body_ang_vel_w = torch.tensor(
            np.concatenate([np.asarray(f["body_angular_velocities"]) for f in frames]),
            dtype=torch.float32,
            device=device,
        )
        self.time_step_total = self.joint_pos.shape[0]
        self.motion_starts = torch.tensor(self.motion_starts, dtype=torch.long, device=device)
        self.motion_ends = torch.tensor(self.motion_ends, dtype=torch.long, device=device)
        # 每帧所属片段的结束帧（不含），用于推进与 goal window 的片段内截断。
        self.frame_clip_ends = torch.repeat_interleave(self.motion_ends, self.motion_ends - self.motion_starts)

        self.motion_body_names = (
            [str(name) for name in np.asarray(data["body_names"]).tolist()] if "body_names" in data else []
        )
        requested_body_names = list(body_names) if body_names is not None else list(self.motion_body_names)
        if self.root_link_name is not None:
            self.root_body_index = requested_body_names.index(self.root_link_name)
        else:
            self.root_body_index = 0
        self._body_indexes = torch.tensor(
            _index_by_names(self.motion_body_names, requested_body_names, "body"),
            dtype=torch.long,
            device=device,
        )

        self.joint_names = (
            [str(name) for name in np.asarray(data["dof_names"]).tolist()] if "dof_names" in data else []
        )
        if self.joint_names and len(self.joint_names) != self.joint_pos.shape[1]:
            raise ValueError(
                f"Motion file '{motion_files[0]}' has {len(self.joint_names)} dof_names "
                f"but dof_positions has {self.joint_pos.shape[1]} joints."
            )

    def clip_end_for_frames(self, frames: torch.Tensor) -> torch.Tensor:
        """Return the owning clip's exclusive end frame for each frame index."""
        return self.frame_clip_ends[frames]

    @property
    def body_pos_w(self) -> torch.Tensor:
        return self._body_pos_w[:, self._body_indexes]

    @property
    def body_quat_w(self) -> torch.Tensor:
        return self._body_quat_w[:, self._body_indexes]

    @property
    def body_lin_vel_w(self) -> torch.Tensor:
        return self._body_lin_vel_w[:, self._body_indexes]

    @property
    def body_ang_vel_w(self) -> torch.Tensor:
        return self._body_ang_vel_w[:, self._body_indexes]


class MotionCommand(CommandTerm):
    cfg: MotionCommandCfg

    def __init__(self, cfg: MotionCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)

        self.robot: Articulation = env.scene[cfg.asset_name]
        self.robot_anchor_body_index = self.robot.body_names.index(self.cfg.anchor_body_name)
        self.motion_anchor_body_index = self.cfg.body_names.index(self.cfg.anchor_body_name)
        body_indexes = self.robot.find_bodies(self.cfg.body_names, preserve_order=True)[0]
        self.body_indexes = torch.as_tensor(body_indexes, dtype=torch.long, device=self.device)

        self.motion = self._load_motion()
        if not math.isclose(self.motion.fps * env.step_dt, 1.0, rel_tol=1e-5):
            raise ValueError(
                f"Task 2 advances one motion frame per control step. "
                f"Motion data is {self.motion.fps:g} Hz, but the environment runs at {1.0 / env.step_dt:g} Hz."
            )
        self._align_motion_joints_to_robot()
        joint_indexes = self.robot.find_joints(self.cfg.joint_names, preserve_order=True)[0]
        self.joint_indexes = torch.as_tensor(joint_indexes, dtype=torch.long, device=self.device)
        self.time_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.body_pos_relative_w = torch.zeros(self.num_envs, len(cfg.body_names), 3, device=self.device)
        self.body_quat_relative_w = torch.zeros(self.num_envs, len(cfg.body_names), 4, device=self.device)
        self.body_quat_relative_w[:, :, 3] = 1.0

        self.bin_count = int(self.motion.time_step_total // (1 / (env.cfg.decimation * env.cfg.sim.dt))) + 1
        self.bin_failed_count = torch.zeros(self.bin_count, dtype=torch.float, device=self.device)
        self._current_bin_failed = torch.zeros(self.bin_count, dtype=torch.float, device=self.device)
        self.kernel = torch.tensor(
            [self.cfg.adaptive_lambda**i for i in range(self.cfg.adaptive_kernel_size)], device=self.device
        )
        self.kernel = self.kernel / self.kernel.sum()
        axes = ("x", "y", "z", "roll", "pitch", "yaw")
        self.pose_bounds = torch.tensor(
            [self.cfg.pose_range.get(axis, (0.0, 0.0)) for axis in axes], device=self.device, dtype=torch.float32
        )
        self.velocity_bounds = torch.tensor(
            [self.cfg.velocity_range.get(axis, (0.0, 0.0)) for axis in axes], device=self.device, dtype=torch.float32
        )

        self.metrics["error_anchor_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_anchor_rot"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_anchor_lin_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_anchor_ang_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_body_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_body_rot"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_body_lin_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_body_ang_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_joint_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_joint_vel"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["sampling_entropy"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["sampling_top1_prob"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["sampling_top1_bin"] = torch.zeros(self.num_envs, device=self.device)

    def _load_motion(self) -> MotionLoader:
        return MotionLoader(
            self.cfg.motion_file,
            body_names=self.cfg.body_names,
            device=self.device,
            clip_offsets=self.cfg.clip_offsets,
        )

    def _align_motion_joints_to_robot(self):
        """Reorder motion joints to the live robot joint order."""
        if not self.motion.joint_names:
            if self.motion.joint_pos.shape[1] != len(self.robot.joint_names):
                raise ValueError(
                    "Motion file has no joint_names and its joint count does not match the robot articulation."
                )
            self.motion.joint_names = list(self.robot.joint_names)
            return
        joint_indexes = torch.tensor(
            _index_by_names(self.motion.joint_names, list(self.robot.joint_names), "joint"),
            dtype=torch.long,
            device=self.device,
        )
        self.motion.joint_pos = self.motion.joint_pos[:, joint_indexes]
        self.motion.joint_vel = self.motion.joint_vel[:, joint_indexes]
        self.motion.joint_names = list(self.robot.joint_names)

    @property
    def command(self) -> torch.Tensor:
        """Reference joint positions and velocities in the configured policy joint order."""
        return torch.cat([self.joint_pos[:, self.joint_indexes], self.joint_vel[:, self.joint_indexes]], dim=1)

    @property
    def joint_pos(self) -> torch.Tensor:
        return self.motion.joint_pos[self.time_steps]

    @property
    def joint_vel(self) -> torch.Tensor:
        return self.motion.joint_vel[self.time_steps]

    @property
    def body_pos_w(self) -> torch.Tensor:
        return self.motion.body_pos_w[self.time_steps] + self._env.scene.env_origins[:, None, :]

    @property
    def body_quat_w(self) -> torch.Tensor:
        return self.motion.body_quat_w[self.time_steps]

    @property
    def body_lin_vel_w(self) -> torch.Tensor:
        return self.motion.body_lin_vel_w[self.time_steps]

    @property
    def body_ang_vel_w(self) -> torch.Tensor:
        return self.motion.body_ang_vel_w[self.time_steps]

    @property
    def anchor_pos_w(self) -> torch.Tensor:
        return self.motion.body_pos_w[self.time_steps, self.motion_anchor_body_index] + self._env.scene.env_origins

    @property
    def anchor_quat_w(self) -> torch.Tensor:
        return self.motion.body_quat_w[self.time_steps, self.motion_anchor_body_index]

    @property
    def anchor_lin_vel_w(self) -> torch.Tensor:
        return self.motion.body_lin_vel_w[self.time_steps, self.motion_anchor_body_index]

    @property
    def anchor_ang_vel_w(self) -> torch.Tensor:
        return self.motion.body_ang_vel_w[self.time_steps, self.motion_anchor_body_index]

    @property
    def robot_joint_pos(self) -> torch.Tensor:
        return self.robot.data.joint_pos.torch

    @property
    def robot_joint_vel(self) -> torch.Tensor:
        return self.robot.data.joint_vel.torch

    @property
    def robot_body_pos_w(self) -> torch.Tensor:
        return self.robot.data.body_link_pos_w.torch[:, self.body_indexes]

    @property
    def robot_body_quat_w(self) -> torch.Tensor:
        return self.robot.data.body_link_quat_w.torch[:, self.body_indexes]

    @property
    def robot_body_lin_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_link_lin_vel_w.torch[:, self.body_indexes]

    @property
    def robot_body_ang_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_link_ang_vel_w.torch[:, self.body_indexes]

    @property
    def robot_anchor_pos_w(self) -> torch.Tensor:
        return self.robot.data.body_link_pos_w.torch[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_quat_w(self) -> torch.Tensor:
        return self.robot.data.body_link_quat_w.torch[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_lin_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_link_lin_vel_w.torch[:, self.robot_anchor_body_index]

    @property
    def robot_anchor_ang_vel_w(self) -> torch.Tensor:
        return self.robot.data.body_link_ang_vel_w.torch[:, self.robot_anchor_body_index]

    def goal_window_indices(self) -> torch.Tensor:
        """Return the future reference frames, clamped to the end of each owning clip."""
        offsets = torch.arange(self.cfg.goal_num_frames, device=self.device) * self.cfg.goal_frame_stride
        clip_end = self.motion.clip_end_for_frames(self.time_steps)
        return torch.minimum(self.time_steps[:, None] + offsets[None, :], (clip_end - 1)[:, None])

    @property
    def motion_goal_joint_window(self) -> torch.Tensor:
        """Future reference joint positions and velocities, frame by frame."""
        indices = self.goal_window_indices()
        joint_pos = self.motion.joint_pos[indices[..., None], self.joint_indexes]
        joint_vel = self.motion.joint_vel[indices[..., None], self.joint_indexes]
        return torch.cat((joint_pos, joint_vel), dim=-1).flatten(start_dim=1)

    @property
    def motion_goal_anchor_pos_b(self) -> torch.Tensor:
        """Future anchor positions relative to the live robot anchor, flattened."""
        indices = self.goal_window_indices()
        num_frames = self.cfg.goal_num_frames
        target_pos = self.motion.body_pos_w[indices, self.motion_anchor_body_index]
        target_pos = target_pos + self._env.scene.env_origins[:, None, :]
        anchor_pos_w = self.robot_anchor_pos_w[:, None, :].expand(self.num_envs, num_frames, 3)
        anchor_quat_w = self.robot_anchor_quat_w[:, None, :].expand(self.num_envs, num_frames, 4)
        relative_pos = quat_apply(quat_inv(anchor_quat_w), target_pos - anchor_pos_w)
        return relative_pos.flatten(start_dim=1)

    @property
    def motion_goal_anchor_ori_b(self) -> torch.Tensor:
        """Future anchor orientations relative to the live robot anchor, as 6D rotations."""
        indices = self.goal_window_indices()
        num_frames = self.cfg.goal_num_frames
        target_quat = self.motion.body_quat_w[indices, self.motion_anchor_body_index]
        anchor_quat_w = self.robot_anchor_quat_w[:, None, :].expand(self.num_envs, num_frames, 4)
        relative_quat = quat_mul(quat_inv(anchor_quat_w), target_quat)
        matrix = matrix_from_quat(relative_quat)
        return matrix[..., :2].reshape(*matrix.shape[:-2], 6).flatten(start_dim=1)

    def _update_metrics(self):
        self.metrics["error_anchor_pos"] = torch.norm(self.anchor_pos_w - self.robot_anchor_pos_w, dim=-1)
        self.metrics["error_anchor_rot"] = quat_error_magnitude(self.anchor_quat_w, self.robot_anchor_quat_w)
        self.metrics["error_anchor_lin_vel"] = torch.norm(self.anchor_lin_vel_w - self.robot_anchor_lin_vel_w, dim=-1)
        self.metrics["error_anchor_ang_vel"] = torch.norm(self.anchor_ang_vel_w - self.robot_anchor_ang_vel_w, dim=-1)

        self.metrics["error_body_pos"] = torch.norm(self.body_pos_relative_w - self.robot_body_pos_w, dim=-1).mean(
            dim=-1
        )
        self.metrics["error_body_rot"] = quat_error_magnitude(self.body_quat_relative_w, self.robot_body_quat_w).mean(
            dim=-1
        )

        self.metrics["error_body_lin_vel"] = torch.norm(self.body_lin_vel_w - self.robot_body_lin_vel_w, dim=-1).mean(
            dim=-1
        )
        self.metrics["error_body_ang_vel"] = torch.norm(self.body_ang_vel_w - self.robot_body_ang_vel_w, dim=-1).mean(
            dim=-1
        )

        self.metrics["error_joint_pos"] = torch.norm(self.joint_pos - self.robot_joint_pos, dim=-1)
        self.metrics["error_joint_vel"] = torch.norm(self.joint_vel - self.robot_joint_vel, dim=-1)

    def _start_sampling(self, env_ids: Sequence[int]):
        self.time_steps[env_ids] = 0
        self.metrics["sampling_entropy"][:] = 0.0
        self.metrics["sampling_top1_prob"][:] = 1.0
        self.metrics["sampling_top1_bin"][:] = 0.0

    def _uniform_sampling(self, env_ids: Sequence[int]):
        self.time_steps[env_ids] = torch.randint(0, self.motion.time_step_total, (len(env_ids),), device=self.device)
        self.metrics["sampling_entropy"][:] = 1.0
        self.metrics["sampling_top1_prob"][:] = 1.0 / self.bin_count
        self.metrics["sampling_top1_bin"][:] = 0.5

    def _adaptive_sampling(self, env_ids: Sequence[int]):
        episode_failed = self._env.termination_manager.terminated[env_ids]
        if torch.any(episode_failed):
            current_bin_index = torch.clamp(
                (self.time_steps * self.bin_count) // max(self.motion.time_step_total, 1), 0, self.bin_count - 1
            )
            fail_bins = current_bin_index[env_ids][episode_failed]
            self._current_bin_failed[:] = torch.bincount(fail_bins, minlength=self.bin_count)

        # Sample
        sampling_probabilities = self.bin_failed_count + self.cfg.adaptive_uniform_ratio / float(self.bin_count)
        sampling_probabilities = torch.nn.functional.pad(
            sampling_probabilities.unsqueeze(0).unsqueeze(0),
            (0, self.cfg.adaptive_kernel_size - 1),  # Non-causal kernel
            mode="replicate",
        )
        sampling_probabilities = torch.nn.functional.conv1d(sampling_probabilities, self.kernel.view(1, 1, -1)).view(-1)

        total_probability = sampling_probabilities.sum()
        uniform_probabilities = torch.full_like(sampling_probabilities, 1.0 / self.bin_count)
        sampling_probabilities = torch.where(
            total_probability > 0, sampling_probabilities / total_probability, uniform_probabilities
        )

        count = len(env_ids)
        sampled_bins = torch.multinomial(sampling_probabilities, count, replacement=True)

        self.time_steps[env_ids] = (
            (sampled_bins + sample_uniform(0.0, 1.0, (count,), device=self.device))
            / self.bin_count
            * (self.motion.time_step_total - 1)
        ).long()

        # Metrics
        H = -(sampling_probabilities * (sampling_probabilities + 1e-12).log()).sum()
        H_norm = H / math.log(self.bin_count) if self.bin_count > 1 else torch.ones_like(H)
        pmax, imax = sampling_probabilities.max(dim=0)
        self.metrics["sampling_entropy"][:] = H_norm
        self.metrics["sampling_top1_prob"][:] = pmax
        self.metrics["sampling_top1_bin"][:] = imax.float() / self.bin_count

    def _resample_command(self, env_ids: Sequence[int]):
        if isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        if len(env_ids) == 0:
            return
        if self.cfg.sampling_mode == "adaptive":
            self._adaptive_sampling(env_ids)
        elif self.cfg.sampling_mode == "uniform":
            self._uniform_sampling(env_ids)
        elif self.cfg.sampling_mode == "start":
            self._start_sampling(env_ids)
        else:
            raise ValueError(f"Unsupported motion sampling mode: '{self.cfg.sampling_mode}'.")

        root_index = self.motion.root_body_index
        root_pos = self.body_pos_w[env_ids, root_index].clone()
        root_ori = self.body_quat_w[env_ids, root_index].clone()
        root_lin_vel = self.body_lin_vel_w[env_ids, root_index].clone()
        root_ang_vel = self.body_ang_vel_w[env_ids, root_index].clone()

        count = len(env_ids)
        rand_samples = sample_uniform(self.pose_bounds[:, 0], self.pose_bounds[:, 1], (count, 6), device=self.device)
        root_pos += rand_samples[:, 0:3]
        orientations_delta = quat_from_euler_xyz(rand_samples[:, 3], rand_samples[:, 4], rand_samples[:, 5])
        root_ori = quat_mul(orientations_delta, root_ori)
        rand_samples = sample_uniform(
            self.velocity_bounds[:, 0], self.velocity_bounds[:, 1], (count, 6), device=self.device
        )
        root_lin_vel += rand_samples[:, :3]
        root_ang_vel += rand_samples[:, 3:]

        joint_pos = self.joint_pos[env_ids].clone()
        joint_vel = self.joint_vel[env_ids].clone()

        joint_pos += sample_uniform(*self.cfg.joint_position_range, joint_pos.shape, joint_pos.device)
        soft_joint_pos_limits = self.robot.data.soft_joint_pos_limits.torch[env_ids]
        joint_pos = torch.clip(joint_pos, soft_joint_pos_limits[:, :, 0], soft_joint_pos_limits[:, :, 1])
        self.robot.write_joint_position_to_sim_index(position=joint_pos, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=joint_vel, env_ids=env_ids)
        self.robot.write_root_link_pose_to_sim_index(root_pose=torch.cat([root_pos, root_ori], dim=-1), env_ids=env_ids)
        self.robot.write_root_link_velocity_to_sim_index(
            root_velocity=torch.cat([root_lin_vel, root_ang_vel], dim=-1), env_ids=env_ids
        )
        reference_pos, reference_quat = self.aligned_body_poses()
        self.body_pos_relative_w[env_ids] = reference_pos[env_ids]
        self.body_quat_relative_w[env_ids] = reference_quat[env_ids]

    def _update_command(self):
        # 刚在同一控制步内 reset 的环境保持采样帧，否则其余环境推进一帧。
        advance = self._env.episode_length_buf > 0
        last_frame = self.motion.clip_end_for_frames(self.time_steps) - 1
        clip_finished = advance & (self.time_steps >= last_frame)
        self.time_steps += (advance & ~clip_finished).to(self.time_steps.dtype)
        self._resample_command(torch.where(clip_finished)[0])

        self.body_pos_relative_w, self.body_quat_relative_w = self.aligned_body_poses()

        if self.cfg.sampling_mode == "adaptive":
            self.bin_failed_count.lerp_(self._current_bin_failed, self.cfg.adaptive_alpha)
        self._current_bin_failed.zero_()

    def aligned_body_poses(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Align reference poses to the live anchor's XY and yaw at the current frame."""
        anchor_pos_w_repeat = self.anchor_pos_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)
        anchor_quat_w_repeat = self.anchor_quat_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)
        robot_anchor_pos_w_repeat = self.robot_anchor_pos_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)
        robot_anchor_quat_w_repeat = self.robot_anchor_quat_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)

        delta_pos_w = robot_anchor_pos_w_repeat
        delta_pos_w[..., 2] = anchor_pos_w_repeat[..., 2]
        delta_ori_w = yaw_quat(quat_mul(robot_anchor_quat_w_repeat, quat_inv(anchor_quat_w_repeat)))

        return (
            delta_pos_w + quat_apply(delta_ori_w, self.body_pos_w - anchor_pos_w_repeat),
            quat_mul(delta_ori_w, self.body_quat_w),
        )

    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis:
            if not hasattr(self, "current_anchor_visualizer"):
                self.current_anchor_visualizer = VisualizationMarkers(
                    self.cfg.anchor_visualizer_cfg.replace(prim_path="/Visuals/Command/current/anchor")
                )
                self.goal_anchor_visualizer = VisualizationMarkers(
                    self.cfg.anchor_visualizer_cfg.replace(prim_path="/Visuals/Command/goal/anchor")
                )

                self.current_body_visualizers = []
                self.goal_body_visualizers = []
                for name in self.cfg.body_names:
                    self.current_body_visualizers.append(
                        VisualizationMarkers(
                            self.cfg.body_visualizer_cfg.replace(prim_path="/Visuals/Command/current/" + name)
                        )
                    )
                    self.goal_body_visualizers.append(
                        VisualizationMarkers(
                            self.cfg.body_visualizer_cfg.replace(prim_path="/Visuals/Command/goal/" + name)
                        )
                    )

            self.current_anchor_visualizer.set_visibility(True)
            self.goal_anchor_visualizer.set_visibility(True)
            for i in range(len(self.cfg.body_names)):
                self.current_body_visualizers[i].set_visibility(True)
                self.goal_body_visualizers[i].set_visibility(True)

        else:
            if hasattr(self, "current_anchor_visualizer"):
                self.current_anchor_visualizer.set_visibility(False)
                self.goal_anchor_visualizer.set_visibility(False)
                for i in range(len(self.cfg.body_names)):
                    self.current_body_visualizers[i].set_visibility(False)
                    self.goal_body_visualizers[i].set_visibility(False)

    def _debug_vis_callback(self, event):
        if not self.robot.is_initialized:
            return

        self.current_anchor_visualizer.visualize(self.robot_anchor_pos_w, self.robot_anchor_quat_w)
        self.goal_anchor_visualizer.visualize(self.anchor_pos_w, self.anchor_quat_w)

        for i in range(len(self.cfg.body_names)):
            self.current_body_visualizers[i].visualize(self.robot_body_pos_w[:, i], self.robot_body_quat_w[:, i])
            self.goal_body_visualizers[i].visualize(self.body_pos_relative_w[:, i], self.body_quat_relative_w[:, i])


@configclass
class MotionCommandCfg(CommandTermCfg):
    """Configuration for the motion command."""

    class_type: type = MotionCommand

    asset_name: str = MISSING

    motion_file: str | list[str] = MISSING
    clip_offsets: list[tuple[float, float, float]] | None = None
    anchor_body_name: str = MISSING
    body_names: list[str] = MISSING
    joint_names: list[str] = [".*"]

    goal_num_frames: int = 10

    goal_frame_stride: int = 5

    pose_range: dict[str, tuple[float, float]] = {}
    velocity_range: dict[str, tuple[float, float]] = {}

    joint_position_range: tuple[float, float] = (-0.52, 0.52)
    sampling_mode: Literal["adaptive", "uniform", "start"] = "adaptive"


    adaptive_kernel_size: int = 1
    adaptive_lambda: float = 0.8
    adaptive_uniform_ratio: float = 0.1
    adaptive_alpha: float = 0.001

    anchor_visualizer_cfg: VisualizationMarkersCfg = FRAME_MARKER_CFG.replace(prim_path="/Visuals/Command/pose")
    anchor_visualizer_cfg.markers["frame"].scale = (0.2, 0.2, 0.2)

    body_visualizer_cfg: VisualizationMarkersCfg = FRAME_MARKER_CFG.replace(prim_path="/Visuals/Command/pose")
    body_visualizer_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)
