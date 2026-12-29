# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Raw expert and policy AMP windows with configurable frame stride."""

from __future__ import annotations

import numpy as np
import torch
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path


@dataclass
class AMPFeatureCfg:
    """Select joint and body features and optional root and anchor observations."""

    root_names: str | None = None
    anchor_name: str | None = None

    selected_bodies: list[str] | None = None
    selected_joints: list[str] | None = None

    root_velocity: bool | None = False
    root_angular_velocity: bool | None = False
    root_projected_gravity: bool | None = False

    anchor_velocity: bool | None = False
    anchor_angular_velocity: bool | None = False
    anchor_projected_gravity: bool | None = False


class AMPFeature:
    """Convert complete raw robot data into a configurable AMP feature vector.

    Raw layout (complete, unchanged between task and expert NPZ):
    ``joint_pos(all) + joint_vel(all) + body_pos(all, 3) + body_quat(all, 4)
    + body_lin(all, 3) + body_ang(all, 3)``.

    Feature blocks are selected by the feature config:
    - ``selected_joints`` present: append joint positions and velocities for those joints.
    - ``selected_bodies`` present: append anchor-relative positions, relative orientation
      first two columns, and body-frame linear/angular velocities for those bodies.
    - Root and anchor options append linear velocity, angular velocity, and projected gravity in each body's frame.
    """

    def __init__(self, feature: AMPFeatureCfg, joint_names: Sequence[str], body_names: Sequence[str]) -> None:
        self.all_joint_names = tuple(str(name) for name in joint_names)
        self.all_body_names = tuple(str(name) for name in body_names)
        if not self.all_joint_names or len(set(self.all_joint_names)) != len(self.all_joint_names):
            raise ValueError("AMPFeature requires unique nonempty joint names")
        if not self.all_body_names or len(set(self.all_body_names)) != len(self.all_body_names):
            raise ValueError("AMPFeature requires unique nonempty body names")

        self.joints_names = list(feature.selected_joints) if feature.selected_joints else None
        self.body_names = list(feature.selected_bodies) if feature.selected_bodies else None
        self.anchor_name = feature.anchor_name
        root_name = feature.root_names
        self._root_features = (
            bool(feature.root_velocity),
            bool(feature.root_angular_velocity),
            bool(feature.root_projected_gravity),
        )
        self._anchor_features = (
            bool(feature.anchor_velocity),
            bool(feature.anchor_angular_velocity),
            bool(feature.anchor_projected_gravity),
        )

        self._root_id: int | None = None
        if any(self._root_features):
            if root_name not in self.all_body_names:
                raise ValueError("AMP root features require root_names to name a body in the raw observations")
            self._root_id = self.all_body_names.index(root_name)

        self._joint_ids: list[int] | None = None
        if self.joints_names is not None:
            try:
                self._joint_ids = [self.all_joint_names.index(name) for name in self.joints_names]
            except ValueError as exc:
                raise ValueError(f"AMP feature joint name not found: {exc}") from exc

        self._anchor_id: int | None = None
        if self.body_names is not None or any(self._anchor_features):
            if self.anchor_name not in self.all_body_names:
                raise ValueError("AMP anchor or selected body features require anchor_name to name a raw body")
            self._anchor_id = self.all_body_names.index(self.anchor_name)

        self._body_ids: list[int] | None = None
        if self.body_names is not None:
            try:
                self._body_ids = [self.all_body_names.index(name) for name in self.body_names]
            except ValueError as exc:
                raise ValueError(f"AMP feature body name not found: {exc}") from exc

        joint_dim = 0 if self.joints_names is None else 2 * len(self.joints_names)
        body_dim = 0 if self.body_names is None else 15 * len(self.body_names)
        self.observation_dim = joint_dim + body_dim + 3 * (sum(self._root_features) + sum(self._anchor_features))
        if self.observation_dim == 0:
            raise ValueError("AMP feature configuration must select at least one feature")
        self.raw_dim = 2 * len(self.all_joint_names) + 13 * len(self.all_body_names)

    def __call__(self, raw: torch.Tensor) -> torch.Tensor:
        """Project raw AMP frames while preserving the leading dimensions."""
        if raw.ndim == 0 or raw.shape[-1] != self.raw_dim:
            raise ValueError(f"Expected complete raw AMP data with width {self.raw_dim}, got shape {tuple(raw.shape)}")
        leading_shape = raw.shape[:-1]
        flat = raw.reshape(-1, self.raw_dim)
        jn = len(self.all_joint_names)
        bn = len(self.all_body_names)
        joint_pos, joint_vel, body_pos, body_quat, body_lin, body_ang = flat.split(
            (jn, jn, 3 * bn, 4 * bn, 3 * bn, 3 * bn), dim=-1
        )
        body_quat = body_quat.reshape(-1, bn, 4)
        body_lin = body_lin.reshape(-1, bn, 3)
        body_ang = body_ang.reshape(-1, bn, 3)

        parts: list[torch.Tensor] = []
        if self._joint_ids is not None:
            joint_ids = torch.tensor(self._joint_ids, dtype=torch.long, device=flat.device)
            parts.append(self._joint_pos(joint_pos, joint_ids))
            parts.append(self._joint_vel(joint_vel, joint_ids))
        if self._body_ids is not None and self._anchor_id is not None:
            from isaaclab.utils.math import quat_inv

            body_pos = body_pos.reshape(-1, bn, 3)
            body_ids = torch.tensor(self._body_ids, dtype=torch.long, device=flat.device)
            anchor_pos = body_pos[:, self._anchor_id : self._anchor_id + 1]
            anchor_quat = body_quat[:, self._anchor_id : self._anchor_id + 1]
            body_pos_sel = body_pos.index_select(1, body_ids)
            body_quat_sel = body_quat.index_select(1, body_ids)
            body_lin_sel = body_lin.index_select(1, body_ids)
            body_ang_sel = body_ang.index_select(1, body_ids)
            anchor_quat_inv = quat_inv(anchor_quat).expand_as(body_quat_sel)
            parts.extend(
                (
                    self._body_pos(body_pos_sel, anchor_pos, anchor_quat_inv),
                    self._body_ori(body_quat_sel, anchor_quat_inv),
                    self._body_lin_vel(body_lin_sel, body_quat_sel),
                    self._body_ang_vel(body_ang_sel, body_quat_sel),
                )
            )
        for body_id, enabled in ((self._root_id, self._root_features), (self._anchor_id, self._anchor_features)):
            if body_id is not None and any(enabled):
                parts.extend(
                    self._reference_features(body_quat[:, body_id], body_lin[:, body_id], body_ang[:, body_id], enabled)
                )
        features = torch.cat(parts, dim=-1)
        return features.reshape(*leading_shape, self.observation_dim)

    def _reference_features(
        self,
        body_quat: torch.Tensor,
        body_lin: torch.Tensor,
        body_ang: torch.Tensor,
        enabled: tuple[bool, bool, bool],
    ) -> list[torch.Tensor]:
        """Extract the enabled velocity and gravity features for a reference body."""
        parts = []
        if enabled[0]:
            parts.append(self._body_lin_vel(body_lin, body_quat))
        if enabled[1]:
            parts.append(self._body_ang_vel(body_ang, body_quat))
        if enabled[2]:
            from isaaclab.utils.math import quat_apply_inverse

            gravity = body_quat.new_tensor((0.0, 0.0, -1.0)).expand_as(body_lin)
            parts.append(quat_apply_inverse(body_quat, gravity))
        return parts

    @staticmethod
    def _joint_pos(joint_pos: torch.Tensor, joint_ids: torch.Tensor) -> torch.Tensor:
        """Select configured joint positions."""
        return joint_pos.index_select(1, joint_ids)

    @staticmethod
    def _joint_vel(joint_vel: torch.Tensor, joint_ids: torch.Tensor) -> torch.Tensor:
        """Select configured joint velocities."""
        return joint_vel.index_select(1, joint_ids)

    @staticmethod
    def _body_pos(body_pos: torch.Tensor, anchor_pos: torch.Tensor, anchor_quat_inv: torch.Tensor) -> torch.Tensor:
        """Express body positions in the anchor frame."""
        from isaaclab.utils.math import quat_apply

        return quat_apply(anchor_quat_inv, body_pos - anchor_pos).flatten(start_dim=1)

    @staticmethod
    def _body_ori(body_quat: torch.Tensor, anchor_quat_inv: torch.Tensor) -> torch.Tensor:
        """Return the first two columns of each anchor-relative rotation matrix."""
        from isaaclab.utils.math import matrix_from_quat, quat_mul

        relative_rot = quat_mul(anchor_quat_inv, body_quat)
        return matrix_from_quat(relative_rot)[..., :, :2].flatten(start_dim=1)

    @staticmethod
    def _body_lin_vel(body_lin_vel: torch.Tensor, body_quat: torch.Tensor) -> torch.Tensor:
        """Express linear velocities in each body's local frame."""
        from isaaclab.utils.math import quat_apply_inverse

        local_vel = quat_apply_inverse(body_quat.reshape(-1, 4), body_lin_vel.reshape(-1, 3))
        return local_vel.reshape_as(body_lin_vel).flatten(start_dim=1)

    @staticmethod
    def _body_ang_vel(body_ang_vel: torch.Tensor, body_quat: torch.Tensor) -> torch.Tensor:
        """Express angular velocities in each body's local frame."""
        from isaaclab.utils.math import quat_apply_inverse

        local_vel = quat_apply_inverse(body_quat.reshape(-1, 4), body_ang_vel.reshape(-1, 3))
        return local_vel.reshape_as(body_ang_vel).flatten(start_dim=1)


class ExpertBuffer:
    """Store complete raw expert clips and sample strided raw windows.

    Expert windows are always taken strictly from real consecutive frames inside
    a clip; clips shorter than the window length are skipped and no frames are
    repeated or padded.
    """

    def __init__(
        self,
        motion_file: str | Path,
        joint_names: Sequence[str],
        body_names: Sequence[str],
        device: str | torch.device = "cpu",
        exclude_motion_names: tuple[str, ...] | list[str] = (),
        num_frames: int = 2,
        frame_stride: int = 1,
    ) -> None:
        self.device = torch.device(device)
        self.num_frames = num_frames
        self.frame_stride = frame_stride
        if num_frames < 2 or frame_stride < 1:
            raise ValueError("AMP windows require num_frames >= 2 and frame_stride >= 1")
        self.window_length = 1 + (num_frames - 1) * frame_stride
        joint_names = tuple(str(name) for name in joint_names)
        body_names = tuple(str(name) for name in body_names)
        if not joint_names or len(set(joint_names)) != len(joint_names):
            raise ValueError("ExpertBuffer requires unique nonempty joint names")
        if not body_names or len(set(body_names)) != len(body_names):
            raise ValueError("ExpertBuffer requires unique nonempty body names")
        self.raw_dim = 2 * len(joint_names) + 13 * len(body_names)

        path = Path(motion_file)
        if not path.exists():
            raise FileNotFoundError(f"AMP motion path does not exist: {path}")
        files = [path] if path.is_file() else sorted(path.rglob("*.npz"))
        excluded = set(exclude_motion_names)
        files = [file for file in files if file.stem not in excluded]
        if not files:
            raise ValueError(f"No AMP motion NPZ files found under {path}")

        clips: list[torch.Tensor] = []
        self.motion_names: list[str] = []
        for file in files:
            with np.load(file, allow_pickle=False) as data:
                required = (
                    "dof_names",
                    "dof_positions",
                    "dof_velocities",
                    "body_names",
                    "body_positions",
                    "body_rotations",
                    "body_linear_velocities",
                    "body_angular_velocities",
                )
                missing = [key for key in required if key not in data]
                if missing:
                    raise KeyError(f"{file} is missing AMP fields: {missing}")
                dof_names = [str(name) for name in data["dof_names"].tolist()]
                clip_body_names = [str(name) for name in data["body_names"].tolist()]
                try:
                    joint_ids = [dof_names.index(name) for name in joint_names]
                    body_ids = [clip_body_names.index(name) for name in body_names]
                except ValueError as exc:
                    raise ValueError(f"{file} is missing required robot joint/body names: {exc}") from exc
                joint_pos = torch.as_tensor(data["dof_positions"], dtype=torch.float32, device=self.device)
                joint_vel = torch.as_tensor(data["dof_velocities"], dtype=torch.float32, device=self.device)
                positions = torch.as_tensor(data["body_positions"], dtype=torch.float32, device=self.device)
                rotations = torch.as_tensor(data["body_rotations"], dtype=torch.float32, device=self.device)
                linear = torch.as_tensor(data["body_linear_velocities"], dtype=torch.float32, device=self.device)
                angular = torch.as_tensor(data["body_angular_velocities"], dtype=torch.float32, device=self.device)
            raw = torch.cat(
                (
                    joint_pos.index_select(1, torch.tensor(joint_ids, device=self.device)).flatten(start_dim=1),
                    joint_vel.index_select(1, torch.tensor(joint_ids, device=self.device)).flatten(start_dim=1),
                    positions.index_select(1, torch.tensor(body_ids, device=self.device)).flatten(start_dim=1),
                    rotations.index_select(1, torch.tensor(body_ids, device=self.device)).flatten(start_dim=1),
                    linear.index_select(1, torch.tensor(body_ids, device=self.device)).flatten(start_dim=1),
                    angular.index_select(1, torch.tensor(body_ids, device=self.device)).flatten(start_dim=1),
                ),
                dim=-1,
            )
            if raw.shape[0] < self.window_length:
                continue
            clips.append(raw.contiguous())
            self.motion_names.append(file.stem)

        if not clips:
            raise ValueError(
                f"AMP motion files under {path} do not contain a clip with at least {self.window_length} frames"
            )
        if any(clip.shape[-1] != self.raw_dim for clip in clips):
            raise ValueError("AMP motion files have inconsistent raw observation dimensions")

        lengths = torch.tensor([len(clip) for clip in clips], device=self.device)
        self._starts = lengths.cumsum(dim=0) - lengths
        self._start_counts = lengths - self.window_length + 1
        self._frame_offsets = torch.arange(num_frames, device=self.device) * frame_stride
        self._raw = torch.cat(clips, dim=0)

    def sample(self, batch_size: int) -> torch.Tensor:
        """Sample complete raw expert windows of shape (batch_size, num_frames, raw_dim)."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        clips = torch.randint(len(self.motion_names), (batch_size,), device=self.device)
        offsets = (torch.rand(batch_size, device=self.device) * self._start_counts[clips]).long()
        indices = self._starts[clips] + offsets
        return self._raw[indices[:, None] + self._frame_offsets]

    def feed_forward_generator(self, num_mini_batches: int, mini_batch_size: int) -> Iterable[torch.Tensor]:
        """Yield complete raw expert window batches for optimizer updates."""
        for _ in range(num_mini_batches):
            yield self.sample(mini_batch_size)


class MultiExpertBuffer:
    """Sample expert windows for multiple discriminators from separate motion groups.

    Path ``i`` defines the motion group for discriminator ``i`` and column ``i`` of the one-hot labels.
    Each path may point to a single motion file or a directory of motion files.
    """

    def __init__(
        self,
        motion_files: Sequence[str | Path],
        joint_names: Sequence[str],
        body_names: Sequence[str],
        device: str | torch.device = "cpu",
        exclude_motion_names: tuple[str, ...] | list[str] = (),
        num_frames: int = 2,
        frame_stride: int = 1,
    ) -> None:
        if isinstance(motion_files, (str, Path)) or not motion_files:
            raise ValueError("MultiExpertBuffer requires a nonempty sequence of motion paths")
        self.device = torch.device(device)
        self.buffers = tuple(
            ExpertBuffer(
                motion_file,
                joint_names,
                body_names,
                device=self.device,
                exclude_motion_names=exclude_motion_names,
                num_frames=num_frames,
                frame_stride=frame_stride,
            )
            for motion_file in motion_files
        )
        self.num_groups = len(self.buffers)
        self.raw_dim = self.buffers[0].raw_dim
        self.num_frames = num_frames
        self.frame_stride = frame_stride
        self.window_length = self.buffers[0].window_length

    def sample(self, batch_size: int, one_hot: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Return raw windows and routing labels in the same batch order.

        Without labels, sample as evenly as possible across groups and shuffle the batch.
        With labels, sample one expert window from the indicated group for each row.
        """
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if one_hot is None:
            groups = torch.randperm(self.num_groups, device=self.device)
            group_ids = groups[torch.arange(batch_size, device=self.device) % self.num_groups]
            group_ids = group_ids[torch.randperm(batch_size, device=self.device)]
            one_hot = torch.nn.functional.one_hot(group_ids, num_classes=self.num_groups)
        else:
            expected_shape = (batch_size, self.num_groups)
            if one_hot.shape != expected_shape:
                raise ValueError(f"Expected one-hot labels with shape {expected_shape}, got {tuple(one_hot.shape)}")
            one_hot = one_hot.to(device=self.device)
            if not (((one_hot == 0) | (one_hot == 1)).all() & ((one_hot == 1).sum(dim=1) == 1).all()):
                raise ValueError("Each AMP label must contain exactly one 1 and otherwise only 0s")

        windows = torch.empty((batch_size, self.num_frames, self.raw_dim), device=self.device, dtype=torch.float32)
        for buffer, column in zip(self.buffers, one_hot.unbind(dim=1)):
            indices = (column == 1).nonzero().squeeze(-1)
            if indices.numel() > 0:
                windows.index_copy_(0, indices, buffer.sample(indices.numel()))
        return windows, one_hot

    def feed_forward_generator(
        self, num_mini_batches: int, mini_batch_size: int
    ) -> Iterable[tuple[torch.Tensor, torch.Tensor]]:
        """Yield raw expert windows and routing labels for optimizer updates."""
        for _ in range(num_mini_batches):
            yield self.sample(mini_batch_size)


class AMPReplayBuffer:
    """Store complete raw policy AMP windows, padding episode history with its first frame."""

    def __init__(
        self,
        observation_dim: int,
        capacity: int,
        device: str | torch.device = "cpu",
        num_frames: int = 2,
        frame_stride: int = 1,
    ) -> None:
        if observation_dim <= 0 or capacity <= 0:
            raise ValueError("observation_dim and capacity must be positive")
        if num_frames < 2 or frame_stride < 1:
            raise ValueError("AMP windows require num_frames >= 2 and frame_stride >= 1")
        self.observation_dim = observation_dim
        self.capacity = capacity
        self.device = torch.device(device)
        self.num_frames = num_frames
        self.frame_stride = frame_stride
        self.window_length = 1 + (num_frames - 1) * frame_stride
        self._history: torch.Tensor | None = None
        self._reset_next: torch.Tensor | None = None
        self._written = 0
        self._windows = torch.empty(
            capacity, num_frames, observation_dim, device=self.device, dtype=torch.float32
        )

    @property
    def size(self) -> int:
        return min(self._written, self.capacity)

    @torch.no_grad()
    def insert(self, observations: torch.Tensor, done: torch.Tensor) -> None:
        """Collect complete raw pre-action observations [env, raw_dim]; done marks the reset after this action."""
        if observations.ndim != 2 or observations.shape[1] != self.observation_dim:
            raise ValueError("Expected one complete raw AMP observation vector per environment.")
        if done.dtype != torch.bool or done.shape != observations.shape[:1]:
            raise ValueError("Expected one boolean post-step reset flag per environment.")
        frame = observations.to(self._windows).unsqueeze(1)
        if self._history is None:
            self._history = frame.repeat(1, self.window_length, 1)
        else:
            if len(self._history) != len(frame):
                raise ValueError("Environment count changed within an AMP collection stream.")
            self._history = torch.cat((self._history[:, 1:], frame), dim=1)
            torch.where(self._reset_next[:, None, None], frame, self._history, out=self._history)
        self._reset_next = done.to(device=self.device, copy=True)

        windows = self._history[-self.capacity :, :: self.frame_stride]
        position = self._written % self.capacity
        first_count = min(len(windows), self.capacity - position)
        self._windows[position : position + first_count].copy_(windows[:first_count])
        self._windows[: len(windows) - first_count].copy_(windows[first_count:])
        self._written += len(windows)

    def sample(self, batch_size: int) -> torch.Tensor:
        """Sample complete raw stored windows of shape (batch_size, num_frames, raw_dim)."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.size == 0:
            raise RuntimeError("Cannot sample from an empty AMP replay buffer")
        indices = torch.randint(self.size, (batch_size,), device=self.device)
        return self._windows[indices]

    def feed_forward_generator(self, num_mini_batches: int, mini_batch_size: int) -> Iterable[torch.Tensor]:
        """Yield complete raw replay window batches for the requested number of optimizer updates."""
        for _ in range(num_mini_batches):
            yield self.sample(mini_batch_size)


class MultiAMPReplayBuffer(AMPReplayBuffer):
    """Store policy windows with routing labels for multiple AMP discriminators."""

    def __init__(
        self,
        observation_dim: int,
        capacity: int,
        num_groups: int,
        device: str | torch.device = "cpu",
        num_frames: int = 2,
        frame_stride: int = 1,
    ) -> None:
        if num_groups < 1:
            raise ValueError("num_groups must be positive")
        super().__init__(observation_dim, capacity, device, num_frames, frame_stride)
        self.num_groups = num_groups
        self._group_ids = torch.empty(capacity, device=self.device, dtype=torch.long)
        self._previous_group_ids: torch.Tensor | None = None

    @torch.no_grad()
    def insert(self, observations: torch.Tensor, done: torch.Tensor, one_hot: torch.Tensor | None = None) -> None:
        """Collect raw policy observations and one motion group per environment."""
        if observations.ndim != 2:
            raise ValueError("Expected one complete raw AMP observation vector per environment.")
        expected_shape = (observations.shape[0], self.num_groups)
        if one_hot is None or one_hot.shape != expected_shape:
            raise ValueError(f"Expected one-hot policy labels with shape {expected_shape}")
        selected = one_hot == 1
        if not ((selected | (one_hot == 0)).all() & (selected.sum(dim=1) == 1).all()):
            raise ValueError("Each AMP label must contain exactly one 1 and otherwise only 0s")
        group_ids = selected.to(device=self.device, dtype=torch.long).argmax(dim=1)

        # A new motion group starts a new history window, just like an episode reset.
        reset_next = self._reset_next
        previous = self._previous_group_ids
        if reset_next is not None and previous is not None and previous.shape == group_ids.shape:
            self._reset_next = reset_next | (previous != group_ids)

        start = self._written
        try:
            super().insert(observations, done)
        except Exception:
            self._reset_next = reset_next
            raise

        count = self._written - start
        indices = torch.arange(count, device=self.device).add_(start % self.capacity).remainder_(self.capacity)
        self._group_ids.index_copy_(0, indices, group_ids[group_ids.numel() - count :])
        self._previous_group_ids = group_ids

    def sample_with_labels(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return raw policy windows and their one-hot labels in matching batch order."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.size == 0:
            raise RuntimeError("Cannot sample from an empty AMP replay buffer")
        indices = torch.randint(self.size, (batch_size,), device=self.device)
        one_hot = torch.nn.functional.one_hot(self._group_ids[indices], num_classes=self.num_groups)
        return self._windows[indices], one_hot

    def feed_forward_generator_with_labels(
        self, num_mini_batches: int, mini_batch_size: int
    ) -> Iterable[tuple[torch.Tensor, torch.Tensor]]:
        """Yield paired policy windows and motion labels for optimizer updates."""
        for _ in range(num_mini_batches):
            yield self.sample_with_labels(mini_batch_size)


@dataclass
class AMPBatch:
    """Paired policy and expert features for an AMP training update."""

    policy_features: torch.Tensor
    expert_features: torch.Tensor


class AMPData:
    """Collect policy windows and supply expert and policy features for AMP training."""

    def __init__(
        self,
        motion_file: str | Path,
        feature_cfg: AMPFeatureCfg,
        joint_names: Sequence[str],
        body_names: Sequence[str],
        replay_capacity: int,
        device: str | torch.device = "cpu",
        exclude_motion_names: tuple[str, ...] | list[str] = (),
        num_frames: int = 2,
        frame_stride: int = 1,
    ) -> None:
        self.feature = AMPFeature(feature_cfg, joint_names, body_names)
        self.expert_buffer = ExpertBuffer(
            motion_file,
            joint_names,
            body_names,
            device=device,
            exclude_motion_names=exclude_motion_names,
            num_frames=num_frames,
            frame_stride=frame_stride,
        )
        self.policy_buffer = AMPReplayBuffer(
            self.feature.raw_dim, replay_capacity, device, num_frames=num_frames, frame_stride=frame_stride
        )

    def insert(self, observations: torch.Tensor, done: torch.Tensor) -> None:
        """Record one raw policy frame per environment with post-step reset flags."""
        self.policy_buffer.insert(observations, done)

    def sample(self, batch_size: int) -> AMPBatch:
        """Sample a batch of policy features and a batch of expert features."""
        policy_windows = self.policy_buffer.sample(batch_size)
        expert_windows = self.expert_buffer.sample(batch_size)
        return AMPBatch(self.feature(policy_windows), self.feature(expert_windows))

    def feed_forward_generator(self, num_mini_batches: int, mini_batch_size: int) -> Iterable[AMPBatch]:
        """Yield feature batches for discriminator updates."""
        for _ in range(num_mini_batches):
            yield self.sample(mini_batch_size)


@dataclass
class MultiAMPBatch(AMPBatch):
    """Paired features and the motion labels shared by the policy and expert rows."""

    one_hot: torch.Tensor


class MultiAMPData(AMPData):
    """Collect policy windows and sample expert features from the same motion group."""

    def __init__(
        self,
        motion_files: Sequence[str | Path],
        feature_cfg: AMPFeatureCfg,
        joint_names: Sequence[str],
        body_names: Sequence[str],
        replay_capacity: int,
        device: str | torch.device = "cpu",
        exclude_motion_names: tuple[str, ...] | list[str] = (),
        num_frames: int = 2,
        frame_stride: int = 1,
    ) -> None:
        self.feature = AMPFeature(feature_cfg, joint_names, body_names)
        self.expert_buffer = MultiExpertBuffer(
            motion_files,
            joint_names,
            body_names,
            device=device,
            exclude_motion_names=exclude_motion_names,
            num_frames=num_frames,
            frame_stride=frame_stride,
        )
        self.num_groups = self.expert_buffer.num_groups
        self.policy_buffer = MultiAMPReplayBuffer(
            self.feature.raw_dim,
            replay_capacity,
            num_groups=self.num_groups,
            device=device,
            num_frames=num_frames,
            frame_stride=frame_stride,
        )

    def insert(self, observations: torch.Tensor, done: torch.Tensor, one_hot: torch.Tensor | None = None) -> None:
        """Record one raw policy frame and its required motion label per environment."""
        self.policy_buffer.insert(observations, done, one_hot)

    def sample(self, batch_size: int) -> MultiAMPBatch:
        """Pair each sampled policy window with an expert window from the same motion group."""
        policy_windows, one_hot = self.policy_buffer.sample_with_labels(batch_size)
        expert_windows, _ = self.expert_buffer.sample(batch_size, one_hot)
        return MultiAMPBatch(self.feature(policy_windows), self.feature(expert_windows), one_hot)

    def feed_forward_generator(self, num_mini_batches: int, mini_batch_size: int) -> Iterable[MultiAMPBatch]:
        """Yield aligned policy and expert features with their routing labels."""
        for _ in range(num_mini_batches):
            yield self.sample(mini_batch_size)
