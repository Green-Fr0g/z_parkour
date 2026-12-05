"""Expert and simulator AMP windows with a configurable frame stride."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from ..utils.amp_features import body_amp_features


def amp_windows(features, done, num_frames=2):
    """Build chronological [window, frame, feature] batches from [time, env, feature]."""
    if features.ndim != 3 or done.shape != features.shape[:2] or done.dtype != torch.bool or num_frames < 2:
        raise ValueError("Expected features [time, env, feature], boolean done [time, env], and at least two frames.")
    if features.shape[0] < num_frames:
        return features.new_empty((0, num_frames, features.shape[-1]))
    windows = features.unfold(0, num_frames, 1).movedim(-1, -2)
    valid = ~done[:-1].unfold(0, num_frames - 1, 1).any(-1)
    return windows[valid]


class ExpertTransitions:
    """Precompute ordered AMP features from control-rate link-origin NPZ clips."""

    def __init__(
        self,
        motion_path: str | Path,
        body_names: Sequence[str],
        anchor_name: str,
        *,
        control_dt: float,
        num_frames: int = 2,
        frame_stride: int = 1,
        device: str | torch.device = "cpu",
        exclude_motion_names: Sequence[str] = (),
    ) -> None:
        if not body_names or len(set(body_names)) != len(body_names):
            raise ValueError("AMP body names must be nonempty and unique")
        if not math.isfinite(control_dt) or control_dt <= 0:
            raise ValueError("control_dt must be finite and positive")
        path = Path(motion_path)
        if not path.exists():
            raise FileNotFoundError(path)
        paths = [path] if path.is_file() else sorted(path.rglob("*.npz"))
        excluded = set(exclude_motion_names)
        self.device = torch.device(device)
        self.num_frames = num_frames
        self.frame_stride = frame_stride
        self.window_length = _window_length(num_frames, frame_stride)
        self.motion_names: list[str] = []
        clips = []
        for clip_path in paths:
            if clip_path.stem in excluded:
                continue
            clip = self.load_motion(clip_path, 1 / control_dt, anchor_name, body_names, self.device)
            if len(clip) >= self.window_length:
                clips.append(clip)
                self.motion_names.append(clip_path.stem)
        if not clips:
            raise ValueError(f"No expert clip with at least {self.window_length} frames found at {path}")

        lengths = torch.tensor([len(clip) for clip in clips], device=self.device)
        self._starts = lengths.cumsum(dim=0) - lengths
        self._start_counts = lengths - self.window_length + 1
        self._frame_offsets = torch.arange(num_frames, device=self.device) * frame_stride
        self._features = torch.cat(clips)
        self.observation_dim = self._features.shape[-1]

    @staticmethod
    def load_motion(
        path: str | Path,
        fps: float,
        anchor_name: str,
        body_names: Sequence[str],
        device: str | torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Load a control-rate NPZ and convert each frame in the requested body order."""
        with np.load(path, allow_pickle=False) as clip:
            if not np.isclose(clip["fps"].item(), fps):
                raise ValueError(f"Convert {path} to {fps} fps before sampling AMP windows.")
            names = clip["body_names"].tolist()
            keys = ("body_positions", "body_rotations", "body_linear_velocities", "body_angular_velocities")
            bodies = [torch.as_tensor(clip[key], device=device, dtype=dtype) for key in keys]
        return body_amp_features(*bodies, names.index(anchor_name), [names.index(name) for name in body_names])

    def sample(self, batch_size: int) -> torch.Tensor:
        """Sample windows of shape (batch_size, num_frames, observation_dim) within clips."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        clips = torch.randint(len(self.motion_names), (batch_size,), device=self.device)
        offsets = (torch.rand(batch_size, device=self.device) * self._start_counts[clips]).long()
        indices = self._starts[clips] + offsets
        return self._features[indices[:, None] + self._frame_offsets]


class AMPReplayBuffer:
    """Store strided AMP windows, padding each episode's history with its first frame."""

    def __init__(
        self,
        observation_dim: int,
        capacity: int,
        device: str | torch.device = "cpu",
        *,
        num_frames: int = 2,
        frame_stride: int = 1,
    ) -> None:
        if observation_dim <= 0 or capacity <= 0:
            raise ValueError("observation_dim and capacity must be positive")
        self.observation_dim = observation_dim
        self.capacity = capacity
        self.device = torch.device(device)
        self.num_frames = num_frames
        self.frame_stride = frame_stride
        self.window_length = _window_length(num_frames, frame_stride)
        self._history = None
        self._reset_next = None
        self._written = 0
        self._windows = torch.empty(capacity, num_frames, observation_dim, device=self.device, dtype=torch.float32)

    @property
    def size(self) -> int:
        return min(self._written, self.capacity)

    @torch.no_grad()
    def insert(self, features: torch.Tensor, done: torch.Tensor) -> None:
        """Collect pre-action features [env, feature]; done marks the reset after this action."""
        if features.ndim != 2 or features.shape[1] != self.observation_dim:
            raise ValueError("Expected one ordered AMP feature vector per environment.")
        if done.dtype != torch.bool or done.shape != features.shape[:1]:
            raise ValueError("Expected one boolean post-step reset flag per environment.")
        frame = features.to(self._windows).unsqueeze(1)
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
        """Sample stored windows of shape (batch_size, num_frames, observation_dim)."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.size == 0:
            raise RuntimeError("Cannot sample from an empty AMP replay buffer")
        indices = torch.randint(self.size, (batch_size,), device=self.device)
        return self._windows[indices]


def _window_length(num_frames: int, frame_stride: int) -> int:
    if num_frames < 2 or frame_stride < 1:
        raise ValueError("AMP windows require num_frames >= 2 and frame_stride >= 1")
    return 1 + (num_frames - 1) * frame_stride
