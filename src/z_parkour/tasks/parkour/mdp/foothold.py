"""Online supervision and terrain queries for the privileged FPM task."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import nn

from isaaclab.managers import ManagerTermBase
from isaaclab.utils.math import quat_apply, quat_apply_inverse, yaw_quat

from .rewards import _sole_edge_cost, _sole_flat_cost, _sole_hold_cost, _sole_samples, _sole_samples_at_pose

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import ObservationTermCfg, SceneEntityCfg

COMMAND_NAME = "base_velocity"
MISSING_HEIGHT = -2.0


def future_foothold_labels(
    contact: torch.Tensor,
    root_pos: torch.Tensor,
    root_yaw: torch.Tensor,
    foot_pos: torch.Tensor,
    episode: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return XY targets and per-foot validity for a time-major control-frame window."""
    targets = torch.zeros_like(foot_pos)
    valid = torch.zeros_like(contact)
    next_landing = torch.zeros_like(foot_pos[0])
    has_landing = torch.zeros_like(contact[0])

    for step in range(len(contact) - 1, 0, -1):
        # Read the future first so a frame that is itself a touchdown targets the next swing.
        targets[step] = next_landing
        valid[step] = has_landing
        same_episode = (episode[step] == episode[step - 1]).unsqueeze(-1)
        touchdown = same_episode & ~contact[step - 1] & contact[step]
        next_landing = torch.where(touchdown.unsqueeze(-1), foot_pos[step], next_landing)
        has_landing = (has_landing & same_episode) | touchdown
    targets[0] = next_landing
    valid[0] = has_landing

    local = quat_apply_inverse(root_yaw.unsqueeze(-2), targets - root_pos.unsqueeze(-2))[..., :2]
    valid &= torch.isfinite(local).all(dim=-1)
    return local.masked_fill(~valid.unsqueeze(-1), 0.0), valid


class _Predictor(nn.Module):
    def __init__(self, input_size: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.LayerNorm(128),
            nn.LeakyReLU(0.1),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.LeakyReLU(0.1),
            nn.Linear(128, 4),
        )
        self.register_buffer("mean", torch.zeros(input_size))
        self.register_buffer("std", torch.ones(input_size))
        self.register_buffer("trained_feet", torch.zeros(2, dtype=torch.bool))
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net((state - self.mean) / self.std).reshape(-1, 2, 2)


class FootholdPrediction(ManagerTermBase):
    """Own the FPM model, bounded collection window, and critic observation."""

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        params = cfg.params
        self.robot = env.scene[params["asset_cfg"].name]
        self.asset_cfg = params["asset_cfg"]
        self.sensor_cfg = params["sensor_cfg"]
        self.input_size = 12 + 2 * self.robot.num_joints
        self.train = params["train"]
        self.bootstrap_steps = params["bootstrap_steps"]
        self.refit_steps = params["refit_steps"]
        self.record_steps = params["record_steps"]
        self.fit_epochs = params["fit_epochs"]
        patch_size = params["patch_size"]
        if not 2 <= self.record_steps <= self.refit_steps or params["max_record_samples"] < self.record_steps:
            raise ValueError("FPM needs at least two recording frames and space for a full per-environment window.")
        if self.bootstrap_steps < 0 or self.fit_epochs < 1 or patch_size < 1 or params["patch_spacing"] <= 0:
            raise ValueError("FPM requires a nonnegative warmup and positive fitting epochs and patch dimensions.")
        self.record_envs = min(env.num_envs, params["max_record_samples"] // self.record_steps)
        axis = (torch.arange(patch_size, device=self.device) - (patch_size - 1) / 2) * params["patch_spacing"]
        xy = torch.cartesian_prod(axis, axis)
        self.patch_offsets = torch.cat((xy, torch.zeros_like(xy[:, :1])), dim=-1)
        self.empty_obs = torch.zeros((env.num_envs, 2, 2 + patch_size**2), device=self.device)
        self.empty_obs[..., 2:] = MISSING_HEIGHT
        self.episode = torch.zeros(env.num_envs, dtype=torch.long, device=self.device)
        self.samples = []
        self.sample_ids = slice(None)
        self.model = None
        self.model_file = None
        self.log_dir = Path(env.cfg.log_dir) if env.cfg.log_dir else None
        self.step_count = 0
        self.reward_step = -1
        self.reward_prediction = None
        env.foothold_prediction = self
        if params["model_file"]:
            self._load_model(Path(params["model_file"]))

    def reset(self, env_ids=None) -> None:
        self.episode[slice(None) if env_ids is None else env_ids] += 1

    def _state(self, command: torch.Tensor, heading: torch.Tensor) -> torch.Tensor:
        data = self.robot.data
        return torch.cat(
            (
                quat_apply_inverse(heading, data.root_link_lin_vel_w.torch),
                quat_apply_inverse(heading, data.root_link_ang_vel_w.torch),
                data.projected_gravity_b.torch,
                command,
                data.joint_pos.torch - data.default_joint_pos.torch,
                data.joint_vel.torch,
            ),
            dim=-1,
        )

    @torch.no_grad()
    def for_reward(self, env: ManagerBasedRLEnv):
        # Rewards run after physics, before any resets, and share this frame's prediction.
        if self.reward_step == env.common_step_counter:
            return self.reward_prediction

        self.reward_step = env.common_step_counter
        self.step_count += int(self.train)
        phase = self.step_count - self.bootstrap_steps - 1
        recording = self.train and phase >= 0 and phase % self.refit_steps < self.record_steps
        self.reward_prediction = None
        if recording or self.model is not None:
            command = env.command_manager.get_term(COMMAND_NAME)
            data = self.robot.data
            root = data.root_link_pos_w.torch
            heading = yaw_quat(data.root_link_quat_w.torch)
            state = self._state(command.command, heading)
            if recording:
                self._record(env, state, root, heading)
            if self.model is not None:
                _, points, valid = self._predict(state, root, heading)
                self.reward_prediction = points, heading, valid & ~command.standing_requested.unsqueeze(-1)
        return self.reward_prediction

    def _record(self, env: ManagerBasedRLEnv, state: torch.Tensor, root: torch.Tensor, heading: torch.Tensor):
        if not self.samples and self.record_envs < self.num_envs:
            self.sample_ids = torch.randperm(self.num_envs, device=self.device)[: self.record_envs]
        sensor = env.scene.sensors[self.sensor_cfg.name]
        forces = sensor.data.net_forces_w.torch[:, self.sensor_cfg.body_ids]
        contact = forces.norm(dim=-1) > 1.0
        feet = self.robot.data.body_link_pos_w.torch[:, self.asset_cfg.body_ids]
        ids = self.sample_ids
        self.samples.append(tuple(value[ids].clone() for value in (state, contact, root, heading, feet, self.episode)))
        if len(self.samples) == self.record_steps:
            self._fit()
            self.samples.clear()

    @torch.inference_mode(False)
    @torch.enable_grad()
    def _fit(self) -> None:
        # Stack outside inference mode so autograd may save the rollout inputs.
        state, contact, root, heading, feet, episode = (
            torch.stack(values) for values in zip(*self.samples, strict=True)
        )
        targets, valid = future_foothold_labels(contact, root, heading, feet, episode)
        valid &= torch.isfinite(state).all(dim=-1, keepdim=True)
        rows = valid.any(dim=-1)
        state, targets, valid = state[rows], targets[rows], valid[rows]
        if len(state) == 0:
            print("[FPM] no future touchdowns in this sampling window")
            return

        model = _Predictor(self.input_size).to(self.device)
        model.mean.copy_(state.mean(dim=0))
        model.std.copy_(state.std(dim=0, unbiased=False).clamp_min(1e-3))
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        for _ in range(self.fit_epochs):
            order = torch.randperm(len(state), device=self.device)
            for batch in order.split(2048):
                error = nn.functional.huber_loss(model(state[batch]), targets[batch], delta=0.01, reduction="none")
                mask = valid[batch]
                loss = error.masked_fill(~mask.unsqueeze(-1), 0.0).sum() / (2 * mask.sum())
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        model.trained_feet.copy_(valid.any(dim=0))
        self.model = model.eval()
        self.model_file = None
        if self.log_dir is not None:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            model_file = self.log_dir / f"foot_model_{self.step_count}.pt"
            temporary = model_file.with_suffix(".tmp")
            torch.jit.script(model).save(str(temporary))
            temporary.replace(model_file)
            self.model_file = model_file.resolve()
        print(f"[FPM] fitted on {len(state)} control frames, valid touchdown labels per foot {valid.sum(0).tolist()}")

    def _predict(self, state: torch.Tensor, root: torch.Tensor, heading: torch.Tensor):
        local = self.model(state)
        valid = torch.isfinite(local).all(dim=-1) & self.model.trained_feet
        local = local.masked_fill(~valid.unsqueeze(-1), 0.0)
        offsets = torch.cat((local, torch.zeros_like(local[..., :1])), dim=-1)
        points = root.unsqueeze(-2) + quat_apply(heading.unsqueeze(-2), offsets)
        valid &= torch.isfinite(points).all(dim=-1)
        points = points.masked_fill(~valid.unsqueeze(-1), 0.0)
        return local, points, valid

    @torch.no_grad()
    def __call__(
        self,
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg,
        sensor_cfg: SceneEntityCfg,
        patch_size: int,
        patch_spacing: float,
        bootstrap_steps: int,
        refit_steps: int,
        record_steps: int,
        max_record_samples: int,
        fit_epochs: int,
        train: bool,
        model_file: str | None,
    ) -> torch.Tensor:
        if self.model is None:
            return self.empty_obs.flatten(1).clone()

        data = self.robot.data
        heading = yaw_quat(data.root_link_quat_w.torch)
        state = self._state(env.command_manager.get_command(COMMAND_NAME), heading)
        local, points, valid = self._predict(state, data.root_link_pos_w.torch, heading)
        offsets = quat_apply(heading[:, None, None], self.patch_offsets)
        samples_xy = (points.unsqueeze(-2) + offsets)[..., :2]
        height_map = env.scene.terrain.get_height_map()
        center, center_valid = height_map.query(points[..., :2])
        heights, sample_valid = height_map.query(samples_xy)
        valid &= center_valid & torch.isfinite(center)
        sample_valid &= valid.unsqueeze(-1) & torch.isfinite(heights)
        patch = (heights - center.unsqueeze(-1)).clamp(-1.0, 1.0).masked_fill(~sample_valid, MISSING_HEIGHT)
        return torch.cat((local.masked_fill(~valid.unsqueeze(-1), 0.0), patch), dim=-1).flatten(1)

    def checkpoint_state(self) -> dict:
        # Partial windows cannot be continued across simulator restarts.
        if self.model is not None and self.model_file is None:
            raise RuntimeError("Set the FPM environment log_dir before training so its fitted model can be saved.")
        return {
            "model_file": None if self.model_file is None else str(self.model_file),
            "step_count": self.step_count - len(self.samples),
        }

    def restore_checkpoint(self, state: dict) -> None:
        self.samples.clear()
        self.reward_step = -1
        self.reward_prediction = None
        self.step_count = state["step_count"]
        self.model = None
        self.model_file = None
        model_file = self.cfg.params["model_file"] or state["model_file"]
        if model_file:
            path = Path(model_file)
            if not path.is_file() and self.log_dir is not None:
                path = self.log_dir / path.name
            self._load_model(path)

    def _load_model(self, path: Path) -> None:
        self.model = torch.jit.load(str(path), map_location=self.device).eval()
        self.model_file = path.resolve()
        print(f"[FPM] loaded predictor from {self.model_file}")


def foothold_terrain_cost(
    env: ManagerBasedRLEnv,
    foot_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    sole_local_x_start: float,
    sole_local_x_spacing: float,
    sole_local_y_start: float,
    sole_local_y_spacing: float,
    sole_local_z: float,
    kind: str,
) -> torch.Tensor:
    """Blend equally per foot when the predicted sole is valid."""
    prediction = env.foothold_prediction.for_reward(env)
    height_map = env.scene.terrain.get_height_map()
    sole = (sole_local_x_start, sole_local_x_spacing, sole_local_y_start, sole_local_y_spacing, sole_local_z)
    actual, center, _ = _sole_samples(env, foot_cfg, *sole, include_height=kind == "flat")
    forces = env.scene.sensors[sensor_cfg.name].data.net_forces_w.torch[:, sensor_cfg.body_ids]
    contact = forces.norm(dim=-1) > 1.0

    if kind == "hold":
        actual_cost = _sole_hold_cost(height_map, actual, center[..., :2])
    elif kind == "edge":
        actual_cost = _sole_edge_cost(height_map, actual)
    else:
        heights, valid = height_map.query(actual[..., :2])
        actual_cost = _sole_flat_cost(actual[..., 2] - heights, valid)
    actual_cost = actual_cost * contact
    if prediction is None:
        return actual_cost.sum(dim=-1)

    points, heading, prediction_valid = prediction
    # FPM predicts ankle XY only. Evaluate a level sole aligned with root yaw.
    samples, center, _ = _sole_samples_at_pose(points, heading.unsqueeze(-2), *sole)
    heights, samples_valid = height_map.query(samples)
    center_height, center_valid = height_map.query(center[..., :2])
    prediction_valid = (
        prediction_valid
        & center_valid
        & torch.isfinite(center_height)
        & (samples_valid & torch.isfinite(heights)).all(dim=-1)
    )
    if kind == "hold":
        predicted_cost = _sole_hold_cost(height_map, samples, center[..., :2])
    elif kind == "edge":
        predicted_cost = _sole_edge_cost(height_map, samples)
    else:
        predicted_cost = _sole_flat_cost(-heights, samples_valid)

    return torch.where(prediction_valid, 0.5 * (actual_cost + predicted_cost), actual_cost).sum(dim=-1)
