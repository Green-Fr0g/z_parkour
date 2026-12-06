"""Parkour task data exposed to the world model."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from world_model.kinematics import ForwardKinematics, RobotModel
    from world_model.modules import Dynamics, VisionDynamics
    from world_model.utils.rewards import ParkourRewards
    from z_parkour.tasks.parkour.terrains.heightmap import TerrainHeightMap


class ParkourTaskReader:
    """Read task parameters, observations, and terrain for the world model."""

    def __init__(self, env) -> None:
        self._task = task = env.unwrapped
        self._action_term = task.action_manager.get_term("joint_pos")
        action_cfg = self._action_term.cfg
        self._robot = task.scene[action_cfg.asset_name]
        joint_ids, joint_names = self._robot.find_joints(
            action_cfg.joint_names, preserve_order=action_cfg.preserve_order
        )
        self.joint_names = tuple(joint_names)
        self._action_joint_ids = torch.as_tensor(joint_ids, device=task.action_manager.action.device, dtype=torch.long)

    def load_robot_model(self, body_names: Sequence[str] | None = None) -> RobotModel:
        """Read the composed USD with action joints and the task's tracked bodies in order."""
        from isaaclab.sim.utils.queries import find_first_matching_prim

        from world_model.kinematics import load_robot_model

        task = self._task
        cfg = task.cfg
        if body_names is None:
            tracked_bodies = (cfg.root_link_name, cfg.anchor_link_name, *cfg.foot_links, *cfg.amp_body_names)
            body_names = tuple(dict.fromkeys(tracked_bodies))
        prim_path = self._robot.cfg.prim_path
        prim = find_first_matching_prim(prim_path, stage=task.scene.stage)
        if prim is None:
            raise ValueError(f"No robot prim found for {prim_path!r}")
        return load_robot_model(prim, self.joint_names, body_names, root_name=cfg.root_link_name)

    def build_dynamics(
        self,
        *,
        latent_dim: int | None = None,
        use_terrain_contact: bool = True,
        hidden_dims: tuple[int, ...] = (2048, 2048, 2048),
    ) -> Dynamics | VisionDynamics:
        """Build physical or visual dynamics with the task's control and context parameters."""
        from world_model.kinematics import ForwardKinematics
        from world_model.modules import Dynamics, TerrainContact, VisionDynamics

        action_scale, action_offset = self.action_scale_offset()
        context_scale, context_midpoint = self._sim_context_normalization()
        feet = self._task.cfg.foot_links
        terrain_contact = None
        if use_terrain_contact:
            fk = ForwardKinematics(self.load_robot_model(feet), dtype=action_scale.dtype, device=action_scale.device)
            sole = self._task.reward_manager.get_term_cfg("foothold").params
            x = sole["sole_local_x_start"] + sole["sole_local_x_spacing"] * torch.arange(5, device=action_scale.device)
            y = sole["sole_local_y_start"] + sole["sole_local_y_spacing"] * torch.arange(3, device=action_scale.device)
            xy = torch.cartesian_prod(x, y)
            sole_points = torch.cat((xy, torch.full_like(xy[:, :1], sole["sole_local_z"])), dim=-1)
            height_map = self.height_map()
            terrain_contact = TerrainContact(
                fk, feet, height_map.query, sole_points, nearest_height_query=height_map.query_nearest
            )

        args = (action_scale, action_offset, self._task.step_dt, self._task.cfg.decimation)
        kwargs = dict(
            num_feet=len(feet),
            hidden_dims=hidden_dims,
            sim_context_scale=context_scale,
            sim_context_midpoint=context_midpoint,
            terrain_contact=terrain_contact,
        )
        dynamics = (
            Dynamics(*args, **kwargs) if latent_dim is None else VisionDynamics(*args, latent_dim=latent_dim, **kwargs)
        )
        return dynamics.to(action_scale)

    def observations(self) -> dict[str, torch.Tensor]:
        """Snapshot current task observations after a reset or step using transition field names."""
        observations = self._task.obs_buf
        if not observations:
            raise RuntimeError("Task observations are available after the first reset or step.")
        return {
            **self.replay_observations(observations),
            "command": observations["goal"]["velocity"].clone(),
        }

    def replay_observations(self, observations) -> dict[str, torch.Tensor]:
        """Copy the current observations and previous action into replay field names."""
        actor_obs, previous_action, _, depth = self.policy_observations(observations)
        terrain = self._task.scene.terrain
        vision = observations["vision"]
        world_model = observations["world_model"]
        return {
            "state": world_model["state"].clone(),
            "actor_obs": actor_obs.clone(),
            "pre_action": previous_action.clone(),
            "goal_record": observations["goal"]["record"].clone(),
            "terrain_cell": torch.stack((terrain.terrain_levels, terrain.terrain_types), dim=-1),
            "depth": depth.clone(),
            "clean_depth": vision["depth_clean"].clone(),
            "foot_contact": world_model["foot_contact"].clone(),
            "foot_contact_force": world_model["foot_contact_force"].clone(),
        }

    def policy_observations(self, observations) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Read the latest actor frame, previous action, command, and noisy depth."""
        previous_action = self._task.action_manager.action
        num_joints = previous_action.shape[-1]
        return (
            observations["actor"][..., : 6 + 2 * num_joints],
            previous_action,
            observations["goal"]["velocity"],
            observations["vision"]["depth"],
        )

    def encoder_bias(self) -> torch.Tensor:
        """Return the realized encoder bias in radians, shaped (num_envs, num_joints)."""
        bias = getattr(self._task, "encoder_bias", None)
        if bias is None:
            return torch.zeros_like(self._action_term.raw_actions)
        return bias.index_select(-1, self._action_joint_ids)

    def sim_context(self, *, normalized: bool = False) -> torch.Tensor:
        """Read per-env friction, torso-local CoM offset, and encoder bias, optionally normalized."""
        task = self._task
        context = torch.cat((task.parkour_foot_friction, task.parkour_com_offset, self.encoder_bias()), dim=-1)
        return self.normalize_sim_context(context) if normalized else context

    def _sim_context_normalization(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return scale and midpoint in context column order, using the task's randomization ranges."""
        events = self._task.event_manager
        friction_range = events.get_term_cfg("foot_friction").params["friction_range"]
        com_ranges = events.get_term_cfg("base_com").params["com_range"]
        bias_range = events.get_term_cfg("encoder_bias").params["bias_range"]
        ranges = (friction_range, com_ranges["x"], com_ranges["y"], com_ranges["z"])
        bounds = self._action_term.raw_actions.new_tensor((*ranges, *([bias_range] * len(self.joint_names))))
        lower, upper = bounds.unbind(-1)
        half_width = (upper - lower) * 0.5
        scale = torch.where(half_width > 1e-3, half_width, 1.0)
        return scale, (lower + upper) * 0.5

    def normalize_sim_context(self, context: torch.Tensor) -> torch.Tensor:
        """Normalize raw live or replay contexts along the last dimension."""
        scale, midpoint = self._sim_context_normalization()
        if context.ndim == 0 or context.shape[-1] != scale.numel():
            raise ValueError(f"Expected {scale.numel()} simulation context columns")
        return (context - midpoint.to(context)) / scale.to(context)

    def encoder_bias_context(self) -> tuple[slice, float, float]:
        """Return encoder columns and affine coefficients to recover radians from normalized context."""
        scale, midpoint = self._sim_context_normalization()
        return slice(4, None), float(scale[4]), float(midpoint[4])

    def action_scale_offset(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the shared action scale and position offset, each in action joint order."""
        term = self._action_term
        return self._action_parameter(term._scale), self._action_parameter(term._offset)

    def default_joint_pos(self) -> torch.Tensor:
        """Return the nominal joint angles in radians, in action joint order."""
        return self._robot.data.default_joint_pos.torch[0].index_select(0, self._action_joint_ids)

    def default_joint_vel(self) -> torch.Tensor:
        """Return the nominal joint velocities in radians per second, in action joint order."""
        return self._robot.data.default_joint_vel.torch[0].index_select(0, self._action_joint_ids)

    def soft_joint_pos_limits(self) -> torch.Tensor:
        """Return nominal lower and upper limits in radians, shaped (num_joints, 2)."""
        return self._robot.data.soft_joint_pos_limits.torch[0].index_select(0, self._action_joint_ids)

    def reward_weights(self) -> dict[str, float]:
        """Return the current task reward weights before control-step time scaling."""
        manager = self._task.reward_manager
        return {name: float(manager.get_term_cfg(name).weight) for name in manager.active_terms}

    def reward_params(self) -> dict[str, dict[str, float | tuple[float, float, float]]]:
        """Read tracking tolerances and sole geometry used in Parkour reward formulas."""
        manager = self._task.reward_manager
        parameter_names = {
            "track_lin_vel_xy": ("std",),
            "track_ang_vel_z": ("std",),
            "body_ang_vel_xy_l2": ("std",),
            "foothold": (
                "sole_local_x_start",
                "sole_local_x_spacing",
                "sole_local_y_start",
                "sole_local_y_spacing",
                "sole_local_z",
            ),
            "slip": ("sole_center_local",),
        }
        params = {}
        for name, keys in parameter_names.items():
            if name in manager.active_terms:
                configured = manager.get_term_cfg(name).params
                params[name] = {key: configured[key] for key in keys}
        return params

    def build_rewards(self, fk: ForwardKinematics) -> ParkourRewards:
        """Build the reward calculator for imagined kinematics in the given body order."""
        from world_model.utils.rewards import ParkourRewards

        cfg = self._task.cfg
        weights = self.reward_weights()
        return ParkourRewards(
            weights,
            self.reward_params(),
            self.soft_joint_pos_limits(),
            dt=self._task.step_dt,
            body_names=fk.body_names,
            root_name=cfg.root_link_name,
            anchor_name=cfg.anchor_link_name,
            foot_names=cfg.foot_links,
            height_query=self.height_map().query if weights.get("foothold", 0.0) != 0 else None,
        )

    def _action_parameter(self, value: float | torch.Tensor) -> torch.Tensor:
        actions = self._action_term.raw_actions
        parameter = torch.as_tensor(value, dtype=actions.dtype, device=actions.device)
        if parameter.ndim == 2:
            parameter = parameter[0]
        return parameter.expand(actions.shape[-1]).clone()

    def height_map(self, resolution: float = 0.04) -> TerrainHeightMap:
        """Return the task's cached world-space height map."""
        return self._task.scene.terrain.get_height_map(resolution)
