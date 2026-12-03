"""Opt-in per-control-step dynamics samples for the standard parkour environment."""

from __future__ import annotations

from dataclasses import MISSING
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import DatasetExportMode, RecorderManagerBaseCfg, RecorderTerm, RecorderTermCfg, SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

from .mdp.observations import gencoord_state
from .mdp.physics import ComplexPhysicsCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from .parkour_env_cfg import ParkourEnvCfg


class DynamicsRecorder(RecorderTerm):
    """Publish one batch in extras["dynamics"] before automatic resets."""

    def __init__(self, cfg: DynamicsRecorderCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.robot = SceneEntityCfg("robot", joint_names=env.cfg.actions.joint_pos.joint_names, preserve_order=True)
        self.robot.resolve(env.scene)
        self.contact_sensor = env.scene.sensors["contact_forces"]
        _, contact_names = self.contact_sensor.find_sensors(list(cfg.contact_body_names), preserve_order=True)
        self.contact_body_names = tuple(contact_names)
        self.feet_sensor_ids, _ = self.contact_sensor.find_sensors(list(cfg.feet_body_names), preserve_order=True)
        self.height_map = env.scene.terrain.get_height_map()
        self.samples: list[torch.Tensor] = []
        self.wrench = None

        physics = env.sim.physics_manager
        if env._physics_handles_decimation:
            physics.set_decimation(1)
            env._physics_handles_decimation = False
        if hasattr(physics, "contact_wrench"):
            from .utils.contact_wrench import NewtonContactWrench

            self.wrench = NewtonContactWrench(
                physics.get_model(), self.contact_body_names, env.scene.terrain.cfg.prim_path
            )
            physics.contact_wrench = self.wrench

    def record_pre_step(self):
        env = self._env
        state = gencoord_state(env, self.robot)
        state[:, :3] = env.scene[self.robot.name].data.root_link_pos_w.torch
        height, valid = self.height_map.local_patch(state[:, :3], state[:, 3:7])
        terrain = env.scene.terrain
        self.samples.clear()
        self.batch = {
            "state": state,
            "joint_target": env.action_manager.get_term("joint_pos").processed_actions.clone(),
            "dynamics_params": torch.cat((env.parkour_foot_friction, env.parkour_com_offset), dim=-1),
            "encoder_bias": env.encoder_bias[:, self.robot.joint_ids].clone(),
            "terrain_tile": torch.stack((terrain.terrain_levels, terrain.terrain_types), dim=-1),
            "height_patch": height,
            "height_patch_valid": valid,
        }
        return None, None

    def record_post_physics_decimation_step(self):
        if self.wrench is not None:
            self.samples.append(self.wrench.snapshot())
        return None, None

    def record_post_step(self):
        ticks = self._env.cfg.decimation
        data = self.contact_sensor.data
        force = data.net_forces_w_history.torch[:, :ticks, self.feet_sensor_ids].mean(dim=1)
        contact = data.net_forces_w.torch[:, self.feet_sensor_ids].norm(dim=-1) > 1.0
        if self.wrench is None:
            wrench = force.new_zeros((force.shape[0], ticks, len(self.contact_body_names), 6))
            valid = torch.zeros_like(wrench, dtype=torch.bool)
        else:
            if len(self.samples) != ticks:
                raise RuntimeError(f"Expected {ticks} physics ticks, recorded {len(self.samples)}.")
            wrench = torch.stack(self.samples, dim=1)
            valid = torch.isfinite(wrench)
            wrench.masked_fill_(~valid, 0.0)
        self.batch.update(
            mean_foot_contact_force_w=force,
            foot_contact_at_step_end=contact.to(force.dtype),
            wrench=wrench,
            wrench_valid=valid,
        )
        self._env.extras["dynamics"] = self.batch
        return None, None


@configclass
class DynamicsRecorderCfg(RecorderTermCfg):
    class_type: type = DynamicsRecorder
    contact_body_names: tuple[str, ...] = MISSING
    feet_body_names: tuple[str, ...] = MISSING


def enable_dynamics_recording(
    cfg: ParkourEnvCfg, contact_body_names: tuple[str, ...], feet_body_names: tuple[str, ...]
) -> None:
    """Configure the selected physics backend and recorder before constructing the environment."""
    physics = cfg.sim.physics
    if isinstance(physics, ComplexPhysicsCfg):
        physics = physics.default
        cfg.sim.physics = physics
    if (
        isinstance(physics, NewtonCfg)
        and isinstance(physics.solver_cfg, MJWarpSolverCfg)
        and not physics.solver_cfg.use_mujoco_cpu
    ):
        from .utils.contact_wrench import NewtonMJWarpWrenchManager

        solver = physics.solver_cfg.replace(class_type=NewtonMJWarpWrenchManager)
        cfg.sim.physics = physics.replace(solver_cfg=solver, class_type=None)
    cfg.scene.lazy_sensor_update = False
    sensor = cfg.scene.contact_forces
    sensor.update_period = 0.0
    sensor.history_length = max(cfg.decimation, sensor.history_length)
    if cfg.recorders is None:
        cfg.recorders = RecorderManagerBaseCfg()
    if not any(isinstance(term, RecorderTermCfg) for term in vars(cfg.recorders).values()):
        cfg.recorders.dataset_export_mode = DatasetExportMode.EXPORT_NONE
        cfg.recorders.export_in_record_pre_reset = False
    cfg.recorders.dynamics = DynamicsRecorderCfg(contact_body_names=contact_body_names, feet_body_names=feet_body_names)
