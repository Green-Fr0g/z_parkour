"""Bind the G1 23-DOF asset, depth camera, joint order, and reward weights."""

import math
from pathlib import Path

from isaaclab.sensors import MultiMeshRayCasterCameraCfg, patterns
from isaaclab.utils import configclass

from z_parkour.assets.robots.g1_23 import (
    G1_23DOF_ACTION_SCALE,
    G1_23DOF_AMP_LINK_NAMES,
    G1_23DOF_ANCHOR_LINK_NAME,
    G1_23DOF_CFG,
    G1_23DOF_DOF_ORDER,
    G1_23DOF_ROOT_LINK_NAME,
)
from z_parkour.tasks.parkour.parkour_env_cfg import ParkourEnvCfg

MOTION_DIR = Path(__file__).resolve().parent / "motions"
VISUAL_CONTROL_STRIDE = 1


@configclass
class G1_23DOFParkourEnvCfg(ParkourEnvCfg):
    """G1 23-DOF Parkour with proprioception and depth observations."""

    joint_names = G1_23DOF_DOF_ORDER
    anchor_link_name = G1_23DOF_ANCHOR_LINK_NAME
    root_link_name = G1_23DOF_ROOT_LINK_NAME
    foot_links: list[str] = ["left_ankle_roll_link", "right_ankle_roll_link"]
    action_scale = G1_23DOF_ACTION_SCALE

    def __post_init__(self) -> None:
        super().__post_init__()

        # ------------------------------scene------------------------------
        self.scene.robot = G1_23DOF_CFG.replace(
            prim_path="{ENV_REGEX_NS}/Robot",
        )

        self.scene.depth_camera = MultiMeshRayCasterCameraCfg(
            prim_path="{ENV_REGEX_NS}/Robot/torso_link",
            # The head shell shares the torso rigid body.
            mesh_prim_paths=[
                self.scene.terrain.prim_path,
                MultiMeshRayCasterCameraCfg.RaycastTargetCfg(
                    prim_expr="{ENV_REGEX_NS}/Robot/(?!torso_link/)[^/]+/visuals",
                    track_mesh_transforms=True,
                ),
                MultiMeshRayCasterCameraCfg.RaycastTargetCfg(
                    prim_expr="{ENV_REGEX_NS}/Robot/torso_link/visuals/torso_link_23dof_rev_1_0",
                    track_mesh_transforms=True,
                ),
                MultiMeshRayCasterCameraCfg.RaycastTargetCfg(
                    prim_expr="{ENV_REGEX_NS}/Robot/torso_link/visuals/logo_link",
                    track_mesh_transforms=True,
                ),
            ],
            # D435 housing relative to torso_link, with +X forward and +Z up.
            offset=MultiMeshRayCasterCameraCfg.OffsetCfg(
                pos=(0.0576235, 0.01753, 0.42987),
                rot=(0.0, 0.40354529635, 0.0, 0.91495966785),
                convention="world",
            ),
            pattern_cfg=patterns.PinholeCameraPatternCfg(
                width=64,
                height=36,
                focal_length=1.0,
                horizontal_aperture=2 * math.tan(math.radians(87.0) / 2),
                vertical_aperture=2 * math.tan(math.radians(58.0) / 2),
            ),
            # One new camera frame every control step gives 50 Hz visual input.
            update_period=self.sim.dt * self.decimation * VISUAL_CONTROL_STRIDE,
            data_types=["distance_to_image_plane"],
            max_distance=3.0,
            depth_clipping_behavior="max",
        )

        # ------------------------------actions------------------------------
        self.actions.joint_pos.joint_names = self.joint_names
        self.actions.joint_pos.scale = self.action_scale

        # ------------------------------observations------------------------------
        self.observations.actor.joint_pos.params["asset_cfg"].joint_names = self.joint_names
        self.observations.actor.joint_vel.params["asset_cfg"].joint_names = self.joint_names
        self.observations.critic.joint_pos_rel.params["asset_cfg"].joint_names = self.joint_names
        self.observations.critic.joint_vel_rel.params["asset_cfg"].joint_names = self.joint_names
        self.observations.critic.body_pos_b.params["anchor_cfg"].body_names = [self.anchor_link_name]
        self.observations.critic.body_pos_b.params["body_cfg"].body_names = G1_23DOF_AMP_LINK_NAMES
        self.observations.critic.body_ori_b.params["anchor_cfg"].body_names = [self.anchor_link_name]
        self.observations.critic.body_ori_b.params["body_cfg"].body_names = G1_23DOF_AMP_LINK_NAMES
        for term_name in ("body_pos_b", "body_ori_b", "body_lin_vel_b", "body_ang_vel_b"):
            term = getattr(self.observations.amp, term_name)
            term.params["anchor_cfg"].body_names = [self.anchor_link_name]
            term.params["body_cfg"].body_names = G1_23DOF_AMP_LINK_NAMES

        # ------------------------------rewards------------------------------
        self.rewards.goal_progress.weight = 1.0
        self.rewards.track_anchor_lin_vel_xy.weight = 1.0
        self.rewards.track_anchor_angular_velocity.weight = 1.0
        self.rewards.overspeed.weight = -1.0
        self.rewards.anchor_lin_vel_z_l2.weight = -0.5

        self.rewards.foot_impact.weight = -1.0
        self.rewards.foot_impact.params["sensor_cfg"].body_names = self.foot_links
        self.rewards.foot_stumble.weight = -1.0
        self.rewards.foot_stumble.params["sensor_cfg"].body_names = self.foot_links
        self.rewards.undesired_contacts.weight = -1.0
        self.rewards.undesired_contacts.params["sensor_cfg"].body_names = "(?!.*_ankle_roll_link).*"
        self.rewards.foot_hold.weight = -3.0
        self.rewards.foot_edge.weight = -0.5
        self.rewards.foot_clearance.weight = -2.0
        self.rewards.foot_flat.weight = -300.0
        for term in (self.rewards.foot_hold, self.rewards.foot_edge, self.rewards.foot_flat):
            term.params["sensor_cfg"].body_names = self.foot_links
        # Sole sample coordinates and spacing in the ankle-roll link frame (m).
        for term in (
            self.rewards.foot_hold,
            self.rewards.foot_edge,
            self.rewards.foot_clearance,
            self.rewards.foot_flat,
        ):
            term.params["foot_cfg"].body_names = self.foot_links
            term.params.update(
                sole_local_x_start=-0.06,
                sole_local_x_spacing=0.05,
                sole_local_y_start=-0.04,
                sole_local_y_spacing=0.04,
                sole_local_z=-0.037,
            )
        self.rewards.foot_slip.weight = -0.1
        self.rewards.foot_slip.params["foot_cfg"].body_names = self.foot_links
        self.rewards.foot_slip.params["sensor_cfg"].body_names = self.foot_links
        self.rewards.foot_slip.params["sole_center_local"] = (0.04, 0.0, -0.037)
        self.rewards.standing_foot_contact.weight = -1.0
        self.rewards.standing_foot_contact.params["sensor_cfg"].body_names = self.foot_links

        self.rewards.body_ang_vel_xy_l2.weight = 0.5
        self.rewards.joint_vel_l2.weight = -1.0e-4
        self.rewards.joint_torques_l2.weight = -1.5e-7
        self.rewards.joint_torques_l2.params["asset_cfg"].joint_names = [
            ".*_hip_.*",
            ".*_knee_joint",
            ".*_ankle_.*",
        ]
        self.rewards.joint_acc_l2.weight = -2.5e-7
        self.rewards.joint_pos_limits.weight = -10.0
        self.rewards.action_rate_l2.weight = -0.01

        self.rewards.goal_progress.params["anchor_cfg"].body_names = [self.anchor_link_name]
        self.rewards.track_anchor_lin_vel_xy.params["anchor_cfg"].body_names = [self.anchor_link_name]
        self.rewards.overspeed.params["anchor_cfg"].body_names = [self.anchor_link_name]
        self.rewards.anchor_lin_vel_z_l2.params["anchor_cfg"].body_names = [self.anchor_link_name]
        self.rewards.track_anchor_angular_velocity.params["anchor_cfg"].body_names = [self.anchor_link_name]
        self.rewards.body_ang_vel_xy_l2.params["body_cfg"].body_names = [self.root_link_name]
        self.rewards.body_ang_vel_xy_l2.params["std"] = 3.14
        self.rewards.joint_pos_limits.params["asset_cfg"].joint_names = self.joint_names

        # ------------------------------events------------------------------
        self.events.reset_from_expert.params["motion_file"] = str(MOTION_DIR)
        self.events.reset_from_expert.params["root_name"] = self.root_link_name
        self.events.foot_friction.params["asset_cfg"].body_names = self.foot_links
        self.events.base_com.params["asset_cfg"].body_names = [self.anchor_link_name]
