"""Bind the G1 23-DOF asset, depth camera, state order, expert motions, and reward weights."""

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


@configclass
class G1_23DOFParkourEnvCfg(ParkourEnvCfg):
    """G1 23-DOF Parkour locomotion with generalized-coordinate observations."""

    joint_names = G1_23DOF_DOF_ORDER
    amp_body_names = G1_23DOF_AMP_LINK_NAMES
    anchor_link_name = G1_23DOF_ANCHOR_LINK_NAME
    root_link_name = G1_23DOF_ROOT_LINK_NAME
    foot_links: list[str] = ["left_ankle_roll_link", "right_ankle_roll_link"]
    action_scale = G1_23DOF_ACTION_SCALE

    def __post_init__(self) -> None:
        super().__post_init__()

        # ------------------------------scene------------------------------
        self.scene.robot = G1_23DOF_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

        self.scene.depth_camera = MultiMeshRayCasterCameraCfg(
            prim_path="{ENV_REGEX_NS}/Robot/torso_link",
            # The head shell shares the torso rigid body.
            mesh_prim_paths=[
                self.scene.terrain.prim_path,
                MultiMeshRayCasterCameraCfg.RaycastTargetCfg(
                    prim_expr="{ENV_REGEX_NS}/Robot/(?!torso_link/)[^/]+/visuals", track_mesh_transforms=True
                ),
                MultiMeshRayCasterCameraCfg.RaycastTargetCfg(
                    prim_expr="{ENV_REGEX_NS}/Robot/torso_link/visuals/torso_link_23dof_rev_1_0",
                    track_mesh_transforms=True,
                ),
                MultiMeshRayCasterCameraCfg.RaycastTargetCfg(
                    prim_expr="{ENV_REGEX_NS}/Robot/torso_link/visuals/logo_link", track_mesh_transforms=True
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
            update_period=1.0 / 50.0,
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
        wm = self.observations.world_model
        wm.state.params["asset_cfg"].joint_names = self.joint_names
        wm.foot_contact.params["sensor_cfg"].body_names = self.foot_links
        wm.foot_contact_force.params["sensor_cfg"].body_names = self.foot_links

        # ------------------------------rewards------------------------------
        self.rewards.foothold.weight = -3.0
        self.rewards.foothold.params["foot_cfg"].body_names = self.foot_links
        self.rewards.foothold.params["sensor_cfg"].body_names = self.foot_links
        # Sole sample coordinates and spacing in the ankle-roll link frame (m).
        self.rewards.foothold.params["sole_local_x_start"] = -0.06
        self.rewards.foothold.params["sole_local_x_spacing"] = 0.05
        self.rewards.foothold.params["sole_local_y_start"] = -0.04
        self.rewards.foothold.params["sole_local_y_spacing"] = 0.04
        self.rewards.foothold.params["sole_local_z"] = -0.037
        self.rewards.slip.weight = -0.1
        self.rewards.slip.params["foot_cfg"].body_names = self.foot_links
        self.rewards.slip.params["sensor_cfg"].body_names = self.foot_links
        self.rewards.slip.params["sole_center_local"] = (0.04, 0.0, -0.037)
        self.rewards.still.weight = -1.0
        self.rewards.still.params["sensor_cfg"].body_names = self.foot_links
        self.rewards.track_lin_vel_xy.weight = 1.0
        self.rewards.track_ang_vel_z.weight = 1.0
        self.rewards.body_ang_vel_xy_l2.weight = 0.5
        self.rewards.joint_acc_l2.weight = -2.5e-7
        self.rewards.joint_pos_limits.weight = -10.0
        self.rewards.action_rate_l2.weight = -0.01

        self.rewards.track_lin_vel_xy.params["anchor_cfg"].body_names = [self.anchor_link_name]
        self.rewards.track_ang_vel_z.params["anchor_cfg"].body_names = [self.anchor_link_name]
        self.rewards.body_ang_vel_xy_l2.params["body_cfg"].body_names = [self.root_link_name]
        self.rewards.body_ang_vel_xy_l2.params["std"] = 3.14
        self.rewards.joint_pos_limits.params["asset_cfg"].joint_names = self.joint_names

        # ------------------------------events------------------------------
        self.events.reset_from_expert.params["motion_file"] = str(MOTION_DIR)
        self.events.reset_from_expert.params["root_name"] = self.root_link_name
        self.events.foot_friction.params["asset_cfg"].body_names = self.foot_links
        self.events.base_com.params["asset_cfg"].body_names = [self.anchor_link_name]
