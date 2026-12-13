"""Shared manager-based Parkour environment (robot-agnostic).

The robot-specific subclasses in ``config/<robot>/`` bind the asset, the ordered
joints/links, the depth camera, and the reward weights.
"""

import math
from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, MultiMeshRayCasterCameraCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from . import mdp
from .terrains.importer import ParkourTerrainImporter
from .terrains.terrain_cfg import PARKOUR_TILE_TERRAINS_CFG


@configclass
class SceneCfg(InteractiveSceneCfg):
    """Parkour tile terrain with a robot-specific depth camera."""

    terrain = TerrainImporterCfg(
        class_type=ParkourTerrainImporter,
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=PARKOUR_TILE_TERRAINS_CFG,
        max_init_terrain_level=10,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        visual_material=sim_utils.PreviewSurfaceCfg(
            diffuse_color=(0.35, 0.38, 0.4),
        ),
    )
    robot: ArticulationCfg = MISSING
    depth_camera: MultiMeshRayCasterCameraCfg = MISSING
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*",
        update_period=0.0,
    )
    lazy_sensor_update: bool = False
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAACLAB_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )


@configclass
class CommandsCfg:
    """Body-frame velocity command pointing toward the current tile's target."""

    base_velocity = mdp.ParkourGoalCommandCfg(
        asset_name="robot",
        rel_standing_envs=0.02,
        debug_vis=False,
        waypoint_radius=0.30,
        forward_speed_range=(0.45, 0.80),
        slowdown_distance=1.0,
        velocity_gain=2.0,
        heading_gain=2.0,
        max_lateral_speed=0.0,
        max_yaw_rate=1.0,
    )


@configclass
class ActionsCfg:
    """Joint position control in policy joint order, with encoder bias."""

    joint_pos = mdp.BiasedJointPositionActionCfg(
        asset_name="robot",
        joint_names=[".*"],
        preserve_order=True,
        use_default_offset=True,
    )


@configclass
class EventsCfg:
    """Camera mount, dynamics randomization, and expert-frame reset."""

    camera_mount = EventTerm(
        func=mdp.randomize_camera_mount,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("depth_camera"),
            "pose_range": {
                "x": (-0.01, 0.01),
                "y": (-0.01, 0.01),
                "z": (-0.01, 0.01),
                "roll": (-math.radians(2), math.radians(2)),
                "pitch": (-math.radians(2), math.radians(2)),
                "yaw": (-math.radians(2), math.radians(2)),
            },
        },
    )
    foot_friction = EventTerm(
        func=mdp.randomize_foot_friction,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "friction_range": (0.3, 1.2),
        },
    )
    base_com = EventTerm(
        func=mdp.randomize_torso_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "com_range": {
                "x": (-0.025, 0.025),
                "y": (-0.05, 0.05),
                "z": (-0.05, 0.05),
            },
        },
    )
    encoder_bias = EventTerm(
        func=mdp.randomize_encoder_bias,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "bias_range": (-0.01, 0.01),
        },
    )
    reset_from_expert = EventTerm(
        func=mdp.ResetFromExpertMotion,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "motion_file": MISSING,
            "root_name": MISSING,
            "exclude_motion_names": (),
        },
    )


@configclass
class ObservationsCfg:
    """Proprioception, velocity commands, depth images, terrain heights, and AMP motion features."""

    @configclass
    class ActorCfg(ObsGroup):
        """Proprioception in policy joint order."""

        projected_gravity = ObsTerm(
            func=mdp.projected_gravity,
            noise=Unoise(n_min=-0.05, n_max=0.05),
        )
        base_ang_vel = ObsTerm(
            func=mdp.base_ang_vel,
            scale=0.2,
            noise=Unoise(n_min=-0.2, n_max=0.2),
        )
        velocity = ObsTerm(
            func=mdp.generated_commands,
            params={
                "command_name": "base_velocity",
            },
        )
        joint_pos = ObsTerm(
            func=mdp.biased_joint_pos_rel,
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=[".*"], preserve_order=True),
            },
            noise=Unoise(n_min=-0.01, n_max=0.01),
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=[".*"], preserve_order=True),
            },
            scale=0.05,
            noise=Unoise(n_min=-1.5, n_max=1.5),
        )
        actions = ObsTerm(
            func=mdp.last_action,
        )

        def __post_init__(self) -> None:
            self.enable_corruption = True
            self.concatenate_terms = True
            self.history_length = 5

    @configclass
    class CriticCfg(ObsGroup):
        base_lin_vel = ObsTerm(
            func=mdp.base_lin_vel,
        )
        base_ang_vel = ObsTerm(
            func=mdp.base_ang_vel,
            scale=0.2,
        )
        projected_gravity = ObsTerm(
            func=mdp.projected_gravity,
        )
        velocity_commands = ObsTerm(
            func=mdp.generated_commands,
            params={
                "command_name": "base_velocity",
            },
        )
        joint_pos_rel = ObsTerm(
            func=mdp.joint_pos_rel,
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=[".*"], preserve_order=True),
            },
        )
        joint_vel_rel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=[".*"], preserve_order=True),
            },
            scale=0.05,
        )
        last_action = ObsTerm(
            func=mdp.last_action,
        )
        body_pos_b = ObsTerm(
            func=mdp.robot_body_pos_b,
            params={
                "anchor_cfg": SceneEntityCfg("robot", preserve_order=True),
                "body_cfg": SceneEntityCfg("robot", preserve_order=True),
            },
        )
        body_ori_b = ObsTerm(
            func=mdp.robot_body_ori_b,
            params={
                "anchor_cfg": SceneEntityCfg("robot", preserve_order=True),
                "body_cfg": SceneEntityCfg("robot", preserve_order=True),
            },
        )
        terrain_height = ObsTerm(
            func=mdp.terrain_height_grid,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "grid_size": (17, 11),
                "grid_spacing": 0.1,
                "nominal_height": 0.6,
            },
        )

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class VisionCfg(ObsGroup):
        depth = ObsTerm(
            func=mdp.HiwDepthImage,
            params={
                "sensor_cfg": SceneEntityCfg("depth_camera"),
                # Shift the 18-row window down to keep nearby step edges in view.
                "crop": (15, 3, 14, 14),
                "depth_range": (0.3, 2.0),
                "noise_std": 0.01,
                "patch_hw": (3, 5),
                "patch_probability": 0.1,
                "blur_kernel_size": 3,
                "blur_sigma": 0.8,
                "dropout_probability": 0.01,
                "dropout_mean": 0.5,
                "dropout_std": 0.2,
                "frames": 8,
                "stride": 5,
            },
            delay_min_lag=0,
            delay_max_lag=3,
        )

        def __post_init__(self) -> None:
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class AmpCfg(ObsGroup):
        # Keep the term order aligned with RSL-RL's AMPLoader.
        body_pos_b = ObsTerm(
            func=mdp.robot_body_pos_b,
            params={
                "anchor_cfg": SceneEntityCfg("robot"),
                "body_cfg": SceneEntityCfg("robot", preserve_order=True),
            },
        )
        body_ori_b = ObsTerm(
            func=mdp.robot_body_ori_b,
            params={
                "anchor_cfg": SceneEntityCfg("robot"),
                "body_cfg": SceneEntityCfg("robot", preserve_order=True),
            },
        )
        body_lin_vel_b = ObsTerm(
            func=mdp.robot_body_lin_vel_b,
            params={
                "anchor_cfg": SceneEntityCfg("robot"),
                "body_cfg": SceneEntityCfg("robot", preserve_order=True),
            },
        )
        body_ang_vel_b = ObsTerm(
            func=mdp.robot_body_ang_vel_b,
            params={
                "anchor_cfg": SceneEntityCfg("robot"),
                "body_cfg": SceneEntityCfg("robot", preserve_order=True),
            },
        )

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    actor: ActorCfg = ActorCfg()
    critic: CriticCfg = CriticCfg()
    vision: VisionCfg = VisionCfg()
    amp: AmpCfg = AmpCfg()


@configclass
class RewardsCfg:
    """Task tracking, foot contact, body stability, and joint regularization rewards."""

    # Task and velocity tracking.
    track_anchor_lin_vel_xy = RewTerm(
        func=mdp.track_anchor_lin_vel_xy,
        weight=0.0,
        params={
            "std": 0.5,
            "command_name": "base_velocity",
            "anchor_cfg": SceneEntityCfg("robot"),
        },
    )
    track_anchor_angular_velocity = RewTerm(
        func=mdp.track_anchor_angular_velocity,
        weight=0.0,
        params={
            "std": 1.0,
            "command_name": "base_velocity",
            "anchor_cfg": SceneEntityCfg("robot"),
        },
    )
    goal_progress = RewTerm(
        func=mdp.goal_progress,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "anchor_cfg": SceneEntityCfg("robot"),
            "min_normalization_speed": 0.20,
        },
    )
    overspeed = RewTerm(
        func=mdp.overspeed,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "anchor_cfg": SceneEntityCfg("robot"),
            "speed_margin": 0.10,
            "saturation_range": 0.40,
        },
    )
    anchor_lin_vel_z_l2 = RewTerm(
        func=mdp.anchor_lin_vel_z_l2,
        weight=0.0,
        params={"anchor_cfg": SceneEntityCfg("robot")},
    )
    # Foot contact, support, and swing.
    foot_impact = RewTerm(
        func=mdp.foot_impact,
        weight=0.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", preserve_order=True),
            "threshold": 450.0,
        },
    )
    foot_stumble = RewTerm(
        func=mdp.foot_stumble,
        weight=0.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", preserve_order=True),
            "horizontal_to_vertical_ratio": 4.0,
        },
    )
    foot_flat_ori = RewTerm(
        func=mdp.foot_flat_ori,
        weight=0.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", preserve_order=True),
            "sensor_cfg": SceneEntityCfg("contact_forces", preserve_order=True),
            "threshold": 1.0,
        },
    )
    foot_hold = RewTerm(
        func=mdp.foot_hold,
        weight=0.0,
        params={
            "foot_cfg": SceneEntityCfg("robot", preserve_order=True),
            "sensor_cfg": SceneEntityCfg("contact_forces", preserve_order=True),
        },
    )
    foot_edge = RewTerm(
        func=mdp.foot_edge,
        weight=0.0,
        params={
            "foot_cfg": SceneEntityCfg("robot", preserve_order=True),
            "sensor_cfg": SceneEntityCfg("contact_forces", preserve_order=True),
        },
    )
    foot_clearance = RewTerm(
        func=mdp.foot_clearance,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "foot_cfg": SceneEntityCfg("robot", preserve_order=True),
            "clearance_target": 0.10,
            "command_threshold": 0.05,
        },
    )
    foot_flat = RewTerm(
        func=mdp.foot_flat,
        weight=0.0,
        params={
            "foot_cfg": SceneEntityCfg("robot", preserve_order=True),
            "sensor_cfg": SceneEntityCfg("contact_forces", preserve_order=True),
        },
    )
    foot_slip = RewTerm(
        func=mdp.foot_slip,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "foot_cfg": SceneEntityCfg("robot", preserve_order=True),
            "sensor_cfg": SceneEntityCfg("contact_forces", preserve_order=True),
        },
    )
    standing_foot_contact = RewTerm(
        func=mdp.standing_foot_contact,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces", preserve_order=True),
        },
    )
    # Body stability and joint regularization.
    body_ang_vel_xy_l2 = RewTerm(
        func=mdp.body_ang_vel_xy_l2,
        weight=0.0,
        params={
            "std": 1.0,
            "body_cfg": SceneEntityCfg("robot"),
        },
    )
    joint_pos_limits = RewTerm(
        func=mdp.joint_pos_limits,
        weight=0.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*"], preserve_order=True),
        },
    )
    joint_vel_l2 = RewTerm(
        func=mdp.joint_vel_l2,
        weight=0.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*"]),
        },
    )
    joint_torques_l2 = RewTerm(
        func=mdp.joint_torques_l2,
        weight=0.0,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    joint_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=0.0)
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=0.0)
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=0.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces"),
            "threshold": 1.0,
        },
    )


@configclass
class TerminationsCfg:
    """End an episode on time limit, terrain exit, excessive tilt, or a fall into a gap."""

    time_out = DoneTerm(
        func=mdp.time_out,
        time_out=True,
    )
    terrain_out_bound = DoneTerm(
        func=mdp.terrain_out_of_bounds,
        time_out=True,
        params={
            "distance_buffer": 2.0,
        },
    )
    bad_orientation = DoneTerm(
        func=mdp.bad_orientation,
        time_out=False,
        params={
            "limit_angle": math.radians(40.0),
        },
    )
    # fallen_into_gap = DoneTerm(
    #     func=mdp.fallen_into_gap,
    #     time_out=False,
    #     params={
    #         "asset_cfg": SceneEntityCfg("robot"),
    #         "min_hole_clearance": 0.3,
    #     },
    # )


@configclass
class CurriculumCfg:
    """Adjust tile difficulty when an episode ends."""

    terrain_levels = CurrTerm(
        func=mdp.SuccessGuidedTerrain,
        params={
            "window": 16,
            "target": 0.8,
            "neighbor": 0.25,
            "group_adapt": 0.25,
        },
    )


@configclass
class ParkourEnvCfg(ManagerBasedRLEnvCfg):
    """Depth-visual Parkour locomotion."""

    scene: SceneCfg = SceneCfg(
        num_envs=4096,
        env_spacing=2.5,
    )
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    events: EventsCfg = EventsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self) -> None:
        self.compute_final_obs = True
        self.decimation = 4
        self.episode_length_s = 15.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics = mdp.ComplexPhysicsCfg()
        self.sim.physics_material = self.scene.terrain.physics_material
        self.scene.contact_forces.history_length = self.decimation
        self.viewer.eye = (1.5, 1.5, 1.5)
        self.viewer.origin_type = "asset_root"
        self.viewer.asset_name = "robot"

    def play_mode(self) -> None:
        """Use the tile goal command with fixed startup randomization during playback."""
        super().play_mode()
        self.scene.num_envs = 20
        self.curriculum.terrain_levels = None
        self.events.foot_friction.params["friction_range"] = (0.75, 0.75)
        self.events.base_com.params["com_range"] = {
            "x": (0.0, 0.0),
            "y": (0.0, 0.0),
            "z": (0.0, 0.0),
        }
        self.events.encoder_bias.params["bias_range"] = (0.0, 0.0)
