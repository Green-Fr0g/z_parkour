"""Shared manager-based Parkour environment (robot-agnostic).

The robot-specific subclasses in ``config/<robot>/`` bind the asset, the ordered
joints/links, the camera mount, the expert motion directory, and the reward weights.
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
from isaaclab.sensors import ContactSensorCfg, MultiMeshRayCasterCameraCfg, patterns
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR

from . import mdp
from .terrains.importer import ParkourTerrainImporter
from .terrains.terrain_cfg import PARKOUR_TILE_TERRAINS_CFG


@configclass
class SceneCfg(InteractiveSceneCfg):
    """Parkour tile terrain with a torso-mounted depth camera."""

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
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.35, 0.38, 0.4)),
    )
    robot: ArticulationCfg = MISSING
    depth_camera = MultiMeshRayCasterCameraCfg(
        prim_path=MISSING,
        mesh_prim_paths=[
            "/World/ground",
            MultiMeshRayCasterCameraCfg.RaycastTargetCfg(
                prim_expr="{ENV_REGEX_NS}/Robot/.*/visuals", track_mesh_transforms=True
            ),
        ],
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
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=4)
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
        forward_speed_range=(0.45, 1.00),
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
        params={"asset_cfg": SceneEntityCfg("robot"), "friction_range": (0.3, 1.2)},
    )
    base_com = EventTerm(
        func=mdp.randomize_torso_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "com_range": {"x": (-0.025, 0.025), "y": (-0.05, 0.05), "z": (-0.05, 0.05)},
        },
    )
    encoder_bias = EventTerm(
        func=mdp.randomize_encoder_bias,
        mode="startup",
        params={"asset_cfg": SceneEntityCfg("robot"), "bias_range": (-0.01, 0.01)},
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
    """Proprioception, world-model state, velocity goal, waypoint, and vision."""

    @configclass
    class ActorCfg(ObsGroup):
        """Proprioception in policy joint order."""

        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        joint_pos = ObsTerm(
            func=mdp.biased_joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"], preserve_order=True)},
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"], preserve_order=True)},
        )
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class WaypointCfg(ObsGroup):
        """Active parkour waypoint with forward speed and yaw rate limits."""

        target = ObsTerm(func=mdp.parkour_waypoint, params={"command_name": "base_velocity"})

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class TimedGoalCfg(ObsGroup):
        target = ObsTerm(func=mdp.timed_goal, params={"command_name": "base_velocity"})

    @configclass
    class GoalCfg(ObsGroup):
        """Commanded planar velocity and yaw rate."""

        velocity = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class GenCoordStateCfg(ObsGroup):
        """Floating-base and joint state in the configured joint order."""

        state = ObsTerm(
            func=mdp.gencoord_state,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"], preserve_order=True)},
        )

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class MaxCoordStateCfg(ObsGroup):
        """Tracked link poses and velocities in the robot-specific link order."""

        state = ObsTerm(
            func=mdp.maxcoord_state,
            params={"asset_cfg": SceneEntityCfg("robot", body_names=[".*"], preserve_order=True)},
        )

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class VisionCfg(ObsGroup):
        """Cropped single-channel depth normalized to [0, 1]."""

        depth = ObsTerm(
            func=mdp.DepthImage,
            params={"sensor_cfg": SceneEntityCfg("depth_camera"), "crop": (9, 9, 14, 14), "depth_range": (0.3, 2.0)},
        )
        depth_hiw = depth.replace(
            func=mdp.HiwDepthImage,
            params={
                **depth.params,
                "noise_std": 0.01,
                "patch_hw": (3, 5),
                "patch_probability": 0.1,
                "blur_kernel_size": 3,
                "blur_sigma": 0.8,
                "dropout_probability": 0.01,
                "dropout_mean": 0.5,
                "dropout_std": 0.2,
            },
        )

        def __post_init__(self) -> None:
            self.concatenate_terms = False

    actor: ActorCfg = ActorCfg()
    full_state: GenCoordStateCfg | MaxCoordStateCfg = GenCoordStateCfg()
    goal: GoalCfg = GoalCfg()
    vision: VisionCfg = VisionCfg()

    timed_goal: TimedGoalCfg = TimedGoalCfg()
    waypoint: WaypointCfg = WaypointCfg()


@configclass
class RewardsCfg:
    """Velocity tracking and regularization terms available to the world model."""

    foothold = RewTerm(
        func=mdp.foothold,
        weight=0.0,
        params={
            "foot_cfg": SceneEntityCfg("robot", preserve_order=True),
            "sensor_cfg": SceneEntityCfg("contact_forces", preserve_order=True),
        },
    )
    slip = RewTerm(
        func=mdp.foot_slip,
        weight=0.0,
        params={
            "command_name": "base_velocity",
            "foot_cfg": SceneEntityCfg("robot", preserve_order=True),
            "sensor_cfg": SceneEntityCfg("contact_forces", preserve_order=True),
        },
    )
    still = RewTerm(
        func=mdp.standing_foot_contact,
        weight=0.0,
        params={"command_name": "base_velocity", "sensor_cfg": SceneEntityCfg("contact_forces", preserve_order=True)},
    )
    track_lin_vel_xy = RewTerm(
        func=mdp.track_anchor_lin_vel_xy,
        weight=0.0,
        params={"std": 1.0, "command_name": "base_velocity", "anchor_cfg": SceneEntityCfg("robot")},
    )
    track_ang_vel_z = RewTerm(
        func=mdp.track_anchor_angular_velocity,
        weight=0.0,
        params={"std": 1.0, "command_name": "base_velocity", "anchor_cfg": SceneEntityCfg("robot")},
    )
    body_ang_vel_xy_l2 = RewTerm(
        func=mdp.body_ang_vel_xy_l2, weight=0.0, params={"std": 1.0, "body_cfg": SceneEntityCfg("robot")}
    )
    joint_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=0.0)
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=0.0)
    joint_pos_limits = RewTerm(
        func=mdp.joint_pos_limits,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"], preserve_order=True)},
    )


@configclass
class TerminationsCfg:
    """End an episode at the time limit, out of bounds, or when the root tilts too far."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    terrain_out_bound = DoneTerm(func=mdp.terrain_out_of_bounds, time_out=True, params={"distance_buffer": 2.0})
    bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": math.radians(70.0)})


@configclass
class CurriculumCfg:
    """Adjust tile difficulty when an episode ends."""

    terrain_levels = CurrTerm(
        func=mdp.SuccessGuidedTerrain,
        params={"window": 16, "target": 0.8, "neighbor": 0.25, "group_adapt": 0.25},
    )


@configclass
class ParkourEnvCfg(ManagerBasedRLEnvCfg):
    """Parkour depth-visual locomotion with a generalized-coordinate world-model state."""

    scene: SceneCfg = SceneCfg(num_envs=4096, env_spacing=2.5)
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
        self.episode_length_s = 20.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics = mdp.ComplexPhysicsCfg()
        self.sim.physics_material = self.scene.terrain.physics_material
        self.viewer.eye = (1.5, 1.5, 1.5)
        self.viewer.origin_type = "asset_root"
        self.viewer.asset_name = "robot"

    def play_mode(self) -> None:
        """Use the tile goal command with fixed startup randomization during playback."""
        super().play_mode()
        self.scene.num_envs = 20
        self.curriculum.terrain_levels = None
        self.events.foot_friction.params["friction_range"] = (0.75, 0.75)
        self.events.base_com.params["com_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0)}
        self.events.encoder_bias.params["bias_range"] = (0.0, 0.0)


@configclass
class ParkourMaxCoordEnvCfg(ParkourEnvCfg):
    """Parkour locomotion with a maximal-coordinate world-model state."""

    observations: ObservationsCfg = ObservationsCfg(full_state=ObservationsCfg.MaxCoordStateCfg())
