"""Shared scene and MDP configuration for Task 1."""

import math

from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg, mdp
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import DomeLightCfg, PreviewSurfaceCfg, SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

from z_parkour.assets.robots.g1_23 import (
    G1_23DOF_ACTION_SCALE,
    G1_23DOF_CFG,
    G1_23DOF_DOF_ORDER,
)

from .mdp.commands import ParkourGoalCommandCfg
from .mdp.curriculums import SuccessGuidedTerrain
from .mdp.observations import feet_contact, feet_scan, goal_offset_xy, terrain_height_grid
from .mdp.rewards import (
    FeetSwingHeight,
    dont_wait,
    feet_gait,
    feet_orientation_contact,
    feet_slip,
    feet_y_separation,
    foot_edge,
    foot_foothold,
    foot_stumble,
    heading_error,
    soft_landing,
    track_linear_velocity,
)
from .mdp.terminations import first_goal_success_at_timeout, root_clearance_below_minimum, terrain_out_of_bounds
from .terrains.importer import Task1TerrainImporter
from .terrains.terrain_cfg import TASK1_TERRAIN_GENERATOR_CFG


@configclass
class Task1SceneCfg(InteractiveSceneCfg):
    """G1 parkour scene with contact sensors and cached terrain heights."""

    terrain = TerrainImporterCfg(
        class_type=Task1TerrainImporter,
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=TASK1_TERRAIN_GENERATOR_CFG,
        max_init_terrain_level=0,
        visual_material=PreviewSurfaceCfg(diffuse_color=(0.35, 0.38, 0.4)),
    )

    sky_light = AssetBaseCfg(
        prim_path="/World/SkyLight",
        spawn=DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75)),
    )

    robot: ArticulationCfg = G1_23DOF_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    lazy_sensor_update: bool = False

    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*",
        history_length=4,
        track_air_time=True,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Robot/.*"],
    )

    foot_terrain_contacts = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/(left|right)_ankle_roll_link",
        filter_shape_prim_expr=["/World/ground/terrain/mesh"],
    )

@configclass
class ActionsCfg:
    """Joint position targets in G1 policy order."""

    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=G1_23DOF_DOF_ORDER,
        preserve_order=True,
        use_default_offset=True,
        scale=dict(zip(G1_23DOF_DOF_ORDER, G1_23DOF_ACTION_SCALE, strict=True)),
    )


@configclass
class EventsCfg:
    """Randomize robot dynamics and the standing reset state."""

    foot_friction = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["left_ankle_roll_link", "right_ankle_roll_link"]),
            # Newton uses one friction coefficient and samples it continuously.
            "static_friction_range": (0.3, 1.2),
            "dynamic_friction_range": (0.3, 1.2),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )
    torso_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["torso_link"]),
            "mass_distribution_params": (0.9, 1.1),
            "operation": "scale",
            "distribution": "uniform",
            "recompute_inertia": True,
        },
    )

    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={
            "position_range": (1.0, 1.0),
            "velocity_range": (-1.0, 1.0),
        },
    )

    reset_root_pose = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "pose_range": {
                "x": (-0.05, 0.05),
                "y": (-0.05, 0.05),
                "yaw": (-math.radians(10.0), math.radians(10.0)),
            },
            "velocity_range": {},
        },
    )


@configclass
class CommandsCfg:
    """Body-frame velocity command pointing toward the selected terrain goal."""

    base_velocity = ParkourGoalCommandCfg(
        asset_name="robot",
        resampling_time_range=(0.0, 0.0),
        goal_hold_s=1.0,
        rel_standing_envs=0.02,
        waypoint_radius=0.30,
        forward_speed_range=(0.45, 1.0),
        slowdown_distance=1.0,
        velocity_gain=2.0,
        heading_gain=2.0,
        max_lateral_speed=0.0,
        max_yaw_rate=1.0,
        debug_vis=False,
    )


@configclass
class ObservationsCfg:
    """G1 proprioception, actor terrain scan, and privileged critic observations."""

    @configclass
    class ActorCfg(ObsGroup):
        """Five frames of proprioception in the G1 policy joint order."""

        projected_gravity = ObsTerm(
            func=mdp.projected_gravity,
            noise=Unoise(n_min=-0.05, n_max=0.05),
            delay_min_lag=0,
            delay_max_lag=1,
            delay_hold_prob=0.5,
        )
        base_ang_vel = ObsTerm(
            func=mdp.base_ang_vel,
            noise=Unoise(n_min=-0.2, n_max=0.2),
            scale=0.2,
            delay_min_lag=0,
            delay_max_lag=1,
            delay_hold_prob=0.5,
        )
        velocity = ObsTerm(
            func=mdp.generated_commands,
            params={"command_name": "base_velocity"},
        )
        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=G1_23DOF_DOF_ORDER, preserve_order=True)},
            noise=Unoise(n_min=-0.01, n_max=0.01),
            delay_min_lag=0,
            delay_max_lag=1,
            delay_hold_prob=0.5,
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=G1_23DOF_DOF_ORDER, preserve_order=True)},
            scale=0.05,
            noise=Unoise(n_min=-1.5, n_max=1.5),
            delay_min_lag=0,
            delay_max_lag=1,
            delay_hold_prob=0.5,
        )
        actions = ObsTerm(
            func=mdp.last_action
        )

        def __post_init__(self) -> None:
            self.enable_corruption = True
            self.concatenate_terms = True
            self.history_length = 5

    @configclass
    class ActorScanCfg(ObsGroup):
        """Single-frame height scan flattened for the actor MLP."""

        terrain_height = ObsTerm(
            func=terrain_height_grid,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "grid_size": (17, 11),
                "grid_spacing": 0.10,
                "nominal_height": 0.6,
            },
        )

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        """Current proprioception, foot state, local terrain, and relative goal position."""

        base_lin_vel = ObsTerm(
            func=mdp.base_lin_vel
        )
        base_ang_vel = ObsTerm(
            func=mdp.base_ang_vel,
            scale=0.2,
        )
        projected_gravity = ObsTerm(
            func=mdp.projected_gravity
        )
        velocity_commands = ObsTerm(
            func=mdp.generated_commands,
            params={"command_name": "base_velocity"},
        )
        joint_pos_rel = ObsTerm(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=G1_23DOF_DOF_ORDER, preserve_order=True)},
        )
        joint_vel_rel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=G1_23DOF_DOF_ORDER, preserve_order=True)},
            scale=0.05,
        )
        last_action = ObsTerm(
            func=mdp.last_action
        )
        terrain_height = ObsTerm(
            func=terrain_height_grid,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "grid_size": (17, 11),
                "grid_spacing": 0.10,
                "nominal_height": 0.6,
            },
        )
        feet_contact = ObsTerm(
            func=feet_contact,
            params={
                "sensor_cfg": SceneEntityCfg(
                    "foot_terrain_contacts",
                    body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
                    preserve_order=True,
                ),
                "threshold": 1.0,
            },
        )
        feet_scan = ObsTerm(
            func=feet_scan,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
                    preserve_order=True,
                ),
                # Center of the lower surface of the middle foot collision capsule.
                "sole_center_local": (0.039, 0.0, -0.035),
                "grid_size": (5, 3),
                "grid_spacing": 0.06,
            },
        )
        goal_offset_xy = ObsTerm(
            func=goal_offset_xy,
            params={"command_name": "base_velocity"},
        )

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    actor: ActorCfg = ActorCfg()
    actor_scan: ActorScanCfg = ActorScanCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class RewardsCfg:
    """Shared locomotion and parkour rewards with weights set by the experiment config."""

    track_linear_velocity = RewTerm(
        func=track_linear_velocity,
        weight=0.0,
        params={"command_name": "base_velocity", "std": 0.5},
    )
    track_angular_velocity = RewTerm(
        func=mdp.track_ang_vel_z_exp,
        weight=0.0,
        params={"command_name": "base_velocity", "std": math.sqrt(0.5)},
    )
    heading_error = RewTerm(
        func=heading_error,
        weight=0.0,
        params={"command_name": "base_velocity"},
    )
    dont_wait = RewTerm(
        func=dont_wait,
        weight=0.0,
        params={"command_name": "base_velocity"},
    )
    flat_orientation = RewTerm(
        func=mdp.flat_orientation_l2, weight=0.0
    )
    lin_vel_z = RewTerm(
        func=mdp.lin_vel_z_l2, weight=0.0
    )
    body_ang_vel = RewTerm(
        func=mdp.ang_vel_xy_l2, weight=0.0
    )
    joint_vel = RewTerm(
        func=mdp.joint_vel_l2, weight=0.0
    )
    joint_acc = RewTerm(
        func=mdp.joint_acc_l2, weight=0.0
    )
    dof_pos_limits = RewTerm(
        func=mdp.joint_pos_limits, weight=0.0
    )
    action_rate_l2 = RewTerm(
        func=mdp.action_rate_l2, weight=0.0
    )
    upper_body_pose = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=0.0,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=["waist_yaw_joint", ".*_shoulder_.*", ".*_elbow_joint", ".*_wrist_roll_joint"],
            ),
        },
    )

    gait = RewTerm(
        func=feet_gait,
        weight=0.0,
        params={
            "sensor_cfg": SceneEntityCfg(
                "foot_terrain_contacts",
                body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
                preserve_order=True,
            ),
            "command_name": "base_velocity",
            "period": 1.0,
            "offset": (0.0, 0.5),
            "stance_ratio": 0.55,
            "contact_threshold": 1.0,
            "command_threshold": 0.05,
        },
    )
    foot_swing_height = RewTerm(
        func=FeetSwingHeight,
        weight=0.0,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
                preserve_order=True,
            ),
            "sensor_cfg": SceneEntityCfg(
                "foot_terrain_contacts",
                body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
                preserve_order=True,
            ),
            "command_name": "base_velocity",
            "sole_center_local": (0.039, 0.0, -0.035),
            "target_height": 0.10,
            "contact_threshold": 1.0,
            "command_threshold": 0.05,
        },
    )
    soft_landing = RewTerm(
        func=soft_landing,
        weight=0.0,
        params={
            "sensor_cfg": SceneEntityCfg("foot_terrain_contacts"),
            "command_name": "base_velocity",
            "contact_threshold": 1.0,
            "command_threshold": 0.05,
        },
    )
    feet_y_separation = RewTerm(
        func=feet_y_separation,
        weight=0.0,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
                preserve_order=True,
            ),
            "min_distance": 0.10,
        },
    )
    feet_slip = RewTerm(
        func=feet_slip,
        weight=0.0,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
                preserve_order=True,
            ),
            "sensor_cfg": SceneEntityCfg(
                "foot_terrain_contacts",
                body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
                preserve_order=True,
            ),
            "sole_center_local": (0.039, 0.0, -0.035),
            "contact_threshold": 1.0,
        },
    )
    feet_orientation_contact = RewTerm(
        func=feet_orientation_contact,
        weight=0.0,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
                preserve_order=True,
            ),
            "sensor_cfg": SceneEntityCfg(
                "foot_terrain_contacts",
                body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
                preserve_order=True,
            ),
        },
    )
    foot_edge = RewTerm(
        func=foot_edge,
        weight=0.0,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", body_names=["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True
            ),
            "sensor_cfg": SceneEntityCfg(
                "foot_terrain_contacts",
                body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
                preserve_order=True,
            ),
            "sole_center_local": (0.039, 0.0, -0.035),
            "sole_size": (0.19, 0.06),
            "contact_threshold": 1.0,
            "speed_for_max_penalty": 0.5,
        },
    )
    foot_foothold = RewTerm(
        func=foot_foothold,
        weight=0.0,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", body_names=["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True
            ),
            "sensor_cfg": SceneEntityCfg(
                "foot_terrain_contacts",
                body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
                preserve_order=True,
            ),
            "sole_center_local": (0.039, 0.0, -0.035),
            "sole_size": (0.19, 0.06),
            "support_tolerance": 0.05,
            "contact_threshold": 1.0,
        },
    )
    foot_stumble = RewTerm(
        func=foot_stumble,
        weight=0.0,
        params={
            "sensor_cfg": SceneEntityCfg("foot_terrain_contacts"),
            "min_horizontal_force": 20.0,
            "horizontal_to_vertical_ratio": 2.0,
        },
    )
    self_collisions = RewTerm(
        func=mdp.self_collision_cost,
        weight=0.0,
        params={"sensor_cfg": SceneEntityCfg("contact_forces"), "threshold": 10.0},
    )
    termination = RewTerm(
        func=mdp.is_terminated, weight=0.0
    )


@configclass
class TerminationsCfg:
    """End episodes on time limit, falls, or departure from the assigned tile."""

    time_out = DoneTerm(
        func=mdp.time_out,
        time_out=True,
    )
    bad_orientation = DoneTerm(
        func=mdp.bad_orientation,
        params={"limit_angle": math.radians(40.0)},
    )
    low_root_clearance = DoneTerm(
        func=root_clearance_below_minimum,
        params={"asset_cfg": SceneEntityCfg("robot"), "minimum_height": 0.25},
    )
    terrain_out_of_bounds = DoneTerm(
        func=terrain_out_of_bounds,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    first_goal_success: DoneTerm | None = None


@configclass
class CurriculumCfg:
    """Adjust terrain assignment from completed goal-tracking episodes."""

    terrain_levels = CurrTerm(
        func=SuccessGuidedTerrain,
        params={"window": 16, "target": 0.8, "neighbor": 0.25, "group_adapt": 0.25, "resample_terrain": True},
    )


@configclass
class Task1EnvCfg(ManagerBasedRLEnvCfg):
    """Task 1 timing and signals on the G1 and terrain scene."""

    scene: Task1SceneCfg = Task1SceneCfg(
        num_envs=4096,
        env_spacing=2.5,
    )
    actions: ActionsCfg = ActionsCfg()
    events: EventsCfg = EventsCfg()
    commands: CommandsCfg = CommandsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    rewards: RewardsCfg = RewardsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()
    sim: SimulationCfg = SimulationCfg(
        dt=0.005,
        physics=NewtonCfg(solver_cfg=MJWarpSolverCfg(nconmax=128, use_mujoco_contacts=False)),
    )
    decimation: int = 4
    episode_length_s: float = 15.0

    def __post_init__(self) -> None:
        self.sim.render_interval = self.decimation
        self.scene.contact_forces.history_length = self.decimation
        self.scene.foot_terrain_contacts.history_length = self.decimation + 1

    def play_mode(self) -> None:
        """Keep each environment on its sampled tile while collecting success statistics."""
        super().play_mode()
        self.scene.terrain.max_init_terrain_level = None
        self.curriculum.terrain_levels.params["resample_terrain"] = False
        self.commands.base_velocity.rel_standing_envs = 0.0
        self.terminations.first_goal_success = DoneTerm(
            func=first_goal_success_at_timeout, time_out=True, params={"command_name": "base_velocity"}
        )
