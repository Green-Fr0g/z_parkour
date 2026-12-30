"""Shared scene, observations, rewards, and timing for Task 2 motion tracking."""

from __future__ import annotations

from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg, mdp
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise
from isaaclab_newton.sensors import NewtonRaycastSensorCfg

from z_parkour.assets import Z_PARKOUR_ASSETS_DIR
from z_parkour.assets.robots.g1_23 import (
    G1_23DOF_ACTION_SCALE,
    G1_23DOF_ANCHOR_LINK_NAME,
    G1_23DOF_CFG,
    G1_23DOF_DOF_ORDER,
    G1_23DOF_IMU_OFFSET,
)

from . import mdp
from .terrains.terrains import compute_clip_offsets, terrain_assets_from_json

TRACKER_LINK_NAMES = [
    "pelvis",
    "torso_link",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_roll_rubber_hand",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_roll_rubber_hand",
]

LIMB_END_LINK_NAMES = [
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "left_wrist_roll_rubber_hand",
    "right_wrist_roll_rubber_hand",
]


@configclass
class Task2SceneCfg(InteractiveSceneCfg):
    """Flat ground with manually placed terrain objects and the G1 robot."""

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
    )
    robot: ArticulationCfg = G1_23DOF_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    # 手工摆放的地形几何体不在此处声明：实验配置按数量动态挂载为
    # terrain_object_0、terrain_object_1、…，场景会枚举实例上的全部资产字段。
    sky_light = AssetBaseCfg(
        prim_path="/World/SkyLight",
        spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75)),
    )

    lazy_sensor_update: bool = False

    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*",
        history_length=4,
        track_air_time=True,
        force_threshold=10.0,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Robot/.*"],
    )

    height_scanner = NewtonRaycastSensorCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Robot/{G1_23DOF_ANCHOR_LINK_NAME}",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.5)),
        pattern_cfg=patterns.GridPatternCfg(resolution=0.15, size=[1.2, 1.0]),
        update_period=0.02,
        max_distance=1.5,
        debug_vis=False,
        mesh_prim_paths=[],
    )


@configclass
class ActionsCfg:
    """Target joint positions with the default-offset action term."""

    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=G1_23DOF_DOF_ORDER,
        preserve_order=True,
        use_default_offset=True,
        scale=dict(zip(G1_23DOF_DOF_ORDER, G1_23DOF_ACTION_SCALE)),
    )


@configclass
class CommandsCfg:
    """Reference motion command."""

    motion = mdp.MotionCommandCfg(
        asset_name="robot",
        resampling_time_range=(1.0e9, 1.0e9),
        debug_vis=True,
        anchor_body_name=G1_23DOF_ANCHOR_LINK_NAME,
        body_names=TRACKER_LINK_NAMES,
        joint_names=G1_23DOF_DOF_ORDER,
        pose_range={
            "x": (-0.05, 0.05),
            "y": (-0.05, 0.05),
            "z": (-0.01, 0.01),
            "roll": (-0.1, 0.1),
            "pitch": (-0.1, 0.1),
            "yaw": (-0.2, 0.2),
        },
        velocity_range={
            "x": (-0.5, 0.5),
            "y": (-0.5, 0.5),
            "z": (-0.2, 0.2),
            "roll": (-0.52, 0.52),
            "pitch": (-0.52, 0.52),
            "yaw": (-0.78, 0.78),
        },
        joint_position_range=(-0.1, 0.1),
    )


@configclass
class ObservationsCfg:
    """Reference state, goal window, proprioception, and height scan."""

    @configclass
    class PolicyCfg(ObsGroup):
        command = ObsTerm(func=mdp.generated_commands, params={"command_name": "motion"})

        motion_anchor_pos_b = ObsTerm(
            func=mdp.motion_anchor_pos_b, params={"command_name": "motion"}, noise=Unoise(n_min=-0.25, n_max=0.25)
        )

        motion_anchor_ori_b = ObsTerm(
            func=mdp.motion_anchor_ori_b, params={"command_name": "motion"}, noise=Unoise(n_min=-0.05, n_max=0.05)
        )

        motion_goal_joint_window = ObsTerm(func=mdp.motion_goal_joint_window, params={"command_name": "motion"})

        motion_goal_anchor_ori_b = ObsTerm(func=mdp.motion_goal_anchor_ori_b, params={"command_name": "motion"})

        base_lin_vel = ObsTerm(
            func=mdp.imu_lin_vel_b,
            params={"offset": G1_23DOF_IMU_OFFSET},
            noise=Unoise(n_min=-0.5, n_max=0.5),
        )

        base_ang_vel = ObsTerm(func=mdp.imu_ang_vel_b, noise=Unoise(n_min=-0.2, n_max=0.2))

        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=G1_23DOF_DOF_ORDER, preserve_order=True)},
            noise=Unoise(n_min=-0.01, n_max=0.01),
        )

        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=G1_23DOF_DOF_ORDER, preserve_order=True)},
            noise=Unoise(n_min=-0.5, n_max=0.5),
        )

        actions = ObsTerm(func=mdp.last_action)

        height_scan = ObsTerm(
            func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            noise=Unoise(n_min=-0.05, n_max=0.05),
        )

        def __post_init__(self) -> None:
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        command = ObsTerm(func=mdp.generated_commands, params={"command_name": "motion"})

        motion_anchor_pos_b = ObsTerm(func=mdp.motion_anchor_pos_b, params={"command_name": "motion"})

        motion_anchor_ori_b = ObsTerm(func=mdp.motion_anchor_ori_b, params={"command_name": "motion"})

        motion_goal_joint_window = ObsTerm(func=mdp.motion_goal_joint_window, params={"command_name": "motion"})

        motion_goal_anchor_pos_b = ObsTerm(func=mdp.motion_goal_anchor_pos_b, params={"command_name": "motion"})

        motion_goal_anchor_ori_b = ObsTerm(func=mdp.motion_goal_anchor_ori_b, params={"command_name": "motion"})

        body_pos = ObsTerm(func=mdp.robot_body_pos_b, params={"command_name": "motion"})

        body_ori = ObsTerm(func=mdp.robot_body_ori_b, params={"command_name": "motion"})

        base_lin_vel = ObsTerm(func=mdp.imu_lin_vel_b, params={"offset": G1_23DOF_IMU_OFFSET})

        base_ang_vel = ObsTerm(func=mdp.imu_ang_vel_b)

        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=G1_23DOF_DOF_ORDER, preserve_order=True)},
        )

        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=G1_23DOF_DOF_ORDER, preserve_order=True)},
        )

        actions = ObsTerm(func=mdp.last_action)

        height_scan = ObsTerm(
            func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
        )

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class EventCfg:
    """Domain randomization events."""

    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.8, 1.2),
            "dynamic_friction_range": (0.8, 1.2),
            "restitution_range": (0.0, 0.5),
            "num_buckets": 64,
        },
    )

    add_joint_default_pos = EventTerm(
        func=mdp.randomize_joint_default_pos,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=G1_23DOF_DOF_ORDER, preserve_order=True),
            "pos_distribution_params": (-0.01, 0.01),
            "operation": "add",
        },
    )

    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(1.0, 3.0),
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "velocity_range": {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                "z": (-0.2, 0.2),
                "roll": (-0.52, 0.52),
                "pitch": (-0.52, 0.52),
                "yaw": (-0.78, 0.78),
            },
        },
    )


@configclass
class RewardsCfg:
    """Imitation reward terms; the experiment config assigns the actual weights."""

    motion_global_anchor_pos = RewTerm(
        func=mdp.motion_global_anchor_position_error_exp,
        weight=0.0,
        params={"command_name": "motion", "std": 0.3},
    )

    motion_global_anchor_ori = RewTerm(
        func=mdp.motion_global_anchor_orientation_error_exp,
        weight=0.0,
        params={"command_name": "motion", "std": 0.4},
    )

    motion_body_pos = RewTerm(
        func=mdp.motion_relative_body_position_error_exp,
        weight=0.0,
        params={"command_name": "motion", "std": 0.3},
    )

    motion_body_ori = RewTerm(
        func=mdp.motion_relative_body_orientation_error_exp,
        weight=0.0,
        params={"command_name": "motion", "std": 0.4},
    )

    motion_body_lin_vel = RewTerm(
        func=mdp.motion_global_body_linear_velocity_error_exp,
        weight=0.0,
        params={"command_name": "motion", "std": 1.0},
    )

    motion_body_ang_vel = RewTerm(
        func=mdp.motion_global_body_angular_velocity_error_exp,
        weight=0.0,
        params={"command_name": "motion", "std": 3.14},
    )

    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=0.0)

    joint_limit = RewTerm(
        func=mdp.joint_pos_limits,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=G1_23DOF_DOF_ORDER, preserve_order=True)},
    )

    self_collisions = RewTerm(
        func=mdp.self_collision_cost,
        weight=0.0,
        params={"force_threshold": 10.0},
    )


@configclass
class TerminationsCfg:
    """Imitation failure terminations plus the time limit."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    anchor_pos = DoneTerm(
        func=mdp.bad_anchor_pos_z_only,
        params={"command_name": "motion", "threshold": 0.25},
    )
    anchor_ori = DoneTerm(
        func=mdp.bad_anchor_ori,
        params={"asset_cfg": SceneEntityCfg("robot"), "command_name": "motion", "threshold": 0.8},
    )
    limb_end_body_pos = DoneTerm(
        func=mdp.bad_motion_body_pos_z_only,
        params={
            "command_name": "motion",
            "threshold": 0.25,
            "body_names": LIMB_END_LINK_NAMES,
        },
    )


@configclass
class Task2EnvCfg(ManagerBasedRLEnvCfg):
    """Base configuration for Task 2 whole-body motion tracking on the G1-23."""

    scene: Task2SceneCfg = Task2SceneCfg(num_envs=1024, env_spacing=4.0)
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()

    def __post_init__(self) -> None:
        self.decimation = 4
        self.episode_length_s = 10.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics = mdp.simple_physics_cfg()
        self.sim.physics_material = self.scene.terrain.physics_material
        self.scene.contact_forces.update_period = self.sim.dt
        self.scene.height_scanner.update_period = self.sim.dt * self.decimation
        self.viewer.eye = (1.5, 1.5, 1.5)
        self.viewer.origin_type = "asset_root"
        self.viewer.asset_name = "robot"

    def play_mode(self) -> None:
        super().play_mode()

        # 播放时关闭随机推力事件，并从动作起始帧确定性回放。
        self.events.physics_material = None
        self.events.add_joint_default_pos = None
        self.events.push_robot = None
        self.commands.motion.sampling_mode = "start"
        self.commands.motion.pose_range = {}
        self.commands.motion.velocity_range = {}
        self.commands.motion.joint_position_range = (0.0, 0.0)

        self.scene.num_envs = 4
