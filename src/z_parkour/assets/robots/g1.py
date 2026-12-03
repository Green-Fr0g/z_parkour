"""Unitree G1 29-DOF asset configuration for Isaac Lab 3.0.

``G1_DOF_ORDER`` contains the 29 policy joints (including waist and wrists).
Select ``G1_DOF_ORDER`` explicitly in policy action terms.

All joints use implicit PD drives handled by the physics solver.
"""

import re

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

from z_parkour.assets import Z_PARKOUR_ASSETS_DIR

# ---------------------------------------------------------------------------
# G1 (29-DOF)
# ---------------------------------------------------------------------------
G1_USD_PATH = Z_PARKOUR_ASSETS_DIR / "models" / "g1" / "g1_29dof_rev_1_0.usd"
G1_PARKOUR_USD_PATH = Z_PARKOUR_ASSETS_DIR / "models" / "g1" / "g1_29dof_rev_1_0_mjlab_feet.usda"

G1_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(G1_PARKOUR_USD_PATH),
        fix_root_link=False,
        activate_contact_sensors=True,
        rigid_props=PhysxRigidBodyCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=[
            PhysxArticulationCfg(
                enabled_self_collisions=True,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=4,
            ),
            NewtonArticulationCfg(self_collision_enabled=True),
        ],
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.8),
        joint_pos={
            "left_hip_pitch_joint": -0.1,
            "right_hip_pitch_joint": -0.1,
            ".*_knee_joint": 0.3,
            ".*_ankle_pitch_joint": -0.2,
            ".*_shoulder_pitch_joint": 0.3,
            "left_shoulder_roll_joint": 0.25,
            "right_shoulder_roll_joint": -0.25,
            ".*_elbow_joint": 0.97,
            "left_wrist_roll_joint": 0.15,
            "right_wrist_roll_joint": -0.15,
        },
        joint_vel={".*": 0.0},
    ),
    actuators={
        # All 29 policy joints, with parameters selected by joint-name patterns.
        "joints": ImplicitActuatorCfg(
            joint_names_expr=[".*"],
            joint_effort_limit={
                ".*_hip_pitch_joint|.*_hip_yaw_joint|waist_yaw_joint": 88.0,
                ".*_hip_roll_joint|.*_knee_joint": 139.0,
                ".*_ankle_.*|waist_[rp]itch_joint|waist_roll_joint": 50.0,
                ".*_shoulder_.*|.*_elbow_joint|.*_wrist_roll_joint": 25.0,
                ".*_wrist_pitch_joint|.*_wrist_yaw_joint": 5.0,
            },
            actuator_velocity_limit={
                ".*_hip_pitch_joint|.*_hip_yaw_joint|waist_yaw_joint": 32.0,
                ".*_hip_roll_joint|.*_knee_joint": 20.0,
                ".*_ankle_.*|waist_[rp]itch_joint|waist_roll_joint": 37.0,
                ".*_shoulder_.*|.*_elbow_joint": 37.0,
                ".*_wrist_roll_joint": 37.0,
                ".*_wrist_pitch_joint|.*_wrist_yaw_joint": 22.0,
            },
            stiffness={
                ".*_hip_pitch_joint|.*_hip_yaw_joint|waist_yaw_joint": 40.2,
                ".*_hip_roll_joint|.*_knee_joint": 99.1,
                ".*_ankle_.*|waist_[rp]itch_joint|waist_roll_joint": 28.5,
                ".*_shoulder_.*|.*_elbow_joint|.*_wrist_roll_joint": 14.3,
                ".*_wrist_pitch_joint|.*_wrist_yaw_joint": 16.8,
            },
            damping={
                ".*_hip_pitch_joint|.*_hip_yaw_joint|waist_yaw_joint": 2.6,
                ".*_hip_roll_joint|.*_knee_joint": 6.3,
                ".*_ankle_.*|waist_[rp]itch_joint|waist_roll_joint": 1.8,
                ".*_shoulder_.*|.*_elbow_joint|.*_wrist_roll_joint": 0.9,
                ".*_wrist_pitch_joint|.*_wrist_yaw_joint": 1.1,
            },
            armature=0.01,
        ),
    },
)

G1_DOF_ORDER = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]
G1_AMP_DOF_ORDER = G1_DOF_ORDER

G1_ROOT_LINK_NAME = "pelvis"
G1_ANCHOR_LINK_NAME = "torso_link"
G1_AMP_LINK_NAMES = [
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
]


G1_FULL_STATE_LINK_NAMES = [
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
]


def _g1_actuator_value(joint_name: str, attribute: str) -> float | None:
    """Resolve one actuator parameter for a G1 joint."""
    for actuator_cfg in G1_CFG.actuators.values():
        if not any(re.fullmatch(pattern, joint_name) for pattern in actuator_cfg.joint_names_expr):
            continue
        values = getattr(actuator_cfg, attribute, None)
        if values is None:
            return None
        if not isinstance(values, dict):
            return float(values)
        for pattern, value in values.items():
            if re.fullmatch(pattern, joint_name):
                return float(value)
        return 0.0
    return None


def _g1_action_scale() -> dict[str, float]:
    """Map each policy joint to ``0.25 * effort_limit / stiffness``."""
    scales = {}
    for joint_name in G1_DOF_ORDER:
        effort_limit = _g1_actuator_value(joint_name, "joint_effort_limit")
        stiffness = _g1_actuator_value(joint_name, "stiffness")
        if effort_limit and stiffness:
            scales[joint_name] = 0.25 * effort_limit / stiffness
    return scales


G1_ACTION_SCALE = _g1_action_scale()
