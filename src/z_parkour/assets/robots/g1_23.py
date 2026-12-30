# Copyright (c) 2026, zhangyuheng.
# SPDX-License-Identifier: BSD-3-Clause

"""Unitree G1 23-DOF configuration and joint metadata from z_lab."""

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab_isaacsim.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg
from isaaclab_newton.sim.schemas import NewtonArticulationCfg

from z_parkour.assets import Z_PARKOUR_ASSETS_DIR

_MODEL_DIR = Z_PARKOUR_ASSETS_DIR / "models" / "g1_23"
G1_23DOF_USD_PATH = _MODEL_DIR / "g1_23dof_rev_1_0.usd"
G1_23DOF_PARKOUR_USD_PATH = _MODEL_DIR / "g1_23dof_rev_1_0_mjlab_feet.usda"

G1_23DOF_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(G1_23DOF_PARKOUR_USD_PATH),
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
            ".*_hip_pitch_joint": -0.1,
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
        "N7520-14.3": ImplicitActuatorCfg(
            joint_names_expr=[".*_hip_pitch_.*", ".*_hip_yaw_.*", "waist_yaw_joint"],
            joint_effort_limit=88.0,
            actuator_velocity_limit=32.0,
            stiffness={".*_hip_.*": 100.0, "waist_yaw_joint": 200.0},
            damping={".*_hip_.*": 2.0, "waist_yaw_joint": 5.0},
            armature=0.01,
        ),
        "N7520-22.5": ImplicitActuatorCfg(
            joint_names_expr=[".*_hip_roll_.*", ".*_knee_.*"],
            joint_effort_limit=139.0,
            actuator_velocity_limit=20.0,
            stiffness={".*_hip_roll_.*": 100.0, ".*_knee_.*": 150.0},
            damping={".*_hip_roll_.*": 2.0, ".*_knee_.*": 4.0},
            armature=0.01,
        ),
        "N5020-16": ImplicitActuatorCfg(
            joint_names_expr=[".*_shoulder_.*", ".*_elbow_.*", ".*_wrist_roll_.*"],
            joint_effort_limit=25.0,
            actuator_velocity_limit=37.0,
            stiffness=40.0,
            damping=1.0,
            armature=0.01,
        ),
        "N5020-16-parallel": ImplicitActuatorCfg(
            joint_names_expr=[".*ankle.*"],
            joint_effort_limit=35.0,
            actuator_velocity_limit=30.0,
            stiffness=40.0,
            damping=2.0,
            armature=0.01,
        ),
    },
)

G1_23DOF_DOF_ORDER = [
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
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
]

# Radians per unit action, in G1_23DOF_DOF_ORDER. Each value is 0.25 × effort limit / stiffness.
G1_23DOF_ACTION_SCALE: list[float] = [
    0.220,  # left_hip_pitch_joint
    0.348,  # left_hip_roll_joint
    0.220,  # left_hip_yaw_joint
    0.232,  # left_knee_joint
    0.219,  # left_ankle_pitch_joint
    0.219,  # left_ankle_roll_joint
    0.220,  # right_hip_pitch_joint
    0.348,  # right_hip_roll_joint
    0.220,  # right_hip_yaw_joint
    0.232,  # right_knee_joint
    0.219,  # right_ankle_pitch_joint
    0.219,  # right_ankle_roll_joint
    0.220,  # waist_yaw_joint
    0.156,  # left_shoulder_pitch_joint
    0.156,  # left_shoulder_roll_joint
    0.156,  # left_shoulder_yaw_joint
    0.156,  # left_elbow_joint
    0.156,  # left_wrist_roll_joint
    0.156,  # right_shoulder_pitch_joint
    0.156,  # right_shoulder_roll_joint
    0.156,  # right_shoulder_yaw_joint
    0.156,  # right_elbow_joint
    0.156,  # right_wrist_roll_joint
]

G1_23DOF_ROOT_LINK_NAME = "pelvis"
G1_23DOF_ANCHOR_LINK_NAME = "torso_link"
G1_23DOF_IMU_OFFSET = (0.04525, 0.0, -0.08339)  # IMU position in the pelvis frame.
