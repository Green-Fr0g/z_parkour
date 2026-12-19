"""Parkour MDP terms: commands, observations, events, rewards, terminations, curriculum."""

from isaaclab.envs.mdp import (
    action_rate_l2,
    bad_orientation,
    base_ang_vel,
    base_lin_vel,
    generated_commands,
    joint_acc_l2,
    joint_pos_limits,
    joint_pos_rel,
    joint_torques_l2,
    joint_vel_l2,
    joint_vel_rel,
    last_action,
    projected_gravity,
    time_out,
)

from isaaclab_tasks.core.velocity.mdp.terminations import terrain_out_of_bounds

from .actions import BiasedJointPositionAction, BiasedJointPositionActionCfg
from .commands import ParkourGoalCommand, ParkourGoalCommandCfg
from .curriculums import SuccessGuidedTerrain
from .events import (
    ResetFromExpertMotion,
    randomize_camera_mount,
    randomize_encoder_bias,
    randomize_foot_friction,
    randomize_torso_com,
)
from .foothold import FootholdPrediction, foothold_terrain_cost
from .observations import (
    DepthImage,
    HiwDepthImage,
    NysDepthImage,
    biased_joint_pos_rel,
    robot_body_ang_vel_b,
    robot_body_lin_vel_b,
    robot_body_ori_b,
    robot_body_pos_b,
    terrain_height_grid,
)
from .physics import ComplexPhysicsCfg
from .rewards import (
    FootSwingHeight,
    anchor_lin_vel_z_l2,
    body_ang_vel_xy_l2,
    foot_clearance,
    foot_edge,
    foot_flat,
    foot_flat_ori,
    foot_hold,
    foot_impact,
    foot_slip,
    foot_stumble,
    goal_progress,
    overspeed,
    standing_foot_contact,
    track_anchor_angular_velocity,
    track_anchor_lin_vel_xy,
    undesired_contacts,
)
from .terminations import fallen_into_gap
