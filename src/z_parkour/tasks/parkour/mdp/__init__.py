"""Parkour MDP terms: commands, observations, events, rewards, terminations, curriculum."""

from isaaclab.envs.mdp import (
    action_rate_l2,
    bad_orientation,
    base_ang_vel,
    generated_commands,
    joint_acc_l2,
    joint_pos_limits,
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
from .observations import (
    DepthImage,
    HiwDepthImage,
    NysDepthImage,
    biased_joint_pos_rel,
    foot_contact,
    foot_contact_force,
    gencoord_state,
    parkour_goal_record,
)
from .physics import ComplexPhysicsCfg
from .rewards import (
    body_ang_vel_xy_l2,
    foot_slip,
    foothold,
    standing_foot_contact,
    track_anchor_angular_velocity,
    track_anchor_lin_vel_xy,
)
from .terminations import fallen_into_gap
