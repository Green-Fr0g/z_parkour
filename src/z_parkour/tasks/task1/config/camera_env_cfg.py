"""Camera Task 1 experiment sharing the Scan base rewards."""

from isaaclab.utils import configclass

from ..camera_env_cfg import Task1EnvCfg


@configclass
class Task1CameraEnvCfg(Task1EnvCfg):
    """Depth-image locomotion trained with the same rewards as the Scan base experiment."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.rewards.track_linear_velocity.weight = 2.0
        self.rewards.track_angular_velocity.weight = 2.0
        self.rewards.heading_error.weight = -1.0
        self.rewards.dont_wait.weight = -0.5
        self.rewards.flat_orientation.weight = -1.0
        self.rewards.lin_vel_z.weight = -0.25
        self.rewards.body_ang_vel.weight = -0.05

        self.rewards.joint_vel.weight = -0.001
        self.rewards.joint_acc.weight = -2.5e-7
        self.rewards.dof_pos_limits.weight = -1.0
        self.rewards.action_rate_l2.weight = -0.1
        self.rewards.upper_body_pose.weight = -0.1

        self.rewards.gait.weight = 0.5
        self.rewards.foot_swing_height.weight = -0.25
        self.rewards.soft_landing.weight = -1.0e-5
        self.rewards.feet_y_separation.weight = -40.0
        self.rewards.feet_slip.weight = -0.1
        self.rewards.feet_orientation_contact.weight = -0.4
        self.rewards.foot_edge.weight = -0.5
        self.rewards.foot_foothold.weight = -1.0
        self.rewards.foot_stumble.weight = -0.5
        self.rewards.self_collisions.weight = -1.0
        self.rewards.termination.weight = -5.0
