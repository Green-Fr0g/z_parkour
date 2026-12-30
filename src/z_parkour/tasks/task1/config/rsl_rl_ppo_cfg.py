"""RSL-RL PPO configurations for Task 1."""

from dataclasses import MISSING

from rsl_rl.storage.amp_replay_buffer import AMPFeatureCfg

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import (
    RslRlCNNModelCfg,
    RslRlMLPModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
)

from z_parkour.assets import Z_PARKOUR_ASSETS_DIR
from z_parkour.assets.robots.g1_23 import G1_23DOF_DOF_ORDER, G1_23DOF_ROOT_LINK_NAME


@configclass
class RslRlAmpPpoAlgorithmCfg(RslRlPpoAlgorithmCfg):
    """Configuration fields for the AMP-PPO algorithm."""

    class_name: str = "rsl_rl.algorithms.amp_ppo:AMPPPO"
    amp_motion_files: str = MISSING
    feature: AMPFeatureCfg = MISSING
    amp_num_frames: int = MISSING
    amp_frame_stride: int = MISSING
    amp_reward_coef: float = MISSING
    amp_task_reward_lerp: float = MISSING


@configclass
class RslRlCNNMoEModelCfg(RslRlCNNModelCfg):
    """Configuration for the CNN mixture-of-experts model."""

    class_name: str = "CNNMoEModel"
    num_experts: int = 4
    top_k: int | None = 2


@configclass
class Task1ScanPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """Feed proprioceptive history and the current terrain scan into the actor MLP."""

    num_steps_per_env = 24
    max_iterations = 30000
    save_interval = 500
    experiment_name = "task1_scan"
    obs_groups = {"actor": ["actor", "actor_scan"], "critic": ["critic"]}

    actor = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    critic = RslRlMLPModelCfg(hidden_dims=[512, 256, 128], activation="elu", obs_normalization=True)
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class Task1ScanAmpPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """Train the Scan actor and critic with AMP-PPO."""

    num_steps_per_env = 24
    max_iterations = 30000
    save_interval = 500
    experiment_name = "task1_scan_amp"
    obs_groups = {"actor": ["actor", "actor_scan"], "critic": ["critic"]}

    actor = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    critic = RslRlMLPModelCfg(hidden_dims=[512, 256, 128], activation="elu", obs_normalization=True)
    algorithm = RslRlAmpPpoAlgorithmCfg(
        amp_motion_files=str(Z_PARKOUR_ASSETS_DIR / "parkour_data" / "task1"),
        feature=AMPFeatureCfg(
            root_names=G1_23DOF_ROOT_LINK_NAME,
            selected_joints=G1_23DOF_DOF_ORDER,
            root_velocity=True,
            root_angular_velocity=True,
            root_projected_gravity=True,
        ),
        amp_num_frames=4,
        amp_frame_stride=1,
        amp_reward_coef=0.1,
        amp_task_reward_lerp=0.75,
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class Task1CameraPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """Feed proprioceptive history and depth image history into the CNN-MoE actor."""

    num_steps_per_env = 24
    max_iterations = 30000
    save_interval = 500
    experiment_name = "task1_camera"
    obs_groups = {"actor": ["actor", "actor_camera"], "critic": ["critic"]}

    actor = RslRlCNNMoEModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        cnn_cfg=RslRlCNNModelCfg.CNNCfg(
            output_channels=[16, 32, 32],
            kernel_size=3,
            stride=[2, 2, 1],
            padding="zeros",
            activation="elu",
        ),
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
        num_experts=4,
    )
    critic = RslRlMLPModelCfg(hidden_dims=[512, 256, 128], activation="elu", obs_normalization=True)
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class Task1CameraAmpPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """Train the CNN-MoE Camera policy with AMP-PPO."""

    num_steps_per_env = 24
    max_iterations = 30000
    save_interval = 500
    experiment_name = "task1_camera_amp"
    obs_groups = {"actor": ["actor", "actor_camera"], "critic": ["critic"]}

    actor = RslRlCNNMoEModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        cnn_cfg=RslRlCNNModelCfg.CNNCfg(
            output_channels=[16, 32, 32],
            kernel_size=3,
            stride=[2, 2, 1],
            padding="zeros",
            activation="elu",
        ),
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
        num_experts=4,
    )
    critic = RslRlMLPModelCfg(hidden_dims=[512, 256, 128], activation="elu", obs_normalization=True)
    algorithm = RslRlAmpPpoAlgorithmCfg(
        amp_motion_files=str(Z_PARKOUR_ASSETS_DIR / "parkour_data" / "task1"),
        feature=AMPFeatureCfg(
            root_names=G1_23DOF_ROOT_LINK_NAME,
            selected_joints=G1_23DOF_DOF_ORDER,
            root_velocity=True,
            root_angular_velocity=True,
            root_projected_gravity=True,
        ),
        amp_num_frames=4,
        amp_frame_stride=1,
        amp_reward_coef=0.1,
        amp_task_reward_lerp=0.75,
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
