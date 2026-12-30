"""RSL-RL PPO configuration for the Task 1 Scan policy."""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import (
    RslRlCNNModelCfg,
    RslRlMLPModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
)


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
