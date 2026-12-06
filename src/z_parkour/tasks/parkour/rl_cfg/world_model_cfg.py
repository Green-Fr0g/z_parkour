"""Training configuration for visual Parkour agents."""

from math import pi

from isaaclab.utils import configclass


@configclass
class ParkourWorldModelCfg:
    """Replay sampling, dynamics network, and supervised losses."""

    hidden_dims: tuple[int, ...] = (2048, 2048, 2048)
    horizon: int = 8
    batch_size: int = 2048
    learning_rate: float = 2e-4
    max_grad_norm: float = 1.0
    nominal_root_position_error: float = 0.01
    nominal_root_orientation_error: float = 0.02
    nominal_joint_position_error: float = 0.1
    nominal_root_velocity_error: float = 1.0
    nominal_root_angular_velocity_error: float = pi
    nominal_joint_velocity_error: float = 3.14
    contact_weight: float = 0.5
    force_weight: float = 0.5
    latent_weight: float = 1.0
    force_scale: float = 100.0
    impact_threshold: float = 450.0  # Force threshold in N for diagnostics.


@configclass
class ParkourPolicyCfg:
    """MoE actor, optional value critic, and imagined rollout settings."""

    hidden_dims: tuple[int, ...] = (512, 256, 128)
    num_experts: int = 3
    critic_hidden_dims: tuple[int, ...] | None = None
    horizon: int = 32
    batch_size: int = 4096
    learning_rate: float = 2e-4
    critic_learning_rate: float = 2e-4
    gamma: float | None = None  # Default is 1.0 for BPTT and 0.99 with a critic.
    gae_lambda: float = 0.95
    max_grad_norm: float = 1.0
    termination_softness: float = 0.03
    min_root_clearance: float = 0.3
    min_hole_clearance: float = 0.3
    touchdown_cutoff: float = 0.3


@configclass
class ParkourDepthCfg:
    """Causal camera history and depth autoencoder training."""

    history_length: int = 5
    history_stride: int = 5  # Control steps between frames.
    latent_dim: int = 128
    learning_rate: float = 2e-4
    consistency_weight: float = 0.1


@configclass
class ParkourDiscriminatorCfg:
    """AMP replay, classifier optimization, and style reward."""

    enabled: bool = True
    replay_capacity: int = 200_000
    hidden_dims: tuple[int, ...] = (1024, 512, 256)
    num_frames: int = 2
    frame_stride: int = 1
    # Match AMP-PPO's five samples per collected transition with four updates per step at 4096 envs.
    batch_size: int = 5120
    num_batches: int = 1
    learning_rate: float = 1e-3
    gradient_penalty: float = 10.0
    trunk_weight_decay: float = 1e-3
    head_weight_decay: float = 0.1
    reward_coef: float = 0.1
    task_reward_weight: float = 0.75


@configclass
class ParkourRunnerCfg:
    """Task-registered settings for collection, learners, and run artifacts."""

    experiment_name: str = ""
    run_name: str = ""
    seed: int = 42
    max_iterations: int = 40_000
    num_steps_per_env: int = 1
    warmup_steps: int = 16
    replay_ratio: float = 16.0
    world_model_only_updates: int = 300
    log_interval: int = 10
    save_interval: int = 1_000
    replay_capacity: int = 500
    replay_device: str = "cuda"
    history_length: int = 3
    action_noise: float = 0.1
    proprio_noise: dict[str, float] = {
        "projected_gravity": 0.05,
        "base_ang_vel": 0.2,
        "joint_pos": 0.01,
        "joint_vel": 0.5,
    }
    world_model: ParkourWorldModelCfg = ParkourWorldModelCfg()
    policy: ParkourPolicyCfg = ParkourPolicyCfg()
    depth: ParkourDepthCfg = ParkourDepthCfg()
    discriminator: ParkourDiscriminatorCfg = ParkourDiscriminatorCfg()
