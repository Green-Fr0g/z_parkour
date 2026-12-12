"""Reusable RSL-RL algorithm configuration for Parkour AMP tasks."""

from dataclasses import MISSING

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlCNNModelCfg, RslRlMLPModelCfg, RslRlPpoAlgorithmCfg


@configclass
class RslRlMoEModelCfg(RslRlMLPModelCfg):
    """Configure an MoE model whose experts use the same MLP architecture."""

    class_name: str = "MoEModel"
    hidden_dims: list[int] = [256, 128, 128]
    num_experts: int = 3
    top_k: int | None = None


@configclass
class RslRlMoECNNModelCfg(RslRlCNNModelCfg):
    """Configure a CNN encoder followed by a mixture-of-experts MLP head."""

    class_name: str = "MoECNNModel"
    hidden_dims: list[int] = [256, 128, 128]
    num_experts: int = 3
    top_k: int | None = None


@configclass
class RslRlAMPPpoAlgorithmCfg(RslRlPpoAlgorithmCfg):
    """Describe the AMP-PPO constructor arguments consumed by the RSL-RL runner."""

    class_name: str = "rsl_rl.algorithms:AMPPPO"
    amp_motion_files: str = MISSING
    amp_body_names: list[str] = MISSING
    amp_anchor_name: str = MISSING
    amp_exclude_motion_names: tuple[str, ...] = ()
    amp_reward_coef: float = 0.1
    amp_task_reward_lerp: float = 0.75
    amp_replay_buffer_size: int = 100_000
    amp_discr_hidden_dims: list[int] = [1024, 512, 256]
    amp_trunk_weight_decay: float = 1.0e-3
    amp_head_weight_decay: float = 0.1
    amp_min_std: float = 0.05
