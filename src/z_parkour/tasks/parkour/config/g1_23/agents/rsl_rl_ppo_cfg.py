"""RSL-RL AMP-PPO configuration for the G1 23-DOF Parkour task."""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg

from z_parkour.assets.robots.g1_23 import G1_23DOF_AMP_LINK_NAMES, G1_23DOF_ANCHOR_LINK_NAME
from z_parkour.tasks.parkour.rl_cfg import RslRlAMPPpoAlgorithmCfg, RslRlMoECNNModelCfg

from ..parkour_env_cfg import MOTION_DIR


@configclass
class G1_23DOFParkourPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """Train the visual policy on rollouts collected directly in simulation."""

    num_steps_per_env = 24
    init_at_random_ep_len = False
    max_iterations = 100_001
    save_interval = 200
    experiment_name = "g1_23dof_parkour_amp_ppo"
    obs_groups = {"actor": ["actor", "vision"], "critic": ["critic"]}
    actor = RslRlMoECNNModelCfg(
        hidden_dims=[1024, 512, 256],
        num_experts=4,
        top_k=4,
        activation="elu",
        obs_normalization=True,
        cnn_cfg=RslRlMoECNNModelCfg.CNNCfg(
            output_channels=[16, 32, 32],
            kernel_size=3,
            stride=2,
            padding="zeros",
            activation="elu",
        ),
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0, std_type="scalar"),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
    )
    algorithm = RslRlAMPPpoAlgorithmCfg(
        amp_motion_files=str(MOTION_DIR),
        amp_body_names=G1_23DOF_AMP_LINK_NAMES,
        amp_anchor_name=G1_23DOF_ANCHOR_LINK_NAME,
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
