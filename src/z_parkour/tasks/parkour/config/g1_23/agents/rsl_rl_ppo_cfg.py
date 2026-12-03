"""rsl_rl PPO runner configuration for the G1 23-DOF Parkour task."""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg


@configclass
class G1_23DOFParkourPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """PPO baseline used to check that the Parkour task is solvable."""

    num_steps_per_env = 24
    max_iterations = 100_001
    save_interval = 200
    experiment_name = "g1_23dof_parkour"
    obs_groups = {"actor": ["actor", "goal", "timed_goal"], "critic": ["actor", "goal", "timed_goal"]}
    actor = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0, std_type="scalar"),
    )
    critic = RslRlMLPModelCfg(hidden_dims=[512, 256, 128], activation="elu", obs_normalization=True)
    algorithm = RslRlOnPolicyRunnerCfg.PpoAlgorithmCfg(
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
