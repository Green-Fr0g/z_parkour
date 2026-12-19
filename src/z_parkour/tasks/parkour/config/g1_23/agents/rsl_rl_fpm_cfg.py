"""PPO configuration for G1-23 Parkour with online FPM supervision."""

from rsl_rl.algorithms import PPO

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

from z_parkour.tasks.parkour.rl_cfg import RslRlMoECNNModelCfg


class FpmPPO(PPO):
    """Standard PPO with checkpoint and playback hooks for the environment's FPM."""

    @staticmethod
    def construct_algorithm(obs, env, cfg, device):
        algorithm = PPO.construct_algorithm(obs, env, cfg, device)
        algorithm.fpm_env = env.unwrapped
        return algorithm

    def save(self) -> dict:
        state = super().save()
        state["foothold_prediction"] = self.fpm_env.foothold_prediction.checkpoint_state()
        return state

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        load_iteration = super().load(loaded_dict, load_cfg, strict)
        if "foothold_prediction" in loaded_dict:
            env = self.fpm_env
            env.foothold_prediction.restore_checkpoint(loaded_dict["foothold_prediction"])
            env.obs_buf["critic"] = env.observation_manager.compute_group("critic")
        return load_iteration

    def train_mode(self) -> None:
        super().train_mode()
        fpm = self.fpm_env.foothold_prediction
        fpm.train = fpm.cfg.params["train"]

    def eval_mode(self) -> None:
        super().eval_mode()
        fpm = self.fpm_env.foothold_prediction
        fpm.train = False
        fpm.step_count -= len(fpm.samples)
        fpm.samples.clear()


@configclass
class G1_23DOFFpmParkourPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    init_at_random_ep_len = False
    max_iterations = 100_001
    save_interval = 200
    experiment_name = "g1_23dof_parkour_fpm"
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
    critic = RslRlMLPModelCfg(hidden_dims=[512, 256, 128], activation="elu", obs_normalization=True)
    algorithm = RslRlPpoAlgorithmCfg(
        class_name=f"{__name__}:FpmPPO",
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
