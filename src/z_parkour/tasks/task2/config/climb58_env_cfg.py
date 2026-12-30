"""climb_58 实验：G1-23 tracker 复现 MGMT pre-training 阶段（阶段 0）。

机器人、动作缩放与观测等公共项在 task2_env_cfg.Task2EnvCfg 中设置；本配置
保留实验差异：片段集、网格布局、手工摆放的箱体与 imitation 奖励权重。

默认数据目录包含三种长度的攀爬动作片段（~12s/6s/4s）及其镜像。
"""

from isaaclab.utils import configclass

from z_parkour.assets import Z_PARKOUR_ASSETS_DIR

from ..task2_env_cfg import Task2EnvCfg
from ..terrains.terrains import assemble_motion_dataset


@configclass
class Climb58TrackingEnvCfg(Task2EnvCfg):
    """G1-23 tracker on the clips discovered under the dataset directory."""

    dataset_dir: str = str(Z_PARKOUR_ASSETS_DIR / "parkour_data" / "task2" / "climb_58")

    def __post_init__(self) -> None:
        super().__post_init__()
        dataset = assemble_motion_dataset(self.dataset_dir)
        self.scene.env_spacing = dataset["env_spacing"]
        self.commands.motion.motion_file = dataset["motion_files"]
        self.commands.motion.clip_offsets = dataset["clip_offsets"]
        for index, asset in enumerate(dataset["terrain_assets"]):
            setattr(self.scene, f"terrain_object_{index}", asset)
            self.scene.height_scanner.mesh_prim_paths.append(asset.prim_path)

        # MGMT Table II / z_lab g1_23 的 imitation 奖励权重。
        self.rewards.motion_global_anchor_pos.weight = 0.5
        self.rewards.motion_global_anchor_ori.weight = 0.5
        self.rewards.motion_body_pos.weight = 1.0
        self.rewards.motion_body_ori.weight = 1.0
        self.rewards.motion_body_lin_vel.weight = 1.0
        self.rewards.motion_body_ang_vel.weight = 1.0
        self.rewards.action_rate_l2.weight = -0.1
        self.rewards.joint_limit.weight = -10.0
        self.rewards.self_collisions.weight = -1.0
