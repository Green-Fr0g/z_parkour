# CLAUDE.md — z_parkour

本文件记录项目的定位、上下游关系、关键代码地图与工作约定，供后续新对话直接读取。

## 1. 项目定位

`z_parkour` 是**独立移植出来的 Isaac Lab 任务包**，目标是把已在上游 `z_lab` 中验证过的"深度视觉跑酷"链路（视觉世界模型 + 想象 BPTT）拆分成可独立开发、独立安装的下游项目。

三个仓库的角色：

| 仓库 | 角色 | 关系 |
| --- | --- | --- |
| `/home/zhang/code/train/lab/z_parkour` | **当前项目**，移植目标 | 下游 Isaac Lab 任务包，目前是空壳 |
| `/home/zhang/code/train/lab/z_lab` | **作者自己的上游代码** | 已实现 SuperMimic 的 Isaac Lab 移植、SuperAMP 及视觉版 `amp_vision`（`ZLab-SuperAMP-Vision-*`）；是本项目要移植的直接来源 |
| `/home/zhang/code/train/lab/reference/supermimic` | 算法源头（只读参考） | SuperMimic 原始 mjlab 实现，Python 3.13 + `../mjlab_research`，**不能直接 import** |
| `/home/zhang/code/train/lab/reference/terrain-grounded-imagination` | 待移植的 TGI（只读参考） | 2.5D/3D TGI + FPM 的 Isaac Lab 实现，提供"地形可微查询 + 想象训练 + 梯度切断 + 冲击惩罚"的训练配方 |

此外参考 Isaac Lab 3.0.0 源码 checkout 位于 `/home/zhang/code/train/lab/reference/IsaacLab`（`VERSION` = 3.0.0）。

**当前状态**：已完成第一步迁移——`scripts/motion/`（CSV→NPZ 转换与 NPZ 回放）和 `src/z_parkour/assets/`（G1 29-DOF、G1 23-DOF、DR02 的机器人配置与 USD 资产，以及仅 AMP 的 CSV 动作数据，按 `recovery/`、`walk/`、`run/` 分类；仓库不保存生成的 NPZ）。**仍未注册任何任务，也没有 `.venv`**。依赖已改为已发布的 `isaaclab==3.0.0` wheel，不需要本地 Isaac Lab 源码 checkout。

**首个里程碑**：G1 23-DOF 深度视觉跑酷——前向深度相机 + 本体历史 + 局部目标点，直接输出关节目标；可微世界模型同时预测物理状态、接触和深度 latent；在想象轨迹上 BPTT。完整方案见 `z_lab/doc/plan/plan_parkour.md` 与 `z_lab/doc/super_amp_design.md`，移植时应优先遵循这两份文档的阶段划分与验收标准。

## 2. 环境与命令

`z_parkour` 与 `z_lab` 一样依赖已发布的 `isaaclab==3.0.0` wheel（含 `isaaclab_tasks` 等子包），不需要本地 Isaac Lab 源码 checkout。

```bash
cd /home/zhang/code/train/lab/z_parkour
./z_parkour.sh -i                    # 安装 uv（缺失时）→ Git LFS 拉取资产 → 建 .venv → uv sync --locked → 环境校验
./z_parkour.sh -l                    # 列出已注册任务
uv run pytest
uv run pre-commit run --all-files
```

`z_parkour.sh` 目前只提供 `-i` 与 `-l`；额外依赖通过 `-i` 透传（如 `./z_parkour.sh -i --extra isaacsim`）。`UV_PROJECT_ENVIRONMENT` 可重定向虚拟环境路径。训练/回放直接用 `uv run isaaclab train|play`。

登录/交互式命令可让用户以 `! <command>` 方式执行。

版本约束：Python **3.12**（`>=3.12,<3.13`），Isaac Lab **3.0.0**，torch 2.11（保留 `override-dependencies` 中的引脚），默认物理后端 Newton/MJWarp。基础依赖为 `isaaclab==3.0.0`、`tensorboard`、`viser>=1.0.24`；`uv.lock` 已生成，`uv sync --locked` 可复现环境。

### 已迁移的动作脚本

```bash
cd /home/zhang/code/train/lab/z_parkour
# 单个 CSV → NPZ（机器人由 --robot_name 选择：g1 / g1_23 / dr02）
uv run python scripts/motion/csv_to_npz.py \
  --input_file <motion.csv> --input_fps 120 --robot_name g1_23 \
  --root_link_name pelvis --csv_joint_names <关节列顺序> \
  --output_name <output.npz> --physics newton_mjwarp --visual none

# YAML 配置批量转换（CSV 路径相对 YAML 所在目录解析）
uv run python scripts/motion/config_csv_to_npz.py --config <config.yaml> --output_dir <dir> --headless

# 回放 NPZ
uv run python scripts/motion/replay_npz.py -f <motion.npz> --visual none
```

仓库只保存 AMP 的 CSV 源动作；NPZ 不入库，需要时用 `config_csv_to_npz.py` 生成到 `--output_dir`，后续任务把 `MOTION_DIR` 指向该目录。

### z_lab 的运行方式（移植时的行为基准）

```bash
cd /home/zhang/code/train/lab/z_lab
# 视觉 SuperAMP 训练（任务要求存在 vision 观测组）
uv run --extra superamp python scripts/superamp/train_vision.py \
  --task ZLab-SuperAMP-Vision-GenCoord-G1-23DOF --viz none
# 回放
uv run --extra superamp python scripts/superamp/play.py \
  --task ZLab-SuperAMP-Vision-GenCoord-G1-23DOF --checkpoint latest
```

`z_lab` 的本地包：`src/rsl_rl`（`rsl-rl-lib`，含 AMP-PPO）、`src/supermimic`（`z-lab-supermimic`，模块名 `supermimic`）、`src/superamp`（`z-lab-superamp`，模块名 `superamp`）。`z_parkour` 若要复用这些模块，应复制/裁剪为自有包（如 `src/z_parkour/superamp`），而不是依赖 `z_lab` 的 editable 安装。

## 3. 代码地图

### 3.1 z_lab 的 amp_vision 链路（移植主来源）

**任务注册与配置**

- `src/z_lab/tasks/superamp/config/g1_23/__init__.py`：注册 `ZLab-SuperAMP-Vision-{GenCoord,MaxCoord}-G1-23DOF`，`env_cfg_entry_point` + `superamp_cfg_entry_point`。
- `src/z_lab/tasks/superamp/superamp_vision_env_cfg.py`（326 行）：共享视觉环境。
  - `SceneCfg`：`PARKOUR_TILE_TERRAINS_CFG`（10 行 × 20 列，8×8 m tile，来自 InstinctLab，CC-BY-NC-4.0）+ `MultiMeshRayCasterCameraCfg`（64×36，87°×58°，3 m，50 Hz，`distance_to_image_plane`，命中机器人 visuals 时不遮挡）。
  - 观测组：`actor`（投影重力/根部角速度/biased 关节位置/关节速度/上一步动作，75 维）、`full_state`（GenCoord `13+2J` 或 MaxCoord `13×B`）、`goal`（速度指令）、`waypoint`（目标 xy + 速度/偏航上限）、`vision`（`depth` 干净帧 + `depth_hiw` HIW 噪声帧；NYST 增强被注释保留）。
  - 指令：`ParkourGoalCommand`；奖励：速度跟踪、根部 xy 角速度、关节加速度、动作变化率、软限位；终止：超时、出界、姿态；课程：`terrain_levels` 按跟踪分数升降。
- `src/z_lab/tasks/superamp/config/g1_23/superamp_vision_env_cfg.py`：绑定 G1 23-DOF 资产、关节/连杆顺序、相机安装位姿（D435 相对 `torso_link`）、动作 scale、奖励权重、专家 NPZ 目录、随机化 body 列表。
- `src/z_lab/tasks/superamp/mdp/`
  - `commands.py`：从 tile `flat_patches["target"]` 采样世界系目标，按机器人位姿生成机身系 `(vx, vy, ωz)`，含减速与 heading gain、`waypoint` 观测、跟踪 metrics。
  - `observations.py`：`DepthImage`（读取/裁剪/归一化）、`HiwDepthImage`、`NysDepthImage`、`gencoord_state`、`maxcoord_state`、`parkour_waypoint`。
  - `events.py`：`randomize_camera_mount`（直接改 multi-mesh ray caster 的 per-env 外参）、`ResetFromExpertMotion`（专家 NPZ 复位）。
  - `curriculums.py`、`rewards.py`、`physics.py`（含 Newton/PhysX/OvPhysX presets）。
- `src/z_lab/tasks/superamp/terrains/tile/`：Parkour 高度场/网格地形生成器（台阶、方沟、踏石、箱子、坡、随机墙）。
- `src/z_lab/tasks/superamp/utils/depth_augmentation.py`：NYST 与 HIW 两套深度退化算子（卷积、距离相关噪声、Perlin、比例缩放、坏点、白块、模糊、整帧丢失、填补、时序采样）。
- `src/z_lab/tasks/superamp/rl_cfg/rl_cfg.py`：`SuperAmpRunnerCfg`（世界模型/策略/判别器/proprio 噪声）与 `SuperAmpVisionRunnerCfg`（`depth_history_length=8`、`depth_history_stride=5`、`visual_latent_dim=128`）。

**算法与训练（`src/superamp/superamp/`）**

- `runners/vision_runner.py`：`SuperAmpVisionRunner`（仿真采集 + 世界模型 + 判别器 + 策略）与 `ImaginedSuperAmpVisionRunner`（判别器策略样本来自想象 rollout）。
- `models/vision_dynamics.py`：`VisionDynamics` = 物理状态增量预测 + 深度 CNN encoder（2×stride-2 → 128 维）+ 反卷积 decoder，latent 以残差方式递推。
- `models/vision_actor.py`：`VisionVelocityActor`（本体历史 + goal + latent → 动作）。
- `learners/vision_world_model_learner.py`：状态损失 + 多步 latent 损失 + 重建 L1 + 干净/带噪 latent 一致性（×0.1）。
- `storage/vision_replay_buffer.py`：uint8 深度环形缓冲、按轨迹对齐的 waypoint 窗口、终止帧特判；`storage/depth_history.py` 提供 strided 帧历史。
- `envs/vision_world_model_env.py`：想象中将固定世界系 waypoint 按预测位姿重算为速度目标；critic 输入加 latent。
- `envs/isaaclab_vision_adapter.py`：从 Isaac Lab 观测组读取 `depth` / `clean_depth` / `waypoint`。
- `scripts/superamp/train_vision.py`、`play.py`：训练/回放入口，checkpoint 含 `encoder.*`、`actor`、`dynamics`、`critic`、优化器与配置。

**z_lab 中的 supermimic 移植版（`src/supermimic/supermimic/`）**

- `representations.py`：`GenCoordRepresentation` / `MaxCoordRepresentation`、状态编解码、goal 布局、AMP 特征、proprio 合成与噪声。
- `models/networks.py`：`Dynamics`（动作 scale/offset 内部处理）、`_StableEmpiricalNormalization`、MLP 构造。
- `envs/world_model_env.py`：`WorldModelRollout` / `WorldModelEnv`，采样起点、软终止、任务奖励。
- `learners/policy_learner.py`：BPTT 与 Actor-Critic 两种策略学习器；`learners/world_model_learner.py` 监督动力学。
- `runners/runner.py`：采集节奏、检查点、`ReplayBuffer`；`runners/exporter.py` 导出部署策略。
- `kinematics/`：USD/机器人模型读取、正/逆运动学。

### 3.2 reference/supermimic（算法语义基准）

- `src/supermimic/representations.py:240` `StateRepresentation`：`represent` / `apply_prediction` / `reconstruct_full_state` / `joint_state` / `world_frame_bodies` / `loss_blocks`；`GenCoordRepresentation`（469）、`MaxCoordRepresentation`（612）。
- `src/supermimic/models.py:46` `Dynamics`；`:102` `MultiEncoderAE`（多任务 goal encoder + 共享 decoder + latent BC）。
- `src/supermimic/envs/world_model_env.py:32` `WorldModelEnv`：模板方法 `reset → _on_reset → get_observations`、`step → _wm_step`。
- `src/supermimic/tasks/task_spec.py:57` `TaskSpec`：`make_motion_task` / `make_velocity_task`。
- `learners/`：world-model 拟合、BPTT/actor-critic；`runners/`：训练装配、`reset_sampling.py`、`exporter.py`。
- 注意：该仓库依赖 mjlab / Python 3.13 / 2 空格缩进，**仅作语义与公式参考**；实际代码以 z_lab 的 Isaac Lab 移植版为准。

### 3.3 reference/terrain-grounded-imagination（训练配方来源）

- `tgi/src/tgi/training/trainer.py`：核心循环——仿真采样 → 拟合世界模型 → 在想象中反传 32 步回报更新策略 → critic bootstrap；在"支撑不足的想象触地"处切断梯度（`pg_event`）。含 `torch.compile`/CUDA graph/异步采集线程/显存预算。
- `tgi/src/tgi/mdp/heightmap.py`：全局高度场，`query`（bilinear，可微）、`query_nearest`、`query_support`、`query_edge`、`query_lava`；support/edge 场由 maxpool+conv 预计算。
- `tgi/src/tgi/mdp/terrain.py`：`TerrainFeatures`——足底 5×3 点、机身/足端 scan、净空、粗糙度、支撑不足比例、接触几何（间隙 `phi`、法向、接触点、足旋转）。
- `tgi/src/tgi/world_model/networks.py`：`WorldModel`（航向系增量 + 接触 logits）与 `ImpulseWorldModel`（自由运动 + 通过精确 `Jᵀ` 的足端力旋量，含门控/摩擦锥/CoP 约束）。
- `tgi/src/tgi/mdp/mdp.py`：`MDP` 的奖励、软终止、critic 特征、`proprio`、`joint_target`、`context`（地形从仿真可微读取，**不进入网络**）。
- `tgi_g1_3d/src/tgi_g1_3d/mdp/lidar_vox.py`：两躯干 LiDAR → 32×32×40 体素（5 cm），warp 射线投射 + CNN 编码；支持低梁/低顶/檐口。
- `fpm/src/fpm/foot_pred/`：落脚预测模型（MLP），bootstrap 后周期 refit，供策略外感受输入。
- `tgi/src/tgi/training/config.py`：全部默认超参与课程/速度/地形列配置，移植时作为参数表。

### 3.4 z_parkour 已迁移内容（第一步）

- `scripts/motion/csv_to_npz.py`：单 CSV → NPZ；`ROBOT_ASSET_REGISTRY = {g1, g1_23, dr02}`；保留 Isaac Lab 3.0 launcher 的 `--physics` / `--visual`。
- `scripts/motion/config_csv_to_npz.py`：读取 YAML `motion_data` 映射并批量转换，CSV 路径相对 YAML 所在目录解析，复用 `csv_to_npz.py` 的转换函数。
- `scripts/motion/replay_npz.py`：回放标准动作 NPZ。
- `src/z_parkour/assets/robots/{g1,g1_23,dr02}.py`：三个文件结构一致（对齐 dr02）——`*_CFG`（单一执行器组 `"joints"`）→ `*_DOF_ORDER` → `*_AMP_LINK_NAMES` / `*_FULL_STATE_LINK_NAMES` → `*_ACTION_SCALE`（`0.25 * effort_limit / stiffness`）；另含 `*_USD_PATH`、`*_PARKOUR_USD_PATH`。G1 29-DOF 与 G1 23-DOF 各只有一套配置（原 z_lab 的 `MIMIC_*` 变体，现直接作为 `G1_CFG` / `G1_23DOF_CFG`）。
- `src/z_parkour/assets/data/models/{g1,g1_23,dr02}/`：USD/USDA 与 `configuration/` 依赖资产。
- AMP 动作数据（仅保留 CSV 源；NPZ 由转换脚本按需生成，不入库）：
  - `assets/data/motions/amp/<robot>/recovery/`：起身片段。
  - `assets/data/motions/amp/<robot>/walk/`：`walk_*`、`arc_walk_*`、`idle_turn_*`、`step_rotate_idle_*`。
  - `assets/data/motions/amp/<robot>/run/`：`jog_*`、`arc_jog_*`。
  - `assets/data/motions/config/<robot>_amp_{all,walk,walk_run}.yaml`：批量转换配置。`_all` = recovery + walk + run（34 条路径），`_walk` = 仅 walk（22 条），`_walk_run` = walk + run（33 条，不含 recovery）。
- 尚未迁移：`assets/data/motions/motion_tracking/`（只含 `dance.csv`，非 AMP）、AMP / supermimic / superamp 任务与训练栈。`.gitattributes` 已将 `*.csv`、`*.npz` 纳入 Git LFS（`*.npz` 规则用于生成物）。

### 3.5 包结构骨架（任务端已接通）

项目只有一个任务族：`parkour`。可微世界模型是运行库而非任务，放在 `z_parkour/world_model`。

```
src/z_parkour/
├── assets/                    # 机器人配置与资产（见 3.4）
├── tasks/                     # 只有 parkour 一个任务
│   ├── __init__.py            # import_packages + 显式 import parkour
│   └── parkour/
│       ├── parkour_env_cfg.py # 共享 ManagerBasedRLEnvCfg（场景/指令/动作/观测/事件/奖励/终止/课程）
│       ├── config/g1_23/
│       │   ├── __init__.py    # gym.register 两个任务 ID
│       │   ├── parkour_env_cfg.py   # G1 23-DOF 绑定（资产、相机位姿、关节/连杆、奖励权重）
│       │   ├── agents/rsl_rl_ppo_cfg.py
│       │   └── motions/       # 专家 NPZ（本地生成，不入库）
│       ├── mdp/               # commands / observations / events / rewards / curriculums / physics / actions
│       ├── terrains/          # terrain_cfg.py（tile 预设）+ terrains.py（高度场/网格生成器）
│       ├── utils/             # depth_augmentation.py
│       └── rl_cfg/            # 训练配置模板（待填）
└── world_model/               # 可微世界模型运行时（从 z_lab supermimic/superamp 移植）
    ├── envs/  learners/  models/  runners/  storage/  kinematics/  utils/
```

**任务 ID**：`ZParkour-Parkour-GenCoord-G1-23DOF`、`ZParkour-Parkour-MaxCoord-G1-23DOF`（`entry_point=isaaclab.envs:ManagerBasedRLEnv`，带 `env_cfg_entry_point` 与 `rsl_rl_cfg_entry_point`）。

**Isaac Lab 输出契约**（已在冒烟测试中验证）：

| 组 | 形状 | 说明 |
| --- | --- | --- |
| `actor` | `(75,)` | 投影重力 3 + 根部角速度 3 + biased 关节位置 23 + 关节速度 23 + 上一步动作 23 |
| `full_state` | `(59,)` GenCoord / `(182,)` MaxCoord | `13 + 2J`；MaxCoord 为 `13 × 14` 连杆 |
| `goal` | `(3,)` | `[vx, vy, ωz]` |
| `waypoint` | `(4,)` | 目标 xy（环境局部）+ 前向速度上限 + 偏航上限 |
| `vision.depth` | `(N, 1, 18, 36)` | 干净深度，裁剪 `(9,9,14,14)`、量程 `(0.3, 2.0)`、归一化到 [0,1] |
| `vision.depth_hiw` | `(N, 1, 18, 36)` | HIW 噪声深度（量程噪声/白块/模糊/整帧 dropout） |

动作维度 23（`joint_pos`，`preserve_order=True`，scale 取 `G1_23DOF_ACTION_SCALE`）。`compute_final_obs=True`，终止时 `extras["final_obs"]` 带 `full_state` / `vision`。

**本地跑通方式**（专家 NPZ 需要先由 CSV 转换生成，不入库）：

```bash
mkdir -p src/z_parkour/tasks/parkour/config/g1_23/motions
uv run python scripts/motion/csv_to_npz.py \
  --input_file src/z_parkour/assets/data/motions/amp/g1_23/walk/walk_forward_loop_002__A022_from_g1_g1_23.csv \
  --input_fps 120 --output_fps 50 --robot_name g1_23 --root_link_name pelvis \
  --csv_joint_names <23 个关节名，顺序同 G1_23DOF_DOF_ORDER> \
  --output_name src/z_parkour/tasks/parkour/config/g1_23/motions/walk_forward_loop_002__A022_from_g1_g1_23.npz \
  --physics newton_mjwarp --visual none
```

本机内存 15 GB / 显存 6 GB，冒烟测试需把 `terrain_generator.num_rows/num_cols` 调小、`num_envs=1`，否则会被 OOM 杀掉。

任务注册写在 `tasks/parkour/config/<robot>/__init__.py` 的 `gym.register` 中；`tasks/__init__.py` 的 `import_packages` 会递归导入所有包（`utils`、`.mdp` 除外）。

## 4. 关键契约（移植时必须保持一致）

- **控制频率**：`sim.dt=0.005`、`decimation=4` → 50 Hz；专家 NPZ 的 `fps` 必须与 `1/step_dt` 一致（`ResetFromExpertMotion` 会校验）。
- **关节顺序**：动作项 `joint_pos` 使用 `G1_23DOF_DOF_ORDER`，actor 观测 `joint_pos/joint_vel` 必须同序（`preserve_order=True`）；`full_state` 的 GenCoord 关节顺序也必须与动作一致，MaxCoord 连杆顺序由 `full_state_body_names` 固定。
- **AMP 特征布局**：`amp_body_names`（13 连杆）+ `anchor_link_name`，专家与策略样本必须使用相同顺序、四元数约定与 50 Hz 间隔。
- **深度观测**：原始 64×36 单通道 `distance_to_image_plane`，裁剪 `(9,9,14,14)` → 18×36，量程 `(0.3, 2.0)` 归一化到 `[0,1]`；干净帧与 HIW 噪声帧成对采集；replay 存 uint8（`×255`）。
- **想象接口**：起点来自回放（`state`、`prev_action`、`sim_ctx`、waypoint 窗口），每步 actor 输出动作、世界模型推进物理与 latent；速度目标在想象中由固定世界系 waypoint 与预测位姿重算，而非冻结。
- **终止/重置**：`compute_final_obs=True`；自动重置时用 `final_obs` 补终止状态，GUI 重置的终止行标记为无效后继。
- **随机化上下文**：足摩擦、躯干质心、编码器 bias 归一化后作为 `sim_ctx` 输入动力学；增益变化必须同步修改 `IsaacLabSuperAmpAdapter.sim_context`。
- **资产**：USD 使用 Git LFS；项目自有资产放 `src/z_parkour/assets/data`，路径用 `Z_PARKOUR_ASSETS_DIR`。
- **检查点**：视觉版 format_version=4，含 `encoder.*`、`depth_history_length`、`depth_history_stride`、`visual_latent_dim`；加载时会校验表示、关节/连杆顺序、动作 scale 与隐层配置。

## 5. 移植顺序（来自 plan_parkour.md）

1. **地形与目标**：平地 → 一级台阶 → 窄沟；tile 记录起点/走廊/关卡/终点；脚本化轨迹验证直穿、侧绕、跳关、超时。
2. **相机与落地检查**：同源干净/带噪帧、真实时序与复位后历史；验证相机盲区、边缘可见时长、脚底采样点与实际碰撞几何对应。
3. **离线表示与世界模型**：用采集过渡在持出地形上报告多步物理误差、接触 F1、latent 误差、配对距离；与"复制上一 latent"基线对比。
4. **在线 BPTT**：平地和单台阶开始交替采样/拟合/更新，再加窄沟；报告真实仿真有序穿越率、跌倒/超时、落地边缘率、滑移率，并对照想象回报。
5. **对照与混合障碍**：固定种子比较仅重构 / 重构+配对一致 / 不同预测目标 / latent 梯度开关；在持出几何、外参、延迟、结构化缺失下复测。

## 6. 工作约定

- **`reference/` 三个目录只读**，不要在其中改代码；`z_lab` 是上游，除非用户明确要求否则不改。需要修改时先说明改哪个仓库、为什么。
- 新增任务：在 `src/z_parkour/tasks/<family>/config/<robot>/` 下用 `gym.register` 注册，入口 `env_cfg_entry_point`（可再加 agent entry point），并从 `src/z_parkour/tasks/__init__.py` 导入；任务 ID 前缀用 `ZParkour-`。
- 新增机器人/资产：资产配置放 `src/z_parkour/assets`，数据放 `src/z_parkour/assets/data`；关节名、动作顺序、奖励权重放在机器人自己的配置内，公共配置只保留通用逻辑。
- 代码风格：ruff line-length 120、target py312、`select = ["E","F","I","UP","B","SIM"]`；`__init__.py` 忽略 F401/F403；`scripts/**` 忽略 E402。提交前跑 `uv run pre-commit run --all-files`。
- 测试标记：`unit` / `integration` / `smoke` / `kitless`；逻辑改动优先补 unit 或 smoke，涉及仿真时尽量用 `--num_envs 4/16` 小批量。
- 文档与解释使用中文；代码 docstring 与所在模块保持一致（z_lab 上游多为英文，`depth_augmentation.py` 为中文）。
- 不要提交生成物：`logs/`、`outputs/`、`videos/`、`wandb/`、checkpoint、`.venv`。

## 7. 已知差异与坑

- **命名**：原 z_lab 的 `scripts/mimic/` 改为 `scripts/motion/`；`MIMIC_G1_CFG` / `MIMIC_G1_23DOF_CFG` 在本项目直接作为唯一的 `G1_CFG` / `G1_23DOF_CFG`，连杆名常量改为 `*_FULL_STATE_LINK_NAMES`，执行器组名为 `"joints"`。后续从 z_lab 复制任务代码时需要同步改名。
- **Python 版本**：supermimic 原始仓库要求 3.13，z_lab 移植版与 z_parkour 均为 3.12；不要直接复制 `from __future__` 之外的 mjlab 依赖代码。
- **包名**：z_lab 的本地包为 `z-lab-supermimic` / `z-lab-superamp`，模块名分别是 `supermimic` / `superamp`；z_parkour 应避免同名冲突（建议 `z_parkour` 下自带 `world_model` 子包或改名）。
- **依赖**：`pyproject.toml` 依赖已发布的 `isaaclab==3.0.0` wheel，不再使用 `[tool.uv.sources]` 的本地路径；`override-dependencies` 与 z_lab 一致（torch 2.11.0 / torchvision 0.26.0 / usd-exchange 3.0.1）。`rl-games` extra 在发布的 wheel 中不存在，按 z_lab 的方式单独声明。
- **相机与 Newton**：`MultiMeshRayCasterCameraCfg` 需要 `mesh_prim_paths` 指向地形与机器人 visuals；G1 的头部外壳与 torso 共享刚体，需要按 `superamp_vision_env_cfg.py` 中的 prim_expr 排除/包含。
- **TGI 的重依赖**：warp 射线/体素 kernel、`torch.compile`、CUDA graph、异步采集线程、`--vram_gb` 显存预算；移植时先关闭 compile/CUDA graph 跑通正确性，再逐项开启。
- **TGI 的命令接口与 z_lab 不同**：TGI 2.5D 用速度指令、3D 用目标点 + 停留判定；z_lab Parkour 用 tile 目标点转速度指令。移植时需要把 TGI 的 `goal` 语义适配到 z_lab 的 `ParkourGoalCommand` / `waypoint` 布局。
- **世界模型地形条件**：z_lab 当前视觉世界模型只吃深度 latent，不含显式地形特征；TGI 的核心是"地形从仿真可微查询"。两者融合是本项目的关键设计点，需在 `VisionDynamics` 的输入与想象 MDP 中明确取舍。
