# z_parkour 开发指南

本指南根据相邻仓库 `../z_lab` 的 `CLAUDE.md`、`README.md`、`pyproject.toml` 和实际源码整理。沿用它的任务分层与编码风格；依赖版本、资产路径和运行命令以 `z_parkour` 自己的配置为准。

## 参考项目：z_lab

`z_lab` 是 Isaac Lab 的下游强化学习项目，采用 Python 3.12、`uv`、Git LFS 和 `src` 布局。它使用包索引安装 Isaac Lab 3.0.0，将项目维护的训练算法作为独立的可编辑包安装。任务以 Isaac Lab 的 Manager-Based 环境为主。

```text
../z_lab/
├── assets/                         # USD 模型和原始参考动作
│   ├── models/{g1,g1_23,dr02}/
│   └── motions/{amp,config,motion_tracking}/
├── src/
│   ├── algorithms/{rsl_rl,superamp,supermimic}/  # 独立算法包
│   └── z_lab/
│       ├── assets/robots/           # ArticulationCfg、关节顺序和机型常量
│       └── tasks/                   # 按任务家族组织
│           ├── locomotion/          # 速度跟踪；共享场景、环境配置和 MDP 项
│           ├── dreamwaq/            # 带速度估计和历史观测的步态训练
│           └── {amp,mimic,superamp,supermimic}/
├── scripts/                        # 入口脚本、资产转换、动作预处理
├── tests/                          # 注册、MDP 和算法测试
└── z_lab.sh                         # 安装、列任务、训练、播放
```

具体参考：

- [`locomotion_env_cfg.py`](../z_lab/src/z_lab/tasks/locomotion/locomotion_env_cfg.py) 声明共享场景、观测、动作、奖励、事件和课程。
- [`locomotion/config/g1_23dof/`](../z_lab/src/z_lab/tasks/locomotion/config/g1_23dof/) 包含机型专属的环境配置、`gym.register` 和 `agents/rsl_rl_ppo_cfg.py`。其他任务如 DreamWaQ 的同机型目录名为 `g1_23`。
- [`locomotion/mdp/`](../z_lab/src/z_lab/tasks/locomotion/mdp/) 按职责实现 MDP 项；[`tests/test_registration.py`](../z_lab/tests/test_registration.py) 检查任务 ID 和配置入口。
- `z_lab` 通过 `isaaclab.tasks` 入口发现任务包，再从机型配置包注册任务。其资产路径在源码中指向仓库的 `assets/`，打包后指向 `z_lab/assets/data/`。

## 本项目：z_parkour

- 使用 **Python 3.12、Isaac Lab 3.1.0**，默认物理后端为 Newton/MJWarp。Isaac Lab 从包索引安装；`src/rsl_rl/` 保存配套的 `rsl-rl-lib-extras==6.0.0.2`（上游 `extras-v6.0.0.2`），由 `uv` 按可编辑模式安装。
- 项目机器人为 **Unitree G1 23-DOF (`g1_23`)**。机器人配置与关节、连杆常量放在 `src/z_parkour/assets/robots/g1_23.py`；USD 模型和依赖层保存在 `src/z_parkour/assets/models/g1_23/`。从 `Z_PARKOUR_ASSETS_DIR` 拼接路径，向要求字符串的字段传 `str(path)`，避免硬编码工作目录。
- 复用 `G1_23DOF_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")` 创建场景配置。策略动作和关节观测使用 `G1_23DOF_DOF_ORDER`；通过名称筛选关节时保留配置顺序。USD 入口为足底碰撞覆盖层 `g1_23dof_rev_1_0_mjlab_feet.usda`，移动资产时保持各层的相对引用。
- 当前项目提供资产，还没有自有任务注册。新增 Parkour 任务时，按以下结构放置实际用到的文件，再由 `[project.entry-points."isaaclab.tasks"]` 指向 `z_parkour.tasks`，从机型配置包完成 Gymnasium 注册：

```text
src/z_parkour/tasks/parkour/
├── __init__.py                     # 导入配置包以触发注册
├── parkour_env_cfg.py               # 共享场景和环境配置
├── mdp/                            # 指令、观测、奖励、终止、事件、课程等
├── terrains/                       # 有独立地形生成或导入逻辑时使用
└── config/
    ├── __init__.py
    └── g1_23/
        ├── __init__.py             # gym.register；配置入口用 模块:类名
        ├── parkour_env_cfg.py       # 机器人绑定、足端、传感器和任务参数
        └── agents/
            ├── __init__.py
            └── rsl_rl_ppo_cfg.py   # 网络、观测组和 PPO runner 参数
```

## 编码风格

- **配置显式声明。** 使用 `@configclass`。共享环境声明通用场景和 MDP 项，用 `dataclasses.MISSING` 标记机型必须绑定的字段。机型子类在 `__post_init__()` 中先调用 `super()`，再按场景、动作、观测、事件和奖励逐项覆盖；避免在配置层使用 `getattr()`、`setattr()` 或批量绑定。
- **按需启用奖励。** 机型决定是否启用的共享奖励默认 `weight=0.0`，实际权重、关节和连杆选择放在机型配置。`mdp/rewards.py` 等模块实现计算，配置负责组合和赋参。优先复用 Isaac Lab 或任务家族已有项。
- **按职责拆分 MDP。** 依据实际需要使用 `actions.py`、`commands.py`、`observations.py`、`rewards.py`、`terminations.py`、`events.py`、`curriculums.py`、`physics.py`；`mdp/__init__.py` 汇总配置需要的入口。自定义指令使用 `CommandTerm`，有状态的观测和奖励使用 `ManagerTermBase`，按 `env_ids` 重置相应环境的缓存。
- **并行环境用批量张量。** 每个控制步的计算用布尔掩码、广播和索引，避免逐环境 Python 循环。跨场景、训练和部署传递观测或动作时，确认张量形状、顺序、单位和坐标系一致。
- **格式由 Ruff 管理。** 行长 120，目标 `py312`。导入顺序为 `future` → 标准库 → 第三方 → `isaaclab` → `isaaclab-rl` → `isaaclab-tasks` → `isaaclab-assets` → 项目包 → 相对导入。具体分组以本项目 `pyproject.toml` 为准。
- **公共接口可读。** 模块 docstring 说明职责；新增公共接口写清类型、参数和返回值，复杂张量注明形状和坐标系。沿用 Google 风格 docstring，在有明确公开接口的模块用 `__all__`。保留上游源码的版权声明。
- **脚本保持薄入口。** 根目录 Bash 脚本统一分发命令，在仓库根目录执行，使用 `set -euo pipefail`，并把参数透传给 `uv` 或 Isaac Lab。环境逻辑和算法放在各自的 Python 包中。

## 本项目检查与提交

```bash
./z_parkour.sh -i                        # 拉取 LFS 模型，按 uv.lock 安装并校验
./z_parkour.sh -l --show_presets           # 查看当前可用的任务和后端
uv run ruff check src/z_parkour scripts tests
uv run ruff format --check src/z_parkour scripts tests
env -u PYTHONPATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run python -m pytest -q
git diff --check
```

- 按改动验证对应入口：资产改动检查 USD 能组成 23 个关节；任务改动检查任务注册、环境和 agent 配置能加载，必要时用 Newton 做短程无界面运行；MDP 逻辑优先用小批量张量验证。pytest 配置提供 `unit`、`integration`、`smoke`、`kitless` 标记。
- USD 大文件按 `.gitattributes` 走 Git LFS。`docs/` 放本地论文，不提交；训练日志、输出、缓存和生成的检查点也不进 Git。
- 需要提交时，沿用 `z_lab` 的 `<type>(<scope>): <中文动宾短标题>`，`scope` 可省略，标题不带句号。提交前用 `git status -sb` 和 `git diff --cached` 核对范围。
