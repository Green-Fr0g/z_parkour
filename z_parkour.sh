#!/usr/bin/env bash

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

VENV_PATH="${UV_PROJECT_ENVIRONMENT:-.venv}"

die() {
    echo "[错误] $*" >&2
    exit 1
}

ensure_uv() {
    if ! command -v uv >/dev/null 2>&1; then
        command -v curl >/dev/null 2>&1 || die "请先安装 uv 或 curl。"
        echo "[信息] 安装 uv。"
        curl -LsSf https://astral.sh/uv/install.sh | sh
        export PATH="${HOME}/.local/bin:${PATH}"
        command -v uv >/dev/null 2>&1 || die "未找到 uv，请检查 PATH。"
    fi
}

install_project() {
    ensure_uv
    command -v git-lfs >/dev/null 2>&1 || die "请先安装 Git LFS。"
    git lfs install --local >/dev/null
    if [[ -n "$(git remote)" ]]; then
        echo "[信息] 拉取 G1-23 模型和训练动作数据。"
        local lfs_assets='src/z_parkour/assets/models/g1_23/**,src/z_parkour/assets/parkour_data/task1/**,src/z_parkour/assets/parkour_data/task2/climb_58/**'
        git lfs pull --include="$lfs_assets" --exclude=''
    else
        git lfs checkout 'src/z_parkour/assets/models/g1_23/**' \
            'src/z_parkour/assets/parkour_data/task1/**' \
            'src/z_parkour/assets/parkour_data/task2/climb_58/**'
    fi

    if [[ ! -x "${VENV_PATH}/bin/python" ]]; then
        uv venv "${VENV_PATH}" --python 3.12
    fi
    echo "[信息] 安装 z_parkour 并同步 Python 依赖。"
    uv sync --locked --python 3.12 "$@"

    env -u PYTHONPATH uv run --no-sync python - <<'PY'
from importlib.metadata import distribution, version
from pathlib import Path

import gymnasium as gym
import mujoco
import rsl_rl
from pxr import Usd, UsdPhysics
from rsl_rl.algorithms import PPO

from z_parkour.assets.robots.g1_23 import G1_23DOF_CFG, G1_23DOF_DOF_ORDER

project = distribution("z_parkour")
task_entry = project.entry_points.select(group="isaaclab.tasks", name="z_parkour")
if not task_entry:
    raise SystemExit("z_parkour 缺少 Isaac Lab 任务发现入口。")
task_entry["z_parkour"].load()
gym.spec("Z-Parkour-Task1-Scan-v0")
gym.spec("Z-Parkour-Task2-Tracking-Climb58-v0")

rsl_source = Path(rsl_rl.__file__).resolve().parent
if rsl_source != Path("src/rsl_rl/rsl_rl").resolve():
    raise SystemExit(f"未从项目源码加载 RSL-RL：{rsl_source}")

stage = Usd.Stage.Open(G1_23DOF_CFG.spawn.usd_path)
joints = {prim.GetName() for prim in stage.Traverse() if prim.IsA(UsdPhysics.RevoluteJoint)}
if joints != set(G1_23DOF_DOF_ORDER):
    raise SystemExit("G1-23 模型不完整，请检查 Git LFS 资产。")

print(f"Isaac Lab {version('isaaclab')} | MuJoCo {mujoco.__version__}")
print(f"RSL-RL {version('rsl-rl-lib-extras')} ({PPO.__name__}): {rsl_source}")
print(f"G1-23 USD: {stage.GetRootLayer().realPath}")
PY
    echo "[完成] z_parkour 安装完成。"
}

case "${1:-}" in
    -i|--install)
        shift
        install_project "$@"
        ;;
    -l|--list)
        shift
        command -v uv >/dev/null 2>&1 || die "请先运行 ./z_parkour.sh -i。"
        [[ -x "${VENV_PATH}/bin/python" ]] || die "请先运行 ./z_parkour.sh -i。"
        env -u PYTHONPATH uv run --no-sync isaaclab list_envs "$@"
        ;;
    -h|--help|"")
        cat <<'EOF'
用法：
  ./z_parkour.sh -i [uv sync 参数]      拉取 G1-23 模型，安装并校验环境
  ./z_parkour.sh -l [list_envs 参数]    列出 Isaac Lab 环境

示例：./z_parkour.sh -i --extra isaacsim
EOF
        ;;
    *)
        die "未知选项 '$1'。使用 ./z_parkour.sh --help 查看用法。"
        ;;
esac
