#!/usr/bin/env bash

# z_parkour 统一入口脚本。
# -i/--install: 拉取资产、安装并校验 AMP-PPO 环境、转换 G1-23 walk 动作
# -l/--list:    列出已注册任务

set -euo pipefail

Z_PARKOUR_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${Z_PARKOUR_PATH}"

PYTHON_VERSION="3.12"
# 与 uv 保持一致：允许用 UV_PROJECT_ENVIRONMENT 指定虚拟环境位置。
VENV_PATH="${UV_PROJECT_ENVIRONMENT:-${Z_PARKOUR_PATH}/.venv}"

die() {
    echo "[错误] $*" >&2
    exit 1
}

info() {
    echo "[信息] $*"
}

require_command() {
    command -v "$1" >/dev/null 2>&1 || die "找不到命令 '$1'，请先安装后重试。"
}

install_uv() {
    require_command curl
    info "安装 uv。"
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="${HOME}/.local/bin:${PATH}"
    require_command uv
    uv --version
}

ensure_uv() {
    if ! command -v uv >/dev/null 2>&1; then
        info "未检测到 uv，自动安装。"
        install_uv
    fi
    uv --version
}

ensure_git_lfs() {
    if ! command -v git-lfs >/dev/null 2>&1; then
        die "找不到 git-lfs。请先安装：sudo apt install git-lfs（或参考 https://git-lfs.com）。"
    fi
    git lfs install >/dev/null
    info "Git LFS：$(git lfs version)"
}

pull_lfs_assets() {
    # 资产目录很多时只拉取实际存在的路径，避免无意义地拉整个历史。
    local asset_dirs=(
        "src/z_parkour/assets/data/models"
        "src/z_parkour/assets/data/motions"
    )
    local existing=()
    for dir in "${asset_dirs[@]}"; do
        [[ -d "${dir}" ]] && existing+=("${dir}")
    done
    if [[ ${#existing[@]} -eq 0 ]]; then
        info "未发现资产目录，跳过 Git LFS 拉取。"
        return
    fi
    info "拉取 Git LFS 资产：${existing[*]}"
    git lfs pull --include="$(IFS=,; echo "${existing[*]}")"
}

create_venv() {
    if [[ -x "${VENV_PATH}/bin/python" ]]; then
        info "复用已有虚拟环境：${VENV_PATH}"
    else
        info "创建 Python ${PYTHON_VERSION} 虚拟环境：${VENV_PATH}"
        uv venv "${VENV_PATH}" --python "${PYTHON_VERSION}"
    fi
}

sync_dependencies() {
    local extras=("$@")
    if [[ -f uv.lock ]]; then
        info "按 uv.lock 同步依赖（可复现）${extras[*]:+，额外：${extras[*]}}。"
        uv sync --locked "${extras[@]}"
    else
        info "未找到 uv.lock，生成锁文件并同步依赖。"
        uv lock
        uv sync "${extras[@]}"
    fi
}

verify_environment() {
    info "校验环境。"
    uv run --no-sync python - <<'PY'
import importlib
import platform
import sys
from pathlib import Path

print(f"Python: {sys.version.split()[0]} ({platform.system()} {platform.machine()})")

import torch

print(f"torch: {torch.__version__} | CUDA 可用: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA 设备: {torch.cuda.get_device_name(0)}")

modules = [
    "isaaclab",
    "isaaclab_tasks",
    "isaaclab_newton",
    "isaaclab_physx",
    "isaaclab_rl",
    "isaaclab_assets",
    "rsl_rl.algorithms.amp_ppo",
    "tensorboard",
    "viser",
    "z_parkour",
]
missing = []
for name in modules:
    try:
        module = importlib.import_module(name)
    except Exception as exc:  # noqa: BLE001 - 只为汇总缺失模块
        missing.append(f"{name}: {exc}")
        continue
    print(f"{name}: {getattr(module, '__file__', '<namespace>')}")

from z_parkour.assets import Z_PARKOUR_ASSETS_DIR
from z_parkour.assets.robots import dr02, g1, g1_23

for robot, cfg, scale in (
    ("g1", g1.G1_CFG, g1.G1_ACTION_SCALE),
    ("g1_23", g1_23.G1_23DOF_CFG, g1_23.G1_23DOF_ACTION_SCALE),
    ("dr02", dr02.DR02_CFG, dr02.DR02_ACTION_SCALE),
):
    usd = cfg.spawn.usd_path
    print(f"{robot}: actuators={list(cfg.actuators)} joints={len(scale)} usd_exists={Path(usd).is_file()}")

print(f"assets: {Z_PARKOUR_ASSETS_DIR}")

if missing:
    raise SystemExit("缺失或无法导入：\n  " + "\n  ".join(missing))
PY
}

convert_g1_23_walk() {
    info "转换 G1-23 walk 专家动作（50 FPS）。"
    uv run --no-sync python scripts/motion/config_csv_to_npz.py \
        --config src/z_parkour/assets/data/motions/config/g1_23_amp_walk.yaml \
        --output_dir src/z_parkour/tasks/parkour/config/g1_23/motions \
        --output_fps 50 \
        --physics newton_mjwarp \
        --device cpu \
        --headless
}

install_project() {
    ensure_uv
    ensure_git_lfs
    pull_lfs_assets
    create_venv
    sync_dependencies "$@"
    verify_environment
    convert_g1_23_walk
    info "z_parkour 安装完成。"
}

list_tasks() {
    ensure_uv
    [[ -x "${VENV_PATH}/bin/python" ]] || die "未发现虚拟环境 ${VENV_PATH}，请先执行 ./z_parkour.sh -i。"
    uv run --no-sync isaaclab list_envs "$@"
}

case "${1:-}" in
    -i|--install)
        shift
        install_project "$@"
        ;;
    -l|--list)
        shift
        list_tasks "$@"
        ;;
    -h|--help|"")
        cat <<'EOF'
用法：
  ./z_parkour.sh -i                拉取资产、安装 AMP-PPO 环境并转换 G1-23 walk 动作
  ./z_parkour.sh -l                列出已注册训练任务

示例：
  ./z_parkour.sh -i
  ./z_parkour.sh -l

说明：
  -i 会在缺少 uv 时自动安装 uv。
  额外依赖通过 -i 透传给 uv sync，例如 ./z_parkour.sh -i --extra isaacsim
EOF
        ;;
    *)
        die "未知选项 '$1'。使用 './z_parkour.sh --help' 查看用法。"
        ;;
esac
