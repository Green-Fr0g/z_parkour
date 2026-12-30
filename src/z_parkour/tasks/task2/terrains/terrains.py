from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.sim import CollisionPropertiesCfg


def compute_clip_offsets(
    motion_files: Sequence[str | Path], margin_ratio: float = 0.1, min_dim: float = 3.0
) -> tuple[list[tuple[float, float, float]], float]:
    """Lay motion clips out on a grid by their root-trajectory XY bounds.

    Mirrors php_parkour ``compute_motion_grids``: each clip gets a cell of the
    largest clip bounding box (at least ``min_dim`` per axis) plus margin, and
    is translated so its bbox minimum sits at the cell origin. Returns the
    per-clip world offsets and the environment spacing (cell size + 1 m).
    """
    mins, maxs = [], []
    for path in motion_files:
        with np.load(path, allow_pickle=True) as data:
            root_xy = np.asarray(data["body_positions"])[:, 0, :2]
        mins.append(root_xy.min(axis=0))
        maxs.append(root_xy.max(axis=0))
    mins = np.asarray(mins)
    maxs = np.asarray(maxs)
    sizes = np.maximum(maxs - mins, 1e-6)
    width = max(float(sizes[:, 0].max()), min_dim)
    height = max(float(sizes[:, 1].max()), min_dim)

    num_clips = len(motion_files)
    cols = math.ceil(math.sqrt(num_clips))
    stride_x = width * (1.0 + margin_ratio) + 0.2
    stride_y = height * (1.0 + margin_ratio) + 0.2
    origins = np.zeros((num_clips, 2))
    for i in range(num_clips):
        origins[i, 0] = (i % cols) * stride_x
        origins[i, 1] = (i // cols) * stride_y
    offsets_xy = origins - mins
    offsets = [(float(x), float(y), 0.0) for x, y in offsets_xy]
    env_spacing = max(stride_x, stride_y) + 1.0
    return offsets, env_spacing


def assemble_motion_dataset(dataset_dir: str | Path) -> dict:
    """Recursively load motion clips and their terrain JSONs in path order.

    每个动作 ``<clip>.npz`` 同目录下的 ``<clip>_terrain.json`` 描述其地形。
    片段按 root 轨迹包围盒做网格布局，地形几何体随片段平移。
    返回值可直接写入环境配置：``{"motion_files", "clip_offsets",
    "env_spacing", "terrain_assets"}``。
    """
    dataset_dir = Path(dataset_dir).expanduser()
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"动作数据目录不存在：{dataset_dir}")
    motion_files = sorted(path for path in dataset_dir.rglob("*.npz") if path.is_file())
    if not motion_files:
        raise FileNotFoundError(f"动作数据目录下未找到 .npz 文件：{dataset_dir}")

    clip_offsets, env_spacing = compute_clip_offsets(motion_files)
    terrain_assets = []
    for clip_index, (motion_path, offset) in enumerate(zip(motion_files, clip_offsets, strict=True)):
        terrain_json = motion_path.with_name(f"{motion_path.stem}_terrain.json")
        if not terrain_json.is_file():
            raise FileNotFoundError(f"地形描述不存在：{terrain_json}")
        terrain_assets.extend(
            terrain_assets_from_json(
                terrain_json, offset=offset, prim_path=f"{{ENV_REGEX_NS}}/Terrain/clip_{clip_index}"
            )
        )
    return {
        "motion_files": [str(path) for path in motion_files],
        "clip_offsets": clip_offsets,
        "env_spacing": env_spacing,
        "terrain_assets": terrain_assets,
    }


def terrain_assets_from_json(
    terrain_json_path: Path,
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    *,
    prim_path: str = "{ENV_REGEX_NS}/Terrain",
) -> list[AssetBaseCfg]:
    """Parse the terrain JSON into static collision assets, one per geometry.

    `offset` shifts every geometry, pairing with motion clip translations.
    `prim_path` is the parent path for all geometries in this file.
    Quaternion fields are stored in Isaac Lab's native xyzw order.
    """
    terrain = json.loads(Path(terrain_json_path).read_text())
    assets: list[AssetBaseCfg] = []
    for index, geometry in enumerate(terrain.get("geometries", [])):
        if geometry["type"] != "box":
            raise ValueError(f"Unsupported terrain geometry type: {geometry['type']}")
        pos = tuple(p + o for p, o in zip(geometry["pos"], offset, strict=True))
        assets.append(
            AssetBaseCfg(
                prim_path=f"{prim_path}/geometry_{index}",
                spawn=sim_utils.CuboidCfg(
                    size=tuple(geometry["size"]),
                    collision_props=CollisionPropertiesCfg(),
                    physics_material=sim_utils.RigidBodyMaterialCfg(
                        friction_combine_mode="multiply",
                        restitution_combine_mode="multiply",
                        static_friction=1.0,
                        dynamic_friction=1.0,
                    ),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.35, 0.38, 0.4)),
                ),
                init_state=AssetBaseCfg.InitialStateCfg(
                    pos=pos,
                    rot=tuple(geometry["quat"]),
                ),
            )
        )
    if not assets:
        raise ValueError(f"Terrain JSON '{terrain_json_path}' contains no geometries.")
    return assets
