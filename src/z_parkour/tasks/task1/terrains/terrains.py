"""Task 1 adaptations of built-in Isaac Lab terrain generators."""

from __future__ import annotations

import numpy as np
import trimesh

from isaaclab.terrains import HfWaveTerrainCfg
from isaaclab.terrains.height_field.hf_terrains import wave_terrain
from isaaclab.utils import configclass


def wave_with_spawn(difficulty: float, cfg: WaveTerrainWithSpawnCfg) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    """Generate built-in waves and fade them out around a flat central spawn."""
    meshes, origin = wave_terrain(difficulty, cfg)
    for mesh in meshes:
        xy = mesh.vertices[:, :2] - origin[:2]
        distance = np.max(np.abs(xy), axis=1)
        fade = np.clip((distance - cfg.spawn_half_width) / cfg.spawn_transition, 0.0, 1.0)
        mesh.vertices[:, 2] *= fade
    origin[2] = 0.0
    return meshes, origin


@configclass
class WaveTerrainWithSpawnCfg(HfWaveTerrainCfg):
    """Built-in wave terrain with a level spawn square."""

    function = wave_with_spawn

    spawn_half_width: float = 0.6
    """Half the side length of the spawn square in meters."""

    spawn_transition: float = 0.5
    """Distance in meters over which waves return to full amplitude."""
