"""Task 1 adaptations of built-in Isaac Lab terrain generators."""

from __future__ import annotations

import numpy as np
import trimesh

from isaaclab.terrains import HfWaveTerrainCfg, SubTerrainBaseCfg
from isaaclab.terrains.height_field.hf_terrains import wave_terrain
from isaaclab.utils import configclass


def ramp_terrain(difficulty: float, cfg: RampTerrainCfg) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    """Connect a flat central spawn to flat landings via opposite slopes."""
    half_length, half_width = np.asarray(cfg.size) / 2
    ramp_end = half_length - cfg.landing_width
    x = np.array([-half_length, -ramp_end, -cfg.spawn_half_width, cfg.spawn_half_width, ramp_end, half_length])
    slope = np.interp(difficulty, (0.0, 1.0), cfg.slope_range)
    z = np.sign(x) * slope * (np.minimum(np.abs(x), ramp_end) - cfg.spawn_half_width).clip(min=0)
    vertices = [(px + half_length, py, pz) for px, pz in zip(x, z, strict=True) for py in (0.0, 2 * half_width)]
    faces = [(i, i + 2, i + 1) for i in range(0, 2 * (len(x) - 1), 2)]
    faces += [(i + 1, i + 2, i + 3) for i in range(0, 2 * (len(x) - 1), 2)]
    return [trimesh.Trimesh(vertices=vertices, faces=faces, process=False)], np.array([half_length, half_width, 0.0])


@configclass
class RampTerrainCfg(SubTerrainBaseCfg):
    """A bidirectional ramp with a flat spawn and landings."""

    function = ramp_terrain
    slope_range: tuple[float, float] = (0.05, 0.13)
    spawn_half_width: float = 0.5
    landing_width: float = 0.55


def wave_with_spawn(difficulty: float, cfg: WaveTerrainWithSpawnCfg) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    """Scale one wave profile continuously and flatten the spawn and both landings."""
    meshes, origin = wave_terrain(1.0, cfg)
    amplitude = np.interp(difficulty, (0.0, 1.0), cfg.amplitude_range)
    for mesh in meshes:
        xy = mesh.vertices[:, :2] - origin[:2]
        distance = np.max(np.abs(xy), axis=1)
        spawn_fade = np.clip((distance - cfg.spawn_half_width) / cfg.spawn_transition, 0.0, 1.0)
        landing_distance = cfg.size[0] / 2 - cfg.landing_width - np.abs(xy[:, 0])
        landing_fade = np.clip(landing_distance / cfg.spawn_transition, 0.0, 1.0)
        mesh.vertices[:, 2] *= amplitude / cfg.amplitude_range[1] * spawn_fade * landing_fade
    origin[2] = 0.0
    return meshes, origin


@configclass
class WaveTerrainWithSpawnCfg(HfWaveTerrainCfg):
    """Built-in wave terrain with a level spawn square and end landings."""

    function = wave_with_spawn

    spawn_half_width: float = 0.6
    """Half the side length of the spawn square in meters."""

    spawn_transition: float = 0.5
    """Distance in meters over which waves return to full amplitude."""

    landing_width: float = 0.55
