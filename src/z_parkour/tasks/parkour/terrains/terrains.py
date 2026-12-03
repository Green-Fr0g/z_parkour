# SPDX-License-Identifier: CC-BY-NC-4.0
"""Height-field and mesh terrain generators for Parkour tiles.

Adapted from Project Instinct's InstinctLab (de6b92f).
https://github.com/project-instinct/InstinctLab/tree/de6b92f
"""

from __future__ import annotations

from collections.abc import Callable
from functools import wraps

import numpy as np
import trimesh

from isaaclab.terrains import SubTerrainBaseCfg
from isaaclab.terrains.height_field import HfTerrainBaseCfg
from isaaclab.terrains.height_field.utils import height_field_to_mesh
from isaaclab.utils import configclass


def _height_field_with_walls[CfgT: ParkourHfTerrainCfg](
    function: Callable[[float, CfgT], tuple[np.ndarray, np.ndarray]],
) -> Callable[[float, CfgT], tuple[list[trimesh.Trimesh], np.ndarray]]:
    """Convert the height field to a mesh and append the configured walls."""
    mesh_function = height_field_to_mesh(function)

    @wraps(function)
    def wrapper(difficulty: float, cfg: CfgT) -> tuple[list[trimesh.Trimesh], np.ndarray]:
        meshes, origin = mesh_function(difficulty, cfg)
        if cfg.add_walls:
            _add_walls(meshes, cfg.wall_prob)
        return meshes, origin

    return wrapper


@_height_field_with_walls
def perlin_terrain(difficulty: float, cfg: HfPerlinTerrainCfg) -> tuple[np.ndarray, np.ndarray]:
    """Generate a flat terrain with difficulty-dependent Perlin roughness."""
    shape = tuple(int(length / cfg.horizontal_scale) for length in cfg.size)
    return _finalize_height_field(np.zeros(shape), difficulty, cfg)


@_height_field_with_walls
def square_gap_terrain(difficulty: float, cfg: HfSquareGapTerrainCfg) -> tuple[np.ndarray, np.ndarray]:
    """Cut a square ring-shaped gap around a central platform."""
    dx, dz = cfg.horizontal_scale, cfg.vertical_scale
    nx, ny = (int(length / dx) for length in cfg.size)
    cx, cy = nx // 2, ny // 2
    half_platform = round(cfg.platform_width / dx) // 2
    gap = round(np.interp(difficulty, (0, 1), cfg.gap_width_range) / dx)
    depth = round(np.random.uniform(*cfg.gap_depth_range) / dz)

    heights = np.zeros((nx, ny))
    outer_half_width = half_platform + gap
    heights[cx - outer_half_width : cx + outer_half_width, cy - outer_half_width : cy + outer_half_width] = -depth
    heights[cx - half_platform : cx + half_platform, cy - half_platform : cy + half_platform] = 0
    return _finalize_height_field(heights, difficulty, cfg)


@_height_field_with_walls
def pyramid_stairs_terrain(difficulty: float, cfg: HfParkourPyramidStairsTerrainCfg) -> tuple[np.ndarray, np.ndarray]:
    """Build concentric steps rising or descending toward the center."""
    dx, dz = cfg.horizontal_scale, cfg.vertical_scale
    nx, ny = (int(length / dx) for length in cfg.size)
    platform = round(cfg.platform_width / dx)
    step = max(1, round(cfg.step_width / dx))
    direction = -1 if cfg.inverted else 1
    step_height = round(direction * np.interp(difficulty, (0, 1), cfg.step_height_range) / dz)

    heights = np.zeros((nx, ny))
    for offset in range(step, (min(nx, ny) - platform - 1) // 2 + step, step):
        heights[offset : nx - offset, offset : ny - offset] = offset // step * step_height
    return _finalize_height_field(heights, difficulty, cfg)


@_height_field_with_walls
def discrete_obstacles_terrain(
    difficulty: float, cfg: HfParkourDiscreteObstaclesTerrainCfg
) -> tuple[np.ndarray, np.ndarray]:
    """Add axis-aligned obstacles and clear a platform in the middle."""
    dx, dz = cfg.horizontal_scale, cfg.vertical_scale
    nx, ny = (int(length / dx) for length in cfg.size)
    cx, cy = nx // 2, ny // 2
    half_platform = round(cfg.platform_width / dx) // 2
    obstacle_height = round(np.interp(difficulty, (0, 1), cfg.obstacle_height_range) / dz)
    min_width, max_width = (round(width / dx) for width in cfg.obstacle_width_range)
    widths = np.arange(min_width, max_width, 4)
    x_candidates = np.arange(1, nx, 4)
    y_candidates = np.arange(1, ny, 4)

    heights = np.zeros((nx, ny))
    for _ in range(cfg.num_obstacles):
        width, length = np.random.choice(widths, size=2)
        x = min(np.random.choice(x_candidates), nx - width - 1)
        y = min(np.random.choice(y_candidates), ny - length - 1)
        heights[x : x + width, y : y + length] = obstacle_height
    heights[cx - half_platform : cx + half_platform, cy - half_platform : cy + half_platform] = 0
    return _finalize_height_field(heights, difficulty, cfg)


@_height_field_with_walls
def inverted_pyramid_sloped_terrain(
    difficulty: float, cfg: HfParkourInvertedPyramidSlopedTerrainCfg
) -> tuple[np.ndarray, np.ndarray]:
    """Make a slope down to a flat platform at the center."""
    dx, dz = cfg.horizontal_scale, cfg.vertical_scale
    nx, ny = (int(length / dx) for length in cfg.size)
    cx, cy = nx // 2, ny // 2
    x = 1 - np.abs(np.arange(nx) - cx) / cx
    y = 1 - np.abs(np.arange(ny) - cy) / cy
    slope = -np.interp(difficulty, (0, 1), cfg.slope_range)
    heights = int(slope * cfg.size[0] / (2 * dz)) * x[:, None] * y[None, :]
    half_platform = int(cfg.platform_width / dx / 2)
    limit = heights[cx - half_platform, cy - half_platform]
    return _finalize_height_field(np.clip(heights, min(0, limit), max(0, limit)), difficulty, cfg)


def _finalize_height_field(
    heights: np.ndarray, difficulty: float, cfg: ParkourHfTerrainCfg
) -> tuple[np.ndarray, np.ndarray]:
    """Apply optional Perlin noise and find the spawn reference height."""
    nx, ny = heights.shape
    dx, dz = cfg.horizontal_scale, cfg.vertical_scale
    cx, cy = nx // 2, ny // 2
    noise_scale = np.interp(difficulty, (0, 1), cfg.noise_range)
    if noise_scale:
        resolution = tuple(int(20 * length) for length in cfg.size)
        shape = (4 * resolution[0], 4 * resolution[1])
        noise = _perlin_octave(shape, resolution)
        noise += 0.25 * _perlin_octave(shape, (2 * resolution[0], 2 * resolution[1]))
        heights += ((noise[:nx, :ny] - noise.mean()) * noise_scale / dz).astype(np.int16)

    samples = np.rint(heights).astype(np.int16)
    radius = int(1.0 / dx)
    origin_z = samples[cx - radius : cx + radius, cy - radius : cy + radius].max() * dz
    return samples, np.array(((nx - 1) * dx / 2, (ny - 1) * dx / 2, origin_z))


def _perlin_octave(shape: tuple[int, int], resolution: tuple[int, int]) -> np.ndarray:
    grid = np.indices(shape).transpose(1, 2, 0) * (np.array(resolution) / shape)
    cells = grid.astype(int)
    fraction = grid - cells
    fade = fraction**3 * (fraction * (6 * fraction - 15) + 10)
    angles = np.random.uniform(0, 2 * np.pi, (resolution[0] + 1, resolution[1] + 1))
    gradients = np.stack((np.cos(angles), np.sin(angles)), axis=-1)
    ramps = []
    for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        gradient = gradients[cells[..., 0] + dx, cells[..., 1] + dy]
        ramps.append(((fraction - (dx, dy)) * gradient).sum(axis=-1))
    low = ramps[0] * (1 - fade[..., 0]) + ramps[1] * fade[..., 0]
    high = ramps[2] * (1 - fade[..., 0]) + ramps[3] * fade[..., 0]
    return (low * (1 - fade[..., 1]) + high * fade[..., 1]) / np.sqrt(2) + 0.5


def random_boxes_terrain(difficulty: float, cfg: MeshRandomBoxesTerrainCfg) -> tuple[list[trimesh.Trimesh], np.ndarray]:
    """Place randomly rotated boxes around a clear central platform."""
    length, width = cfg.size
    origin = np.array((length / 2, width / 2, 0.0))
    meshes = [trimesh.creation.box((length, width, 0), trimesh.transformations.translation_matrix(origin))]
    mean_height = np.interp(difficulty, (0, 1), cfg.box_height_mean)
    platform_width = 1.5
    count = max(1, int(0.3 * length * width / 0.4**2))
    for _ in range(count):
        box_length, box_width = np.random.uniform(0.3, 0.5, 2)
        height = mean_height + np.random.uniform(-0.05, 0.05)
        x = np.random.uniform(box_length / 2, length - box_length / 2)
        y = np.random.uniform(box_width / 2, width - box_width / 2)
        overlaps_platform_x = abs(x - origin[0]) < (platform_width + box_length) / 2
        overlaps_platform_y = abs(y - origin[1]) < (platform_width + box_width) / 2
        if overlaps_platform_x and overlaps_platform_y:
            continue
        translation = trimesh.transformations.translation_matrix((x, y, height / 2))
        rotation = trimesh.transformations.rotation_matrix(np.random.uniform(0, 2 * np.pi), (0, 0, 1))
        meshes.append(trimesh.creation.box((box_length, box_width, height), translation @ rotation))
    if cfg.add_walls:
        _add_walls(meshes, cfg.wall_prob)
    return meshes, origin


def _add_walls(meshes: list[trimesh.Trimesh], probabilities: tuple[float, float, float, float]) -> None:
    """Append walls to the ground mesh at its min/max X and min/max Y boundaries."""
    # The ground mesh defines the boundary even when rotated boxes extend past it.
    (x_min, y_min, _), (x_max, y_max, _) = meshes[0].bounds
    thickness, height = 0.05, 5.0
    walls = (
        ((thickness, y_max - y_min, height), (x_min - thickness / 2, (y_min + y_max) / 2, height / 2)),
        ((thickness, y_max - y_min, height), (x_max + thickness / 2, (y_min + y_max) / 2, height / 2)),
        ((x_max - x_min, thickness, height), ((x_min + x_max) / 2, y_min - thickness / 2, height / 2)),
        ((x_max - x_min, thickness, height), ((x_min + x_max) / 2, y_max + thickness / 2, height / 2)),
    )
    for probability, (extents, center) in zip(probabilities, walls, strict=True):
        if np.random.uniform() < probability:
            meshes.append(trimesh.creation.box(extents, trimesh.transformations.translation_matrix(center)))


@configclass
class ParkourHfTerrainCfg(HfTerrainBaseCfg):
    """Common settings for Parkour height fields."""

    noise_range: tuple[float, float] = (0.0, 0.0)
    """Perlin noise amplitude [m] at the easiest and hardest difficulties."""

    add_walls: bool = False
    """Whether to add boundary walls around the terrain. Defaults to False."""

    wall_prob: tuple[float, float, float, float] = (0.3, 0.3, 0.3, 0.3)
    """Independent wall probabilities at min X, max X, min Y and max Y."""


@configclass
class HfPerlinTerrainCfg(ParkourHfTerrainCfg):
    """Flat terrain with Perlin roughness."""

    function = perlin_terrain


@configclass
class HfSquareGapTerrainCfg(ParkourHfTerrainCfg):
    """Central platform surrounded by a square gap."""

    function = square_gap_terrain

    platform_width: float = 1.5
    """Width [m] of the central platform."""

    gap_width_range: tuple[float, float] = (0.1, 0.7)
    """Gap width [m] at the easiest and hardest difficulties."""

    gap_depth_range: tuple[float, float] = (0.4, 0.6)
    """Range of depths [m] sampled for the gap."""


@configclass
class HfParkourPyramidStairsTerrainCfg(ParkourHfTerrainCfg):
    """Concentric steps that rise toward a central platform."""

    function = pyramid_stairs_terrain

    step_height_range: tuple[float, float] = (0.05, 0.23)
    """Step height [m] at the easiest and hardest difficulties."""

    step_width: float = 0.3
    """Horizontal depth [m] of each step."""

    platform_width: float = 2.5
    """Desired width [m] of the central platform before discretization."""

    inverted: bool = False
    """Whether the steps descend toward the central platform."""


@configclass
class HfParkourInvertedPyramidStairsTerrainCfg(HfParkourPyramidStairsTerrainCfg):
    """Concentric steps that descend toward a central platform."""

    inverted: bool = True


@configclass
class HfParkourDiscreteObstaclesTerrainCfg(ParkourHfTerrainCfg):
    """Axis-aligned height-field obstacles."""

    function = discrete_obstacles_terrain

    obstacle_height_range: tuple[float, float] = (0.05, 0.45)
    """Obstacle height [m] at the easiest and hardest difficulties."""

    obstacle_width_range: tuple[float, float] = (0.8, 1.5)
    """Range of horizontal side lengths [m] used to form the sampling grid."""

    num_obstacles: int = 20
    """Number of rectangles to place before clearing the platform."""

    platform_width: float = 1.5
    """Width [m] of the clear central platform."""


@configclass
class HfParkourInvertedPyramidSlopedTerrainCfg(ParkourHfTerrainCfg):
    """Slope descending from the perimeter to a central platform."""

    function = inverted_pyramid_sloped_terrain

    slope_range: tuple[float, float] = (0.0, 0.7)
    """Slope magnitude at the easiest and hardest difficulties."""

    platform_width: float = 1.5
    """Width [m] used to determine the central platform's elevation."""


@configclass
class MeshRandomBoxesTerrainCfg(SubTerrainBaseCfg):
    """Randomly rotated mesh boxes with a clear central platform.

    Adapted from InstinctLab (de6b92f) under CC BY-NC 4.0.
    https://github.com/project-instinct/InstinctLab/tree/de6b92f
    """

    function = random_boxes_terrain

    box_height_mean: tuple[float, float] = (0.1, 0.4)
    """Mean box height [m] at the easiest and hardest difficulties."""

    add_walls: bool = False
    """Whether to add boundary walls around the terrain. Defaults to False."""

    wall_prob: tuple[float, float, float, float] = (0.3, 0.3, 0.3, 0.3)
    """Independent wall probabilities at min X, max X, min Y and max Y."""
