# SPDX-License-Identifier: CC-BY-NC-4.0
"""Tile terrain preset for Parkour.

The InstinctLab preset is adapted from Project Instinct (de6b92f).

https://github.com/project-instinct/InstinctLab/tree/de6b92f
"""

from isaaclab.terrains import FlatPatchSamplingCfg, TerrainGeneratorCfg

from .importer import ParkourTerrainGenerator
from .terrains import (
    HfParkourDiscreteObstaclesTerrainCfg,
    HfParkourInvertedPyramidSlopedTerrainCfg,
    HfParkourInvertedPyramidStairsTerrainCfg,
    HfParkourPyramidStairsTerrainCfg,
    HfPerlinTerrainCfg,
    HfSquareGapTerrainCfg,
    MeshRandomBoxesTerrainCfg,
)

TILE_TARGET = "target"


def _target_patch_sampling(at_edge: bool = False) -> dict[str, FlatPatchSamplingCfg]:
    patch = FlatPatchSamplingCfg(num_patches=50, patch_radius=[0.05, 0.10, 0.15, 0.20], max_height_diff=0.05)
    if at_edge:
        patch.x_range = (3.7, 3.7)
        patch.y_range = (-1.5, 1.5)
    return {TILE_TARGET: patch}


PARKOUR_TILE_TERRAINS_CFG = TerrainGeneratorCfg(
    class_type=ParkourTerrainGenerator,
    seed=0,
    size=(8.0, 8.0),
    border_width=3.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.05,
    vertical_scale=0.005,
    slope_threshold=1.0,
    curriculum=True,
    sub_terrains={
        "perlin_rough": HfPerlinTerrainCfg(
            proportion=0.05, noise_range=(0.0, 0.1), flat_patch_sampling=_target_patch_sampling()
        ),
        "perlin_rough_stand": HfPerlinTerrainCfg(
            proportion=0.05, noise_range=(0.0, 0.1), flat_patch_sampling=_target_patch_sampling()
        ),
        "square_gaps": HfSquareGapTerrainCfg(
            proportion=0.1,
            platform_width=2.5,
            border_width=1.0,
            flat_patch_sampling=_target_patch_sampling(at_edge=True),
        ),
        "pyramid_stairs": HfParkourPyramidStairsTerrainCfg(
            proportion=0.15,
            step_height_range=(0.05, 0.23),
            platform_width=2.5,
            border_width=1.0,
            noise_range=(0.05, 0.05),
            flat_patch_sampling=_target_patch_sampling(at_edge=True),
        ),
        "pyramid_stairs_high": HfParkourPyramidStairsTerrainCfg(
            proportion=0.1,
            step_height_range=(0.05, 0.45),
            platform_width=4.0,
            step_width=1.5,
            border_width=1.0,
            noise_range=(0.05, 0.05),
            flat_patch_sampling=_target_patch_sampling(at_edge=True),
        ),
        "pyramid_stairs_inv": HfParkourInvertedPyramidStairsTerrainCfg(
            proportion=0.15,
            step_height_range=(0.05, 0.23),
            platform_width=2.5,
            border_width=1.0,
            noise_range=(0.05, 0.05),
            flat_patch_sampling=_target_patch_sampling(at_edge=True),
        ),
        "pyramid_stairs_inv_high": HfParkourInvertedPyramidStairsTerrainCfg(
            proportion=0.1,
            step_height_range=(0.05, 0.45),
            platform_width=4.0,
            step_width=1.5,
            border_width=1.0,
            noise_range=(0.05, 0.05),
            flat_patch_sampling=_target_patch_sampling(at_edge=True),
        ),
        "boxes": HfParkourDiscreteObstaclesTerrainCfg(
            proportion=0.1,
            obstacle_height_range=(0.05, 0.45),
            noise_range=(0.05, 0.05),
            flat_patch_sampling=_target_patch_sampling(),
        ),
        "mesh_boxes": MeshRandomBoxesTerrainCfg(proportion=0.1, flat_patch_sampling=_target_patch_sampling()),
        "hf_pyramid_slope_inv": HfParkourInvertedPyramidSlopedTerrainCfg(
            proportion=0.1,
            slope_range=(0.0, 0.7),
            border_width=1.0,
            flat_patch_sampling=_target_patch_sampling(),
        ),
    },
)
