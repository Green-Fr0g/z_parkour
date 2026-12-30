"""Curriculum and goal patch configuration for Task 1 terrain."""

from isaaclab.terrains import (
    FlatPatchSamplingCfg,
    HfInvertedPyramidSlopedTerrainCfg,
    HfPyramidSlopedTerrainCfg,
    MeshInvertedPyramidStairsTerrainCfg,
    MeshPlaneTerrainCfg,
    MeshPyramidStairsTerrainCfg,
    TerrainGeneratorCfg,
)

from .terrains import WaveTerrainWithSpawnCfg

TARGET_PATCHES = {
    "target_neg_x": FlatPatchSamplingCfg(
        num_patches=8, patch_radius=0.20, x_range=(-3.75, -3.75), y_range=(-1.2, 1.2), max_height_diff=0.01
    ),
    "target_pos_x": FlatPatchSamplingCfg(
        num_patches=8, patch_radius=0.20, x_range=(3.75, 3.75), y_range=(-1.2, 1.2), max_height_diff=0.01
    ),
    "target_neg_y": FlatPatchSamplingCfg(
        num_patches=8, patch_radius=0.20, x_range=(-1.2, 1.2), y_range=(-3.75, -3.75), max_height_diff=0.01
    ),
    "target_pos_y": FlatPatchSamplingCfg(
        num_patches=8, patch_radius=0.20, x_range=(-1.2, 1.2), y_range=(3.75, 3.75), max_height_diff=0.01
    ),
}

TASK1_TERRAIN_GENERATOR_CFG = TerrainGeneratorCfg(
    seed=0,
    size=(8.0, 8.0),
    border_width=3.0,
    num_rows=10,
    num_cols=8,
    curriculum=True,
    sub_terrains={
        "two_steps_up": MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.125,
            step_height_range=(0.10, 0.27),
            step_width=1.1,
            platform_width=2.5,
            border_width=1.7,
            flat_patch_sampling=TARGET_PATCHES,
        ),
        "two_steps_down": MeshPyramidStairsTerrainCfg(
            proportion=0.125,
            step_height_range=(0.10, 0.27),
            step_width=1.1,
            platform_width=2.5,
            border_width=1.7,
            flat_patch_sampling=TARGET_PATCHES,
        ),
        "stairs_up": MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.125,
            step_height_range=(0.05, 0.35),
            step_width=0.35,
            platform_width=2.5,
            border_width=1.0,
            flat_patch_sampling=TARGET_PATCHES,
        ),
        "stairs_down": MeshPyramidStairsTerrainCfg(
            proportion=0.125,
            step_height_range=(0.05, 0.35),
            step_width=0.35,
            platform_width=2.5,
            border_width=1.0,
            flat_patch_sampling=TARGET_PATCHES,
        ),
        "ramp_up": HfPyramidSlopedTerrainCfg(
            proportion=0.125,
            slope_range=(0.05, 0.13),
            platform_width=1.0,
            border_width=0.5,
            flat_patch_sampling=TARGET_PATCHES,
        ),
        "ramp_down": HfInvertedPyramidSlopedTerrainCfg(
            proportion=0.125,
            slope_range=(0.05, 0.13),
            platform_width=1.0,
            border_width=0.5,
            flat_patch_sampling=TARGET_PATCHES,
        ),
        "rough": WaveTerrainWithSpawnCfg(
            proportion=0.125,
            amplitude_range=(0.02, 0.1),
            num_waves=4,
            border_width=0.5,
            flat_patch_sampling=TARGET_PATCHES,
        ),
        "flat": MeshPlaneTerrainCfg(proportion=0.125, flat_patch_sampling=TARGET_PATCHES),
    },
)
