"""Curriculum and goal patch configuration for Task 1 terrain."""

from isaaclab.terrains import (
    FlatPatchSamplingCfg,
    MeshInvertedPyramidStairsTerrainCfg,
    MeshPyramidStairsTerrainCfg,
    TerrainGeneratorCfg,
)

from .terrains import RampTerrainCfg, WaveTerrainWithSpawnCfg

TARGET_PATCHES = {
    "target_neg_x": FlatPatchSamplingCfg(
        num_patches=8, patch_radius=0.20, x_range=(-3.7, -3.7), y_range=(-1.2, 1.2), max_height_diff=0.01
    ),
    "target_pos_x": FlatPatchSamplingCfg(
        num_patches=8, patch_radius=0.20, x_range=(3.7, 3.7), y_range=(-1.2, 1.2), max_height_diff=0.01
    ),
}

TASK1_TERRAIN_GENERATOR_CFG = TerrainGeneratorCfg(
    seed=0,
    size=(8.0, 8.0),
    border_width=3.0,
    num_rows=10,
    num_cols=20,
    curriculum=True,
    sub_terrains={
        "two_steps_up": MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.20,
            step_height_range=(0.10, 0.27),
            step_width=1.1,
            platform_width=2.5,
            border_width=1.7,
            flat_patch_sampling=TARGET_PATCHES,
        ),
        "two_steps_down": MeshPyramidStairsTerrainCfg(
            proportion=0.20,
            step_height_range=(0.10, 0.27),
            step_width=1.1,
            platform_width=2.5,
            border_width=1.7,
            flat_patch_sampling=TARGET_PATCHES,
        ),
        "stairs_up": MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.15,
            step_height_range=(0.05, 0.35),
            step_width=0.35,
            platform_width=2.5,
            border_width=1.35,
            flat_patch_sampling=TARGET_PATCHES,
        ),
        "stairs_down": MeshPyramidStairsTerrainCfg(
            proportion=0.15,
            step_height_range=(0.05, 0.35),
            step_width=0.35,
            platform_width=2.5,
            border_width=1.35,
            flat_patch_sampling=TARGET_PATCHES,
        ),
        "ramp": RampTerrainCfg(
            proportion=0.15,
            slope_range=(0.05, 0.13),
            flat_patch_sampling=TARGET_PATCHES,
        ),
        "rough": WaveTerrainWithSpawnCfg(
            proportion=0.15,
            amplitude_range=(0.02, 0.1),
            num_waves=4,
            border_width=0.5,
            flat_patch_sampling=TARGET_PATCHES,
        ),
    },
)
