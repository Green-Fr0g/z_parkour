"""Camera-input base configuration for Task 1, derived from the Scan task."""

import math

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import MultiMeshRayCasterCameraCfg, patterns
from isaaclab.utils import configclass

from . import scan_env_cfg
from .mdp.events import randomize_camera_mount
from .mdp.observations import HiwDepthImage


@configclass
class Task1SceneCfg(scan_env_cfg.Task1SceneCfg):
    """G1 parkour scene with a depth camera on the D435 mount link."""

    depth_camera = MultiMeshRayCasterCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/torso_link/d435_link",
        mesh_prim_paths=[
            "/World/ground/terrain",
            MultiMeshRayCasterCameraCfg.RaycastTargetCfg(
                prim_expr="{ENV_REGEX_NS}/Robot/(?!torso_link/)[^/]+/visuals",
                track_mesh_transforms=True,
            ),
            MultiMeshRayCasterCameraCfg.RaycastTargetCfg(
                prim_expr="{ENV_REGEX_NS}/Robot/torso_link/visuals/torso_link_23dof_rev_1_0",
                track_mesh_transforms=True,
            ),
            MultiMeshRayCasterCameraCfg.RaycastTargetCfg(
                prim_expr="{ENV_REGEX_NS}/Robot/torso_link/visuals/logo_link",
                track_mesh_transforms=True,
            ),
        ],
        offset=MultiMeshRayCasterCameraCfg.OffsetCfg(
            convention="world",
        ),
        pattern_cfg=patterns.PinholeCameraPatternCfg(
            width=64,
            height=36,
            focal_length=1.0,
            horizontal_aperture=2.0 * math.tan(math.radians(87.0) / 2.0),
            vertical_aperture=2.0 * math.tan(math.radians(58.0) / 2.0),
        ),
        ray_alignment="base",
        update_period=0.02,
        data_types=["distance_to_image_plane"],
        max_distance=3.0,
        depth_clipping_behavior="max",
    )


@configclass
class EventsCfg(scan_env_cfg.EventsCfg):
    """Scan dynamics randomization plus camera installation randomization."""

    camera_mount: EventTerm | None = EventTerm(
        func=randomize_camera_mount,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("depth_camera"),
            "pose_range": {
                "x": (-0.01, 0.01),
                "y": (-0.01, 0.01),
                "z": (-0.01, 0.01),
                "roll": (-math.radians(2), math.radians(2)),
                "pitch": (-math.radians(2), math.radians(2)),
                "yaw": (-math.radians(2), math.radians(2)),
            },
        },
    )


@configclass
class ObservationsCfg(scan_env_cfg.ObservationsCfg):
    """Scan observations with the actor's terrain scan replaced by depth images."""

    @configclass
    class ActorCameraCfg(ObsGroup):
        """Depth image history as CNN channels, newest first."""

        depth = ObsTerm(
            func=HiwDepthImage,
            params={
                "sensor_cfg": SceneEntityCfg("depth_camera"),
                "crop": (15, 3, 14, 14),
                "depth_range": (0.3, 2.0),
                "noise_std": 0.01,
                "patch_hw": (3, 5),
                "patch_probability": 0.1,
                "blur_kernel_size": 3,
                "blur_sigma": 0.8,
                "dropout_probability": 0.01,
                "dropout_mean": 0.5,
                "dropout_std": 0.2,
                "frames": 8,
                "stride": 5,
                "apply_augmentation": True,
            },
            delay_min_lag=0,
            delay_max_lag=1,
        )

        def __post_init__(self) -> None:
            self.enable_corruption = True
            self.concatenate_terms = True

    actor_scan: scan_env_cfg.ObservationsCfg.ActorScanCfg | None = None
    actor_camera: ActorCameraCfg = ActorCameraCfg()


@configclass
class Task1EnvCfg(scan_env_cfg.Task1EnvCfg):
    """Camera Task 1 base configuration; reward weights come from the experiment config."""

    scene: Task1SceneCfg = Task1SceneCfg(
        num_envs=4096,
        env_spacing=2.5,
    )
    events: EventsCfg = EventsCfg()
    observations: ObservationsCfg = ObservationsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.depth_camera.update_period = self.sim.dt * self.decimation

    def play_mode(self) -> None:
        """Use the nominal camera pose and clean depth history for playback."""
        super().play_mode()
        self.events.camera_mount = None
        depth = self.observations.actor_camera.depth
        depth.params["apply_augmentation"] = False
        depth.delay_min_lag = 0
        depth.delay_max_lag = 0
